package grad

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// The base every deployed-model handle shares (docs/MODEL_CONTRACTS.md): name and version
// resolution, the cached contract, retries under a hard deadline, typed errors and batching.

const (
	// ContractTTL is how long a contract is reused before it is refreshed in the background.
	ContractTTL = 5 * time.Minute
	// ContractLoadTimeout bounds a background contract load.
	ContractLoadTimeout = 10 * time.Second
	// DefaultModelTimeout bounds a deployed-model call (retries and the first contract load included).
	DefaultModelTimeout = 30 * time.Second
	// DefaultConcurrency is how many calls a *Many batch runs at once.
	DefaultConcurrency = 8
	generationIDHeader = "X-Gradiated-Generation-Id"
)

// ModelRef is a parsed model name: "name", "name@version", "name@live", "org/name", "org/name/version".
type ModelRef struct {
	Model string
	Org   string
	// Version is "" for the production version.
	Version string
}

// ParseModelRef parses a deployed model's name.
func ParseModelRef(name string) (ModelRef, error) {
	text := strings.TrimSpace(name)
	if text == "" {
		return ModelRef{}, fmt.Errorf("grad: model name is required, e.g. \"support-triage\" or \"support-triage@v3\"")
	}
	pinned, hasPin := "", false
	if i := strings.Index(text, "@"); i >= 0 {
		text, pinned, hasPin = text[:i], text[i+1:], true
	}
	parts := strings.Split(text, "/")
	if len(parts) == 3 && !hasPin {
		parts, pinned, hasPin = parts[:2], parts[2], true
	}
	if len(parts) > 2 || contains(parts, "") || (hasPin && (pinned == "" || strings.Contains(pinned, "/"))) {
		return ModelRef{}, fmt.Errorf("grad: model name %q must be \"name\", \"name@version\", \"org/name\" or \"org/name/version\"", name)
	}
	ref := ModelRef{Model: parts[len(parts)-1]}
	if len(parts) == 2 {
		ref.Org = parts[0]
	}
	if pinned != "live" {
		ref.Version = pinned
	}
	return ref, nil
}

func (r ModelRef) String() string {
	s := r.Model
	if r.Org != "" {
		s = r.Org + "/" + s
	}
	if r.Version != "" {
		s += "@" + r.Version
	}
	return s
}

type cloudIdentity struct {
	workspaceID string
	org         string
}

type getter func(ctx context.Context, path string, out any) error

// identity is the workspace and organization of the client's credential, read once per client.
func (c *Client) identity(ctx context.Context, get getter) (*cloudIdentity, error) {
	c.identityMu.Lock()
	cached := c.identityID
	c.identityMu.Unlock()
	if cached != nil {
		return cached, nil
	}
	var whoami struct {
		WorkspaceID    string `json:"workspace_id"`
		DeploymentMode string `json:"deployment_mode"`
	}
	if err := get(ctx, "/v1/whoami", &whoami); err != nil {
		return nil, err
	}
	if whoami.DeploymentMode != "cloud" {
		mode := whoami.DeploymentMode
		if mode == "" {
			mode = "self-hosted"
		}
		return nil, modelError(ErrModelNotFound, "cloud_only", fmt.Sprintf("grad: deployed models are served on Gradiated Cloud only; this is a %s grad server. Download the artifact and use the reference loaders in docs/ARTIFACT_FORMATS.md instead", mode), nil)
	}
	var credential struct {
		WorkspaceID      string `json:"workspace_id"`
		OrganizationSlug string `json:"organization_slug"`
	}
	if err := get(ctx, "/api/v1/credentials/current", &credential); err != nil {
		return nil, err
	}
	if credential.WorkspaceID == "" {
		credential.WorkspaceID = whoami.WorkspaceID
	}
	if credential.WorkspaceID == "" || credential.OrganizationSlug == "" {
		return nil, modelError(ErrModelNotFound, "cloud_only", "grad: could not resolve the workspace and organization of this API key", nil)
	}
	id := &cloudIdentity{workspaceID: credential.WorkspaceID, org: credential.OrganizationSlug}
	c.identityMu.Lock()
	c.identityID = id
	c.identityMu.Unlock()
	return id, nil
}

// typedModelError maps an HTTP or transport failure to a *DeployedModelError.
func typedModelError(err error, what string) error {
	var dme *DeployedModelError
	if err == nil || errors.As(err, &dme) {
		return err
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return modelError(ErrDeadlineExceeded, "timeout", fmt.Sprintf("grad: %s didn't answer within the timeout", what), err)
	}
	var timeout *TimeoutError
	if errors.As(err, &timeout) {
		return modelError(ErrDeadlineExceeded, "timeout", fmt.Sprintf("grad: %s didn't answer within the timeout", what), err)
	}
	var conn *ConnectionError
	if errors.As(err, &conn) {
		return modelError(ErrUnavailable, "connection_error", fmt.Sprintf("grad: %s is unreachable: %v", what, err), err)
	}
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		return err
	}
	detail := apiErr.Detail
	if detail == "" {
		detail = apiErr.Title
	}
	switch {
	case apiErr.Status == 404:
		return modelError(ErrModelNotFound, apiErr.Code, fmt.Sprintf("grad: %s was not found (%s). Deployed models are served on Gradiated Cloud only", what, detail), err)
	case apiErr.Status == 429:
		return modelError(ErrRateLimited, apiErr.Code, fmt.Sprintf("grad: %s is rate limited: %s", what, detail), err)
	case apiErr.Status == 400 || apiErr.Status == 413 || apiErr.Status == 422:
		return modelError(ErrInvalidInput, apiErr.Code, fmt.Sprintf("grad: %s rejected the request: %s", what, detail), err)
	case apiErr.Status >= 500 || apiErr.Status == 408 || apiErr.Status == 409:
		return modelError(ErrUnavailable, apiErr.Code, fmt.Sprintf("grad: %s is unavailable: %s", what, detail), err)
	}
	return err
}

// DeployedModel is a model deployed on Gradiated Cloud; Client.Model returns one for discovery,
// and the shape handles (Decision, Router) build on it. Creating one makes no network call.
type DeployedModel struct {
	Ref        ModelRef
	Timeout    time.Duration
	MaxRetries int

	c       *Client
	shape   string
	mu      sync.Mutex
	cached  *Contract
	at      time.Time
	loading *contractLoad
	checked string
	// draining counts this handle's requests running past their deadline (see drained).
	draining atomic.Int32
}

type contractLoad struct {
	done     chan struct{}
	contract *Contract
	err      error
}

// Model returns an untyped handle for a deployed model: its Kind, Contract and Versions.
func (c *Client) Model(name string) (*DeployedModel, error) {
	return newDeployedModel(c, name, "")
}

func newDeployedModel(c *Client, name, shape string) (*DeployedModel, error) {
	ref, err := ParseModelRef(name)
	if err != nil {
		return nil, err
	}
	return &DeployedModel{Ref: ref, Timeout: DefaultModelTimeout, MaxRetries: 2, c: c, shape: shape}, nil
}

// Contract returns the deployed version's contract (cached for ContractTTL; refresh re-reads it).
func (m *DeployedModel) Contract(ctx context.Context, refresh bool) (*Contract, error) {
	if refresh {
		m.forget()
	}
	return m.currentContract(ctx)
}

// Kind returns the deployed version's shape: decision, router, chat, ...
func (m *DeployedModel) Kind(ctx context.Context) (string, error) {
	c, err := m.Contract(ctx, false)
	if err != nil {
		return "", err
	}
	return c.Kind, nil
}

// Versions returns the model's versions, newest first.
func (m *DeployedModel) Versions(ctx context.Context) ([]ModelVersion, error) {
	id, err := m.c.identity(ctx, m.get)
	if err != nil {
		return nil, err
	}
	var out struct {
		Data []cloudModelVersion `json:"data"`
	}
	if err := m.get(ctx, m.modelPath(id)+"/versions", &out); err != nil {
		return nil, err
	}
	versions := make([]ModelVersion, len(out.Data))
	for i, item := range out.Data {
		versions[i] = item.version()
	}
	return versions, nil
}

func (m *DeployedModel) forget() {
	m.mu.Lock()
	m.cached, m.checked = nil, ""
	m.mu.Unlock()
}

// currentContract is the cached contract (stale too, while a background refresh runs), or a load
// waited for until the caller's deadline; the load goes on for later calls.
func (m *DeployedModel) currentContract(ctx context.Context) (*Contract, error) {
	m.mu.Lock()
	cached, fresh := m.cached, m.cached != nil && time.Since(m.at) < ContractTTL
	if fresh {
		m.mu.Unlock()
		return cached, nil
	}
	load := m.loading
	if load == nil {
		load = &contractLoad{done: make(chan struct{})}
		m.loading = load
		budget := ContractLoadTimeout
		if deadline, ok := ctx.Deadline(); ok && time.Until(deadline) > budget {
			budget = time.Until(deadline)
		}
		go func() {
			lctx, cancel := context.WithTimeout(context.Background(), budget)
			defer cancel()
			contract, err := m.fetchContract(lctx)
			m.mu.Lock()
			if err == nil {
				m.cached, m.at = contract, time.Now()
			}
			load.contract, load.err = contract, err
			m.loading = nil
			m.mu.Unlock()
			close(load.done)
		}()
	}
	m.mu.Unlock()
	if cached != nil {
		return cached, nil
	}
	select {
	case <-load.done:
		return load.contract, load.err
	case <-ctx.Done():
		return nil, modelError(ErrDeadlineExceeded, "timeout", fmt.Sprintf("grad: timed out loading %s's contract", m.Ref), ctx.Err())
	}
}

// checkedContract is the contract checked against the local typing once per version: structural
// drift is ErrContractMismatch, wording drift a logged warning.
func (m *DeployedModel) checkedContract(ctx context.Context, check func(*Contract) *ContractCheck, warn func(string)) (*Contract, error) {
	contract, err := m.currentContract(ctx)
	if err != nil {
		return nil, err
	}
	if m.shape != "" && contract.Kind != m.shape {
		return nil, modelError(ErrModelNotFound, "not_a_"+m.shape, fmt.Sprintf("grad: %s is a %s model, not a %s model", m.Ref, contract.Kind, m.shape), nil)
	}
	key := contract.Fingerprint + contract.VersionID
	m.mu.Lock()
	done := m.checked == key
	m.mu.Unlock()
	if !done && check != nil {
		result := check(contract)
		if err := result.mismatch(); err != nil {
			return nil, err
		}
		for _, w := range result.Warnings {
			warn(fmt.Sprintf("%s@%s: %s", contract.Model, contract.Version, w))
		}
		m.mu.Lock()
		m.checked = key
		m.mu.Unlock()
	}
	return contract, nil
}

func (m *DeployedModel) fetchContract(ctx context.Context) (*Contract, error) {
	id, err := m.c.identity(ctx, m.get)
	if err != nil {
		return nil, err
	}
	if m.Ref.Org != "" && m.Ref.Org != id.org {
		return nil, modelError(ErrModelNotFound, "not_found", fmt.Sprintf("grad: %s belongs to another organization than this API key (%s)", m.Ref, id.org), nil)
	}
	base := m.modelPath(id)
	reference := m.Ref.Version
	if reference == "" {
		var task struct {
			ProductionVersionID *string `json:"production_version_id"`
		}
		if err := m.get(ctx, base, &task); err != nil {
			return nil, err
		}
		if task.ProductionVersionID == nil || *task.ProductionVersionID == "" {
			return nil, modelError(ErrModelNotFound, "no_production_version", fmt.Sprintf("grad: %s has no production version: deploy one (Client.Deploy or `grad deploy`) or pin a version", m.Ref), nil)
		}
		reference = *task.ProductionVersionID
	}
	var raw json.RawMessage
	if err := m.get(ctx, base+"/versions/"+url.PathEscape(reference), &raw); err != nil {
		return nil, err
	}
	decoded, err := decodeOrdered(raw)
	if err != nil {
		return nil, modelError(ErrUnavailable, "invalid_response", "grad: invalid version metadata", err)
	}
	version := asOmap(decoded)
	adapter := asOmap(version.get("adapter"))
	var definitions *omap
	// Versions published before the wording was kept have type and options only: the trained
	// wording comes from the source artifact's manifest.
	questions := asOmap(asOmap(asOmap(version.get("contract")).get("decision")).get("questions"))
	if len(questions.keys) == 0 && asString(adapter.get("format")) == "decision_bundle" {
		questions = asOmap(adapter.get("questions"))
	}
	if len(questions.keys) > 0 {
		worded := true
		for _, k := range questions.keys {
			worded = worded && asOmap(questions.get(k)).has("criteria")
		}
		if !worded {
			definitions = m.definitions(ctx, asString(asOmap(adapter.get("source")).get("artifact_id")))
		}
	}
	contract, err := contractFromVersion(m.Ref.Model, id.org, version, definitions)
	if err != nil {
		return nil, modelError(ErrUnavailable, "invalid_contract", err.Error(), err)
	}
	return contract, nil
}

// definitions is the trained decision wording from the source artifact's manifest (nil if unreadable).
func (m *DeployedModel) definitions(ctx context.Context, artifact string) *omap {
	if artifact == "" {
		return nil
	}
	var raw json.RawMessage
	if err := m.get(ctx, "/v1/artifacts/"+url.PathEscape(artifact), &raw); err != nil {
		return nil
	}
	decoded, err := decodeOrdered(raw)
	if err != nil {
		return nil
	}
	return asOmap(asOmap(asOmap(decoded).get("manifest")).get("questions"))
}

func (m *DeployedModel) modelPath(id *cloudIdentity) string {
	return "/api/v1/workspaces/" + url.PathEscape(id.workspaceID) + "/models/" + url.PathEscape(m.Ref.Model)
}

func (m *DeployedModel) get(ctx context.Context, path string, out any) error {
	api, err := m.c.api()
	if err != nil {
		return err
	}
	opts := []generated.RequestOption{generated.RequireWorkspaceKey()}
	if deadline, ok := ctx.Deadline(); ok {
		opts = append(opts, generated.WithRequestTimeout(time.Until(deadline)))
	}
	return typedModelError(api.T.DoJSON(ctx, generated.RequestSpec{Method: "GET", Path: path}, out, opts...), m.Ref.String())
}

// post sends one inference request (idempotent): transient failures are retried while the
// deadline allows a backoff; failures are *DeployedModelError. A 4xx drops the cached contract.
func (m *DeployedModel) post(ctx context.Context, path string, body any, out any) (http.Header, error) {
	api, err := m.c.api()
	if err != nil {
		return nil, err
	}
	for attempt := 0; ; attempt++ {
		var header http.Header
		err := drained(ctx, &m.draining, "POST", path, func(ctx context.Context) error {
			opts := []generated.RequestOption{generated.WithRetries(0), generated.WithResponseInfo(func(info generated.ResponseInfo) {
				header = info.Header.Clone()
			})}
			if deadline, ok := ctx.Deadline(); ok {
				opts = append(opts, generated.WithRequestTimeout(time.Until(deadline)))
			}
			return api.T.DoJSON(ctx, generated.RequestSpec{Method: "POST", Path: path, Body: body}, out, opts...)
		})
		if err == nil {
			return header, nil
		}
		var apiErr *APIError
		var conn *ConnectionError
		var timeout *TimeoutError
		status := 0
		if errors.As(err, &apiErr) {
			status = apiErr.Status
		}
		transient := status == 408 || status == 429 || status == 500 || status == 502 || status == 503 || status == 504 ||
			(status == 0 && errors.As(err, &conn) && !errors.As(err, &timeout) && ctx.Err() == nil)
		if transient && attempt < m.MaxRetries {
			wait := time.Duration(float64(min(8*time.Second, 500*time.Millisecond<<attempt)) * (0.5 + rand.Float64()/2))
			if apiErr != nil && (apiErr.Header.Get("Retry-After") != "" || apiErr.Header.Get("Retry-After-Ms") != "") {
				wait = apiErr.RetryAfter
			}
			deadline, hasDeadline := ctx.Deadline()
			if wait <= generated.MaxRetryAfter && (!hasDeadline || time.Now().Add(wait).Before(deadline)) {
				timer := time.NewTimer(wait)
				select {
				case <-timer.C:
					continue
				case <-ctx.Done():
					timer.Stop()
				}
			}
		}
		if status >= 400 && status < 500 && status != 429 {
			m.forget()
		}
		if ctx.Err() != nil {
			return nil, modelError(ErrDeadlineExceeded, "timeout", fmt.Sprintf("grad: %s didn't answer within the timeout", m.Ref), ctx.Err())
		}
		return nil, typedModelError(err, m.Ref.String())
	}
}

// DrainGrace is how long a deployed-model request may keep running after its caller stops waiting
// (its deadline passes or it is cancelled),
// so that it finishes and its connection goes back to the pool instead of being closed: from far
// away a new connection's TCP and TLS handshakes can take longer than a whole router deadline, so
// closing it at every timeout could make every later call time out too.
const DrainGrace = 2 * time.Second

// maxDraining bounds a handle's requests running on after their caller stopped waiting.
const maxDraining = 8

// drained runs one request, do, for a caller whose ctx has a deadline, on its own goroutine and
// context, so that a request the caller stops waiting for can finish and leave its connection in
// the pool instead of closing it. The caller still returns when its ctx is done (with the error
// the transport gives a cancelled request). Only then is the request's fate decided: while fewer
// than maxDraining of the handle's requests are running on after their caller, it gets DrainGrace
// more time from that moment and holds a place until it ends; otherwise it is cancelled at once.
// It never runs past the caller's deadline plus DrainGrace. A request lost on a stale pooled
// connection is retried once while the caller waits (see retryStale).
func drained(ctx context.Context, draining *atomic.Int32, method, path string, do func(context.Context) error) error {
	deadline, ok := ctx.Deadline()
	if !ok {
		return retryStale(ctx, ctx, do)
	}
	run, cancel := context.WithDeadline(context.WithoutCancel(ctx), deadline.Add(DrainGrace))
	var mu sync.Mutex
	ended, placed := false, false
	var grace *time.Timer
	stop := context.AfterFunc(ctx, func() {
		mu.Lock()
		defer mu.Unlock()
		switch {
		case ended:
		case draining.Add(1) <= maxDraining:
			placed = true
			grace = time.AfterFunc(DrainGrace, cancel)
		default:
			draining.Add(-1)
			cancel()
		}
	})
	done := make(chan error, 1)
	go func() {
		err := retryStale(run, ctx, do)
		stop()
		cancel()
		mu.Lock()
		ended = true
		if placed {
			grace.Stop()
			draining.Add(-1)
		}
		mu.Unlock()
		done <- err
	}()
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		return &GradError{Code: "aborted", Message: fmt.Sprintf("%s %s was cancelled: %v", method, path, ctx.Err()), Cause: ctx.Err()}
	}
}

// retryStale runs do on ctx and, once and at once, again when the first attempt failed on a
// reused keep-alive connection with a connection error before any response byte (not a timeout)
// while the caller (whose ctx is caller) is still waiting: the server, a NAT or a load balancer
// had dropped the idle connection, so the request never reached the model.
//
// net/http retries a POST on a reused connection by itself only when none of it was written
// (nothingWrittenError, with a GetBody to rewind the body), or when it is replayable (an
// Idempotency-Key header) and the read of the first response byte failed or found the connection
// closed (errServerClosedIdle). Deployed-model POSTs carry no Idempotency-Key, so a request
// written to a connection the far side has already dropped fails with EOF instead.
func retryStale(ctx, caller context.Context, do func(context.Context) error) error {
	var reused, answered atomic.Bool
	traced := httptrace.WithClientTrace(ctx, &httptrace.ClientTrace{
		GotConn:              func(info httptrace.GotConnInfo) { reused.Store(info.Reused) },
		GotFirstResponseByte: func() { answered.Store(true) },
	})
	err := do(traced)
	var conn *ConnectionError
	var timeout *TimeoutError
	if err == nil || !reused.Load() || answered.Load() || caller.Err() != nil || ctx.Err() != nil ||
		!errors.As(err, &conn) || errors.As(err, &timeout) {
		return err
	}
	return do(ctx)
}

func (m *DeployedModel) withTimeout(ctx context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	if timeout <= 0 {
		timeout = m.Timeout
	}
	return context.WithTimeout(ctx, timeout)
}

// runMany calls call for each item with at most concurrency in flight; results in input order.
// The first failure (in input order) is returned after every call has finished.
func runMany[T, R any](ctx context.Context, items []T, concurrency int, call func(context.Context, T) (R, error)) ([]R, error) {
	if concurrency <= 0 {
		concurrency = DefaultConcurrency
	}
	results := make([]R, len(items))
	errs := make([]error, len(items))
	sem := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	for i, item := range items {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			results[i], errs[i] = call(ctx, item)
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return results, err
		}
	}
	return results, nil
}

// ModelUsage is the input tokens a call used.
type ModelUsage struct {
	InputTokens       int `json:"input_tokens"`
	CachedInputTokens int `json:"cached_input_tokens"`
	OutputTokens      int `json:"output_tokens"`
}

func systemOneRequestID(header http.Header) string {
	if id := header.Get("X-Request-Id"); id != "" {
		return id
	}
	return header.Get("X-Typesafe-Request-Id")
}

func systemOneLatency(latency *float64, header http.Header) *float64 {
	if latency != nil && *latency >= 0 && !math.IsInf(*latency, 0) {
		return latency
	}
	for _, metric := range strings.Split(header.Get("Server-Timing"), ",") {
		name, params, _ := strings.Cut(metric, ";")
		if strings.TrimSpace(name) != "systemone" {
			continue
		}
		for _, param := range strings.Split(params, ";") {
			key, value, _ := strings.Cut(param, "=")
			if strings.TrimSpace(key) != "dur" {
				continue
			}
			if ms, err := strconv.ParseFloat(strings.TrimSpace(value), 64); err == nil && ms >= 0 && !math.IsInf(ms, 0) {
				return &ms
			}
		}
	}
	return nil
}
