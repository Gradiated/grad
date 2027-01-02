package grad

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/url"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// DefaultRouterTimeout is how long Select waits for the router before falling back: long enough
// for a new connection's TCP and TLS handshakes from far away, so a cold call still answers.
const DefaultRouterTimeout = 3 * time.Second

// RouterInfoTTL is how long a router's metadata (its production version's candidates) is reused.
const RouterInfoTTL = 5 * time.Minute

// RouterInfoLoadTimeout bounds a background metadata load; it never counts against a Select's timeout.
const RouterInfoLoadTimeout = 5 * time.Second

// RouterInfoFailureBackoff is how long after a failed metadata load calls fall back at once
// instead of loading again.
const RouterInfoFailureBackoff = 30 * time.Second

const (
	routerQuestion           = "model"
	routerGenerationIDHeader = "X-Gradiated-Generation-Id"
)

// RouterError is a router call failure; Select returns it only with Strict.
type RouterError struct {
	Message string
	Cause   error
}

func (e *RouterError) Error() string { return e.Message }

// Unwrap returns the underlying cause.
func (e *RouterError) Unwrap() error { return e.Cause }

// RouterOptions configures a router handle.
type RouterOptions struct {
	// Fallback is the model Select returns when the router cannot answer (default: the router's
	// trained fallback once its metadata has loaded, else the first candidate).
	Fallback string
	// Candidates to offer (default: M's Values() when M has that method, else the router's trained
	// candidates). Checked against the deployed router's.
	Candidates []string
	// Timeout bounds each Select (default DefaultRouterTimeout, 3 s).
	Timeout time.Duration
	// Logger receives one warning per fallback (default slog.Default()).
	Logger *slog.Logger
}

// SelectOptions customizes one Select call.
type SelectOptions struct {
	// Candidates restricts this call to some trained candidates (e.g. while a provider is down).
	Candidates []string
	// Timeout bounds the whole call (default the router's).
	Timeout time.Duration
	// Strict returns an error (a *RouterError, or a *DeployedModelError for a contract mismatch)
	// instead of falling back.
	Strict bool
	// Fallback is the model to return on a failure for this call (default the router's, or the
	// first of Candidates when they leave it out).
	Fallback string
}

// RouterSelection is the model to call for one prompt. Probabilities are each offered candidate's
// calibrated success probability, independently estimated. Cost can influence the selected model.
// ID (the gateway's generation ID) and Version can join decisions to downstream traces. On a
// fallback, Fallback is true and FallbackReason describes the error.
type RouterSelection[M ~string] struct {
	Model         M
	Confidence    *float64
	Probabilities map[string]float64
	ID            string
	Version       string
	// DecisionID is ID; RouterVersion is org/name/version of the router that answered.
	DecisionID      string
	RouterVersion   string
	Fallback        bool
	FallbackReason  string
	RequestID       string
	Usage           *ModelUsage
	ServerLatencyMS *float64
}

// RouterInfo is a deployed router version: its candidates, trained fallback and fingerprint.
type RouterInfo struct {
	Name          string
	VersionID     string
	VersionName   string
	Candidates    []string
	FallbackModel string
	Fingerprint   string
	Contract      *Contract
}

// RouterHandle is a router deployed on Gradiated Cloud, typed by its candidate type M. Create it
// with Router (typed) or Client.Router (string).
type RouterHandle[M ~string] struct {
	Name       string
	Ref        ModelRef
	Fallback   string
	Candidates []string
	Timeout    time.Duration

	c       *Client
	logger  *slog.Logger
	mu      sync.Mutex
	info    *RouterInfo
	infoAt  time.Time
	loading *infoLoad
	// failed and failedAt: the last metadata load's error, while backing off.
	failed   error
	failedAt time.Time
	// draining counts this handle's selects running past their deadline (see drained).
	draining atomic.Int32
}

// infoLoad is one background metadata load that every waiting caller shares.
type infoLoad struct {
	done chan struct{}
	info *RouterInfo
	err  error
}

// Router returns a handle for a router deployed on Gradiated Cloud ("name", "name@version", or
// "org/name[/version]") whose picks are of type M, a string type of model IDs. Give M a
// `Values() []M` method listing its constants (or pass opts.Candidates) to restrict and check the
// candidates. It makes no network call and panics only on a malformed name.
//
//	type Model string
//	const (Mini Model = "openai/gpt-5-mini"; Full Model = "openai/gpt-5.5")
//	func (Model) Values() []Model { return []Model{Mini, Full} }
//
//	router := grad.Router[Model](client, "support-router", grad.RouterOptions{Fallback: string(Full)})
//	pick, err := router.Select(ctx, messages, nil) // pick.Model is a Model
func Router[M ~string](c *Client, name string, opts RouterOptions) *RouterHandle[M] {
	name = strings.TrimSpace(name)
	ref, err := ParseModelRef(name)
	if err != nil {
		panic(err.Error())
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = DefaultRouterTimeout
	}
	logger := opts.Logger
	if logger == nil {
		logger = slog.Default()
	}
	candidates := append([]string(nil), opts.Candidates...)
	if len(candidates) == 0 {
		for _, v := range valuesOf(reflect.TypeOf(*new(M))) {
			candidates = append(candidates, fmt.Sprint(v))
		}
	}
	return &RouterHandle[M]{Name: name, Ref: ref, Fallback: strings.TrimSpace(opts.Fallback), Candidates: candidates, Timeout: timeout, c: c, logger: logger}
}

// Router returns an untyped (string) router handle; see the generic Router.
func (c *Client) Router(name string, opts RouterOptions) *RouterHandle[string] {
	return Router[string](c, name, opts)
}

// Select returns the model to call for provider request history. Pass Chat Completions messages,
// a native provider request, or RouterInput to select the format explicitly. On any
// router failure, or when the candidates don't match the deployed router's, it returns the
// fallback with Fallback set and logs a warning; with Strict it returns the error instead.
// Invalid arguments and training-only CLI credentials always return an error.
func (r *RouterHandle[M]) Select(ctx context.Context, input any, opts *SelectOptions) (*RouterSelection[M], error) {
	if opts == nil {
		opts = &SelectOptions{}
	}
	messages, err := normalizeRouterInput(input)
	if err != nil {
		return nil, err
	}
	for _, list := range [][]string{opts.Candidates, r.Candidates} {
		if err := checkCandidates(list); err != nil {
			return nil, err
		}
	}
	if len(r.Candidates) > 0 {
		for _, c := range opts.Candidates {
			if !contains(r.Candidates, c) {
				return nil, &GradError{Code: "invalid_argument", Message: fmt.Sprintf("grad: candidate %q isn't among the router's candidates %v", c, r.Candidates)}
			}
		}
	}
	if r.Fallback != "" && len(r.Candidates) > 0 && !contains(r.Candidates, r.Fallback) {
		return nil, &GradError{Code: "invalid_argument", Message: "grad: RouterOptions.Fallback must be one of the router's candidates"}
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = r.Timeout
	}
	if r.c.API != nil {
		if err := r.c.API.T.CheckWorkspaceKey(); err != nil {
			return nil, err
		}
	}
	if opts.Fallback == "" && r.Fallback == "" {
		// No fallback known yet: the first metadata load (the trained fallback) gets its own
		// budget before selecting, so failing open never has nothing to fall back to.
		r.awaitInfo(ctx)
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	fallback := ""
	if opts.Fallback != "" || r.Fallback != "" {
		var err error
		if fallback, err = callFallback(opts.Fallback, r.Fallback, opts.Candidates); err != nil {
			return nil, err
		}
	}
	sel, usedInfo, err := r.selectOnce(ctx, messages, opts.Candidates)
	if err == nil {
		return sel, nil
	}
	if usedInfo && staleMetadata(err) {
		// A promoted version can change the candidates: the next call re-reads them.
		r.mu.Lock()
		r.info = nil
		r.mu.Unlock()
	}
	var mismatch *DeployedModelError
	if opts.Strict && errors.As(err, &mismatch) && errors.Is(err, ErrContractMismatch) {
		return nil, err
	}
	reason := routerReason(ctx, err)
	if opts.Strict {
		return nil, &RouterError{Message: fmt.Sprintf("grad: router %s failed: %s", r.Name, reason), Cause: err}
	}
	if fallback == "" {
		fallback = r.trainedFallback(firstNonEmpty(opts.Candidates, r.Candidates))
	}
	if fallback == "" {
		return nil, &RouterError{Message: fmt.Sprintf("grad: router %s failed (%s) before its trained fallback was known: set RouterOptions.Fallback to fail open", r.Name, reason), Cause: err}
	}
	r.logger.Warn("grad: router failed; using fallback", "router", r.Name, "reason", reason, "fallback", fallback)
	selection := &RouterSelection[M]{Model: M(fallback), Probabilities: map[string]float64{}, Fallback: true, FallbackReason: reason}
	var responseError *GradError
	if errors.As(err, &responseError) {
		selection.RequestID = responseError.RequestID
	}
	return selection, nil
}

// awaitInfo waits up to RouterInfoLoadTimeout for metadata that isn't loaded yet; errors are
// left to the call.
func (r *RouterHandle[M]) awaitInfo(ctx context.Context) {
	r.mu.Lock()
	loaded := r.info != nil
	r.mu.Unlock()
	if loaded {
		return
	}
	if load := r.refresh(false); load != nil {
		timer := time.NewTimer(RouterInfoLoadTimeout)
		defer timer.Stop()
		select {
		case <-load.done:
		case <-timer.C:
		case <-ctx.Done():
		}
	}
}

// SelectAmong is Select restricted to candidates, type-checked as M.
func (r *RouterHandle[M]) SelectAmong(ctx context.Context, messages []map[string]any, candidates []M, opts *SelectOptions) (*RouterSelection[M], error) {
	o := SelectOptions{}
	if opts != nil {
		o = *opts
	}
	o.Candidates = make([]string, len(candidates))
	for i, c := range candidates {
		o.Candidates[i] = string(c)
	}
	return r.Select(ctx, messages, &o)
}

// Info returns the deployed version's candidates and trained fallback (cached for RouterInfoTTL
// and dropped after the router rejects a request; refresh re-reads).
func (r *RouterHandle[M]) Info(ctx context.Context, refresh bool) (*RouterInfo, error) {
	r.mu.Lock()
	if refresh {
		r.info = nil
	}
	r.mu.Unlock()
	load := r.refresh(true)
	if load == nil {
		r.mu.Lock()
		defer r.mu.Unlock()
		return r.info, nil
	}
	select {
	case <-load.done:
		return load.info, load.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Check compares the handle's candidates with the deployed router's (what `grad check` runs).
func (r *RouterHandle[M]) Check(ctx context.Context) (*ContractCheck, error) {
	info, err := r.Info(ctx, false)
	if err != nil {
		return nil, err
	}
	var local []string
	if len(r.Candidates) > 0 {
		local = r.Candidates
	}
	return checkRouterCandidates(local, info.Contract, r.Fallback), nil
}

// refresh starts a background metadata load unless the cached copy is fresh or one is in
// flight. Within RouterInfoFailureBackoff of a failed load it returns that failure at once
// instead (force ignores the backoff).
func (r *RouterHandle[M]) refresh(force bool) *infoLoad {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.info != nil && time.Since(r.infoAt) < RouterInfoTTL {
		return nil
	}
	if r.loading != nil {
		return r.loading
	}
	if r.failed != nil && !force && time.Since(r.failedAt) < RouterInfoFailureBackoff {
		failed := &infoLoad{done: make(chan struct{}), err: r.failed}
		close(failed.done)
		return failed
	}
	load := &infoLoad{done: make(chan struct{})}
	r.loading = load
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), RouterInfoLoadTimeout)
		defer cancel()
		info, err := r.fetchInfo(ctx)
		r.mu.Lock()
		if err == nil {
			r.info, r.infoAt, r.failed = info, time.Now(), nil
		} else {
			r.failed, r.failedAt = err, time.Now()
		}
		load.info, load.err = info, err
		r.loading = nil
		r.mu.Unlock()
		close(load.done)
	}()
	return load
}

func (r *RouterHandle[M]) currentInfo(ctx context.Context) (*RouterInfo, error) {
	load := r.refresh(false)
	r.mu.Lock()
	cached := r.info
	r.mu.Unlock()
	if cached != nil {
		return cached, nil
	}
	select {
	case <-load.done:
		return load.info, load.err
	case <-ctx.Done():
		return nil, &RouterError{Message: "timed out loading the router's metadata", Cause: ctx.Err()}
	}
}

// direct is the model to send without reading metadata, when the name gives the organization.
func (r *RouterHandle[M]) direct() string {
	if r.Ref.Org == "" {
		return ""
	}
	model := r.Ref.Org + "/" + r.Ref.Model
	if r.Ref.Version != "" {
		model += "/" + r.Ref.Version
	}
	return model
}

func (r *RouterHandle[M]) trainedFallback(offered []string) string {
	r.mu.Lock()
	info := r.info
	r.mu.Unlock()
	if info == nil || info.FallbackModel == "" {
		if len(offered) > 0 {
			return offered[0]
		}
		return ""
	}
	fb, _ := callFallback("", info.FallbackModel, offered)
	return fb
}

func (r *RouterHandle[M]) selectOnce(ctx context.Context, messages []map[string]any, perCall []string) (*RouterSelection[M], bool, error) {
	offered := firstNonEmpty(perCall, r.Candidates)
	model := r.direct()
	usedInfo := false
	if len(offered) == 0 || model == "" {
		usedInfo = true
		info, err := r.currentInfo(ctx)
		if err != nil {
			return nil, usedInfo, err
		}
		if len(offered) == 0 {
			offered = info.Candidates
		}
		model = info.Contract.ServedAs
	} else if len(r.Candidates) > 0 {
		r.refresh(false) // Load the contract in the background, to check the candidates.
	}
	if len(r.Candidates) > 0 {
		r.mu.Lock()
		info := r.info
		r.mu.Unlock()
		if info != nil {
			if err := checkRouterCandidates(r.Candidates, info.Contract, r.Fallback).mismatch(); err != nil {
				return nil, usedInfo, err
			}
		}
	}
	body := map[string]any{
		"model":     model,
		"state":     messages,
		"questions": map[string]any{routerQuestion: map[string]any{"type": "choice", "criteria": offered}},
	}
	var out struct {
		Model     string                     `json:"model"`
		Answers   map[string]json.RawMessage `json:"answers"`
		Usage     *ModelUsage                `json:"usage"`
		LatencyMS *float64                   `json:"latency_ms"`
	}
	var response generated.ResponseInfo
	err := drained(ctx, &r.draining, "POST", "/v1/systemone", func(ctx context.Context) error {
		return r.do(ctx, generated.RequestSpec{Method: "POST", Path: "/v1/systemone", Body: body}, &out,
			generated.WithResponseInfo(func(info generated.ResponseInfo) { response = info }))
	})
	if err != nil {
		var notFound *NotFoundError
		if errors.As(err, &notFound) {
			return nil, usedInfo, &RouterError{Message: "HTTP 404 from /v1/systemone: the router was not found, or this server is not Gradiated Cloud (routers are served on Gradiated Cloud only)", Cause: err}
		}
		return nil, usedInfo, err
	}
	raw, ok := out.Answers[routerQuestion]
	if !ok {
		return nil, usedInfo, &RouterError{Message: "the router's answer is missing"}
	}
	var answer struct {
		Choice        *string            `json:"choice"`
		Confidence    *float64           `json:"confidence"`
		Probabilities map[string]float64 `json:"probabilities"`
	}
	if err := json.Unmarshal(raw, &answer); err != nil || answer.Choice == nil || answer.Probabilities == nil {
		return nil, usedInfo, &RouterError{Message: "the router's answer is invalid", Cause: err}
	}
	if !contains(offered, *answer.Choice) {
		return nil, usedInfo, &RouterError{Message: fmt.Sprintf("the router chose %q, which was not offered", *answer.Choice)}
	}
	if !isProbability(answer.Confidence) {
		return nil, usedInfo, &RouterError{Message: "the router's confidence is invalid"}
	}
	for _, p := range answer.Probabilities {
		if !isProbability(&p) {
			return nil, usedInfo, &RouterError{Message: "the router's probabilities are invalid"}
		}
	}
	version := ""
	if parts := strings.Split(out.Model, "/"); len(parts) == 3 {
		version = parts[2]
	}
	decisionID := response.Header.Get(routerGenerationIDHeader)
	return &RouterSelection[M]{
		Model:           M(*answer.Choice),
		Confidence:      answer.Confidence,
		Probabilities:   answer.Probabilities,
		ID:              decisionID,
		Version:         version,
		DecisionID:      decisionID,
		RouterVersion:   out.Model,
		RequestID:       systemOneRequestID(response.Header),
		Usage:           out.Usage,
		ServerLatencyMS: systemOneLatency(out.LatencyMS, response.Header),
	}, usedInfo, nil
}

func (r *RouterHandle[M]) fetchInfo(ctx context.Context) (*RouterInfo, error) {
	get := func(ctx context.Context, path string, out any) error {
		return r.do(ctx, generated.RequestSpec{Method: "GET", Path: path}, out)
	}
	id, err := r.c.identity(ctx, get)
	if err != nil {
		return nil, err
	}
	if r.Ref.Org != "" && r.Ref.Org != id.org {
		return nil, &RouterError{Message: fmt.Sprintf("router %s belongs to another organization than this API key (%s)", r.Name, id.org)}
	}
	base := "/api/v1/workspaces/" + url.PathEscape(id.workspaceID) + "/models/" + url.PathEscape(r.Ref.Model)
	reference := r.Ref.Version
	if reference == "" {
		var task struct {
			ProductionVersionID *string `json:"production_version_id"`
		}
		if err := get(ctx, base, &task); err != nil {
			return nil, err
		}
		if task.ProductionVersionID == nil || *task.ProductionVersionID == "" {
			return nil, &RouterError{Message: fmt.Sprintf("router %s has no production version", r.Name)}
		}
		reference = *task.ProductionVersionID
	}
	var raw json.RawMessage
	if err := get(ctx, base+"/versions/"+url.PathEscape(reference), &raw); err != nil {
		return nil, err
	}
	decoded, err := decodeOrdered(raw)
	if err != nil {
		return nil, &RouterError{Message: "invalid router metadata", Cause: err}
	}
	version := asOmap(decoded)
	if asString(asOmap(version.get("adapter")).get("format")) != "router_bundle" && asString(asOmap(version.get("contract")).get("kind")) != "router" {
		return nil, &RouterError{Message: fmt.Sprintf("%s is not a router", r.Name)}
	}
	contract, err := contractFromVersion(r.Ref.Model, id.org, version, nil)
	if err != nil {
		return nil, &RouterError{Message: err.Error(), Cause: err}
	}
	if err := checkCandidates(contract.Candidates); err != nil {
		return nil, err
	}
	info := &RouterInfo{Name: r.Name, VersionID: contract.VersionID, VersionName: contract.Version, Candidates: contract.Candidates, FallbackModel: contract.Fallback, Fingerprint: contract.Fingerprint, Contract: contract}
	if r.Fallback != "" && info.FallbackModel != r.Fallback {
		r.logger.Warn("grad: router was trained with another fallback", "router", r.Name, "trained", info.FallbackModel, "fallback", r.Fallback)
	}
	if len(r.Candidates) > 0 {
		for _, w := range checkRouterCandidates(r.Candidates, contract, r.Fallback).Warnings {
			r.logger.Warn("grad: "+w, "router", r.Name)
		}
	}
	return info, nil
}

// do sends one request without retries: a router answer is only useful before the LLM call it precedes.
func (r *RouterHandle[M]) do(ctx context.Context, spec generated.RequestSpec, out any, opts ...generated.RequestOption) error {
	api, err := r.c.api()
	if err != nil {
		return err
	}
	opts = append(opts, generated.RequireWorkspaceKey(), generated.WithRetries(0))
	if deadline, ok := ctx.Deadline(); ok {
		opts = append(opts, generated.WithRequestTimeout(time.Until(deadline)))
	}
	return api.T.DoJSON(ctx, spec, out, opts...)
}

// CheckRouter compares candidates with a deployed router's contract, as `grad check` does.
func CheckRouter(ctx context.Context, c *Client, name string, candidates []string) (*ContractCheck, error) {
	return Router[string](c, name, RouterOptions{Candidates: candidates, Timeout: DefaultModelTimeout}).Check(ctx)
}

func firstNonEmpty(lists ...[]string) []string {
	for _, l := range lists {
		if len(l) > 0 {
			return l
		}
	}
	return nil
}

// callFallback is a fallback this call allows: an explicit one, else the router's, else the
// first offered candidate.
func callFallback(explicit, fallback string, offered []string) (string, error) {
	if explicit = strings.TrimSpace(explicit); explicit != "" {
		if len(offered) > 0 && !contains(offered, explicit) {
			return "", &GradError{Code: "invalid_argument", Message: "grad: SelectOptions.Fallback must be one of this call's candidates"}
		}
		return explicit, nil
	}
	if len(offered) == 0 || contains(offered, fallback) {
		return fallback, nil
	}
	return offered[0], nil
}

func staleMetadata(err error) bool {
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		return false
	}
	switch apiErr.Status {
	case 400, 404, 409, 422:
		return true
	}
	return false
}

func checkCandidates(list []string) error {
	seen := map[string]bool{}
	for _, name := range list {
		if name == "" || seen[name] {
			return &GradError{Code: "invalid_argument", Message: "grad: candidates must be distinct, non-empty model names"}
		}
		seen[name] = true
	}
	return nil
}

func isProbability(p *float64) bool { return p != nil && *p >= 0 && *p <= 1 }

func contains(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

func routerReason(ctx context.Context, err error) string {
	if routerErr, ok := err.(*RouterError); ok {
		return routerErr.Message
	}
	var dme *DeployedModelError
	if errors.As(err, &dme) {
		return dme.Message
	}
	var timeout *TimeoutError
	if errors.As(err, &timeout) || errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return "timed out"
	}
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		if apiErr.Detail != "" {
			return fmt.Sprintf("HTTP %d: %s", apiErr.Status, apiErr.Detail)
		}
		return fmt.Sprintf("HTTP %d", apiErr.Status)
	}
	return err.Error()
}
