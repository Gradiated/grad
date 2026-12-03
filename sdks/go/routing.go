package grad

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// DefaultRouterTimeout is how long Select waits for the router before falling back.
const DefaultRouterTimeout = 300 * time.Millisecond

// RouterInfoTTL is how long a router's metadata (its production version's candidates) is reused.
const RouterInfoTTL = 5 * time.Minute

// RouterInfoLoadTimeout bounds a background metadata load; it never counts against a Select's timeout.
const RouterInfoLoadTimeout = 5 * time.Second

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

// RouterOptions configures a Router handle.
type RouterOptions struct {
	// Fallback is the model Select returns when the router cannot answer. Required, so that
	// failing open needs no network call.
	Fallback string
	// Candidates to offer (default: the router's trained candidates, read once from the API).
	Candidates []string
	// Timeout bounds each Select (default DefaultRouterTimeout).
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
	// Strict returns a *RouterError instead of falling back.
	Strict bool
	// Fallback is the model to return on a failure for this call (default the router's, or the
	// first of Candidates when they leave it out).
	Fallback string
}

// RouterSelection is the model to call for one prompt. Probabilities are each offered candidate's
// calibrated success probability: independent estimates, not a distribution. DecisionID (the
// gateway's generation ID) and RouterVersion can tag your LLM call's metadata to join decisions to
// traces. On a fallback, Fallback is true and the other fields are empty.
type RouterSelection struct {
	Model         string
	Confidence    *float64
	Probabilities map[string]float64
	DecisionID    string
	RouterVersion string
	Fallback      bool
}

// RouterInfo is a published router's production version: its candidates and trained fallback.
type RouterInfo struct {
	Name          string
	VersionID     string
	VersionName   string
	Candidates    []string
	FallbackModel string
}

// Router is a router published on Gradiated Cloud. Create it with Client.Router.
type Router struct {
	Name       string
	Fallback   string
	Candidates []string
	Timeout    time.Duration

	c       *Client
	logger  *slog.Logger
	mu      sync.Mutex
	info    *RouterInfo
	infoAt  time.Time
	loading *infoLoad
}

// infoLoad is one background metadata load that every waiting caller shares.
type infoLoad struct {
	done chan struct{}
	info *RouterInfo
	err  error
}

// Router returns a handle for a router published on Gradiated Cloud ("org/name" or
// "org/name/version"). It makes no network call; it panics only on a missing name or fallback,
// which are programming errors.
//
//	router := client.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5"})
//	pick, _ := router.Select(ctx, messages, nil) // never fails unless Strict
//	// call pick.Model with your own LLM client
func (c *Client) Router(name string, opts RouterOptions) *Router {
	name, fallback := strings.TrimSpace(name), strings.TrimSpace(opts.Fallback)
	if name == "" {
		panic("grad: router name is required, e.g. \"acme/support-router\"")
	}
	if fallback == "" {
		panic("grad: RouterOptions.Fallback is required: the model Select returns when the router cannot answer")
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = DefaultRouterTimeout
	}
	logger := opts.Logger
	if logger == nil {
		logger = slog.Default()
	}
	return &Router{Name: name, Fallback: fallback, Candidates: append([]string(nil), opts.Candidates...), Timeout: timeout, c: c, logger: logger}
}

// Select returns the model to call for messages (exactly as you will send them to the LLM). On any
// router failure it returns the fallback with Fallback set and logs a warning; with Strict it
// returns a *RouterError instead. Invalid arguments are always an error.
func (r *Router) Select(ctx context.Context, messages []map[string]any, opts *SelectOptions) (*RouterSelection, error) {
	if opts == nil {
		opts = &SelectOptions{}
	}
	if len(messages) == 0 {
		return nil, &GradError{Code: "invalid_argument", Message: "grad: messages must be a non-empty list of chat messages"}
	}
	for _, list := range [][]string{opts.Candidates, r.Candidates} {
		if err := checkCandidates(list); err != nil {
			return nil, err
		}
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = r.Timeout
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	fallback, err := callFallback(opts.Fallback, r.Fallback, opts.Candidates)
	if err != nil {
		return nil, err
	}
	sel, err := r.selectOnce(ctx, messages, opts.Candidates)
	if err == nil {
		return sel, nil
	}
	if len(opts.Candidates) == 0 && len(r.Candidates) == 0 && staleMetadata(err) {
		// A promoted version can change the candidates: the next call re-reads them.
		r.mu.Lock()
		r.info = nil
		r.mu.Unlock()
	}
	reason := routerReason(ctx, err)
	if opts.Strict {
		return nil, &RouterError{Message: fmt.Sprintf("grad: router %s failed: %s", r.Name, reason), Cause: err}
	}
	r.logger.Warn("grad: router failed; using fallback", "router", r.Name, "reason", reason, "fallback", fallback)
	return &RouterSelection{Model: fallback, Probabilities: map[string]float64{}, Fallback: true}, nil
}

// Info returns the production version's candidates and trained fallback (cached for RouterInfoTTL
// and dropped after the router rejects a request; refresh re-reads).
// It logs a warning when the trained fallback differs from this handle's Fallback.
func (r *Router) Info(ctx context.Context, refresh bool) (*RouterInfo, error) {
	r.mu.Lock()
	if refresh {
		r.info = nil
	}
	r.mu.Unlock()
	load := r.refresh()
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

// refresh starts a background metadata load under its own budget unless the cached copy is fresh
// or a load is already running; it returns the running load, or nil when the cache is fresh.
func (r *Router) refresh() *infoLoad {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.info != nil && time.Since(r.infoAt) < RouterInfoTTL {
		return nil
	}
	if r.loading != nil {
		return r.loading
	}
	load := &infoLoad{done: make(chan struct{})}
	r.loading = load
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), RouterInfoLoadTimeout)
		defer cancel()
		info, err := r.fetchInfo(ctx)
		r.mu.Lock()
		if err == nil {
			r.info, r.infoAt = info, time.Now()
		}
		load.info, load.err = info, err
		r.loading = nil
		r.mu.Unlock()
		close(load.done)
	}()
	return load
}

// currentInfo is the cached metadata (stale too, while a refresh runs), or else the running load,
// waited for only until the caller's own deadline; the load goes on for later calls.
func (r *Router) currentInfo(ctx context.Context) (*RouterInfo, error) {
	load := r.refresh()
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

// pinned is org/name/version: the version whose candidates are offered (a production alias moves).
func (r *Router) pinned(info *RouterInfo) string {
	if len(strings.Split(r.Name, "/")) == 2 && info.VersionName != "" {
		return r.Name + "/" + info.VersionName
	}
	return r.Name
}

func (r *Router) selectOnce(ctx context.Context, messages []map[string]any, perCall []string) (*RouterSelection, error) {
	offered := perCall
	if len(offered) == 0 {
		offered = r.Candidates
	}
	model := r.Name
	if len(offered) == 0 {
		info, err := r.currentInfo(ctx)
		if err != nil {
			return nil, err
		}
		offered, model = info.Candidates, r.pinned(info)
	}
	body := map[string]any{
		"model":     model,
		"state":     messages,
		"questions": map[string]any{routerQuestion: map[string]any{"type": "choice", "criteria": offered}},
	}
	var out struct {
		Model   string                     `json:"model"`
		Answers map[string]json.RawMessage `json:"answers"`
	}
	var decisionID string
	err := r.do(ctx, generated.RequestSpec{Method: "POST", Path: "/v1/systemone", Body: body}, &out,
		generated.WithResponseInfo(func(info generated.ResponseInfo) { decisionID = info.Header.Get(routerGenerationIDHeader) }))
	if err != nil {
		var notFound *NotFoundError
		if errors.As(err, &notFound) {
			return nil, &RouterError{Message: "HTTP 404 from /v1/systemone: the router was not found, or this server is not Gradiated Cloud (routers are served on Gradiated Cloud only)", Cause: err}
		}
		return nil, err
	}
	raw, ok := out.Answers[routerQuestion]
	if !ok {
		return nil, &RouterError{Message: "the router's answer is missing"}
	}
	var answer struct {
		Choice        *string            `json:"choice"`
		Confidence    *float64           `json:"confidence"`
		Probabilities map[string]float64 `json:"probabilities"`
	}
	if err := json.Unmarshal(raw, &answer); err != nil || answer.Choice == nil || answer.Probabilities == nil {
		return nil, &RouterError{Message: "the router's answer is invalid", Cause: err}
	}
	if !contains(offered, *answer.Choice) {
		return nil, &RouterError{Message: fmt.Sprintf("the router chose %q, which was not offered", *answer.Choice)}
	}
	if !isProbability(answer.Confidence) {
		return nil, &RouterError{Message: "the router's confidence is invalid"}
	}
	for _, p := range answer.Probabilities {
		if !isProbability(&p) {
			return nil, &RouterError{Message: "the router's probabilities are invalid"}
		}
	}
	return &RouterSelection{
		Model:         *answer.Choice,
		Confidence:    answer.Confidence,
		Probabilities: answer.Probabilities,
		DecisionID:    decisionID,
		RouterVersion: out.Model,
	}, nil
}

func (r *Router) fetchInfo(ctx context.Context) (*RouterInfo, error) {
	parts := strings.Split(r.Name, "/")
	if (len(parts) != 2 && len(parts) != 3) || contains(parts, "") {
		return nil, &RouterError{Message: fmt.Sprintf("router name %q must be \"org/name\" or \"org/name/version\"", r.Name)}
	}
	var whoami struct {
		WorkspaceID    string `json:"workspace_id"`
		DeploymentMode string `json:"deployment_mode"`
	}
	if err := r.do(ctx, generated.RequestSpec{Method: "GET", Path: "/v1/whoami"}, &whoami); err != nil {
		return nil, err
	}
	if whoami.DeploymentMode == "self-hosted" {
		return nil, &RouterError{Message: "routers are served on Gradiated Cloud only"}
	}
	if whoami.WorkspaceID == "" {
		return nil, &RouterError{Message: "could not resolve the workspace for this API key"}
	}
	base := "/api/v1/workspaces/" + url.PathEscape(whoami.WorkspaceID) + "/tasks/" + url.PathEscape(parts[1])
	reference := ""
	if len(parts) == 3 {
		reference = parts[2]
	} else {
		var task struct {
			ProductionVersionID *string `json:"production_version_id"`
		}
		if err := r.do(ctx, generated.RequestSpec{Method: "GET", Path: base}, &task); err != nil {
			return nil, err
		}
		if task.ProductionVersionID == nil || *task.ProductionVersionID == "" {
			return nil, &RouterError{Message: fmt.Sprintf("router %s has no production version", r.Name)}
		}
		reference = *task.ProductionVersionID
	}
	var version struct {
		ID      string `json:"id"`
		Name    string `json:"name"`
		Adapter struct {
			Format        string   `json:"format"`
			Candidates    []string `json:"candidates"`
			FallbackModel string   `json:"fallback_model"`
		} `json:"adapter"`
	}
	if err := r.do(ctx, generated.RequestSpec{Method: "GET", Path: base + "/versions/" + url.PathEscape(reference)}, &version); err != nil {
		return nil, err
	}
	if version.Adapter.Format != "router_bundle" {
		return nil, &RouterError{Message: fmt.Sprintf("%s is not a router", r.Name)}
	}
	if len(version.Adapter.Candidates) == 0 {
		return nil, &RouterError{Message: fmt.Sprintf("router %s lists no candidates", r.Name)}
	}
	if err := checkCandidates(version.Adapter.Candidates); err != nil {
		return nil, err
	}
	info := &RouterInfo{Name: r.Name, VersionID: version.ID, VersionName: version.Name, Candidates: version.Adapter.Candidates, FallbackModel: version.Adapter.FallbackModel}
	if info.FallbackModel != r.Fallback {
		r.logger.Warn("grad: router was trained with another fallback", "router", r.Name, "trained", info.FallbackModel, "fallback", r.Fallback)
	}
	return info, nil
}

// do sends one request without retries: a router answer is only useful before the LLM call it precedes.
func (r *Router) do(ctx context.Context, spec generated.RequestSpec, out any, opts ...generated.RequestOption) error {
	api, err := r.c.api()
	if err != nil {
		return err
	}
	opts = append(opts, generated.WithRetries(0))
	if deadline, ok := ctx.Deadline(); ok {
		opts = append(opts, generated.WithRequestTimeout(time.Until(deadline)))
	}
	return api.T.DoJSON(ctx, spec, out, opts...)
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
	var timeout *TimeoutError
	if errors.As(err, &timeout) || errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return "timed out"
	}
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		var gateway struct {
			Error struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		detail := apiErr.Detail
		if json.Unmarshal(apiErr.Body, &gateway) == nil && gateway.Error.Message != "" {
			detail = gateway.Error.Message
		}
		if detail != "" {
			return fmt.Sprintf("HTTP %d: %s", apiErr.Status, detail)
		}
		return fmt.Sprintf("HTTP %d", apiErr.Status)
	}
	return err.Error()
}
