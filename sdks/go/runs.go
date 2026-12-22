package grad

import (
	"context"
	"iter"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// Wire types re-exported for convenience.
type (
	// MetricPoint is one training step's metrics (extra keys in AdditionalProperties).
	MetricPoint = generated.MetricPoint
	// ResolvedRunConfig is every setting a run resolved to, with rule versions.
	ResolvedRunConfig = generated.ResolvedRunConfig
	// RunStatus is a run's lifecycle state.
	RunStatus = generated.RunStatus
	// RunCounts is the number of runs per status (Runs.Counts).
	RunCounts = generated.RunCounts
	// EvalReport is a run's held-out report: the shared core plus the fields its recipe writes.
	EvalReport = generated.EvalReport
	// RouterParetoSummary is a router run's quality vs. cost summary (EvalReport.ParetoSummary).
	RouterParetoSummary = generated.RouterParetoSummary
	// RunExample is a held-out example with the trained model's prediction (Runs.Examples).
	RunExample = generated.RunExample
	// RouterReport is what a router run trained and how (EvalReport.Router).
	RouterReport = generated.RouterReport
	// DecisionReport is what a decision run trained and how (EvalReport.Decision).
	DecisionReport = generated.DecisionReport
)

// ExamplesOptions narrows Runs.Examples: Filter is disagree, cheap, strong, quality_lost
// (router) or wrong, low_confidence (decision); Question and Class narrow a decision run to
// one question and label; Pick keeps a router run's examples sent to one model; Q searches
// the messages.
type ExamplesOptions struct {
	Filter   string
	Q        string
	Question string
	Class    string
	Pick     string
}

// Run statuses.
const (
	RunQueued        = generated.RunStatusQueued
	RunRunning       = generated.RunStatusRunning
	RunCompleted     = generated.RunStatusCompleted
	RunFailed        = generated.RunStatusFailed
	RunCancelled     = generated.RunStatusCancelled
	RunStoppedBudget = generated.RunStatusStoppedBudget
	// RunStoppedBalance means the workspace ran out of balance (Cloud); top up, then Resume.
	RunStoppedBalance = generated.RunStatusStoppedBalance
)

// IsTerminal reports whether a run in this status will not change again.
func IsTerminal(s RunStatus) bool {
	switch s {
	case RunCompleted, RunFailed, RunCancelled, RunStoppedBudget, RunStoppedBalance:
		return true
	}
	return false
}

// RunParams describes a training run.
type RunParams struct {
	Project string
	// Dataset is a *Dataset or DatasetName("name").
	Dataset DatasetRef
	// Name is the output name; artifacts are versioned under it.
	Name   string
	Recipe Recipe
	// Split defaults to BySession{EvalFraction: 0.10} (0.15 for routers and decision models).
	Split Split
	// MaxCostUSD is the spend cap (0 = none).
	MaxCostUSD float64
	// IdempotencyKey makes a retried Create (even from another process) return
	// the run the first call created (default: a fresh key per call).
	IdempotencyKey string
}

// idempotency returns the per-call Idempotency-Key option, if the caller set one.
func idempotency(key string) []generated.RequestOption {
	if key == "" {
		return nil
	}
	return []generated.RequestOption{generated.WithIdempotencyKey(key)}
}

func (p RunParams) wire() (*generated.PlanRunRequest, error) {
	if p.Dataset == nil || p.Dataset.datasetName() == "" {
		return nil, newError("invalid_request", "RunParams.Dataset is required")
	}
	if p.Recipe == nil {
		return nil, newError("invalid_request", "RunParams.Recipe is required")
	}
	spec, err := p.Recipe.RecipeSpec()
	if err != nil {
		return nil, err
	}
	req := &generated.PlanRunRequest{Dataset: p.Dataset.datasetName(), Project: optString(p.Project), Name: p.Name, Recipe: spec, MaxCostUSD: optFloat(p.MaxCostUSD)}
	if p.Split != nil {
		s := p.Split.splitSpec()
		req.Split = &s
	}
	return req, nil
}

// RunPlan is the dry run of a training run: resolved settings, warnings and estimates.
type RunPlan struct {
	generated.PlanRunResponse
	// ResolvedRecipe is ResolvedConfig under the name the docs use.
	ResolvedRecipe ResolvedRunConfig
}

// Run is a training run.
type Run struct {
	generated.Run
	// Artifact is the produced artifact, loaded by Wait (nil until then or when none was produced).
	Artifact *Artifact
	c        *Client
}

// RunsService manages training runs.
type RunsService struct{ c *Client }

func (c *Client) run(r *generated.Run) *Run { return &Run{Run: *r, c: c} }

// Plan validates the dataset, resolves every default and estimates tokens and cost. Nothing is billed.
func (s *RunsService) Plan(ctx context.Context, p RunParams) (*RunPlan, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	req, err := p.wire()
	if err != nil {
		return nil, err
	}
	plan, err := api.PlanRun(ctx, req)
	if err != nil {
		return nil, err
	}
	return &RunPlan{PlanRunResponse: *plan, ResolvedRecipe: plan.ResolvedConfig}, nil
}

// RunHandle is a submitted run. Call Wait to block until it finishes.
type RunHandle struct {
	run *Run
	err error
}

// Result returns the run as created (or the error that prevented it).
func (h *RunHandle) Result() (*Run, error) { return h.run, h.err }

// Wait blocks until the run finishes; see Run.Wait.
func (h *RunHandle) Wait(ctx context.Context, opts ...WaitOption) (*Run, error) {
	if h.err != nil {
		return nil, h.err
	}
	if err := h.run.Wait(ctx, opts...); err != nil {
		return h.run, err
	}
	return h.run, nil
}

// Create starts a training run: client.Runs.Create(ctx, params).Wait(ctx).
// The created run's Warnings holds the plan's warnings, such as another queued
// or running run with the same name (names aren't unique; this only warns).
func (s *RunsService) Create(ctx context.Context, p RunParams) *RunHandle {
	api, err := s.c.api()
	if err != nil {
		return &RunHandle{err: err}
	}
	req, err := p.wire()
	if err != nil {
		return &RunHandle{err: err}
	}
	r, err := api.CreateRun(ctx, req, idempotency(p.IdempotencyKey)...)
	if err != nil {
		return &RunHandle{err: err}
	}
	return &RunHandle{run: s.c.run(r)}
}

// Get fetches a run.
func (s *RunsService) Get(ctx context.Context, id string) (*Run, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	r, err := api.GetRun(ctx, id)
	if err != nil {
		return nil, err
	}
	return s.c.run(r), nil
}

// RunListOptions filters Runs.List; the zero value lists every run.
type RunListOptions struct {
	// Status keeps runs in these statuses.
	Status []RunStatus
	// Search keeps runs whose name contains it (any case) or whose id is exactly it.
	Search string
}

// List iterates over runs, newest first.
func (s *RunsService) List(ctx context.Context, o RunListOptions) iter.Seq2[*Run, error] {
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*Run, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListRuns(ctx, &generated.ListRunsParams{Cursor: cursor, Status: statusQuery(o.Status), Q: optString(o.Search)})
		if err != nil {
			return nil, nil, err
		}
		out := make([]*Run, len(page.Data))
		for i := range page.Data {
			out[i] = s.c.run(&page.Data[i])
		}
		return out, page.NextCursor, nil
	})
}

// Cancel stops a run (a running attempt is stopped and billed).
func (s *RunsService) Cancel(ctx context.Context, id string) (*Run, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	r, err := api.CancelRun(ctx, id)
	if err != nil {
		return nil, err
	}
	return s.c.run(r), nil
}

// Counts returns the number of runs per status, optionally of the runs search matches
// (names containing it, any case, or the exact id); "" counts every run.
func (s *RunsService) Counts(ctx context.Context, search string) (*RunCounts, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.CountRuns(ctx, &generated.CountRunsParams{Q: optString(search)})
}

// ResumeOptions are the options of Runs.Resume; the zero value keeps the run's cap.
type ResumeOptions struct {
	// MaxCostUSD raises the run's spend cap (resume a stopped_budget run with a higher one).
	MaxCostUSD float64
}

// Resume continues a stopped, failed or cancelled run from its last checkpoint.
func (s *RunsService) Resume(ctx context.Context, id string, o ResumeOptions) (*Run, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	r, err := api.ResumeRun(ctx, id, &generated.ResumeRunRequest{MaxCostUSD: optFloat(o.MaxCostUSD)})
	if err != nil {
		return nil, err
	}
	return s.c.run(r), nil
}

// Wait fetches a run and waits for it; see Run.Wait.
func (s *RunsService) Wait(ctx context.Context, id string, opts ...WaitOption) (*Run, error) {
	r, err := s.Get(ctx, id)
	if err != nil {
		return nil, err
	}
	return r, r.Wait(ctx, opts...)
}

// Metrics iterates over a run's metrics; see Run.Metrics.
func (s *RunsService) Metrics(ctx context.Context, id string, follow bool) iter.Seq2[MetricPoint, error] {
	r := &Run{c: s.c}
	r.ID = id
	return r.Metrics(ctx, follow)
}

// Checkpoints lists a run's checkpoints (step, eval_score, expires_at).
func (s *RunsService) Checkpoints(ctx context.Context, id string) ([]*Checkpoint, error) {
	return Collect(paginate(ctx, func(ctx context.Context, cursor *string) ([]*Checkpoint, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListRunCheckpoints(ctx, id, &generated.ListRunCheckpointsParams{Cursor: cursor})
		if err != nil {
			return nil, nil, err
		}
		out := make([]*Checkpoint, len(page.Data))
		for i := range page.Data {
			out[i] = &Checkpoint{Checkpoint: page.Data[i], c: s.c}
		}
		return out, page.NextCursor, nil
	}))
}

// Examples lists a finished router or decision run's held-out examples with predictions
// (at most 500; none for runs that recorded none).
func (s *RunsService) Examples(ctx context.Context, id string, opts ExamplesOptions) ([]*RunExample, error) {
	limit := 500
	params := generated.ListRunExamplesParams{Limit: &limit}
	if opts.Filter != "" {
		filter := generated.ListRunExamplesParamsFilter(opts.Filter)
		params.Filter = &filter
	}
	if opts.Q != "" {
		params.Q = &opts.Q
	}
	if opts.Question != "" {
		params.Question = &opts.Question
	}
	if opts.Class != "" {
		params.Class = &opts.Class
	}
	if opts.Pick != "" {
		params.Pick = &opts.Pick
	}
	return Collect(paginate(ctx, func(ctx context.Context, cursor *string) ([]*RunExample, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page := params
		page.Cursor = cursor
		res, err := api.ListRunExamples(ctx, id, &page)
		if err != nil {
			return nil, nil, err
		}
		out := make([]*RunExample, len(res.Data))
		for i := range res.Data {
			out[i] = &res.Data[i]
		}
		return out, res.NextCursor, nil
	}))
}

// Refresh reloads the run.
func (r *Run) Refresh(ctx context.Context) error {
	fresh, err := r.c.Runs.Get(ctx, r.ID)
	if err != nil {
		return err
	}
	r.Run = fresh.Run
	return nil
}

// Wait polls until the run has finished (backoff 0.5 s to 5 s, transient errors
// tolerated): a terminal status with FinishedAt set, so a run cancelled while its
// worker still holds it (phase stopping) is waited on until it settles, as the
// event stream does. On completion Artifact is loaded. failed, cancelled and
// stopped_budget (and stopped_balance) return *RunFailedError carrying the run.
func (r *Run) Wait(ctx context.Context, opts ...WaitOption) error {
	w := newWaitConfig(opts)
	var err error
	if w.onEvent != nil {
		err = r.followEvents(ctx, w)
	} else {
		err = r.pollUntilDone(ctx, w)
	}
	if err != nil {
		return err
	}
	return r.finish(ctx)
}

// pollUntilDone polls the run (and, with WithOnMetric, its metric pages).
func (r *Run) pollUntilDone(ctx context.Context, w *waitConfig) error {
	var cursor *string
	onStatus := w.onStatus
	polled := *w
	polled.onStatus = nil
	last := ""
	notifyStatus := func() {
		if key := r.statusKey(); key != last && onStatus != nil {
			last = key
			onStatus(string(r.Status))
		}
	}
	// A callback can resume a stopped run. Recheck it without restarting
	// the timeout or charging a slow callback against a timely result.
	polled.confirmDone = func() bool {
		notifyStatus()
		return r.finished()
	}
	return r.c.poll(ctx, &polled, "run "+r.ID, func(ctx context.Context) (string, bool, error) {
		api, err := r.c.api()
		if err != nil {
			return "", false, err
		}
		fresh, err := api.GetRun(ctx, r.ID)
		if err != nil {
			return "", false, err
		}
		r.Run = *fresh
		// Let poll check the terminal response time before running user code.
		if w.onMetric == nil && r.finished() {
			return string(r.Status), true, nil
		}
		notifyStatus()
		if w.onMetric != nil {
			page, err := api.ListRunMetrics(ctx, r.ID, &generated.ListRunMetricsParams{Cursor: cursor})
			if err != nil {
				return string(r.Status), false, err
			}
			for _, m := range page.Data {
				w.onMetric(m)
			}
			// tail_cursor follows points written later; next_cursor ends at the last page.
			if page.TailCursor != "" {
				cursor = &page.TailCursor
			}
			if len(page.Data) > 0 && r.finished() {
				return string(r.Status), false, nil // drain remaining points first
			}
		}
		return string(r.Status), r.finished(), nil
	})
}

// finished reports a terminal status whose worker has let go (FinishedAt set).
func (r *Run) finished() bool {
	return IsTerminal(r.Status) && r.FinishedAt != nil
}

// finish loads the artifact of a completed run, or reports why it ended.
func (r *Run) finish(ctx context.Context) error {
	if r.ArtifactID != nil && *r.ArtifactID != "" {
		a, err := r.c.Artifacts.Get(ctx, *r.ArtifactID)
		if err != nil {
			return err
		}
		r.Artifact = a
	}
	if r.Status != RunCompleted {
		msg := deref(r.Error)
		if msg == "" {
			msg = "no error reported"
		}
		switch r.Status {
		case RunStoppedBudget:
			msg = "the spend cap was reached; raise it with Run.Resume(ctx, grad.ResumeOptions{MaxCostUSD: ...})"
		case RunStoppedBalance:
			msg = "the workspace ran out of balance; top up, then Run.Resume(ctx, grad.ResumeOptions{})"
		}
		return &RunFailedError{GradError: newError("run_"+string(r.Status), "run %s (%s) ended %s: %s", r.ID, r.Name, r.Status, msg), Run: r}
	}
	return nil
}

// Metrics iterates over training metrics. With follow, it streams live points (the
// metric events of Events with Follow) until the run finishes; without follow it
// returns the points recorded so far.
//
//	for m, err := range run.Metrics(ctx, true) { ... }
func (r *Run) Metrics(ctx context.Context, follow bool) iter.Seq2[MetricPoint, error] {
	if !follow {
		return paginate(ctx, func(ctx context.Context, cursor *string) ([]MetricPoint, *string, error) {
			api, err := r.c.api()
			if err != nil {
				return nil, nil, err
			}
			page, err := api.ListRunMetrics(ctx, r.ID, &generated.ListRunMetricsParams{Cursor: cursor, Limit: ptr(generated.ListRunMetricsLimitMax)})
			if err != nil {
				return nil, nil, err
			}
			return page.Data, page.NextCursor, nil
		})
	}
	// The events stream carries every metric and ends after completed (which refreshes the run).
	return func(yield func(MetricPoint, error) bool) {
		for ev, err := range r.Events(ctx, EventsOptions{Follow: true}) {
			if err != nil {
				yield(MetricPoint{}, err)
				return
			}
			if ev.Type == EventMetric && ev.Metric != nil && !yield(*ev.Metric, nil) {
				return
			}
		}
	}
}

// Cancel stops the run.
func (r *Run) Cancel(ctx context.Context) error {
	fresh, err := r.c.Runs.Cancel(ctx, r.ID)
	if err != nil {
		return err
	}
	r.Run = fresh.Run
	return nil
}

// Resume continues the run (raise ResumeOptions.MaxCostUSD after stopped_budget).
func (r *Run) Resume(ctx context.Context, o ResumeOptions) error {
	fresh, err := r.c.Runs.Resume(ctx, r.ID, o)
	if err != nil {
		return err
	}
	r.Run = fresh.Run
	return nil
}

// Checkpoints lists the run's checkpoints.
func (r *Run) Checkpoints(ctx context.Context) ([]*Checkpoint, error) {
	return r.c.Runs.Checkpoints(ctx, r.ID)
}

func (r *Run) artifactRef() (string, error) {
	if r.ArtifactID == nil || *r.ArtifactID == "" {
		return "", newError("no_artifact", "run %s has no artifact (status %s); wait for it to complete", r.ID, r.Status)
	}
	return *r.ArtifactID, nil
}

// Download streams the run's artifact bundle to dest with SHA-256 verification
// (with Extract, its files into the directory dest); see ArtifactsService.Download.
func (r *Run) Download(ctx context.Context, dest string, opts ...DownloadOption) (*Download, error) {
	ref, err := r.artifactRef()
	if err != nil {
		return nil, err
	}
	return r.c.Artifacts.Download(ctx, ref, dest, opts...)
}

// Checkpoint is a saved training state.
type Checkpoint struct {
	generated.Checkpoint
	c *Client
}

// CheckpointsService inspects, updates and promotes checkpoints.
type CheckpointsService struct{ c *Client }

// Get fetches an active checkpoint by id.
func (s *CheckpointsService) Get(ctx context.Context, id string) (*Checkpoint, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	ck, err := api.GetCheckpoint(ctx, id)
	if err != nil {
		return nil, err
	}
	return &Checkpoint{Checkpoint: *ck, c: s.c}, nil
}

// Promote turns a checkpoint into a versioned artifact (name "" keeps the run's name).
func (s *CheckpointsService) Promote(ctx context.Context, id, name string) (*Artifact, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	a, err := api.PromoteCheckpoint(ctx, id, &generated.PromoteCheckpointRequest{Name: optString(name)})
	if err != nil {
		return nil, err
	}
	return s.c.artifact(a), nil
}

// CheckpointUpdate changes an active checkpoint's TTL and/or user metadata.
type CheckpointUpdate struct {
	// TTLS sets a new TTL in seconds (300 to 7776000) from now. Cannot be combined with Permanent.
	TTLS *int
	// Permanent sets ttl_s to null so the checkpoint never expires.
	Permanent bool
	// Metadata replaces the checkpoint's user metadata when non-nil.
	Metadata map[string]any
}

// Update changes an active checkpoint's TTL (or makes it permanent) and/or metadata.
func (s *CheckpointsService) Update(ctx context.Context, id string, u CheckpointUpdate) (*Checkpoint, error) {
	if u.Permanent && u.TTLS != nil {
		return nil, newError("invalid_request", "CheckpointUpdate cannot set both TTLS and Permanent")
	}
	body := map[string]any{}
	if u.Permanent {
		body["ttl_s"] = nil
	} else if u.TTLS != nil {
		body["ttl_s"] = *u.TTLS
	}
	if u.Metadata != nil {
		body["metadata"] = u.Metadata
	}
	if len(body) == 0 {
		return nil, newError("invalid_request", "CheckpointUpdate needs at least one of TTLS, Permanent or Metadata")
	}
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	path, err := generated.EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	var ck generated.Checkpoint
	if err := api.T.DoJSON(ctx, generated.RequestSpec{Method: "PATCH", Path: "/v1/checkpoints/" + path, Body: body}, &ck); err != nil {
		return nil, err
	}
	return &Checkpoint{Checkpoint: ck, c: s.c}, nil
}

// Promote turns this checkpoint into a versioned artifact.
func (ck *Checkpoint) Promote(ctx context.Context, name string) (*Artifact, error) {
	return ck.c.Checkpoints.Promote(ctx, ck.ID, name)
}

// Update changes this checkpoint's TTL and/or metadata in place.
func (ck *Checkpoint) Update(ctx context.Context, u CheckpointUpdate) error {
	updated, err := ck.c.Checkpoints.Update(ctx, ck.ID, u)
	if err != nil {
		return err
	}
	ck.Checkpoint = updated.Checkpoint
	return nil
}
