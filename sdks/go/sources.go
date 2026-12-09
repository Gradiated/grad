package grad

import (
	"context"
	"errors"
	"iter"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// SourceProvider is an observability provider a dataset can sync from:
// LangfuseSource, LangSmithSource, BraintrustSource, PostHogSource or GradiatedSource.
type SourceProvider interface {
	wire() generated.SourceProvider
}

// ProviderConfig is what every provider but gradiated takes. The host and credentials live on
// the integration (SourceParams.Integration).
type ProviderConfig struct {
	// Project is required for Braintrust (id or name) and PostHog (numeric id).
	Project string
	// Filters narrow what is synced. Every provider takes tags, environment, model, version,
	// release, name, user_id, session_id, metadata, from/to, has_feedback and min_score
	// (LangSmith also "filter"); any other key is a *ValidationError.
	Filters map[string]any
}

func (p ProviderConfig) wire(kind string) generated.SourceProvider {
	out := generated.SourceProvider{Kind: optString(kind), Project: optString(p.Project)}
	if len(p.Filters) > 0 {
		out.Filters = p.Filters
	}
	return out
}

type (
	// LangfuseSource syncs Langfuse traces and scores.
	LangfuseSource ProviderConfig
	// LangSmithSource syncs LangSmith runs and feedback, including corrections.
	LangSmithSource ProviderConfig
	// BraintrustSource syncs Braintrust project logs, scores and expected answers.
	BraintrustSource ProviderConfig
	// PostHogSource syncs PostHog LLM events and survey feedback.
	PostHogSource ProviderConfig
)

func (p LangfuseSource) wire() generated.SourceProvider  { return ProviderConfig(p).wire("langfuse") }
func (p LangSmithSource) wire() generated.SourceProvider { return ProviderConfig(p).wire("langsmith") }
func (p BraintrustSource) wire() generated.SourceProvider {
	return ProviderConfig(p).wire("braintrust")
}
func (p PostHogSource) wire() generated.SourceProvider { return ProviderConfig(p).wire("posthog") }

// GradiatedSource syncs Gradiated Cloud gateway traces and feedback (Cloud only).
type GradiatedSource struct {
	Models, Tasks, Versions []string
	Filters                 map[string]any
}

func (p GradiatedSource) wire() generated.SourceProvider {
	filters := map[string]any{}
	for k, v := range p.Filters {
		filters[k] = v
	}
	for key, values := range map[string][]string{"models": p.Models, "tasks": p.Tasks, "versions": p.Versions} {
		if len(values) > 0 {
			filters[key] = values
		}
	}
	return ProviderConfig{Filters: filters}.wire("gradiated")
}

// SourceParams configures a new source: an Integration, a Provider, or both.
type SourceParams struct {
	// Integration is the integration to read through (its host and credentials); its
	// provider is the source's kind. Optional with a Provider when the workspace has exactly
	// one integration of that provider (several: a *ValidationError integration_ambiguous,
	// see IntegrationChoicesOf).
	Integration IntegrationLike
	// Provider is LangfuseSource{...}, GradiatedSource{...}, ...; optional with an Integration.
	Provider SourceProvider
	// Project and Filters, when set, override the Provider's (see ProviderConfig).
	Project string
	Filters map[string]any
	// Schedule is a five-field UTC cron; empty syncs only on request.
	Schedule string
	// SampleRate in (0, 1] keeps that share of traces, chosen by a hash of the trace id (0: all).
	SampleRate float64
	// MaxRecordsPerSync and MaxRecordsPerDay cap the new traces taken (0: no cap). Feedback on
	// traces already synced always lands.
	MaxRecordsPerSync, MaxRecordsPerDay int
	// VersionInterval is the seconds between the dataset versions scheduled syncs commit
	// (nil: 900; 0: every sync). Manual and full syncs always commit.
	VersionInterval *int
	// IdempotencyKey makes a retried create return the first source.
	IdempotencyKey string
}

// SourceUpdate changes a source from its next sync; nil fields keep their value. Traces
// already synced stay (a FullSync rebuilds the dataset with the new settings).
type SourceUpdate struct {
	// Filters, when non-nil, replaces the filters (an empty map clears them).
	Filters map[string]any
	// Schedule: a five-field UTC cron, or "" to sync only on request.
	Schedule   *string
	SampleRate *float64
	// MaxRecordsPerSync and MaxRecordsPerDay: a cap, or 0 to remove it.
	MaxRecordsPerSync, MaxRecordsPerDay *int
	// VersionInterval: seconds between scheduled syncs' dataset versions (0: every sync).
	VersionInterval *int
}

func (u SourceUpdate) body() map[string]any {
	body := map[string]any{}
	if u.Filters != nil {
		body["filters"] = u.Filters
	}
	if u.Schedule != nil {
		body["schedule"] = nilIfZero(*u.Schedule)
	}
	if u.SampleRate != nil {
		body["sample_rate"] = *u.SampleRate
	}
	if u.MaxRecordsPerSync != nil {
		body["max_records_per_sync"] = nilIfZero(*u.MaxRecordsPerSync)
	}
	if u.MaxRecordsPerDay != nil {
		body["max_records_per_day"] = nilIfZero(*u.MaxRecordsPerDay)
	}
	if u.VersionInterval != nil {
		body["version_interval"] = *u.VersionInterval
	}
	return body
}

func nilIfZero[T comparable](v T) any {
	var zero T
	if v == zero {
		return nil
	}
	return v
}

func optPositive[T int | float64](v T) *T {
	if v <= 0 {
		return nil
	}
	return &v
}

// Source is an observability provider synced into a dataset.
// A source feeds exactly one dataset; a dataset can have several sources, and deleting the
// dataset deletes them. Status is "paused" after 10 failed syncs in a row (PausedReason and
// LastError say why); Sync, or rotating its integration's credentials, resumes it.
type Source struct {
	generated.Source
	c *Client
}

// SyncOption configures a sync.
type SyncOption func(*generated.SyncSourceRequest)

// SourceManifest lists staged uploads for one provider manifest import.
type SourceManifest = generated.SourceManifest

// SourceManifestFile refers to one staged provider object export by its exact key.
type SourceManifestFile = generated.SourceManifestFile

// FullSync rescans all provider history.
func FullSync() SyncOption {
	return func(o *generated.SyncSourceRequest) { o.Full = ptr(true) }
}

// RepairRange merges traces in a half-open range of RFC 3339 timestamps.
func RepairRange(from, to string) SyncOption {
	return func(o *generated.SyncSourceRequest) {
		o.From = &from
		o.To = &to
	}
}

// ReplayMapping reapplies the current mapping to stored provider payloads.
func ReplayMapping() SyncOption {
	return func(o *generated.SyncSourceRequest) { o.Replay = ptr(true) }
}

// SyncManifest applies an export manifest and files staged with purpose dataset_import.
func SyncManifest(manifest SourceManifest) SyncOption {
	return func(o *generated.SyncSourceRequest) { o.Manifest = &manifest }
}

// Sync syncs now (a sync in progress is returned as is; a FullSync then runs right after it).
// A source starts at most one sync a minute: within a minute of the last start this returns
// that sync. It resumes a paused source. Wait on the handle to block.
func (s *Source) Sync(ctx context.Context, opts ...SyncOption) *ImportHandle {
	return s.c.Sources.Sync(ctx, s.ID, opts...)
}

// Refresh reloads the source.
func (s *Source) Refresh(ctx context.Context) error {
	fresh, err := s.c.Sources.Get(ctx, s.ID)
	if err != nil {
		return err
	}
	s.Source = fresh.Source
	return nil
}

// Delete disconnects the source; the dataset and its versions stay.
func (s *Source) Delete(ctx context.Context) error { return s.c.Sources.Delete(ctx, s.ID) }

// Remove disconnects the source.
//
// Deprecated: use Delete.
func (s *Source) Remove(ctx context.Context) error { return s.Delete(ctx) }

// Filters are the effective filters, as the server validated them (single values as lists).
func (s *Source) Filters() map[string]any { return s.Provider.Filters }

// Update changes the source from its next sync (see SourcesService.Update) and reloads it.
func (s *Source) Update(ctx context.Context, u SourceUpdate) error {
	fresh, err := s.c.Sources.Update(ctx, s.ID, u)
	if err != nil {
		return err
	}
	s.Source = fresh.Source
	return nil
}

// AddSource connects an observability provider to this dataset through an integration.
func (d *Dataset) AddSource(ctx context.Context, p SourceParams) (*Source, error) {
	return d.c.Sources.Create(ctx, d, p)
}

// Sources lists the sources syncing into this dataset.
func (d *Dataset) Sources(ctx context.Context) iter.Seq2[*Source, error] {
	return d.c.Sources.List(ctx, d)
}

// SourcesService manages observability sources.
type SourcesService struct{ c *Client }

var errNoProvider = errors.New("grad: SourceParams needs an Integration (grad.IntegrationName(\"langfuse\")) or a Provider (grad.LangfuseSource{...})")

func (p SourceParams) provider() generated.SourceProvider {
	var out generated.SourceProvider
	if p.Provider != nil {
		out = p.Provider.wire()
	}
	if name := integrationRef(p.Integration); name != nil {
		out.Integration = name
	}
	if p.Project != "" {
		out.Project = &p.Project
	}
	if len(p.Filters) > 0 {
		out.Filters = p.Filters
	}
	return out
}

// Create connects a provider to dataset (created if missing) through an integration. A
// source feeds exactly one dataset; a dataset can have several sources.
func (s *SourcesService) Create(ctx context.Context, dataset DatasetRef, p SourceParams) (*Source, error) {
	if p.Provider == nil && integrationRef(p.Integration) == nil {
		return nil, errNoProvider
	}
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	src, err := api.CreateDatasetSource(ctx, dataset.datasetName(),
		&generated.CreateSourceRequest{
			Provider:          p.provider(),
			Schedule:          optString(p.Schedule),
			SampleRate:        optPositive(p.SampleRate),
			MaxRecordsPerSync: optPositive(p.MaxRecordsPerSync),
			MaxRecordsPerDay:  optPositive(p.MaxRecordsPerDay),
			VersionInterval:   p.VersionInterval,
		},
		idempotency(p.IdempotencyKey)...)
	if err != nil {
		return nil, err
	}
	return &Source{Source: *src, c: s.c}, nil
}

// Get fetches a source.
func (s *SourcesService) Get(ctx context.Context, id string) (*Source, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	src, err := api.GetSource(ctx, id)
	if err != nil {
		return nil, err
	}
	return &Source{Source: *src, c: s.c}, nil
}

// List iterates over sources, newest first; pass a dataset to keep its sources only.
func (s *SourcesService) List(ctx context.Context, dataset DatasetRef) iter.Seq2[*Source, error] {
	var name *string
	if dataset != nil && dataset.datasetName() != "" {
		name = ptr(dataset.datasetName())
	}
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*Source, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListSources(ctx, &generated.ListSourcesParams{Cursor: cursor, Dataset: name})
		if err != nil {
			return nil, nil, err
		}
		out := make([]*Source, len(page.Data))
		for i := range page.Data {
			out[i] = &Source{Source: page.Data[i], c: s.c}
		}
		return out, page.NextCursor, nil
	})
}

// Sync queues a sync, repairs a range or replays the mapping for source id.
// The job's SyncRequest.Disposition reports when an existing job was returned.
func (s *SourcesService) Sync(ctx context.Context, id string, opts ...SyncOption) *ImportHandle {
	request := generated.SyncSourceRequest{Full: ptr(false)}
	for _, opt := range opts {
		opt(&request)
	}
	api, err := s.c.api()
	if err != nil {
		return &ImportHandle{c: s.c, err: err}
	}
	job, err := api.SyncSource(ctx, id, &request)
	return &ImportHandle{c: s.c, job: job, err: err}
}

// Update changes source id from its next sync: filters, sampling, record caps or the schedule.
// Unknown or unsupported filter keys are a *ValidationError.
func (s *SourcesService) Update(ctx context.Context, id string, u SourceUpdate) (*Source, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	path, err := generated.EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	// A map body, so a cleared cap or schedule is sent as an explicit null.
	var src generated.Source
	if err := api.T.DoJSON(ctx, generated.RequestSpec{Method: "PATCH", Path: "/v1/sources/" + path, Body: u.body()}, &src); err != nil {
		return nil, err
	}
	return &Source{Source: src, c: s.c}, nil
}

// Remove disconnects a source.
//
// Deprecated: use Delete.
func (s *SourcesService) Remove(ctx context.Context, id string) error { return s.Delete(ctx, id) }

// Delete disconnects a source; its dataset and versions stay.
func (s *SourcesService) Delete(ctx context.Context, id string) error {
	api, err := s.c.api()
	if err != nil {
		return err
	}
	return api.DeleteSource(ctx, id)
}
