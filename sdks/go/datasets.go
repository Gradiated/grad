package grad

import (
	"bufio"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"iter"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// Wire types re-exported for convenience.
type (
	// Message is one chat message: grad.Message{Role: "user", Content: "..."}.
	Message = generated.ChatMessage
	// Trajectory is one dataset record (chat, preference pair, triplet, ...).
	Trajectory = generated.DatasetRecord
	// Record is an alias of Trajectory.
	Record = generated.DatasetRecord
	// ImportJob is the status of a dataset import.
	ImportJob = generated.ImportJob
	// ImportStatus is an import job's lifecycle state.
	ImportStatus = generated.ImportStatus
	// DatasetVersion summarizes one dataset version's readiness and changes.
	DatasetVersion = generated.DatasetVersionSummary
	// RenderResult shows how records render with a model's chat template.
	RenderResult = generated.RenderDatasetResponse
)

// TrajectoryOption customizes TrajectoryFromMessages.
type TrajectoryOption func(*Trajectory)

// WithSessionID groups records of one conversation for the train/eval split.
func WithSessionID(id string) TrajectoryOption { return func(t *Trajectory) { t.SessionID = &id } }

// WithGroupID groups preference pairs.
func WithGroupID(id string) TrajectoryOption { return func(t *Trajectory) { t.GroupID = &id } }

// WithMetadata attaches metadata (for example {"model": "qwen/qwen3-8b"}).
func WithMetadata(m map[string]any) TrajectoryOption {
	return func(t *Trajectory) { t.Metadata = m }
}

// TrajectoryFromMessages builds a chat record. Scores is non-nil so you can set traj.Scores["name"] = 1.0.
func TrajectoryFromMessages(messages []Message, opts ...TrajectoryOption) Trajectory {
	t := Trajectory{Messages: messages, Scores: map[string]float64{}}
	for _, opt := range opts {
		opt(&t)
	}
	return t
}

// DatasetRef names a dataset: a *Dataset, or DatasetName("name").
type DatasetRef interface {
	datasetName() string
}

// DatasetName refers to a dataset by name.
type DatasetName string

func (n DatasetName) datasetName() string { return string(n) }

// Dataset is a versioned collection of records.
type Dataset struct {
	generated.Dataset
	c *Client
}

func (d *Dataset) datasetName() string {
	if d == nil {
		return ""
	}
	return d.Name
}

// DatasetsService manages datasets.
type DatasetsService struct{ c *Client }

func (c *Client) dataset(d *generated.Dataset) *Dataset { return &Dataset{Dataset: *d, c: c} }

// Create creates an empty dataset (ConflictError if the name exists).
func (s *DatasetsService) Create(ctx context.Context, name string, opts ...PushOption) (*Dataset, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	o := pushOptions(opts)
	d, err := api.CreateDataset(ctx, &generated.CreateDatasetRequest{Name: name, Metadata: o.metadata})
	if err != nil {
		return nil, err
	}
	return s.c.dataset(d), nil
}

// Get fetches a dataset by name.
func (s *DatasetsService) Get(ctx context.Context, name string) (*Dataset, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	d, err := api.GetDataset(ctx, name)
	if err != nil {
		return nil, err
	}
	return s.c.dataset(d), nil
}

// Delete deletes a dataset and its versions (ConflictError while referenced).
func (s *DatasetsService) Delete(ctx context.Context, name string) error {
	api, err := s.c.api()
	if err != nil {
		return err
	}
	return api.DeleteDataset(ctx, name)
}

// Delete deletes this dataset and its versions (ConflictError while referenced).
func (d *Dataset) Delete(ctx context.Context) error {
	return d.c.Datasets.Delete(ctx, d.Name)
}

// Count returns the record count of a dataset's latest version.
func (s *DatasetsService) Count(ctx context.Context, name string) (int, error) {
	d, err := s.Get(ctx, name)
	if err != nil {
		return 0, err
	}
	return d.RecordCount, nil
}

// DatasetListOptions filters Datasets.List; the zero value lists every dataset.
type DatasetListOptions struct {
	// Search keeps datasets whose name contains it (any case) or whose id is exactly it.
	Search string
}

// List iterates over datasets, newest first, fetching pages as needed.
func (s *DatasetsService) List(ctx context.Context, o DatasetListOptions) iter.Seq2[*Dataset, error] {
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*Dataset, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListDatasets(ctx, &generated.ListDatasetsParams{Cursor: cursor, Q: optString(o.Search)})
		if err != nil {
			return nil, nil, err
		}
		out := make([]*Dataset, len(page.Data))
		for i := range page.Data {
			out[i] = s.c.dataset(&page.Data[i])
		}
		return out, page.NextCursor, nil
	})
}

type pushConfig struct {
	metadata  map[string]any
	batchSize int
	maxBytes  int
}

// PushOption configures Push, PushFile and Create.
type PushOption func(*pushConfig)

// WithDatasetMetadata sets dataset metadata.
func WithDatasetMetadata(m map[string]any) PushOption { return func(p *pushConfig) { p.metadata = m } }

// WithBatchSize caps records per request (default 1000).
func WithBatchSize(n int) PushOption { return func(p *pushConfig) { p.batchSize = n } }

// WithBatchBytes caps the JSON size of one request (default 8 MB).
func WithBatchBytes(n int) PushOption { return func(p *pushConfig) { p.maxBytes = n } }

func pushOptions(opts []PushOption) *pushConfig {
	p := &pushConfig{batchSize: 1000, maxBytes: 8 << 20}
	for _, opt := range opts {
		if opt != nil {
			opt(p)
		}
	}
	if p.batchSize <= 0 {
		p.batchSize = 1000
	}
	if p.maxBytes <= 0 {
		p.maxBytes = 8 << 20
	}
	return p
}

type batcher struct {
	s       *DatasetsService
	ctx     context.Context
	name    string
	cfg     *pushConfig
	pending []json.RawMessage
	size    int
	pushed  int
	staged  *os.File
	gz      *gzip.Writer
	hash    hash.Hash
	gzSize  int64
}

func (b *batcher) cleanup() {
	if b.gz != nil {
		_ = b.gz.Close()
		b.gz = nil
	}
	if b.staged != nil {
		name := b.staged.Name()
		_ = b.staged.Close()
		_ = os.Remove(name)
		b.staged = nil
	}
}

func (b *batcher) startStaged() error {
	f, err := os.CreateTemp("", "grad-push-*.jsonl.gz")
	if err != nil {
		return fmt.Errorf("grad: creating staged push temp file: %w", err)
	}
	b.staged = f
	b.hash = sha256.New()
	b.gz = gzip.NewWriter(&countingWriter{w: io.MultiWriter(f, b.hash), n: &b.gzSize})
	for _, raw := range b.pending {
		if err := b.writeStagedLine(raw); err != nil {
			b.cleanup()
			return err
		}
	}
	b.pushed += len(b.pending)
	b.pending, b.size = b.pending[:0], 0
	return nil
}

type countingWriter struct {
	w io.Writer
	n *int64
}

func (c *countingWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	*c.n += int64(n)
	return n, err
}

func (b *batcher) writeStagedLine(raw json.RawMessage) error {
	if _, err := b.gz.Write(raw); err != nil {
		return fmt.Errorf("grad: compressing staged push: %w", err)
	}
	if _, err := b.gz.Write([]byte{'\n'}); err != nil {
		return fmt.Errorf("grad: compressing staged push: %w", err)
	}
	return nil
}

func (b *batcher) add(record any) error {
	raw, err := json.Marshal(record)
	if err != nil {
		return fmt.Errorf("grad: encoding record %d: %w", b.pushed+len(b.pending), err)
	}
	if b.staged != nil {
		if err := b.writeStagedLine(raw); err != nil {
			return err
		}
		b.pushed++
		return nil
	}
	if len(b.pending) > 0 && (len(b.pending) >= b.cfg.batchSize || b.size+len(raw) > b.cfg.maxBytes) {
		if err := b.startStaged(); err != nil {
			return err
		}
		if err := b.writeStagedLine(raw); err != nil {
			return err
		}
		b.pushed++
		return nil
	}
	b.pending = append(b.pending, raw)
	b.size += len(raw) + 1
	return nil
}

func (b *batcher) done() (*Dataset, error) {
	defer b.cleanup()
	if b.staged != nil {
		api, err := b.s.c.api()
		if err != nil {
			return nil, err
		}
		if err := b.gz.Close(); err != nil {
			return nil, fmt.Errorf("grad: finalizing staged push: %w", err)
		}
		b.gz = nil
		sha := hex.EncodeToString(b.hash.Sum(nil))
		filename := b.name + ".jsonl.gz"
		if len(filename) > 255 {
			filename = filename[:255]
		}
		ticket, err := api.CreateUpload(b.ctx, &generated.CreateUploadRequest{
			Purpose:   generated.CreateUploadRequestPurposeDatasetImport,
			Filename:  filename,
			SizeBytes: int(b.gzSize),
			SHA256:    sha,
		})
		if err != nil {
			return nil, err
		}
		if _, err := b.staged.Seek(0, io.SeekStart); err != nil {
			return nil, fmt.Errorf("grad: seeking staged push: %w", err)
		}
		if err := b.s.c.upload(b.ctx, ticket, b.staged, b.gzSize); err != nil {
			return nil, err
		}
		fmtGz := generated.PushDatasetFormatJsonlGz
		d, err := api.PushDatasetRecords(b.ctx, b.name, &generated.PushDatasetRequest{
			UploadID: &ticket.UploadID,
			Format:   &fmtGz,
			Metadata: b.cfg.metadata,
		})
		if err != nil {
			return nil, err
		}
		return b.s.c.dataset(d), nil
	}
	if len(b.pending) == 0 {
		return nil, newError("empty_push", "no records to push to dataset %q", b.name)
	}
	api, err := b.s.c.api()
	if err != nil {
		return nil, err
	}
	records := make([]Trajectory, len(b.pending))
	for i, raw := range b.pending {
		if err := json.Unmarshal(raw, &records[i]); err != nil {
			return nil, fmt.Errorf("grad: record %d is not a valid record: %w", b.pushed+i, err)
		}
	}
	d, err := api.PushDatasetRecords(b.ctx, b.name, &generated.PushDatasetRequest{
		Records:  records,
		Metadata: b.cfg.metadata,
	})
	if err != nil {
		return nil, err
	}
	return b.s.c.dataset(d), nil
}

// Push appends records (creating the dataset if needed). Small pushes fit in one inline
// request; larger pushes are gzipped to JSONL, uploaded once via /v1/uploads, and
// committed atomically as a single dataset version.
func (s *DatasetsService) Push(ctx context.Context, name string, records []Trajectory, opts ...PushOption) (*Dataset, error) {
	b := &batcher{s: s, ctx: ctx, name: name, cfg: pushOptions(opts)}
	defer b.cleanup()
	for i := range records {
		if err := b.add(&records[i]); err != nil {
			return nil, err
		}
	}
	return b.done()
}

// PushFile streams a JSONL file of records into the dataset as one atomic version.
// For Parquet, provider exports or very large files use Dataset.ImportFile.
func (s *DatasetsService) PushFile(ctx context.Context, name, path string, opts ...PushOption) (*Dataset, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	defer f.Close()
	b := &batcher{s: s, ctx: ctx, name: name, cfg: pushOptions(opts)}
	defer b.cleanup()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 1<<20), 64<<20)
	line := 0
	for sc.Scan() {
		line++
		text := strings.TrimSpace(sc.Text())
		if text == "" {
			continue
		}
		if !json.Valid([]byte(text)) {
			return nil, newError("invalid_jsonl", "%s:%d is not valid JSON", path, line)
		}
		if err := b.add(json.RawMessage(text)); err != nil {
			return nil, err
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("grad: reading %s: %w", path, err)
	}
	return b.done()
}

type recordsConfig struct {
	version  *int
	pageSize int
}

// RecordsOption configures Records.
type RecordsOption func(*recordsConfig)

// AtVersion reads a specific dataset version (default: the latest).
func AtVersion(v int) RecordsOption { return func(r *recordsConfig) { r.version = &v } }

// WithPageSize sets records fetched per request.
func WithPageSize(n int) RecordsOption { return func(r *recordsConfig) { r.pageSize = n } }

// Records iterates over a dataset's records.
func (s *DatasetsService) Records(ctx context.Context, name string, opts ...RecordsOption) iter.Seq2[Trajectory, error] {
	cfg := &recordsConfig{}
	for _, opt := range opts {
		opt(cfg)
	}
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]Trajectory, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListDatasetRecords(ctx, name, &generated.ListDatasetRecordsParams{Version: cfg.version, Limit: optInt(cfg.pageSize), Cursor: cursor})
		if err != nil {
			return nil, nil, err
		}
		return page.Data, page.NextCursor, nil
	})
}

// RecordOptions configures an exact dataset record lookup.
type RecordOptions struct {
	// Version defaults to the latest ready version when nil.
	Version *int
	// IncludeRaw reads stored provider payloads when available.
	IncludeRaw bool
}

// Record looks up one record. If the record ID is absent, it returns nil and no error.
func (s *DatasetsService) Record(ctx context.Context, name, id string, o RecordOptions) (*Record, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	params := &generated.ListDatasetRecordsParams{ID: &id, Version: o.Version, Limit: ptr(1)}
	if o.IncludeRaw {
		params.IncludeRaw = ptr(true)
	}
	page, err := api.ListDatasetRecords(ctx, name, params)
	if err != nil {
		return nil, err
	}
	for i := range page.Data {
		if deref(page.Data[i].ID) == id {
			return &page.Data[i], nil
		}
	}
	return nil, nil
}

// Versions lists dataset versions, newest first.
func (s *DatasetsService) Versions(ctx context.Context, name string) iter.Seq2[DatasetVersion, error] {
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]DatasetVersion, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListDatasetVersions(ctx, name, &generated.ListDatasetVersionsParams{Cursor: cursor})
		if err != nil {
			return nil, nil, err
		}
		return page.Data, page.NextCursor, nil
	})
}

// RenderOptions configures Render; zero values use the server defaults.
type RenderOptions struct {
	Model            string
	TrainOn          string
	Thinking         string
	PreserveThinking bool
	ReasoningEffort  string
	Limit            int
}

// Render shows how records tokenize with a model's chat template and which tokens train.
func (s *DatasetsService) Render(ctx context.Context, name string, o RenderOptions) (*RenderResult, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	body := &generated.RenderDatasetRequest{Model: optString(o.Model), Limit: optInt(o.Limit)}
	if o.TrainOn != "" {
		body.TrainOn = ptr(generated.RenderDatasetRequestTrainOn(o.TrainOn))
	}
	if o.Thinking != "" {
		body.Thinking = ptr(generated.RenderDatasetRequestThinking(o.Thinking))
	}
	if o.PreserveThinking {
		body.PreserveThinking = ptr(true)
	}
	if o.ReasoningEffort != "" {
		body.ReasoningEffort = ptr(generated.ReasoningEffort(o.ReasoningEffort))
	}
	return api.RenderDataset(ctx, name, body)
}

// HFOptions selects a Hugging Face dataset split and maps its columns.
type HFOptions struct {
	// Name of the grad dataset (default derived from repo, subset and split).
	Name string
	// Subset is the Hugging Face config name.
	Subset   string
	Split    string
	Revision string
	Limit    int
	// Column mapping (supports top-level column names or dotted nested paths).
	Messages, System, Prompt, Completion, Input, Output, Chosen, Rejected, Answer, ExpectedOutput string
	Tools, Query, Positive, Negatives, Scores, Label, ID, GroupID, SessionID                      string
	// Connector forces a trace connector (default auto).
	Connector string
	// Integration is the huggingface integration whose token reads gated or private datasets
	// (default: the workspace's only one; with none, public access).
	Integration IntegrationLike
}

func (o HFOptions) source(repo string) generated.ImportSource {
	src := generated.ImportSource{Kind: generated.ImportSourceKindHF, Repo: &repo, Split: optString(o.Split), Config: optString(o.Subset), Revision: optString(o.Revision), Limit: optInt(o.Limit)}
	cols := generated.HFColumnMapping{
		Messages:       optString(o.Messages),
		System:         optString(o.System),
		Prompt:         optString(o.Prompt),
		Completion:     optString(o.Completion),
		Input:          optString(o.Input),
		Output:         optString(o.Output),
		Chosen:         optString(o.Chosen),
		Rejected:       optString(o.Rejected),
		Answer:         optString(o.Answer),
		ExpectedOutput: optString(o.ExpectedOutput),
		Tools:          optString(o.Tools),
		Query:          optString(o.Query),
		Positive:       optString(o.Positive),
		Negatives:      optString(o.Negatives),
		Scores:         optString(o.Scores),
		Label:          optString(o.Label),
		ID:             optString(o.ID),
		GroupID:        optString(o.GroupID),
		SessionID:      optString(o.SessionID),
	}
	if cols != (generated.HFColumnMapping{}) {
		src.Columns = &cols
	}
	src.Integration = integrationRef(o.Integration)
	return src
}

var slugUnsafe = regexp.MustCompile(`[^a-z0-9._-]+`)

func hfDatasetName(repo string, o HFOptions) string {
	parts := []string{"hf", repo}
	if o.Subset != "" {
		parts = append(parts, o.Subset)
	}
	if o.Split != "" {
		parts = append(parts, o.Split)
	}
	name := strings.Trim(slugUnsafe.ReplaceAllString(strings.ToLower(strings.Join(parts, "-")), "-"), "-._")
	if len(name) > 64 {
		name = strings.TrimRight(name[:64], "-._")
	}
	return name
}

// FromHF imports a Hugging Face dataset (run by the trainer worker) and waits for it.
func (s *DatasetsService) FromHF(ctx context.Context, repo string, o HFOptions, opts ...WaitOption) (*Dataset, error) {
	name := o.Name
	if name == "" {
		name = hfDatasetName(repo, o)
	}
	d, err := s.Create(ctx, name)
	if err != nil {
		var conflict *ConflictError
		if !errors.As(err, &conflict) {
			return nil, err
		}
		if d, err = s.Get(ctx, name); err != nil {
			return nil, err
		}
	}
	if _, err := d.ImportHF(ctx, repo, o).Wait(ctx, opts...); err != nil {
		return nil, err
	}
	return d, d.Refresh(ctx)
}

// Refresh reloads the dataset.
func (d *Dataset) Refresh(ctx context.Context) error {
	fresh, err := d.c.Datasets.Get(ctx, d.Name)
	if err != nil {
		return err
	}
	d.Dataset = fresh.Dataset
	return nil
}

// Count returns the current record count (refreshing the dataset).
func (d *Dataset) Count(ctx context.Context) (int, error) {
	if err := d.Refresh(ctx); err != nil {
		return 0, err
	}
	return d.RecordCount, nil
}

// Push appends records to this dataset.
func (d *Dataset) Push(ctx context.Context, records []Trajectory, opts ...PushOption) error {
	fresh, err := d.c.Datasets.Push(ctx, d.Name, records, opts...)
	if err != nil {
		return err
	}
	d.Dataset = fresh.Dataset
	return nil
}

// Records iterates over this dataset's records.
func (d *Dataset) Records(ctx context.Context, opts ...RecordsOption) iter.Seq2[Trajectory, error] {
	return d.c.Datasets.Records(ctx, d.Name, opts...)
}

// Record looks up one record in this dataset.
func (d *Dataset) Record(ctx context.Context, id string, o RecordOptions) (*Record, error) {
	return d.c.Datasets.Record(ctx, d.Name, id, o)
}

// Versions lists this dataset's versions, newest first.
func (d *Dataset) Versions(ctx context.Context) iter.Seq2[DatasetVersion, error] {
	return d.c.Datasets.Versions(ctx, d.Name)
}

// Render previews tokenization of this dataset.
func (d *Dataset) Render(ctx context.Context, o RenderOptions) (*RenderResult, error) {
	return d.c.Datasets.Render(ctx, d.Name, o)
}

type importConfig struct {
	metadata       map[string]any
	idempotencyKey string
	format         string
	connector      string
}

// ImportOption configures ImportFile.
type ImportOption func(*importConfig)

// WithImportMetadata merges these keys into the dataset when the import succeeds.
func WithImportMetadata(metadata map[string]any) ImportOption {
	return func(c *importConfig) { c.metadata = metadata }
}

// WithImportIdempotencyKey lets callers retry the same import across processes.
func WithImportIdempotencyKey(key string) ImportOption {
	return func(c *importConfig) { c.idempotencyKey = key }
}

// WithFormat forces the file format: jsonl, json or parquet (default auto).
func WithFormat(format string) ImportOption { return func(c *importConfig) { c.format = format } }

// WithConnector forces the trace connector: grad_trajectories, openai_chat, otel, langfuse, ... (default auto).
func WithConnector(connector string) ImportOption {
	return func(c *importConfig) { c.connector = connector }
}

// ImportHandle is a started import. Call Wait to block until it finishes.
type ImportHandle struct {
	c   *Client
	job *ImportJob
	err error
}

// Result returns the job as created (or the error that prevented it).
func (h *ImportHandle) Result() (*ImportJob, error) { return h.job, h.err }

// Wait polls until the import completes; a failed import returns *ImportFailedError.
func (h *ImportHandle) Wait(ctx context.Context, opts ...WaitOption) (*ImportJob, error) {
	if h.err != nil {
		return nil, h.err
	}
	done, err := h.c.Imports.Wait(ctx, h.job.ID, opts...)
	if err == nil {
		done.SyncRequest = h.job.SyncRequest
	} else {
		var failed *ImportFailedError
		if errors.As(err, &failed) {
			failed.Job.SyncRequest = h.job.SyncRequest
		}
	}
	return done, err
}

// ImportFile uploads a JSONL, JSON or Parquet file (grad trajectories or a supported
// trace export) and starts an import job into the named dataset.
func (s *DatasetsService) ImportFile(ctx context.Context, name, path string, opts ...ImportOption) *ImportHandle {
	job, err := s.c.importFile(ctx, name, path, opts)
	return &ImportHandle{c: s.c, job: job, err: err}
}

// ImportFile uploads a JSONL, JSON or Parquet file (grad trajectories or a supported
// trace export) and starts an import job parsed by the trainer worker.
func (d *Dataset) ImportFile(ctx context.Context, path string, opts ...ImportOption) *ImportHandle {
	return d.c.Datasets.ImportFile(ctx, d.Name, path, opts...)
}

// ImportHF starts importing a Hugging Face dataset into this dataset.
func (d *Dataset) ImportHF(ctx context.Context, repo string, o HFOptions) *ImportHandle {
	api, err := d.c.api()
	if err != nil {
		return &ImportHandle{c: d.c, err: err}
	}
	req := &generated.CreateImportRequest{Source: o.source(repo)}
	if o.Connector != "" {
		req.Connector = ptr(generated.CreateImportRequestConnector(o.Connector))
	}
	job, err := api.CreateDatasetImport(ctx, d.Name, req)
	return &ImportHandle{c: d.c, job: job, err: err}
}

func (c *Client) importFile(ctx context.Context, dataset, path string, opts []ImportOption) (*ImportJob, error) {
	cfg := &importConfig{}
	for _, opt := range opts {
		opt(cfg)
	}
	api, err := c.api()
	if err != nil {
		return nil, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	defer f.Close()
	h := sha256.New()
	size, err := io.Copy(h, f)
	if err != nil {
		return nil, fmt.Errorf("grad: hashing %s: %w", path, err)
	}
	ticket, err := api.CreateUpload(ctx, &generated.CreateUploadRequest{
		Purpose:   generated.CreateUploadRequestPurposeDatasetImport,
		Filename:  filepath.Base(path),
		SizeBytes: int(size),
		SHA256:    hex.EncodeToString(h.Sum(nil)),
	})
	if err != nil {
		return nil, err
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	if err := c.upload(ctx, ticket, f, size); err != nil {
		return nil, err
	}
	src := generated.ImportSource{Kind: generated.ImportSourceKindUpload, UploadID: &ticket.UploadID}
	if cfg.format != "" {
		src.Format = ptr(generated.ImportSourceFormat(cfg.format))
	}
	req := &generated.CreateImportRequest{Source: src, Metadata: cfg.metadata}
	if cfg.connector != "" {
		req.Connector = ptr(generated.CreateImportRequestConnector(cfg.connector))
	}
	return api.CreateDatasetImport(ctx, dataset, req, idempotency(cfg.idempotencyKey)...)
}

// upload PUTs a file to an upload ticket URL with the client's retry policy. Only the
// ticket's headers are sent: the URL is presigned, so the API key never leaves the API.
func (c *Client) upload(ctx context.Context, ticket *generated.UploadTicket, body io.ReadSeeker, size int64) error {
	api, err := c.api()
	if err != nil {
		return err
	}
	method := string(ticket.Method)
	if method == "" {
		method = http.MethodPut
	}
	header := http.Header{}
	for k, v := range ticket.Headers {
		header.Set(k, v)
	}
	return api.T.Upload(ctx, method, ticket.URL, header, body, size)
}

// ImportsService reads import jobs.
type ImportsService struct{ c *Client }

// Get fetches an import job.
func (s *ImportsService) Get(ctx context.Context, id string) (*ImportJob, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.GetImport(ctx, id)
}

// ImportListOptions filters Imports.List; the zero value lists every import job.
type ImportListOptions struct {
	// Status keeps jobs in these statuses.
	Status []ImportStatus
	// Dataset keeps the jobs that import into this dataset.
	Dataset DatasetRef
}

// List iterates over import jobs, newest first.
func (s *ImportsService) List(ctx context.Context, o ImportListOptions) iter.Seq2[*ImportJob, error] {
	var dataset *string
	if o.Dataset != nil {
		dataset = optString(o.Dataset.datasetName())
	}
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*ImportJob, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListImports(ctx, &generated.ListImportsParams{Cursor: cursor, Status: statusQuery(o.Status), Dataset: dataset})
		if err != nil {
			return nil, nil, err
		}
		return pointers(page.Data), page.NextCursor, nil
	})
}

// Wait polls an import job until it completes or fails.
func (s *ImportsService) Wait(ctx context.Context, id string, opts ...WaitOption) (*ImportJob, error) {
	w := newWaitConfig(opts)
	var job *ImportJob
	err := s.c.poll(ctx, w, "import "+id, func(ctx context.Context) (string, bool, error) {
		j, err := s.Get(ctx, id)
		if err != nil {
			return "", false, err
		}
		job = j
		switch j.Status {
		case generated.ImportStatusCompleted:
			return string(j.Status), true, nil
		case generated.ImportStatusFailed:
			msg := deref(j.Error)
			if msg == "" {
				msg = "no error reported"
			}
			return string(j.Status), false, &ImportFailedError{GradError: newError("import_failed", "import %s into %q failed: %s", j.ID, j.Dataset, msg), Job: j}
		}
		return string(j.Status), false, nil
	})
	if err != nil {
		return job, err
	}
	// Its version is readable once the dataset's fold job has run.
	if job.DatasetVersion != nil {
		if _, err := s.c.Datasets.waitReady(ctx, job.Dataset, *job.DatasetVersion, opts...); err != nil {
			return job, err
		}
	}
	return job, nil
}
