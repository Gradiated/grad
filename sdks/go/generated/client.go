// Code generated from spec/openapi.yaml by scripts/generate-sdks.mjs. DO NOT EDIT.

package generated

import (
	"context"
	"net/url"
	"regexp"
	"strconv"
)

var loginRedirects = []loginRedirectRule{
	{true, regexp.MustCompile("^(v1/artifact-imports|v1/artifacts|v1/base-models|v1/datasets|v1/environments|v1/evals|v1/imports|v1/projects|v1/runs|v1/trainers|v1/usage|v1/whoami)$")},
	{false, regexp.MustCompile("^(v1/evals/plan)$")},
	{true, regexp.MustCompile("^(v1/runs/counts)$")},
	{false, regexp.MustCompile("^(v1/runs/plan)$")},
	{true, regexp.MustCompile("^(v1/usage/summary|v1/artifact-imports/[A-Za-z0-9._~-]+|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?|v1/checkpoints/[A-Za-z0-9._~-]+|v1/datasets/[A-Za-z0-9._~-]+|v1/environments/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?|v1/evals/[A-Za-z0-9._~-]+|v1/imports/[A-Za-z0-9._~-]+|v1/media/[A-Za-z0-9._~-]+|v1/runs/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?/download|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?/download-url|v1/datasets/[A-Za-z0-9._~-]+/records|v1/datasets/[A-Za-z0-9._~-]+/versions|v1/evals/[A-Za-z0-9._~-]+/failures|v1/evals/[A-Za-z0-9._~-]+/outputs|v1/evals/[A-Za-z0-9._~-]+/results|v1/runs/[A-Za-z0-9._~-]+/checkpoints|v1/runs/[A-Za-z0-9._~-]+/events|v1/runs/[A-Za-z0-9._~-]+/examples|v1/runs/[A-Za-z0-9._~-]+/metrics|v1/trainers/[A-Za-z0-9._~-]+/ops|v1/trainers/[A-Za-z0-9._~-]+/sessions|v1/trainers/[A-Za-z0-9._~-]+/snapshots)$")},
	{false, regexp.MustCompile("^(v1/trainers/[A-Za-z0-9._~-]+/ops/wait)$")},
	{true, regexp.MustCompile("^(v1/datasets/[A-Za-z0-9._~-]+/exports/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+/ops/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+/ops/[A-Za-z0-9._~-]+/stream|v1/trainers/[A-Za-z0-9._~-]+/sessions/[A-Za-z0-9._~-]+/trajectories)$")},
}

// ListAPIKeysLimitMax is the largest limit accepted by ListAPIKeys (the server clamps larger values).
const ListAPIKeysLimitMax = 200

// ListArtifactImportsLimitMax is the largest limit accepted by ListArtifactImports (the server clamps larger values).
const ListArtifactImportsLimitMax = 200

// ListArtifactsLimitMax is the largest limit accepted by ListArtifacts (the server clamps larger values).
const ListArtifactsLimitMax = 200

// ListDatasetRecordsLimitMax is the largest limit accepted by ListDatasetRecords (the server clamps larger values).
const ListDatasetRecordsLimitMax = 1000

// ListDatasetVersionsLimitMax is the largest limit accepted by ListDatasetVersions (the server clamps larger values).
const ListDatasetVersionsLimitMax = 200

// ListDatasetsLimitMax is the largest limit accepted by ListDatasets (the server clamps larger values).
const ListDatasetsLimitMax = 200

// ListEnvironmentsLimitMax is the largest limit accepted by ListEnvironments (the server clamps larger values).
const ListEnvironmentsLimitMax = 200

// ListEvalFailuresLimitMax is the largest limit accepted by ListEvalFailures (the server clamps larger values).
const ListEvalFailuresLimitMax = 200

// ListEvalOutputsLimitMax is the largest limit accepted by ListEvalOutputs (the server clamps larger values).
const ListEvalOutputsLimitMax = 200

// ListEvalResultsLimitMax is the largest limit accepted by ListEvalResults (the server clamps larger values).
const ListEvalResultsLimitMax = 200

// ListEvalsLimitMax is the largest limit accepted by ListEvals (the server clamps larger values).
const ListEvalsLimitMax = 200

// ListImportsLimitMax is the largest limit accepted by ListImports (the server clamps larger values).
const ListImportsLimitMax = 200

// ListIntegrationsLimitMax is the largest limit accepted by ListIntegrations (the server clamps larger values).
const ListIntegrationsLimitMax = 200

// ListRunCheckpointsLimitMax is the largest limit accepted by ListRunCheckpoints (the server clamps larger values).
const ListRunCheckpointsLimitMax = 200

// ListRunEventsLimitMax is the largest limit accepted by ListRunEvents (the server clamps larger values).
const ListRunEventsLimitMax = 5000

// ListRunExamplesLimitMax is the largest limit accepted by ListRunExamples (the server clamps larger values).
const ListRunExamplesLimitMax = 500

// ListRunMetricsLimitMax is the largest limit accepted by ListRunMetrics (the server clamps larger values).
const ListRunMetricsLimitMax = 5000

// ListRunMetricsMaxPointsMax is the largest max_points accepted by ListRunMetrics (the server clamps larger values).
const ListRunMetricsMaxPointsMax = 5000

// ListRunsLimitMax is the largest limit accepted by ListRuns (the server clamps larger values).
const ListRunsLimitMax = 200

// ListSourcesLimitMax is the largest limit accepted by ListSources (the server clamps larger values).
const ListSourcesLimitMax = 200

// ListTrainerOpsLimitMax is the largest limit accepted by ListTrainerOps (the server clamps larger values).
const ListTrainerOpsLimitMax = 200

// ListTrainerOpsAfterSeqMax is the largest after_seq accepted by ListTrainerOps (the server clamps larger values).
const ListTrainerOpsAfterSeqMax = 2147483647

// ListTrainersLimitMax is the largest limit accepted by ListTrainers (the server clamps larger values).
const ListTrainersLimitMax = 200

// ListUsageLimitMax is the largest limit accepted by ListUsage (the server clamps larger values).
const ListUsageLimitMax = 200

// Client is the generated low-level client: one typed method per OpenAPI operation.
type Client struct {
	T *Transport
}

// NewClient wraps a Transport.
func NewClient(t *Transport) *Client { return &Client{T: t} }

// CancelEval calls POST /v1/evals/{id}/cancel.
//
// Cancel a queued, running, awaiting_outputs or awaiting_scores evaluation.
func (c *Client) CancelEval(ctx context.Context, id string, opts ...RequestOption) (*EvalRun, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/evals/" + p0 + "/cancel", Idempotent: true}
	var out EvalRun
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CancelRun calls POST /v1/runs/{id}/cancel.
//
// Cancel a training run (a running attempt is stopped and billed).
func (c *Client) CancelRun(ctx context.Context, id string, opts ...RequestOption) (*Run, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/runs/" + p0 + "/cancel", Idempotent: true}
	var out Run
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ClearTrainerSessions calls DELETE /v1/trainers/{id}/sessions.
//
// Clear recorded trajectories for all sessions (or one ?session=...) on a trainer.
func (c *Client) ClearTrainerSessions(ctx context.Context, id string, params *ClearTrainerSessionsParams, opts ...RequestOption) (*ClearTrainerSessionsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Session != nil {
			q.Add("session", FormatScalar(*params.Session))
		}
	}
	spec := RequestSpec{Method: "DELETE", Path: "/v1/trainers/" + p0 + "/sessions", Query: q}
	var out ClearTrainerSessionsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CloseTrainer calls POST /v1/trainers/{id}/close.
//
// Close a trainer: run the ops already submitted (or fail them with abort), save the final state, release the GPU.
func (c *Client) CloseTrainer(ctx context.Context, id string, body *CloseTrainerRequest, opts ...RequestOption) (*Trainer, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/close", Body: body, Idempotent: true}
	var out Trainer
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CompleteEval calls POST /v1/evals/{id}/complete.
//
// Finalize an env-mode eval once all expected outputs are posted (or queue it for judge scoring).
func (c *Client) CompleteEval(ctx context.Context, id string, body *CompleteEvalRequest, opts ...RequestOption) (*EvalRun, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CompleteEval: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/evals/" + p0 + "/complete", Body: body, Idempotent: true}
	var out EvalRun
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CountRuns calls GET /v1/runs/counts.
//
// Count the workspace's runs per status.
func (c *Client) CountRuns(ctx context.Context, params *CountRunsParams, opts ...RequestOption) (*RunCounts, error) {
	q := url.Values{}
	if params != nil {
		if params.Q != nil {
			q.Add("q", FormatScalar(*params.Q))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/runs/counts", Query: q}
	var out RunCounts
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateAPIKey calls POST /v1/keys.
//
// Create a workspace API key (trainer worker keys are platform config, not keys).
func (c *Client) CreateAPIKey(ctx context.Context, body *CreateAPIKeyRequest, opts ...RequestOption) (*CreatedAPIKey, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateAPIKey: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/keys", Body: body, Idempotent: true}
	var out CreatedAPIKey
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateArtifactImport calls POST /v1/artifact-imports.
//
// Register uploaded files or a Hugging Face repo as an artifact (async import job).
func (c *Client) CreateArtifactImport(ctx context.Context, body *CreateArtifactImportRequest, opts ...RequestOption) (*ArtifactImport, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateArtifactImport: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/artifact-imports", Body: body, Idempotent: true}
	var out ArtifactImport
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateDataset calls POST /v1/datasets.
//
// Create an empty dataset.
func (c *Client) CreateDataset(ctx context.Context, body *CreateDatasetRequest, opts ...RequestOption) (*Dataset, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateDataset: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/datasets", Body: body, Idempotent: true}
	var out Dataset
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateDatasetExport calls POST /v1/datasets/{name}/exports.
//
// Export a dataset version as downloadable files.
func (c *Client) CreateDatasetExport(ctx context.Context, name string, body *CreateDatasetExportRequest, opts ...RequestOption) (*DatasetExport, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateDatasetExport: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/datasets/" + p0 + "/exports", Body: body, Idempotent: true}
	var out DatasetExport
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateDatasetImport calls POST /v1/datasets/{name}/imports.
//
// Import an uploaded file or a Hugging Face dataset into a dataset (async job).
func (c *Client) CreateDatasetImport(ctx context.Context, name string, body *CreateImportRequest, opts ...RequestOption) (*ImportJob, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateDatasetImport: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/datasets/" + p0 + "/imports", Body: body, Idempotent: true}
	var out ImportJob
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateDatasetSource calls POST /v1/datasets/{name}/sources.
//
// Connect an observability provider to a dataset.
func (c *Client) CreateDatasetSource(ctx context.Context, name string, body *CreateSourceRequest, opts ...RequestOption) (*Source, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateDatasetSource: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/datasets/" + p0 + "/sources", Body: body, Idempotent: true}
	var out Source
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateDeploymentPlaygroundCredential calls POST /v1/deployments/playground-credential.
//
// Create a one-hour inference key for the CLI deploy playground.
func (c *Client) CreateDeploymentPlaygroundCredential(ctx context.Context, opts ...RequestOption) (*DeploymentPlaygroundCredential, error) {
	spec := RequestSpec{Method: "POST", Path: "/v1/deployments/playground-credential", Idempotent: true}
	var out DeploymentPlaygroundCredential
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateEnvironment calls POST /v1/environments.
//
// Register a versioned Harbor or sandbox environment bundle.
func (c *Client) CreateEnvironment(ctx context.Context, body *CreateEnvironmentRequest, opts ...RequestOption) (*Environment, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateEnvironment: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/environments", Body: body, Idempotent: true}
	var out Environment
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateEval calls POST /v1/evals.
//
// Queue an evaluation across models on a pinned dataset version (executed by the server).
func (c *Client) CreateEval(ctx context.Context, body *PlanEvalRequest, opts ...RequestOption) (*EvalRun, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateEval: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/evals", Body: body, Idempotent: true}
	var out EvalRun
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateIntegration calls POST /v1/integrations.
//
// Connect a provider (credentials are write-only).
func (c *Client) CreateIntegration(ctx context.Context, body *CreateIntegrationRequest, opts ...RequestOption) (*Integration, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateIntegration: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/integrations", Body: body, Idempotent: true}
	var out Integration
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateProject calls POST /v1/projects.
//
// Create a project with a slug unique within this workspace.
func (c *Client) CreateProject(ctx context.Context, body *CreateProjectRequest, opts ...RequestOption) (*Project, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateProject: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/projects", Body: body}
	var out Project
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreatePublication calls POST /v1/publications.
//
// Share live metrics. Forks also grant perpetual copies of reviewed code and selected state.
func (c *Client) CreatePublication(ctx context.Context, body *CreatePublicationRequest, opts ...RequestOption) (map[string]any, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreatePublication: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/publications", Body: body, Idempotent: true}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// CreateRun calls POST /v1/runs.
//
// Create and enqueue a training run (pins the dataset version).
func (c *Client) CreateRun(ctx context.Context, body *PlanRunRequest, opts ...RequestOption) (*Run, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateRun: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/runs", Body: body, Idempotent: true}
	var out Run
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateTrainer calls POST /v1/trainers.
//
// Start an interactive language model or embedding trainer.
func (c *Client) CreateTrainer(ctx context.Context, body *CreateTrainerRequest, opts ...RequestOption) (*Trainer, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateTrainer: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers", Body: body, Idempotent: true}
	var out Trainer
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateTrainerEndpointToken calls POST /v1/trainers/{id}/endpoint-tokens.
//
// Mint a short-lived token scoped strictly to OpenAI/Anthropic sampling on this trainer.
func (c *Client) CreateTrainerEndpointToken(ctx context.Context, id string, body *CreateTrainerEndpointTokenRequest, opts ...RequestOption) (*TrainerEndpointTokenResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/endpoint-tokens", Body: body, Idempotent: true}
	var out TrainerEndpointTokenResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateUpload calls POST /v1/uploads.
//
// Get an upload URL for a file to import (PUT the bytes, then create a dataset import, artifact import, or environment).
func (c *Client) CreateUpload(ctx context.Context, body *CreateUploadRequest, opts ...RequestOption) (*UploadTicket, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "CreateUpload: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/uploads", Body: body, Idempotent: true}
	var out UploadTicket
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// DeleteDataset calls DELETE /v1/datasets/{name}.
//
// Delete a dataset and its versions (409 while referenced by runs, evals, sources, or active imports).
func (c *Client) DeleteDataset(ctx context.Context, name string, opts ...RequestOption) error {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return err
	}
	spec := RequestSpec{Method: "DELETE", Path: "/v1/datasets/" + p0}
	return c.T.DoJSON(ctx, spec, nil, opts...)
}

// DeleteEnvironment calls DELETE /v1/environments/{id}.
//
// Soft-delete a registered environment.
func (c *Client) DeleteEnvironment(ctx context.Context, id string, opts ...RequestOption) (*DeleteEnvironmentResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "DELETE", Path: "/v1/environments/" + p0}
	var out DeleteEnvironmentResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// DeleteIntegration calls DELETE /v1/integrations/{name}.
//
// Delete an integration (409 integration_in_use, with `used_by`, while anything uses it).
func (c *Client) DeleteIntegration(ctx context.Context, name string, opts ...RequestOption) error {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return err
	}
	spec := RequestSpec{Method: "DELETE", Path: "/v1/integrations/" + p0}
	return c.T.DoJSON(ctx, spec, nil, opts...)
}

// DeleteSource calls DELETE /v1/sources/{id}.
//
// Remove a source (its dataset and versions stay).
func (c *Client) DeleteSource(ctx context.Context, id string, opts ...RequestOption) error {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return err
	}
	spec := RequestSpec{Method: "DELETE", Path: "/v1/sources/" + p0}
	return c.T.DoJSON(ctx, spec, nil, opts...)
}

// DeleteTrainerSession calls DELETE /v1/trainers/{id}/sessions/{session_id}.
//
// Clear recorded trajectories for one trainer session.
func (c *Client) DeleteTrainerSession(ctx context.Context, id string, sessionID string, opts ...RequestOption) (*ClearTrainerSessionsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("session_id", sessionID)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "DELETE", Path: "/v1/trainers/" + p0 + "/sessions/" + p1}
	var out ClearTrainerSessionsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// DownloadArtifact calls GET /v1/artifacts/{id}/download.
//
// Download an artifact bundle (.grad.tar.gz); verify X-Artifact-Sha256.
func (c *Client) DownloadArtifact(ctx context.Context, id string, opts ...RequestOption) (*StreamResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/artifacts/" + p0 + "/download", Accept: "application/octet-stream"}
	return c.T.DoStream(ctx, spec, opts...)
}

// ExportCheckpointState calls GET /v1/checkpoints/{id}/state.
//
// Read a verified trainer state archive up to 20 MiB as a self-hosted administrator.
func (c *Client) ExportCheckpointState(ctx context.Context, id string, opts ...RequestOption) (map[string]any, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/checkpoints/" + p0 + "/state"}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// FilterDataset calls POST /v1/datasets/{name}/filter.
//
// Save a filtered view of a dataset version.
func (c *Client) FilterDataset(ctx context.Context, name string, body *FilterDatasetRequest, opts ...RequestOption) (*Dataset, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "FilterDataset: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/datasets/" + p0 + "/filter", Body: body, Idempotent: true}
	var out Dataset
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetAPIKey calls GET /v1/keys/{id}.
//
// Get a workspace API key by id (metadata only).
func (c *Client) GetAPIKey(ctx context.Context, id string, opts ...RequestOption) (*APIKey, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/keys/" + p0}
	var out APIKey
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetArtifact calls GET /v1/artifacts/{id}.
//
// Get an artifact by id or name@latest.
func (c *Client) GetArtifact(ctx context.Context, id string, opts ...RequestOption) (*Artifact, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/artifacts/" + p0}
	var out Artifact
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetArtifactDownloadURL calls GET /v1/artifacts/{id}/download-url.
//
// A short-lived presigned URL of an artifact bundle (browsers download straight from storage).
func (c *Client) GetArtifactDownloadURL(ctx context.Context, id string, opts ...RequestOption) (*ArtifactDownloadURL, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/artifacts/" + p0 + "/download-url"}
	var out ArtifactDownloadURL
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetArtifactImport calls GET /v1/artifact-imports/{id}.
//
// Get an artifact import.
func (c *Client) GetArtifactImport(ctx context.Context, id string, opts ...RequestOption) (*ArtifactImport, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/artifact-imports/" + p0}
	var out ArtifactImport
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetCheckpoint calls GET /v1/checkpoints/{id}.
//
// Get an active checkpoint by id.
func (c *Client) GetCheckpoint(ctx context.Context, id string, opts ...RequestOption) (*Checkpoint, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/checkpoints/" + p0}
	var out Checkpoint
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetDataset calls GET /v1/datasets/{name}.
//
// Get a dataset by name.
func (c *Client) GetDataset(ctx context.Context, name string, opts ...RequestOption) (*Dataset, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/datasets/" + p0}
	var out Dataset
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetDatasetExport calls GET /v1/datasets/{name}/exports/{id}.
//
// An export's status and, once completed, its files.
func (c *Client) GetDatasetExport(ctx context.Context, name string, id string, opts ...RequestOption) (*DatasetExport, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/datasets/" + p0 + "/exports/" + p1}
	var out DatasetExport
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetDeployedModel calls GET /v1/deployments/models/{model}.
//
// Get a served model.
func (c *Client) GetDeployedModel(ctx context.Context, model string, opts ...RequestOption) (*DeployedModel, error) {
	p0, err := EscapePathParam("model", model)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/deployments/models/" + p0}
	var out DeployedModel
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetDeployedModelVersion calls GET /v1/deployments/models/{model}/versions/{version}.
//
// Get a version of a served model.
func (c *Client) GetDeployedModelVersion(ctx context.Context, model string, version string, opts ...RequestOption) (*DeployedModelVersion, error) {
	p0, err := EscapePathParam("model", model)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("version", version)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/deployments/models/" + p0 + "/versions/" + p1}
	var out DeployedModelVersion
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetDeploymentIdentity calls GET /v1/deployments/identity.
//
// Identify the signed-in user's Cloud workspace and organization.
func (c *Client) GetDeploymentIdentity(ctx context.Context, opts ...RequestOption) (*DeploymentIdentity, error) {
	spec := RequestSpec{Method: "GET", Path: "/v1/deployments/identity"}
	var out DeploymentIdentity
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetEnvironment calls GET /v1/environments/{id}.
//
// Get an environment by id (`env_...`) or `name@version` / `name@latest`.
func (c *Client) GetEnvironment(ctx context.Context, id string, params *GetEnvironmentParams, opts ...RequestOption) (*Environment, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.IncludeBundleURL != nil {
			q.Add("include_bundle_url", FormatScalar(*params.IncludeBundleURL))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/environments/" + p0, Query: q}
	var out Environment
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetEval calls GET /v1/evals/{id}.
//
// Get an evaluation run by ID.
func (c *Client) GetEval(ctx context.Context, id string, opts ...RequestOption) (*EvalRun, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/evals/" + p0}
	var out EvalRun
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetImport calls GET /v1/imports/{id}.
//
// Get a dataset import job.
func (c *Client) GetImport(ctx context.Context, id string, opts ...RequestOption) (*ImportJob, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/imports/" + p0}
	var out ImportJob
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetIntegration calls GET /v1/integrations/{name}.
//
// Get an integration (never its credentials).
func (c *Client) GetIntegration(ctx context.Context, name string, opts ...RequestOption) (*Integration, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/integrations/" + p0}
	var out Integration
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetMedia calls GET /v1/media/{id}.
//
// Get metadata for an uploaded media blob.
func (c *Client) GetMedia(ctx context.Context, id string, opts ...RequestOption) (*MediaObject, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/media/" + p0}
	var out MediaObject
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetPublication calls GET /v1/publications/{id}.
//
// Read an active chart or explicitly approved source.
func (c *Client) GetPublication(ctx context.Context, id string, params *GetPublicationParams, opts ...RequestOption) (map[string]any, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Source != nil {
			q.Add("source", FormatScalar(*params.Source))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/publications/" + p0, Query: q}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// GetRun calls GET /v1/runs/{id}.
//
// Get a training run.
func (c *Client) GetRun(ctx context.Context, id string, opts ...RequestOption) (*Run, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/runs/" + p0}
	var out Run
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetSource calls GET /v1/sources/{id}.
//
// Get a source and its latest sync.
func (c *Client) GetSource(ctx context.Context, id string, opts ...RequestOption) (*Source, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/sources/" + p0}
	var out Source
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetTrainer calls GET /v1/trainers/{id}.
//
// Get a trainer.
func (c *Client) GetTrainer(ctx context.Context, id string, opts ...RequestOption) (*Trainer, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/trainers/" + p0}
	var out Trainer
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetTrainerOp calls GET /v1/trainers/{id}/ops/{op_id}.
//
// Get an op; with wait, long-poll until it finishes.
func (c *Client) GetTrainerOp(ctx context.Context, id string, opID string, params *GetTrainerOpParams, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("op_id", opID)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Wait != nil {
			q.Add("wait", FormatScalar(*params.Wait))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/trainers/" + p0 + "/ops/" + p1, Query: q}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetTrainerSessionTrajectories calls GET /v1/trainers/{id}/sessions/{session_id}/trajectories.
//
// Get recorded token-aligned trajectories for one trainer session.
func (c *Client) GetTrainerSessionTrajectories(ctx context.Context, id string, sessionID string, opts ...RequestOption) (*TrainerSessionsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("session_id", sessionID)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/trainers/" + p0 + "/sessions/" + p1 + "/trajectories"}
	var out TrainerSessionsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetUsageSummary calls GET /v1/usage/summary.
//
// Total cost and tokens over a period (default: this UTC month), by kind, the top runs and evals, and optional groups.
func (c *Client) GetUsageSummary(ctx context.Context, params *GetUsageSummaryParams, opts ...RequestOption) (*UsageSummary, error) {
	q := url.Values{}
	if params != nil {
		if params.From != nil {
			q.Add("from", FormatScalar(*params.From))
		}
		if params.To != nil {
			q.Add("to", FormatScalar(*params.To))
		}
		if params.GroupBy != nil {
			q.Add("group_by", FormatScalar(*params.GroupBy))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/usage/summary", Query: q}
	var out UsageSummary
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ImportCheckpointState calls POST /v1/checkpoint-imports.
//
// Import trusted trainer state into a self-hosted administrator's workspace.
func (c *Client) ImportCheckpointState(ctx context.Context, body *map[string]any, opts ...RequestOption) (map[string]any, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "ImportCheckpointState: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/checkpoint-imports", Body: body, Idempotent: true}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// ImportPublication calls POST /v1/projects/{project}/forks.
//
// Copy authorized state into a project without starting training.
func (c *Client) ImportPublication(ctx context.Context, project string, body *ImportPublicationRequest, opts ...RequestOption) (map[string]any, error) {
	p0, err := EscapePathParam("project", project)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "ImportPublication: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/projects/" + p0 + "/forks", Body: body, Idempotent: true}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// ListAPIKeys calls GET /v1/keys.
//
// List workspace API keys.
func (c *Client) ListAPIKeys(ctx context.Context, params *ListAPIKeysParams, opts ...RequestOption) (*ListAPIKeysResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/keys", Query: q}
	var out ListAPIKeysResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListArtifactImports calls GET /v1/artifact-imports.
//
// List artifact imports (newest first).
func (c *Client) ListArtifactImports(ctx context.Context, params *ListArtifactImportsParams, opts ...RequestOption) (*ListArtifactImportsResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Status != nil {
			q.Add("status", FormatScalar(*params.Status))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/artifact-imports", Query: q}
	var out ListArtifactImportsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListArtifacts calls GET /v1/artifacts.
//
// List immutable artifacts (newest first).
func (c *Client) ListArtifacts(ctx context.Context, params *ListArtifactsParams, opts ...RequestOption) (*ListArtifactsResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Name != nil {
			q.Add("name", FormatScalar(*params.Name))
		}
		if params.Q != nil {
			q.Add("q", FormatScalar(*params.Q))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/artifacts", Query: q}
	var out ListArtifactsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListBaseModels calls GET /v1/base-models.
//
// List trainable base models (the server catalog and price source).
func (c *Client) ListBaseModels(ctx context.Context, opts ...RequestOption) (*ListBaseModelsResponse, error) {
	spec := RequestSpec{Method: "GET", Path: "/v1/base-models"}
	var out ListBaseModelsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListDatasetRecords calls GET /v1/datasets/{name}/records.
//
// Read records of a dataset version.
func (c *Client) ListDatasetRecords(ctx context.Context, name string, params *ListDatasetRecordsParams, opts ...RequestOption) (*DatasetRecordsPage, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Version != nil {
			q.Add("version", FormatScalar(*params.Version))
		}
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.ID != nil {
			q.Add("id", FormatScalar(*params.ID))
		}
		if params.IncludeRaw != nil {
			q.Add("include_raw", FormatScalar(*params.IncludeRaw))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/datasets/" + p0 + "/records", Query: q}
	var out DatasetRecordsPage
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListDatasetVersions calls GET /v1/datasets/{name}/versions.
//
// List dataset versions and their publication status.
func (c *Client) ListDatasetVersions(ctx context.Context, name string, params *ListDatasetVersionsParams, opts ...RequestOption) (*ListDatasetVersionsResponse, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/datasets/" + p0 + "/versions", Query: q}
	var out ListDatasetVersionsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListDatasets calls GET /v1/datasets.
//
// List datasets (newest first).
func (c *Client) ListDatasets(ctx context.Context, params *ListDatasetsParams, opts ...RequestOption) (*ListDatasetsResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Q != nil {
			q.Add("q", FormatScalar(*params.Q))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/datasets", Query: q}
	var out ListDatasetsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListEnvironments calls GET /v1/environments.
//
// List registered environments (newest first).
func (c *Client) ListEnvironments(ctx context.Context, params *ListEnvironmentsParams, opts ...RequestOption) (*ListEnvironmentsResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Name != nil {
			q.Add("name", FormatScalar(*params.Name))
		}
		if params.Q != nil {
			q.Add("q", FormatScalar(*params.Q))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/environments", Query: q}
	var out ListEnvironmentsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListEvalFailures calls GET /v1/evals/{id}/failures.
//
// List failing task records from an evaluation run for mining.
func (c *Client) ListEvalFailures(ctx context.Context, id string, params *ListEvalFailuresParams, opts ...RequestOption) (*ListEvalFailuresResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Model != nil {
			q.Add("model", FormatScalar(*params.Model))
		}
		if params.Threshold != nil {
			q.Add("threshold", FormatScalar(*params.Threshold))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/evals/" + p0 + "/failures", Query: q}
	var out ListEvalFailuresResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListEvalOutputs calls GET /v1/evals/{id}/outputs.
//
// Page through generated model outputs (filter by model or by a code scorer that still needs a score).
func (c *Client) ListEvalOutputs(ctx context.Context, id string, params *ListEvalOutputsParams, opts ...RequestOption) (*ListEvalOutputsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Model != nil {
			q.Add("model", FormatScalar(*params.Model))
		}
		if params.MissingScorer != nil {
			q.Add("missing_scorer", FormatScalar(*params.MissingScorer))
		}
		if params.Fields != nil {
			q.Add("fields", FormatScalar(*params.Fields))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/evals/" + p0 + "/outputs", Query: q}
	var out ListEvalOutputsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListEvalResults calls GET /v1/evals/{id}/results.
//
// Per-task, per-model results of a completed evaluation.
func (c *Client) ListEvalResults(ctx context.Context, id string, params *ListEvalResultsParams, opts ...RequestOption) (*ListEvalResultsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Model != nil {
			q.Add("model", FormatScalar(*params.Model))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/evals/" + p0 + "/results", Query: q}
	var out ListEvalResultsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListEvals calls GET /v1/evals.
//
// List evaluation runs.
func (c *Client) ListEvals(ctx context.Context, params *ListEvalsParams, opts ...RequestOption) (*ListEvalsResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Status != nil {
			q.Add("status", FormatScalar(*params.Status))
		}
		if params.Q != nil {
			q.Add("q", FormatScalar(*params.Q))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/evals", Query: q}
	var out ListEvalsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListImports calls GET /v1/imports.
//
// List dataset import jobs (newest first).
func (c *Client) ListImports(ctx context.Context, params *ListImportsParams, opts ...RequestOption) (*ListImportsResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Status != nil {
			q.Add("status", FormatScalar(*params.Status))
		}
		if params.Dataset != nil {
			q.Add("dataset", FormatScalar(*params.Dataset))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/imports", Query: q}
	var out ListImportsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListIntegrations calls GET /v1/integrations.
//
// List integrations.
func (c *Client) ListIntegrations(ctx context.Context, params *ListIntegrationsParams, opts ...RequestOption) (*ListIntegrationsResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Provider != nil {
			q.Add("provider", FormatScalar(*params.Provider))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/integrations", Query: q}
	var out ListIntegrationsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListProjectRuns calls GET /v1/projects/{project}/runs.
//
// Inspect up to 100 recent executions and 500 metric points per execution.
func (c *Client) ListProjectRuns(ctx context.Context, project string, params *ListProjectRunsParams, opts ...RequestOption) (*ListProjectRunsResponse, error) {
	p0, err := EscapePathParam("project", project)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.RunID != nil {
			q.Add("run_id", FormatScalar(*params.RunID))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/projects/" + p0 + "/runs", Query: q}
	var out ListProjectRunsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListProjects calls GET /v1/projects.
//
// List projects in this workspace.
func (c *Client) ListProjects(ctx context.Context, params *ListProjectsParams, opts ...RequestOption) (*ProjectList, error) {
	q := url.Values{}
	if params != nil {
		if params.Name != nil {
			q.Add("name", FormatScalar(*params.Name))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/projects", Query: q}
	var out ProjectList
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListPublicProjects calls GET /v1/public-projects/{owner}.
//
// Discover projects with listed publications.
func (c *Client) ListPublicProjects(ctx context.Context, owner string, opts ...RequestOption) (map[string]any, error) {
	p0, err := EscapePathParam("owner", owner)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/public-projects/" + p0}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// ListPublicRuns calls GET /v1/public-projects/{owner}/{project}.
//
// Discover listed publications in a public project.
func (c *Client) ListPublicRuns(ctx context.Context, owner string, project string, opts ...RequestOption) (map[string]any, error) {
	p0, err := EscapePathParam("owner", owner)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("project", project)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/public-projects/" + p0 + "/" + p1}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// ListPublications calls GET /v1/publications.
//
// List live links for workspace administrators.
func (c *Client) ListPublications(ctx context.Context, opts ...RequestOption) (map[string]any, error) {
	spec := RequestSpec{Method: "GET", Path: "/v1/publications"}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// ListRunCheckpoints calls GET /v1/runs/{id}/checkpoints.
//
// List unexpired checkpoints of a run (best and final never expire).
func (c *Client) ListRunCheckpoints(ctx context.Context, id string, params *ListRunCheckpointsParams, opts ...RequestOption) (*ListRunCheckpointsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/runs/" + p0 + "/checkpoints", Query: q}
	var out ListRunCheckpointsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListRunEvents calls GET /v1/runs/{id}/events.
//
// A run's lifecycle events (phases, metrics, checkpoints, attempts, warnings, logs).
func (c *Client) ListRunEvents(ctx context.Context, id string, params *ListRunEventsParams, opts ...RequestOption) (*RunEventsPage, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/runs/" + p0 + "/events", Query: q}
	var out RunEventsPage
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListRunEventsStream opens GET /v1/runs/{id}/events as a Server-Sent Events stream (resume with WithLastEventID).
func (c *Client) ListRunEventsStream(ctx context.Context, id string, params *ListRunEventsParams, opts ...RequestOption) (*SSEStream, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/runs/" + p0 + "/events", Query: q}
	return c.T.DoSSE(ctx, spec, opts...)
}

// ListRunExamples calls GET /v1/runs/{id}/examples.
//
// Held-out examples with the trained model's predictions.
func (c *Client) ListRunExamples(ctx context.Context, id string, params *ListRunExamplesParams, opts ...RequestOption) (*RunExamplesPage, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Fold != nil {
			q.Add("fold", FormatScalar(*params.Fold))
		}
		if params.ExampleID != nil {
			q.Add("example_id", FormatScalar(*params.ExampleID))
		}
		if params.Q != nil {
			q.Add("q", FormatScalar(*params.Q))
		}
		if params.Filter != nil {
			q.Add("filter", FormatScalar(*params.Filter))
		}
		if params.Pick != nil {
			q.Add("pick", FormatScalar(*params.Pick))
		}
		if params.Question != nil {
			q.Add("question", FormatScalar(*params.Question))
		}
		if params.Class != nil {
			q.Add("class", FormatScalar(*params.Class))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/runs/" + p0 + "/examples", Query: q}
	var out RunExamplesPage
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListRunMetrics calls GET /v1/runs/{id}/metrics.
//
// Training step metrics as JSON pages.
func (c *Client) ListRunMetrics(ctx context.Context, id string, params *ListRunMetricsParams, opts ...RequestOption) (*MetricsPage, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.AfterStep != nil {
			q.Add("after_step", FormatScalar(*params.AfterStep))
		}
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.MaxPoints != nil {
			q.Add("max_points", FormatScalar(*params.MaxPoints))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/runs/" + p0 + "/metrics", Query: q}
	var out MetricsPage
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListRuns calls GET /v1/runs.
//
// List training runs (newest first).
func (c *Client) ListRuns(ctx context.Context, params *ListRunsParams, opts ...RequestOption) (*ListRunsResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.ProjectID != nil {
			q.Add("project_id", FormatScalar(*params.ProjectID))
		}
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Status != nil {
			q.Add("status", FormatScalar(*params.Status))
		}
		if params.Q != nil {
			q.Add("q", FormatScalar(*params.Q))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/runs", Query: q}
	var out ListRunsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListSources calls GET /v1/sources.
//
// List sources (newest first), optionally for one dataset.
func (c *Client) ListSources(ctx context.Context, params *ListSourcesParams, opts ...RequestOption) (*ListSourcesResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Dataset != nil {
			q.Add("dataset", FormatScalar(*params.Dataset))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/sources", Query: q}
	var out ListSourcesResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListTrainerOps calls GET /v1/trainers/{id}/ops.
//
// List a trainer's ops (newest first), or with after_seq the finished ones after it, in order, waiting for the first.
func (c *Client) ListTrainerOps(ctx context.Context, id string, params *ListTrainerOpsParams, opts ...RequestOption) (*ListTrainerOpsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.AfterSeq != nil {
			q.Add("after_seq", FormatScalar(*params.AfterSeq))
		}
		if params.Wait != nil {
			q.Add("wait", FormatScalar(*params.Wait))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/trainers/" + p0 + "/ops", Query: q}
	var out ListTrainerOpsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListTrainerSessionTrajectories calls GET /v1/trainers/{id}/sessions.
//
// List recorded token-aligned trajectories from this trainer's OpenAI/Anthropic endpoint.
func (c *Client) ListTrainerSessionTrajectories(ctx context.Context, id string, params *ListTrainerSessionTrajectoriesParams, opts ...RequestOption) (*TrainerSessionsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	q := url.Values{}
	if params != nil {
		if params.Session != nil {
			q.Add("session", FormatScalar(*params.Session))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/trainers/" + p0 + "/sessions", Query: q}
	var out TrainerSessionsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListTrainerSnapshots calls GET /v1/trainers/{id}/snapshots.
//
// List a trainer's pending and live snapshots.
func (c *Client) ListTrainerSnapshots(ctx context.Context, id string, opts ...RequestOption) (*ListTrainerSnapshotsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/trainers/" + p0 + "/snapshots"}
	var out ListTrainerSnapshotsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListTrainers calls GET /v1/trainers.
//
// List trainers (newest first).
func (c *Client) ListTrainers(ctx context.Context, params *ListTrainersParams, opts ...RequestOption) (*ListTrainersResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.ProjectID != nil {
			q.Add("project_id", FormatScalar(*params.ProjectID))
		}
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.Q != nil {
			q.Add("q", FormatScalar(*params.Q))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/trainers", Query: q}
	var out ListTrainersResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListUsage calls GET /v1/usage.
//
// List billed usage, newest first (filter by period, run, eval or kind): one record per billed increment of a run or eval attempt.
func (c *Client) ListUsage(ctx context.Context, params *ListUsageParams, opts ...RequestOption) (*ListUsageResponse, error) {
	q := url.Values{}
	if params != nil {
		if params.Limit != nil {
			q.Add("limit", FormatScalar(*params.Limit))
		}
		if params.Cursor != nil {
			q.Add("cursor", FormatScalar(*params.Cursor))
		}
		if params.From != nil {
			q.Add("from", FormatScalar(*params.From))
		}
		if params.To != nil {
			q.Add("to", FormatScalar(*params.To))
		}
		if params.RunID != nil {
			q.Add("run_id", FormatScalar(*params.RunID))
		}
		if params.EvalID != nil {
			q.Add("eval_id", FormatScalar(*params.EvalID))
		}
		if params.Kind != nil {
			q.Add("kind", FormatScalar(*params.Kind))
		}
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/usage", Query: q}
	var out ListUsageResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// LogTrainerMetrics calls POST /v1/trainers/{id}/metrics.
//
// Log client-side scalar metrics (e.g. mean_reward, mean_turns) for a trainer step.
func (c *Client) LogTrainerMetrics(ctx context.Context, id string, body *LogTrainerMetricsRequest, opts ...RequestOption) (*TrainerMetricPoint, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "LogTrainerMetrics: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/metrics", Body: body, Idempotent: true}
	var out TrainerMetricPoint
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// MoveRunToProject calls PUT /v1/run-projects/{id}.
//
// Move a managed run or interactive trainer to a named workspace project.
func (c *Client) MoveRunToProject(ctx context.Context, id string, body *RunProject, opts ...RequestOption) (*RunProject, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "MoveRunToProject: body is required"}
	}
	spec := RequestSpec{Method: "PUT", Path: "/v1/run-projects/" + p0, Body: body}
	var out RunProject
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// PlanEval calls POST /v1/evals/plan.
//
// Estimate tasks, model/judge calls, and cost before running an eval.
func (c *Client) PlanEval(ctx context.Context, body *PlanEvalRequest, opts ...RequestOption) (*PlanEvalResponse, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "PlanEval: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/evals/plan", Body: body, Idempotent: true}
	var out PlanEvalResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// PlanRun calls POST /v1/runs/plan.
//
// Dry-run a training recipe at zero cost.
func (c *Client) PlanRun(ctx context.Context, body *PlanRunRequest, opts ...RequestOption) (*PlanRunResponse, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "PlanRun: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/runs/plan", Body: body, Idempotent: true}
	var out PlanRunResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// PostEvalOutputs calls POST /v1/evals/{id}/outputs.
//
// Post client-side rollout outputs and trajectories for an env-mode eval (idempotent per cell).
func (c *Client) PostEvalOutputs(ctx context.Context, id string, body *PostEvalOutputsRequest, opts ...RequestOption) (*PostEvalOutputsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "PostEvalOutputs: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/evals/" + p0 + "/outputs", Body: body, Idempotent: true}
	var out PostEvalOutputsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// PostEvalScores calls POST /v1/evals/{id}/scores.
//
// Post scores computed by local (SDK-side) code scorers; the eval completes when none are missing.
func (c *Client) PostEvalScores(ctx context.Context, id string, body *PostEvalScoresRequest, opts ...RequestOption) (*PostEvalScoresResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "PostEvalScores: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/evals/" + p0 + "/scores", Body: body, Idempotent: true}
	var out PostEvalScoresResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// PromoteCheckpoint calls POST /v1/checkpoints/{id}/promote.
//
// Release an exportable checkpoint as a named, versioned artifact (promoting it again under the same name returns that release).
func (c *Client) PromoteCheckpoint(ctx context.Context, id string, body *PromoteCheckpointRequest, opts ...RequestOption) (*Artifact, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/checkpoints/" + p0 + "/promote", Body: body, Idempotent: true}
	var out Artifact
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// PromoteDeployedModelVersion calls PUT /v1/deployments/models/{model}/production.
//
// Promote a version of a served model to production.
func (c *Client) PromoteDeployedModelVersion(ctx context.Context, model string, body *PromoteModelVersion, opts ...RequestOption) (*DeployedModel, error) {
	p0, err := EscapePathParam("model", model)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "PromoteDeployedModelVersion: body is required"}
	}
	spec := RequestSpec{Method: "PUT", Path: "/v1/deployments/models/" + p0 + "/production", Body: body}
	var out DeployedModel
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// PublishDeployedModelVersion calls POST /v1/deployments/models/{model}/versions.
//
// Publish an artifact as a version of a served model.
func (c *Client) PublishDeployedModelVersion(ctx context.Context, model string, body *PublishModelVersion, opts ...RequestOption) (*DeployedModelVersion, error) {
	p0, err := EscapePathParam("model", model)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "PublishDeployedModelVersion: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/deployments/models/" + p0 + "/versions", Body: body, Idempotent: true}
	var out DeployedModelVersion
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// PushDatasetRecords calls POST /v1/datasets/{name}/records.
//
// Append records as a new dataset version (creates the dataset if needed).
func (c *Client) PushDatasetRecords(ctx context.Context, name string, body *PushDatasetRequest, opts ...RequestOption) (*Dataset, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "PushDatasetRecords: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/datasets/" + p0 + "/records", Body: body, Idempotent: true}
	var out Dataset
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ReleaseTrainerSnapshot calls DELETE /v1/trainers/{id}/snapshots/{seq}.
//
// Release a snapshot (idempotent): its queued samples fail snapshot_released.
func (c *Client) ReleaseTrainerSnapshot(ctx context.Context, id string, seq int, opts ...RequestOption) (*Snapshot, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("seq", strconv.Itoa(seq))
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "DELETE", Path: "/v1/trainers/" + p0 + "/snapshots/" + p1}
	var out Snapshot
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// RenderDataset calls POST /v1/datasets/{name}/render.
//
// Preview chat-template rendering and loss masks (estimated token counts).
func (c *Client) RenderDataset(ctx context.Context, name string, body *RenderDatasetRequest, opts ...RequestOption) (*RenderDatasetResponse, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "RenderDataset: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/datasets/" + p0 + "/render", Body: body, Idempotent: true}
	var out RenderDatasetResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ResumeRun calls POST /v1/runs/{id}/resume.
//
// Resume a stopped, failed or cancelled run from its latest checkpoint.
func (c *Client) ResumeRun(ctx context.Context, id string, body *ResumeRunRequest, opts ...RequestOption) (*Run, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/runs/" + p0 + "/resume", Body: body, Idempotent: true}
	var out Run
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// RevokeAPIKey calls DELETE /v1/keys/{id}.
//
// Revoke a workspace API key.
func (c *Client) RevokeAPIKey(ctx context.Context, id string, opts ...RequestOption) (*APIKey, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "DELETE", Path: "/v1/keys/" + p0}
	var out APIKey
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// RevokePublication calls POST /v1/publications/{id}/revoke.
//
// Block new views and copies without invalidating previously authorized copies.
func (c *Client) RevokePublication(ctx context.Context, id string, opts ...RequestOption) (map[string]any, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/publications/" + p0 + "/revoke", Idempotent: true}
	var out map[string]any
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return out, nil
}

// SampleTrainerSnapshot calls POST /v1/trainers/{id}/snapshots/{seq}/sample.
//
// Sample from a snapshot on the sample lane (no seq; runs between train ops).
func (c *Client) SampleTrainerSnapshot(ctx context.Context, id string, seq int, body *SnapshotSampleRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("seq", strconv.Itoa(seq))
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "SampleTrainerSnapshot: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/snapshots/" + p1 + "/sample", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// ScoreDataset calls POST /v1/datasets/{name}/score.
//
// Score a dataset's records with a rubric (async; the scores become the next version).
func (c *Client) ScoreDataset(ctx context.Context, name string, body *ScoreDatasetRequest, opts ...RequestOption) (*EvalRun, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "ScoreDataset: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/datasets/" + p0 + "/score", Body: body, Idempotent: true}
	var out EvalRun
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// StreamTrainerOp opens GET /v1/trainers/{id}/ops/{op_id}/stream as a Server-Sent Events stream (resume with WithLastEventID).
func (c *Client) StreamTrainerOp(ctx context.Context, id string, opID string, opts ...RequestOption) (*SSEStream, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	p1, err := EscapePathParam("op_id", opID)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "GET", Path: "/v1/trainers/" + p0 + "/ops/" + p1 + "/stream"}
	return c.T.DoSSE(ctx, spec, opts...)
}

// SyncSource calls POST /v1/sources/{id}/sync.
//
// Sync now: queue an import of new traces and scores (returns the running one if a sync is in progress).
func (c *Client) SyncSource(ctx context.Context, id string, body *SyncSourceRequest, opts ...RequestOption) (*ImportJob, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/sources/" + p0 + "/sync", Body: body, Idempotent: true}
	var out ImportJob
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TestIntegration calls POST /v1/integrations/{name}/test.
//
// Test the connection: one cheap authenticated call to the provider; updates status.
func (c *Client) TestIntegration(ctx context.Context, name string, opts ...RequestOption) (*Integration, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/integrations/" + p0 + "/test", Idempotent: true}
	var out Integration
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TrainerExport calls POST /v1/trainers/{id}/export.
//
// Release the current adapter as a peft_lora artifact.
func (c *Client) TrainerExport(ctx context.Context, id string, body *TrainerExportRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "TrainerExport: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/export", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TrainerForward calls POST /v1/trainers/{id}/forward.
//
// Per-token log-probs of a batch (current, base or initial weights); no gradient.
func (c *Client) TrainerForward(ctx context.Context, id string, body *ForwardRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "TrainerForward: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/forward", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TrainerForwardBackward calls POST /v1/trainers/{id}/forward_backward.
//
// Add the gradient of a loss over a batch (gradients accumulate until optim_step).
func (c *Client) TrainerForwardBackward(ctx context.Context, id string, body *ForwardBackwardRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "TrainerForwardBackward: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/forward_backward", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TrainerOptimStep calls POST /v1/trainers/{id}/optim_step.
//
// One AdamW step from the accumulated gradients.
func (c *Client) TrainerOptimStep(ctx context.Context, id string, body *OptimStepRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "TrainerOptimStep: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/optim_step", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TrainerRender calls POST /v1/trainers/{id}/render.
//
// Render chats with the base's chat template: the exact tokens and weights a messages datum trains.
func (c *Client) TrainerRender(ctx context.Context, id string, body *TrainerRenderRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "TrainerRender: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/render", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TrainerSample calls POST /v1/trainers/{id}/sample.
//
// Sample from the current weights, in op order.
func (c *Client) TrainerSample(ctx context.Context, id string, body *SampleRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "TrainerSample: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/sample", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TrainerSaveState calls POST /v1/trainers/{id}/save_state.
//
// Save the weights, optimizer, pending gradients and step as a checkpoint.
func (c *Client) TrainerSaveState(ctx context.Context, id string, body *SaveStateRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "TrainerSaveState: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/save_state", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// TrainerSnapshot calls POST /v1/trainers/{id}/snapshot.
//
// Freeze the adapter as a snapshot to sample from while training goes on.
func (c *Client) TrainerSnapshot(ctx context.Context, id string, body *SnapshotRequest, opts ...RequestOption) (*TrainerOp, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "TrainerSnapshot: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/snapshot", Body: body, Idempotent: true}
	var out TrainerOp
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// UpdateCheckpoint calls PATCH /v1/checkpoints/{id}.
//
// Update an active checkpoint's TTL and/or user metadata.
func (c *Client) UpdateCheckpoint(ctx context.Context, id string, body *UpdateCheckpointRequest, opts ...RequestOption) (*Checkpoint, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "UpdateCheckpoint: body is required"}
	}
	spec := RequestSpec{Method: "PATCH", Path: "/v1/checkpoints/" + p0, Body: body}
	var out Checkpoint
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// UpdateIntegration calls PATCH /v1/integrations/{name}.
//
// Rotate credentials or change the host (resumes paused sources that use it).
func (c *Client) UpdateIntegration(ctx context.Context, name string, body *UpdateIntegrationRequest, opts ...RequestOption) (*Integration, error) {
	p0, err := EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "UpdateIntegration: body is required"}
	}
	spec := RequestSpec{Method: "PATCH", Path: "/v1/integrations/" + p0, Body: body}
	var out Integration
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// UpdateSource calls PATCH /v1/sources/{id}.
//
// Change a source's filters, sampling, record caps or schedule (from its next sync).
func (c *Client) UpdateSource(ctx context.Context, id string, body *UpdateSourceRequest, opts ...RequestOption) (*Source, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "UpdateSource: body is required"}
	}
	spec := RequestSpec{Method: "PATCH", Path: "/v1/sources/" + p0, Body: body}
	var out Source
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// UploadMedia calls POST /v1/media.
//
// Upload a content-addressed image or WAV audio blob for multimodal trainer ops.
func (c *Client) UploadMedia(ctx context.Context, body *UploadMediaRequest, opts ...RequestOption) (*MediaObject, error) {
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "UploadMedia: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/media", Body: body, Idempotent: true}
	var out MediaObject
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// WaitTrainerOps calls POST /v1/trainers/{id}/ops/wait.
//
// Long-poll many ops (either lane): the finished ones among ids, as soon as there is one.
func (c *Client) WaitTrainerOps(ctx context.Context, id string, body *WaitTrainerOpsRequest, opts ...RequestOption) (*WaitTrainerOpsResponse, error) {
	p0, err := EscapePathParam("id", id)
	if err != nil {
		return nil, err
	}
	if body == nil {
		return nil, &GradError{Code: "invalid_request", Message: "WaitTrainerOps: body is required"}
	}
	spec := RequestSpec{Method: "POST", Path: "/v1/trainers/" + p0 + "/ops/wait", Body: body, Idempotent: true}
	var out WaitTrainerOpsResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}

// Whoami calls GET /v1/whoami.
//
// Identify the authenticated caller, workspace, and server mode.
func (c *Client) Whoami(ctx context.Context, opts ...RequestOption) (*WhoamiResponse, error) {
	spec := RequestSpec{Method: "GET", Path: "/v1/whoami"}
	var out WhoamiResponse
	if err := c.T.DoJSON(ctx, spec, &out, opts...); err != nil {
		return nil, err
	}
	return &out, nil
}
