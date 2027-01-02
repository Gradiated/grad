// Code generated from spec/openapi.yaml by scripts/generate-sdks.mjs. DO NOT EDIT.

package generated

import "encoding/json"

// APIKey is generated from the OpenAPI schema.
type APIKey struct {
	// ID Key id (`key_` and 24 hex characters).
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	// Name Key name.
	Name string `json:"name"`
	// Prefix The first 12 characters of the secret, to tell keys apart (`grad_` on Gradiated Cloud, which keeps no prefix).
	Prefix string `json:"prefix"`
	// Scopes What the key may do; a `:write` scope includes its `:read`, and `admin` includes every workspace scope. Empty on Gradiated Cloud, where a key has its creator's role.
	Scopes    []APIKeyScope `json:"scopes"`
	CreatedAt string        `json:"created_at"`
	// RevokedAt When the key was revoked; null while it works.
	RevokedAt *string `json:"revoked_at"`
	// ExpiresAt Gradiated Cloud: when the key stops working; null if it does not expire.
	ExpiresAt *string `json:"expires_at,omitempty"`
}

// APIKeyScope `x:write` implies `x:read`; `admin` implies every workspace scope. `artifacts:pin`, `deployments:write`, `feedback:write` and `env:serve` are Gradiated Cloud or compatibility scopes: grad-server accepts them on a key but none of its public endpoints checks them.
type APIKeyScope string

// Values of APIKeyScope.
const (
	APIKeyScopeAdmin             APIKeyScope = "admin"
	APIKeyScopeDatasetsRead      APIKeyScope = "datasets:read"
	APIKeyScopeDatasetsWrite     APIKeyScope = "datasets:write"
	APIKeyScopeRunsRead          APIKeyScope = "runs:read"
	APIKeyScopeRunsWrite         APIKeyScope = "runs:write"
	APIKeyScopeArtifactsRead     APIKeyScope = "artifacts:read"
	APIKeyScopeArtifactsWrite    APIKeyScope = "artifacts:write"
	APIKeyScopeArtifactsPin      APIKeyScope = "artifacts:pin"
	APIKeyScopeIntegrationsRead  APIKeyScope = "integrations:read"
	APIKeyScopeIntegrationsWrite APIKeyScope = "integrations:write"
	APIKeyScopeSourcesRead       APIKeyScope = "sources:read"
	APIKeyScopeSourcesWrite      APIKeyScope = "sources:write"
	APIKeyScopeDeploymentsWrite  APIKeyScope = "deployments:write"
	APIKeyScopeFeedbackWrite     APIKeyScope = "feedback:write"
	APIKeyScopeEnvServe          APIKeyScope = "env:serve"
)

// AdapterSpec is a union of object shapes; set the fields of exactly one variant.
type AdapterSpec struct {
	Kind          AdapterSpecKind `json:"kind"`
	Rank          *int            `json:"rank,omitempty"`
	Alpha         *int            `json:"alpha,omitempty"`
	MergeOnExport *bool           `json:"merge_on_export,omitempty"`
	// TrainMultimodalProjector Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false).
	TrainMultimodalProjector *bool `json:"train_multimodal_projector,omitempty"`
	NumTokens                *int  `json:"num_tokens,omitempty"`
}

// AdapterSpecKind is an enumeration of allowed values.
type AdapterSpecKind string

// Values of AdapterSpecKind.
const (
	AdapterSpecKindLora       AdapterSpecKind = "lora"
	AdapterSpecKindPrefixKv   AdapterSpecKind = "prefix_kv"
	AdapterSpecKindFrozenHead AdapterSpecKind = "frozen_head"
)

// Artifact is generated from the OpenAPI schema.
type Artifact struct {
	// ID Artifact id: `name@version`.
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	// Name Artifact name, usually the run name.
	Name string `json:"name"`
	// Version Version, `YYYY-MM-DD-N`: the release date and its sequence that day.
	Version string `json:"version"`
	// RunID The run that trained it; null for uploads and imports.
	RunID *string `json:"run_id"`
	// CheckpointID The checkpoint it was promoted from; null when it is a run's final artifact or was uploaded or imported.
	CheckpointID *string `json:"checkpoint_id"`
	// BaseModel The base model the weights apply to.
	BaseModel  string         `json:"base_model"`
	RecipeKind RecipeKind     `json:"recipe_kind"`
	Format     ArtifactFormat `json:"format"`
	// SHA256 SHA-256 of the bundle; downloads verify it.
	SHA256 string `json:"sha256"`
	// SizeBytes Bundle size in bytes.
	SizeBytes int `json:"size_bytes"`
	// Manifest The bundle's manifest.json: format, base model, adapter and training settings.
	Manifest   map[string]any     `json:"manifest"`
	Provenance ArtifactProvenance `json:"provenance"`
	EvalReport *EvalReport        `json:"eval_report"`
	// CreatedAt When it was released.
	CreatedAt string `json:"created_at"`
	// ConsoleURL Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
	ConsoleURL *string `json:"console_url,omitempty"`
}

// ArtifactDownloadURL is generated from the OpenAPI schema.
type ArtifactDownloadURL struct {
	// URL A presigned GET of the bundle (.grad.tar.gz) straight from storage; no Authorization header. Verify its SHA-256.
	URL       string `json:"url"`
	ExpiresAt string `json:"expires_at"`
	SHA256    string `json:"sha256"`
	SizeBytes int    `json:"size_bytes"`
	Filename  string `json:"filename"`
}

// ArtifactFormat is an enumeration of allowed values.
type ArtifactFormat string

// Values of ArtifactFormat.
const (
	ArtifactFormatPeftLora           ArtifactFormat = "peft_lora"
	ArtifactFormatMergedSafetensors  ArtifactFormat = "merged_safetensors"
	ArtifactFormatPrefixKv           ArtifactFormat = "prefix_kv"
	ArtifactFormatCartridge          ArtifactFormat = "cartridge"
	ArtifactFormatEncoderSafetensors ArtifactFormat = "encoder_safetensors"
	ArtifactFormatRouterBundle       ArtifactFormat = "router_bundle"
	ArtifactFormatDecisionBundle     ArtifactFormat = "decision_bundle"
	ArtifactFormatRewardBundle       ArtifactFormat = "reward_bundle"
	ArtifactFormatReference          ArtifactFormat = "reference"
)

// ArtifactImport is generated from the OpenAPI schema.
type ArtifactImport struct {
	ID          string                   `json:"id"`
	WorkspaceID string                   `json:"workspace_id"`
	Status      ArtifactImportStatus     `json:"status"`
	Name        string                   `json:"name"`
	BaseModel   string                   `json:"base_model"`
	Format      ArtifactFormat           `json:"format"`
	Source      ArtifactImportSourceType `json:"source"`
	// ArtifactID The artifact (name@version) once the import completed.
	ArtifactID *string `json:"artifact_id"`
	// Error Why it failed. Validation failures name the file and the problem (`adapter_config.json: ...`).
	Error *string `json:"error"`
	// ErrorCode invalid_artifact (the files don't match the format spec or the base model), source_unavailable, or null.
	ErrorCode *string `json:"error_code"`
	Attempt   int     `json:"attempt"`
	CreatedAt string  `json:"created_at"`
	UpdatedAt string  `json:"updated_at"`
}

// ArtifactImportSource is a union of object shapes; set the fields of exactly one variant.
type ArtifactImportSource struct {
	Kind ArtifactImportSourceKind `json:"kind"`
	// UploadID A tar (optionally gzip) of the artifact's files, uploaded with POST /v1/uploads.
	UploadID *string `json:"upload_id,omitempty"`
	Repo     *string `json:"repo,omitempty"`
	// Revision Branch, tag or commit (default main). The import pins the commit it resolves.
	Revision *string `json:"revision,omitempty"`
	// Integration A huggingface integration whose token reads gated or private repos. Default: the workspace's only huggingface integration; with none, public access.
	Integration *string `json:"integration,omitempty"`
}

// ArtifactImportSourceKind is an enumeration of allowed values.
type ArtifactImportSourceKind string

// Values of ArtifactImportSourceKind.
const (
	ArtifactImportSourceKindUpload ArtifactImportSourceKind = "upload"
	ArtifactImportSourceKindHF     ArtifactImportSourceKind = "hf"
)

// ArtifactImportSourceType is generated from the OpenAPI schema.
type ArtifactImportSourceType struct {
	Kind     ArtifactImportSourceTypeKind `json:"kind"`
	UploadID *string                      `json:"upload_id"`
	Repo     *string                      `json:"repo"`
	// Revision HF imports: the requested revision, then the pinned commit once imported.
	Revision *string `json:"revision"`
	// Integration HF imports: the huggingface integration used, if any.
	Integration *string `json:"integration"`
}

// ArtifactImportSourceTypeKind is an enumeration of allowed values.
type ArtifactImportSourceTypeKind string

// Values of ArtifactImportSourceTypeKind.
const (
	ArtifactImportSourceTypeKindUpload ArtifactImportSourceTypeKind = "upload"
	ArtifactImportSourceTypeKindHF     ArtifactImportSourceTypeKind = "hf"
)

// ArtifactImportStatus is an enumeration of allowed values.
type ArtifactImportStatus string

// Values of ArtifactImportStatus.
const (
	ArtifactImportStatusQueued    ArtifactImportStatus = "queued"
	ArtifactImportStatusRunning   ArtifactImportStatus = "running"
	ArtifactImportStatusCompleted ArtifactImportStatus = "completed"
	ArtifactImportStatusFailed    ArtifactImportStatus = "failed"
)

// ArtifactProvenance is generated from the OpenAPI schema.
type ArtifactProvenance struct {
	// ProjectID Project of the producing run or trainer at artifact creation. Unset for external models.
	ProjectID *string `json:"project_id,omitempty"`
	// Source run: trained by a grad run; trainer: exported by a trainer (`trainer.export`); upload: files uploaded with `grad artifacts upload`; import: pulled from the Hugging Face Hub with `grad artifacts import`.
	Source ArtifactProvenanceSource `json:"source"`
	// RunID source=run: the run that trained it.
	RunID *string `json:"run_id"`
	// TrainerID source=trainer: the trainer that exported it.
	TrainerID *string `json:"trainer_id"`
	// Uploader source=upload: the API key (principal) that uploaded it.
	Uploader *string `json:"uploader"`
	// URI source=import: `hf://owner/name@<40-hex commit>`, the pinned revision it was imported from.
	URI *string `json:"uri"`
}

// ArtifactProvenanceSource run: trained by a grad run; trainer: exported by a trainer (`trainer.export`); upload: files uploaded with `grad artifacts upload`; import: pulled from the Hugging Face Hub with `grad artifacts import`.
type ArtifactProvenanceSource string

// Values of ArtifactProvenanceSource.
const (
	ArtifactProvenanceSourceRun     ArtifactProvenanceSource = "run"
	ArtifactProvenanceSourceTrainer ArtifactProvenanceSource = "trainer"
	ArtifactProvenanceSourceUpload  ArtifactProvenanceSource = "upload"
	ArtifactProvenanceSourceImport  ArtifactProvenanceSource = "import"
)

// AttemptEvent is generated from the OpenAPI schema.
type AttemptEvent struct {
	Type  AttemptEventType `json:"type"`
	RunID string           `json:"run_id"`
	// Seq Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq.
	Seq       int    `json:"seq"`
	Attempt   int    `json:"attempt"`
	Timestamp string `json:"timestamp"`
	// Event started: a worker claimed attempt N (resume_step: the checkpoint it resumes from). interrupted: attempt N ended without a result at `step` (resume_step: where the next attempt resumes). gave_up: no attempts left; the run failed.
	Event  AttemptEventEvent   `json:"event"`
	Reason *InterruptionReason `json:"reason"`
	Step   *int                `json:"step"`
	// ResumeStep Checkpoint step to resume from; null starts from scratch.
	ResumeStep  *int   `json:"resume_step"`
	MaxAttempts int    `json:"max_attempts"`
	Message     string `json:"message"`
}

// AttemptEventEvent started: a worker claimed attempt N (resume_step: the checkpoint it resumes from). interrupted: attempt N ended without a result at `step` (resume_step: where the next attempt resumes). gave_up: no attempts left; the run failed.
type AttemptEventEvent string

// Values of AttemptEventEvent.
const (
	AttemptEventEventStarted     AttemptEventEvent = "started"
	AttemptEventEventInterrupted AttemptEventEvent = "interrupted"
	AttemptEventEventGaveUp      AttemptEventEvent = "gave_up"
)

// AttemptEventType is an enumeration of allowed values.
type AttemptEventType string

// Values of AttemptEventType.
const (
	AttemptEventTypeAttempt AttemptEventType = "attempt"
)

// BaseArtifact is generated from the OpenAPI schema.
type BaseArtifact struct {
	ID         string             `json:"id"`
	RecipeKind RecipeKind         `json:"recipe_kind"`
	Format     BaseArtifactFormat `json:"format"`
	SHA256     string             `json:"sha256"`
}

// BaseArtifactFormat is an enumeration of allowed values.
type BaseArtifactFormat string

// Values of BaseArtifactFormat.
const (
	BaseArtifactFormatPeftLora           BaseArtifactFormat = "peft_lora"
	BaseArtifactFormatEncoderSafetensors BaseArtifactFormat = "encoder_safetensors"
)

// ChatMessage is generated from the OpenAPI schema.
type ChatMessage struct {
	Role             ChatMessageRole  `json:"role"`
	Content          any              `json:"content,omitempty"`
	ReasoningContent *string          `json:"reasoning_content,omitempty"`
	ToolCalls        []map[string]any `json:"tool_calls,omitzero"`
	ToolCallID       *string          `json:"tool_call_id,omitempty"`
	Name             *string          `json:"name,omitempty"`
	Train            *bool            `json:"train,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownChatMessageFields = map[string]bool{
	"role":              true,
	"content":           true,
	"reasoning_content": true,
	"tool_calls":        true,
	"tool_call_id":      true,
	"name":              true,
	"train":             true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m ChatMessage) MarshalJSON() ([]byte, error) {
	type plain ChatMessage
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *ChatMessage) UnmarshalJSON(data []byte) error {
	type plain ChatMessage
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownChatMessageFields)
	if err != nil {
		return err
	}
	*m = ChatMessage(p)
	m.AdditionalProperties = extra
	return nil
}

// ChatMessageRole is an enumeration of allowed values.
type ChatMessageRole string

// Values of ChatMessageRole.
const (
	ChatMessageRoleSystem    ChatMessageRole = "system"
	ChatMessageRoleUser      ChatMessageRole = "user"
	ChatMessageRoleAssistant ChatMessageRole = "assistant"
	ChatMessageRoleTool      ChatMessageRole = "tool"
)

// Checkpoint is generated from the OpenAPI schema.
type Checkpoint struct {
	// ID Checkpoint id (`ckpt_` and 24 hex characters).
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	// RunID The run that saved it (null for a trainer's).
	RunID *string `json:"run_id"`
	// TrainerID The trainer that saved it (a save_state, autosave, park or close); null for a run's.
	TrainerID *string `json:"trainer_id"`
	// Name Optional human-readable label passed to `trainer.save_state(name=...)`.
	Name *string `json:"name,omitempty"`
	// Attempt The attempt that saved it.
	Attempt int `json:"attempt"`
	// Step Optimizer step it was saved at.
	Step int `json:"step"`
	// EvalScore Held-out score at this step; null when it wasn't evaluated.
	EvalScore *float64 `json:"eval_score"`
	// Format Artifact format when this checkpoint is exportable (promotable); `trainer_state` for an interactive trainer's optimizer-bearing saved state (export weights via `trainer.export()`), or null for training state only.
	Format *CheckpointFormat `json:"format"`
	// SHA256 SHA-256 of the checkpoint bundle.
	SHA256 string `json:"sha256"`
	// SizeBytes Bundle size in bytes.
	SizeBytes int            `json:"size_bytes"`
	Metadata  map[string]any `json:"metadata"`
	// Best True for the checkpoint `select="best"` picks; it never expires.
	Best bool `json:"best"`
	// Final True for the run's last checkpoint; it never expires.
	Final bool `json:"final"`
	// ExpiresAt When it expires (after `checkpoint_ttl_days`, 30 by default); null for checkpoints that never expire, such as the best and final.
	ExpiresAt *string `json:"expires_at"`
	CreatedAt string  `json:"created_at"`
	// ConsoleURL Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
	ConsoleURL *string `json:"console_url,omitempty"`
}

// CheckpointEvalResult is generated from the OpenAPI schema.
type CheckpointEvalResult struct {
	Name           string                     `json:"name"`
	Step           int                        `json:"step"`
	CheckpointID   string                     `json:"checkpoint_id"`
	EvalID         *string                    `json:"eval_id"`
	Dataset        string                     `json:"dataset"`
	DatasetVersion int                        `json:"dataset_version"`
	Status         CheckpointEvalResultStatus `json:"status"`
	// Score The checkpoint's overall rubric score (null unless completed).
	Score   *float64 `json:"score"`
	CostUSD float64  `json:"cost_usd"`
	Error   *string  `json:"error"`
}

// CheckpointEvalResultStatus is an enumeration of allowed values.
type CheckpointEvalResultStatus string

// Values of CheckpointEvalResultStatus.
const (
	CheckpointEvalResultStatusCompleted CheckpointEvalResultStatus = "completed"
	CheckpointEvalResultStatusFailed    CheckpointEvalResultStatus = "failed"
	CheckpointEvalResultStatusCancelled CheckpointEvalResultStatus = "cancelled"
)

// CheckpointEvent is generated from the OpenAPI schema.
type CheckpointEvent struct {
	Type  CheckpointEventType `json:"type"`
	RunID string              `json:"run_id"`
	// Seq Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq.
	Seq          int      `json:"seq"`
	Attempt      int      `json:"attempt"`
	Timestamp    string   `json:"timestamp"`
	Step         int      `json:"step"`
	CheckpointID string   `json:"checkpoint_id"`
	EvalScore    *float64 `json:"eval_score"`
	// Format Artifact format when this checkpoint is exportable (promotable); `trainer_state` for an interactive trainer's optimizer-bearing saved state (export weights via `trainer.export()`), or null for training state only.
	Format *CheckpointFormat `json:"format"`
}

// CheckpointEventType is an enumeration of allowed values.
type CheckpointEventType string

// Values of CheckpointEventType.
const (
	CheckpointEventTypeCheckpoint CheckpointEventType = "checkpoint"
)

// CheckpointFormat is an enumeration of allowed values.
type CheckpointFormat string

// Values of CheckpointFormat.
const (
	CheckpointFormatPeftLora           CheckpointFormat = "peft_lora"
	CheckpointFormatMergedSafetensors  CheckpointFormat = "merged_safetensors"
	CheckpointFormatPrefixKv           CheckpointFormat = "prefix_kv"
	CheckpointFormatCartridge          CheckpointFormat = "cartridge"
	CheckpointFormatEncoderSafetensors CheckpointFormat = "encoder_safetensors"
	CheckpointFormatRouterBundle       CheckpointFormat = "router_bundle"
	CheckpointFormatDecisionBundle     CheckpointFormat = "decision_bundle"
	CheckpointFormatRewardBundle       CheckpointFormat = "reward_bundle"
	CheckpointFormatReference          CheckpointFormat = "reference"
	CheckpointFormatTrainerState       CheckpointFormat = "trainer_state"
)

// CispoLoss `scale * sum(w * -(stop_grad(clip(r, 1 - clip_low, 1 + clip_high)) * A * logprob))` with `r = exp(logprob - sampling_logprob)`: clipped importance-sampling policy optimization. Reads `weights`, `sampling_logprobs` and `advantages`. Prefer `ppo` for async/stale rollouts.
type CispoLoss struct {
	Type CispoLossType `json:"type"`
	// Scale Default `1 / sum(weights)` of this call.
	Scale    *float64 `json:"scale,omitempty"`
	ClipLow  *float64 `json:"clip_low,omitempty"`
	ClipHigh *float64 `json:"clip_high,omitempty"`
}

// CispoLossType is an enumeration of allowed values.
type CispoLossType string

// Values of CispoLossType.
const (
	CispoLossTypeCispo CispoLossType = "cispo"
)

// ClearTrainerSessionsParams holds the query and header parameters of ClearTrainerSessions.
type ClearTrainerSessionsParams struct {
	Session *string
}

// ClearTrainerSessionsResponse is generated from the OpenAPI schema.
type ClearTrainerSessionsResponse struct {
	Cleared int `json:"cleared"`
}

// ClientEvalOutputInput is generated from the OpenAPI schema.
type ClientEvalOutputInput struct {
	// Thinking Mode used for this rollout. Required for pinned evaluations, even when auto. Must match the evaluation.
	Thinking *ClientEvalOutputInputThinking `json:"thinking,omitempty"`
	// PreserveThinking Whether previous thinking was retained. Required for pinned evaluations, even when false. Must match the evaluation.
	PreserveThinking *bool                       `json:"preserve_thinking,omitempty"`
	Model            string                      `json:"model"`
	TaskIndex        int                         `json:"task_index"`
	TaskID           string                      `json:"task_id"`
	SampleIndex      int                         `json:"sample_index"`
	Record           map[string]any              `json:"record"`
	Input            []map[string]any            `json:"input"`
	Output           *string                     `json:"output"`
	ExpectedOutput   any                         `json:"expected_output,omitempty"`
	Scores           map[string]float64          `json:"scores,omitempty"`
	Error            *string                     `json:"error,omitempty"`
	Trajectory       *EvalTrajectory             `json:"trajectory,omitempty"`
	Usage            *ClientEvalOutputInputUsage `json:"usage,omitempty"`
}

// ClientEvalOutputInputThinking Mode used for this rollout. Required for pinned evaluations, even when auto. Must match the evaluation.
type ClientEvalOutputInputThinking string

// Values of ClientEvalOutputInputThinking.
const (
	ClientEvalOutputInputThinkingAuto ClientEvalOutputInputThinking = "auto"
	ClientEvalOutputInputThinkingOn   ClientEvalOutputInputThinking = "on"
	ClientEvalOutputInputThinkingOff  ClientEvalOutputInputThinking = "off"
)

// ClientEvalOutputInputUsage is generated from the OpenAPI schema.
type ClientEvalOutputInputUsage struct {
	PromptTokens     *int     `json:"prompt_tokens,omitempty"`
	CompletionTokens *int     `json:"completion_tokens,omitempty"`
	CostUSD          *float64 `json:"cost_usd,omitempty"`
}

// CloseTrainerRequest is generated from the OpenAPI schema.
type CloseTrainerRequest struct {
	// Abort Fail the ops the worker has not taken yet (`trainer_closed`) instead of running them; the ones it took (the one running, and the next it prefetched) finish.
	Abort *bool `json:"abort,omitempty"`
}

// CompleteEvalRequest is generated from the OpenAPI schema.
type CompleteEvalRequest map[string]any

// CompletedEvent is generated from the OpenAPI schema.
type CompletedEvent struct {
	Type  CompletedEventType `json:"type"`
	RunID string             `json:"run_id"`
	// Seq Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq.
	Seq       int       `json:"seq"`
	Attempt   int       `json:"attempt"`
	Timestamp string    `json:"timestamp"`
	Status    RunStatus `json:"status"`
	Run       Run       `json:"run"`
}

// CompletedEventType is an enumeration of allowed values.
type CompletedEventType string

// Values of CompletedEventType.
const (
	CompletedEventTypeCompleted CompletedEventType = "completed"
)

// CountRunsParams holds the query and header parameters of CountRuns.
type CountRunsParams struct {
	// Q Only items whose name contains this text (any case), or whose id is exactly this.
	Q *string
}

// CreateAPIKeyRequest is generated from the OpenAPI schema.
type CreateAPIKeyRequest struct {
	// Name Key name.
	Name string `json:"name"`
	// Scopes The scopes the key gets (at least one); a `:write` scope includes its `:read`, and `admin` includes every workspace scope. Omit for an `admin` key. Gradiated Cloud refuses scopes for now: its keys have their creator's role, like keys made in the console.
	Scopes []APIKeyScope `json:"scopes,omitzero"`
	// ExpiresAt Gradiated Cloud only: when the key stops working (a future time). Omit for a key that works until revoked. A self-hosted server answers `422 key_expiry_unsupported`.
	ExpiresAt *string `json:"expires_at,omitempty"`
}

// CreateArtifactImportRequest is generated from the OpenAPI schema.
type CreateArtifactImportRequest struct {
	Source ArtifactImportSource `json:"source"`
	// BaseModel The catalog base model (GET /v1/base-models) the files were trained on.
	BaseModel string                    `json:"base_model"`
	Format    *ImportableArtifactFormat `json:"format,omitempty"`
	// Name The artifact name (name@YYYY-MM-DD-n). Required for uploads; HF imports default to the repo's name.
	Name *string `json:"name,omitempty"`
}

// CreateDatasetExportRequest is generated from the OpenAPI schema.
type CreateDatasetExportRequest struct {
	// Version Version to export (default: the latest ready version).
	Version *int                 `json:"version,omitempty"`
	Format  *DatasetExportFormat `json:"format,omitempty"`
	// IncludeRaw Include the original provider objects when present.
	IncludeRaw *bool `json:"include_raw,omitempty"`
}

// CreateDatasetRequest is generated from the OpenAPI schema.
type CreateDatasetRequest struct {
	// Name Dataset name: lowercase letters, digits, `.`, `_` and `-`, unique in the workspace.
	Name string `json:"name"`
	// Metadata Free-form metadata stored on the dataset.
	Metadata map[string]any `json:"metadata,omitempty"`
}

// CreateEnvironmentRequest is generated from the OpenAPI schema.
type CreateEnvironmentRequest struct {
	// Name Environment name slug (unique per workspace with version).
	Name string `json:"name"`
	// Version Optional version tag; auto-increments `v1`, `v2`, ... when omitted.
	Version *string            `json:"version,omitempty"`
	Format  *EnvironmentFormat `json:"format,omitempty"`
	// UploadID Staged `.tar.gz` bundle uploaded via `POST /v1/uploads` (`purpose: "environment_bundle"`, max 64 MiB). Mutually exclusive with `bundle_tar_gz_b64`.
	UploadID *string `json:"upload_id,omitempty"`
	// BundleTarGzB64 Base64-encoded gzipped tar archive for small inline uploads (max 2 MiB decoded). Prefer `upload_id` for larger bundles; mutually exclusive with `upload_id`.
	BundleTarGzB64 *string `json:"bundle_tar_gz_b64,omitempty"`
	// DefaultSpec Optional default sandbox spec overrides (cpus, memory_mb, network, env, workdir, etc.).
	DefaultSpec map[string]any `json:"default_spec,omitempty"`
}

// CreateImportRequest is generated from the OpenAPI schema.
type CreateImportRequest struct {
	// Metadata Fields merged on success. A new key can update metadata on a completed upload without adding rows. Replaying the same key leaves metadata unchanged. Grad reserves view and benchmark. Custom rubrics must be valid evaluation rubrics.
	Metadata  map[string]any                `json:"metadata,omitempty"`
	Source    ImportSource                  `json:"source"`
	Connector *CreateImportRequestConnector `json:"connector,omitempty"`
}

// CreateImportRequestConnector is an enumeration of allowed values.
type CreateImportRequestConnector string

// Values of CreateImportRequestConnector.
const (
	CreateImportRequestConnectorAuto             CreateImportRequestConnector = "auto"
	CreateImportRequestConnectorGradTrajectories CreateImportRequestConnector = "grad_trajectories"
	CreateImportRequestConnectorOpenaiChat       CreateImportRequestConnector = "openai_chat"
	CreateImportRequestConnectorGradiated        CreateImportRequestConnector = "gradiated"
	CreateImportRequestConnectorOTEL             CreateImportRequestConnector = "otel"
	CreateImportRequestConnectorLangfuse         CreateImportRequestConnector = "langfuse"
	CreateImportRequestConnectorPosthog          CreateImportRequestConnector = "posthog"
	CreateImportRequestConnectorBraintrust       CreateImportRequestConnector = "braintrust"
	CreateImportRequestConnectorLangsmith        CreateImportRequestConnector = "langsmith"
)

// CreateIntegrationRequest is generated from the OpenAPI schema.
type CreateIntegrationRequest struct {
	Provider IntegrationProvider `json:"provider"`
	// Name Unique per workspace; how sources, imports and loggers refer to it. Default: the provider (`langfuse`), then `langfuse-2`, `langfuse-3`, ...
	Name *string `json:"name,omitempty"`
	// Host The provider's base URL (https). Defaults to its public host: https://cloud.langfuse.com, https://api.smith.langchain.com, https://api.braintrust.dev, https://us.posthog.com, https://huggingface.co, https://api.wandb.ai. Required for mlflow (the tracking URI). Credentials are only ever sent to this host.
	Host        *string                 `json:"host,omitempty"`
	Credentials *IntegrationCredentials `json:"credentials,omitempty"`
}

// CreateProjectRequest is generated from the OpenAPI schema.
type CreateProjectRequest struct {
	Name string `json:"name"`
}

// CreateSourceRequest is generated from the OpenAPI schema.
type CreateSourceRequest struct {
	Provider SourceProvider `json:"provider"`
	// Schedule Five-field cron in UTC (`*/15 * * * *`); minute resolution, so it fires at most once a minute (a seconds field is rejected). Leave it out to sync only on request.
	Schedule *string `json:"schedule,omitempty"`
	// SampleRate The share of traces to sync, chosen by a hash of the trace id: re-syncs keep the same sample, and a trace's feedback follows it. Default 1.
	SampleRate *float64 `json:"sample_rate,omitempty"`
	// MaxRecordsPerSync At most this many new visible records per sync. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap.
	MaxRecordsPerSync *int `json:"max_records_per_sync,omitempty"`
	// MaxRecordsPerDay At most this many new visible records per UTC day. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap.
	MaxRecordsPerDay *int `json:"max_records_per_day,omitempty"`
	// VersionInterval Legacy scheduled-worker publish interval in seconds (default 900). Current source workers publish changes together with their checkpoint on every sync.
	VersionInterval *int `json:"version_interval,omitempty"`
}

// CreateTrainerEndpointTokenRequest is generated from the OpenAPI schema.
type CreateTrainerEndpointTokenRequest struct {
	// SnapshotSeq Optional snapshot seq to bind this token to. When set, the token can only sample from that snapshot.
	SnapshotSeq *int `json:"snapshot_seq,omitempty"`
	// TTLS Token lifetime in seconds (60..86400, default 3600). Automatically invalid once the trainer closes.
	TTLS *int `json:"ttl_s,omitempty"`
	// Thinking Default thinking mode applied to OpenAI/Anthropic requests authenticated with this token.
	Thinking *CreateTrainerEndpointTokenRequestThinking `json:"thinking,omitempty"`
	// PreserveThinking Default preserve_thinking flag applied to multi-turn continuations authenticated with this token.
	PreserveThinking *bool            `json:"preserve_thinking,omitempty"`
	ReasoningEffort  *ReasoningEffort `json:"reasoning_effort,omitempty"`
}

// CreateTrainerEndpointTokenRequestThinking Default thinking mode applied to OpenAI/Anthropic requests authenticated with this token.
type CreateTrainerEndpointTokenRequestThinking string

// Values of CreateTrainerEndpointTokenRequestThinking.
const (
	CreateTrainerEndpointTokenRequestThinkingAuto CreateTrainerEndpointTokenRequestThinking = "auto"
	CreateTrainerEndpointTokenRequestThinkingOn   CreateTrainerEndpointTokenRequestThinking = "on"
	CreateTrainerEndpointTokenRequestThinkingOff  CreateTrainerEndpointTokenRequestThinking = "off"
)

// CreateTrainerRequest Requests default to language. Select task embedding for an encoder. Saved starts inherit the adapter. The preview adapter kind encoder_full also selects embedding.
type CreateTrainerRequest struct {
	// Project Workspace project slug. Required when several projects exist.
	Project *string `json:"project,omitempty"`
	// Model A trainable LLM or encoder catalog id, or any catalog LLM when `mode` is `sample`.
	Model *string `json:"model,omitempty"`
	// Task Require this task before creating or replaying a session.
	Task *TrainerTask `json:"task,omitempty"`
	Mode *TrainerMode `json:"mode,omitempty"`
	// FromArtifact Start from a LoRA or Grad encoder artifact (id or `name@version`) with a fresh optimizer.
	FromArtifact *string `json:"from_artifact,omitempty"`
	// FromCheckpoint Resume a trainer's `save_state` checkpoint: its weights, optimizer, gradients and step.
	FromCheckpoint *string         `json:"from_checkpoint,omitempty"`
	Adapter        *TrainerAdapter `json:"adapter,omitempty"`
	// MaxCostUSD Hard cap on what the trainer may spend. An op that could pass it is refused (`budget_exceeded`) before it runs.
	MaxCostUSD float64 `json:"max_cost_usd"`
	// IdleTimeoutS Seconds without an op after which the trainer parks: it saves its state and gives the GPU back (nothing is billed while parked). The next op resumes it.
	IdleTimeoutS *int    `json:"idle_timeout_s,omitempty"`
	Name         *string `json:"name,omitempty"`
	// AutosaveEvery Save the state every N optimizer steps (between ops), so a lost worker costs at most N steps.
	AutosaveEvery *int `json:"autosave_every,omitempty"`
	// MaxSnapshots Snapshots (frozen copies of the adapter to sample from) it may hold at once, pending or live; one more is `409 too_many_snapshots`. Each is an adapter-sized copy in GPU memory (about 350 MB at 8B rank 32).
	MaxSnapshots *int `json:"max_snapshots,omitempty"`
	// SnapshotTTLS A snapshot with no sample queued or running for this long is released (a crashed client's snapshots don't hold the slots).
	SnapshotTTLS *int `json:"snapshot_ttl_s,omitempty"`
	// CheckpointTTLS TTL in seconds (300 to 7776000) for automatic `autosave` and `park` checkpoints. Explicit `save_state` (without `ttl_s`) and final `close` checkpoints stay permanent.
	CheckpointTTLS *int `json:"checkpoint_ttl_s,omitempty"`
	// TotalSteps Optional target optimizer step count used for progress indicators in the web console and `grad trainers watch` TUI.
	TotalSteps *int `json:"total_steps,omitempty"`
}

// CreateUploadRequest is generated from the OpenAPI schema.
type CreateUploadRequest struct {
	// ExecutionIdentity Reject a device upload before issuing a ticket if the active account or workspace changed.
	ExecutionIdentity *string `json:"execution_identity,omitempty"`
	// Purpose dataset_import (needs datasets:write), artifact_import (artifacts:write), or environment_bundle (runs:write).
	Purpose   CreateUploadRequestPurpose `json:"purpose"`
	Filename  string                     `json:"filename"`
	SizeBytes int                        `json:"size_bytes"`
	SHA256    string                     `json:"sha256"`
}

// CreateUploadRequestPurpose dataset_import (needs datasets:write), artifact_import (artifacts:write), or environment_bundle (runs:write).
type CreateUploadRequestPurpose string

// Values of CreateUploadRequestPurpose.
const (
	CreateUploadRequestPurposeDatasetImport     CreateUploadRequestPurpose = "dataset_import"
	CreateUploadRequestPurposeArtifactImport    CreateUploadRequestPurpose = "artifact_import"
	CreateUploadRequestPurposeEnvironmentBundle CreateUploadRequestPurpose = "environment_bundle"
)

// CreatedAPIKey is generated from the OpenAPI schema.
type CreatedAPIKey struct {
	Key APIKey `json:"key"`
	// Secret The full key (`grad_` and 48 hex characters). Shown only in this response.
	Secret string `json:"secret"`
}

// CrossEntropyLoss is generated from the OpenAPI schema.
type CrossEntropyLoss struct {
	Type CrossEntropyLossType `json:"type"`
	// Scale Multiplies `sum(weights * -logprobs)`. Default `1 / sum(weights)` of this call (the mean over trained tokens, SFTRecipe's per_token). Splitting one batch across calls: pass `1 / sum(weights)` of the whole batch.
	Scale *float64 `json:"scale,omitempty"`
}

// CrossEntropyLossType is an enumeration of allowed values.
type CrossEntropyLossType string

// Values of CrossEntropyLossType.
const (
	CrossEntropyLossTypeCrossEntropy CrossEntropyLossType = "cross_entropy"
)

// Dataset is generated from the OpenAPI schema.
type Dataset struct {
	// ID Dataset id (`ds_` and 24 hex characters).
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	// Name Dataset name, unique in the workspace.
	Name string `json:"name"`
	// Version Current version. Every push, import, score or sync that changes records adds one; runs and evals pin a version.
	Version int `json:"version"`
	// ReadyVersion The latest readable version. A new version is pending until the dataset's fold job merges it (seconds for a small dataset, a few minutes for a large or constantly syncing one); reads, runs and evals use ready versions.
	ReadyVersion int `json:"ready_version"`
	// RecordCount Records in the current version after merging: score updates fold into their records, and a full source sync restarts the count. Exact once the version is ready for a dataset without a base; for a dataset with one, exact at each major fold and otherwise an upper bound (a record re-sent since then counts twice).
	RecordCount int `json:"record_count"`
	// Metadata Free-form metadata you set at creation.
	Metadata  map[string]any `json:"metadata"`
	CreatedAt string         `json:"created_at"`
	UpdatedAt string         `json:"updated_at"`
	// ConsoleURL Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
	ConsoleURL *string `json:"console_url,omitempty"`
}

// DatasetExport is generated from the OpenAPI schema.
type DatasetExport struct {
	ID         string              `json:"id"`
	Dataset    string              `json:"dataset"`
	Version    int                 `json:"version"`
	Format     DatasetExportFormat `json:"format"`
	IncludeRaw *bool               `json:"include_raw,omitempty"`
	Status     DatasetExportStatus `json:"status"`
	// Files Set once completed, in record order.
	Files      []DatasetExportFilesItem `json:"files"`
	Error      *string                  `json:"error"`
	CreatedAt  string                   `json:"created_at"`
	FinishedAt *string                  `json:"finished_at"`
}

// DatasetExportFilesItem is generated from the OpenAPI schema.
type DatasetExportFilesItem struct {
	// URL Presigned download URL (valid for an hour).
	URL   string `json:"url"`
	Bytes int    `json:"bytes"`
	Rows  int    `json:"rows"`
}

// DatasetExportFormat jsonl: gzip-compressed JSON Lines, one record per line as `GET /records` returns it. parquet: the grad.dataset/2 columns (docs/DATASET_STORAGE.md) without `seq` and `kind`.
type DatasetExportFormat string

// Values of DatasetExportFormat.
const (
	DatasetExportFormatJsonl   DatasetExportFormat = "jsonl"
	DatasetExportFormatParquet DatasetExportFormat = "parquet"
)

// DatasetExportStatus is an enumeration of allowed values.
type DatasetExportStatus string

// Values of DatasetExportStatus.
const (
	DatasetExportStatusQueued    DatasetExportStatus = "queued"
	DatasetExportStatusRunning   DatasetExportStatus = "running"
	DatasetExportStatusCompleted DatasetExportStatus = "completed"
	DatasetExportStatusFailed    DatasetExportStatus = "failed"
	DatasetExportStatusCancelled DatasetExportStatus = "cancelled"
)

// DatasetRecord is generated from the OpenAPI schema.
type DatasetRecord struct {
	Schema         *DatasetRecordSchema `json:"schema,omitempty"`
	ID             *string              `json:"id,omitempty"`
	SessionID      *string              `json:"session_id,omitempty"`
	GroupID        *string              `json:"group_id,omitempty"`
	Role           *DatasetRecordRole   `json:"role,omitempty"`
	Source         *string              `json:"source,omitempty"`
	Timestamp      *string              `json:"timestamp,omitempty"`
	Messages       []ChatMessage        `json:"messages,omitzero"`
	Tools          []map[string]any     `json:"tools,omitzero"`
	Input          *TrajectoryInput     `json:"input,omitempty"`
	Output         *TrajectoryOutput    `json:"output,omitempty"`
	Prompt         any                  `json:"prompt,omitempty"`
	Completion     any                  `json:"completion,omitempty"`
	Chosen         any                  `json:"chosen,omitempty"`
	Rejected       any                  `json:"rejected,omitempty"`
	Query          *string              `json:"query,omitempty"`
	Positive       *string              `json:"positive,omitempty"`
	Negatives      []string             `json:"negatives,omitzero"`
	State          any                  `json:"state,omitempty"`
	Questions      map[string]any       `json:"questions,omitempty"`
	ExpectedOutput any                  `json:"expected_output,omitempty"`
	// Scores Named scores, numbers (routers and reward models read them in [0, 1], or rescale them with recipe.score_range). Booleans are stored as 1 and 0.
	Scores   map[string]float64 `json:"scores,omitempty"`
	Metrics  map[string]float64 `json:"metrics,omitempty"`
	Metadata map[string]any     `json:"metadata,omitempty"`
	// Raw Versioned provider objects and mapping provenance. Omitted from record listings and exports unless include_raw is requested.
	Raw map[string]any `json:"raw,omitempty"`
}

// DatasetRecordRole is an enumeration of allowed values.
type DatasetRecordRole string

// Values of DatasetRecordRole.
const (
	DatasetRecordRoleChosen      DatasetRecordRole = "chosen"
	DatasetRecordRoleRejected    DatasetRecordRole = "rejected"
	DatasetRecordRoleAnchor      DatasetRecordRole = "anchor"
	DatasetRecordRolePositive    DatasetRecordRole = "positive"
	DatasetRecordRoleNegative    DatasetRecordRole = "negative"
	DatasetRecordRoleDesirable   DatasetRecordRole = "desirable"
	DatasetRecordRoleUndesirable DatasetRecordRole = "undesirable"
	DatasetRecordRoleRollout     DatasetRecordRole = "rollout"
)

// DatasetRecordSchema is an enumeration of allowed values.
type DatasetRecordSchema string

// Values of DatasetRecordSchema.
const (
	DatasetRecordSchemaGradTrajectory1 DatasetRecordSchema = "grad.trajectory/1"
)

// DatasetRecordsPage is generated from the OpenAPI schema.
type DatasetRecordsPage struct {
	Dataset string          `json:"dataset"`
	Version int             `json:"version"`
	Total   int             `json:"total"`
	Data    []DatasetRecord `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// DatasetSnapshot is generated from the OpenAPI schema.
type DatasetSnapshot struct {
	ID      string `json:"id"`
	Version int    `json:"version"`
}

// DatasetVersionSummary is generated from the OpenAPI schema.
type DatasetVersionSummary struct {
	Version   int                        `json:"version"`
	State     DatasetVersionSummaryState `json:"state"`
	CreatedAt string                     `json:"created_at"`
	ReadyAt   *string                    `json:"ready_at"`
	// RecordCount Total after folding, or null when the version never folded.
	RecordCount      *int                      `json:"record_count"`
	RecordCountExact bool                      `json:"record_count_exact"`
	Kind             DatasetVersionSummaryKind `json:"kind"`
	// JobID The import, sync or filter job that wrote the version, or null.
	JobID *string `json:"job_id"`
	// EvalID The eval whose scores wrote the version, or null.
	EvalID   *string                      `json:"eval_id"`
	Provider *string                      `json:"provider"`
	Counts   *DatasetVersionSummaryCounts `json:"counts"`
}

// DatasetVersionSummaryCounts is generated from the OpenAPI schema.
type DatasetVersionSummaryCounts struct {
	NewRows     *int `json:"new_rows,omitempty"`
	UpdatedRows *int `json:"updated_rows,omitempty"`
	WrittenRows *int `json:"written_rows,omitempty"`
}

// DatasetVersionSummaryKind is an enumeration of allowed values.
type DatasetVersionSummaryKind string

// Values of DatasetVersionSummaryKind.
const (
	DatasetVersionSummaryKindCreated DatasetVersionSummaryKind = "created"
	DatasetVersionSummaryKindPush    DatasetVersionSummaryKind = "push"
	DatasetVersionSummaryKindImport  DatasetVersionSummaryKind = "import"
	DatasetVersionSummaryKindSync    DatasetVersionSummaryKind = "sync"
	DatasetVersionSummaryKindScore   DatasetVersionSummaryKind = "score"
	DatasetVersionSummaryKindFilter  DatasetVersionSummaryKind = "filter"
	DatasetVersionSummaryKindUnknown DatasetVersionSummaryKind = "unknown"
)

// DatasetVersionSummaryState is an enumeration of allowed values.
type DatasetVersionSummaryState string

// Values of DatasetVersionSummaryState.
const (
	DatasetVersionSummaryStatePending    DatasetVersionSummaryState = "pending"
	DatasetVersionSummaryStateReady      DatasetVersionSummaryState = "ready"
	DatasetVersionSummaryStateSuperseded DatasetVersionSummaryState = "superseded"
)

// Datum is a union of object shapes; set the fields of exactly one variant.
type Datum struct {
	Document         *string  `json:"document,omitempty"`
	Query            *string  `json:"query,omitempty"`
	Positive         *string  `json:"positive,omitempty"`
	Negatives        []string `json:"negatives,omitzero"`
	Tokens           *Tensor  `json:"tokens,omitempty"`
	Weights          *Tensor  `json:"weights,omitempty"`
	Coefficients     *Tensor  `json:"coefficients,omitempty"`
	SamplingLogprobs *Tensor  `json:"sampling_logprobs,omitempty"`
	Advantages       *Tensor  `json:"advantages,omitempty"`
	RefLogprobs      *Tensor  `json:"ref_logprobs,omitempty"`
	// Media Multimodal payloads aligned in left-to-right appearance order with expanded media placeholder tokens in `tokens`.
	Media           []MediaItem      `json:"media,omitzero"`
	Messages        []ChatMessage    `json:"messages,omitzero"`
	Tools           []map[string]any `json:"tools,omitzero"`
	TrainOn         *DatumTrainOn    `json:"train_on,omitempty"`
	Thinking        *DatumThinking   `json:"thinking,omitempty"`
	ReasoningEffort *ReasoningEffort `json:"reasoning_effort,omitempty"`
}

// DatumThinking is an enumeration of allowed values.
type DatumThinking string

// Values of DatumThinking.
const (
	DatumThinkingAuto DatumThinking = "auto"
	DatumThinkingOn   DatumThinking = "on"
	DatumThinkingOff  DatumThinking = "off"
)

// DatumTrainOn is an enumeration of allowed values.
type DatumTrainOn string

// Values of DatumTrainOn.
const (
	DatumTrainOnLast         DatumTrainOn = "last"
	DatumTrainOnAllAssistant DatumTrainOn = "all_assistant"
)

// DecisionAnswer is generated from the OpenAPI schema.
type DecisionAnswer struct {
	Gold any `json:"gold"`
	// GoldSoft Yes/no questions with a soft label: the label itself.
	GoldSoft      *float64           `json:"gold_soft,omitempty"`
	Predicted     any                `json:"predicted"`
	Probabilities map[string]float64 `json:"probabilities"`
	Confidence    float64            `json:"confidence"`
	// Expected Score questions: the expected level index, sum(i * p_i).
	Expected *float64 `json:"expected,omitempty"`
	Correct  bool     `json:"correct"`
}

// DecisionExample is generated from the OpenAPI schema.
type DecisionExample struct {
	// Answers The questions this record answered.
	Answers map[string]DecisionAnswer `json:"answers"`
}

// DecisionHeadReport is generated from the OpenAPI schema.
type DecisionHeadReport struct {
	Type        DecisionHeadReportType `json:"type"`
	Examples    int                    `json:"examples"`
	Accuracy    *float64               `json:"accuracy"`
	Ece         *float64               `json:"ece"`
	Temperature float64                `json:"temperature"`
	// Brier Written by: noul heads.
	Brier *float64 `json:"brier,omitempty"`
	// Mae Written by: score heads.
	Mae *float64 `json:"mae,omitempty"`
	// Qwk Quadratic weighted kappa of the rounded expected score. Written by: score heads.
	Qwk *float64 `json:"qwk,omitempty"`
	// Auroc Written by: noul heads.
	Auroc *float64 `json:"auroc,omitempty"`
	// Nll Negative log-likelihood at the fitted temperature.
	Nll *float64 `json:"nll,omitempty"`
	// Init The head's start: residual (from zero-shot linden-1) or cold (linden-1's logits unused), whichever was better on the selection fold.
	Init *DecisionHeadReportInit `json:"init,omitempty"`
	// ZeroShot The same metrics for zero-shot linden-1 on the report fold, as it serves (for comparison).
	ZeroShot        map[string]any                              `json:"zero_shot,omitempty"`
	MacroF1         *float64                                    `json:"macro_f1,omitempty"`
	PerOption       map[string]DecisionHeadReportPerOptionValue `json:"per_option,omitempty"`
	ConfusionMatrix *DecisionHeadReportConfusionMatrix          `json:"confusion_matrix,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDecisionHeadReportFields = map[string]bool{
	"type":             true,
	"examples":         true,
	"accuracy":         true,
	"ece":              true,
	"temperature":      true,
	"brier":            true,
	"mae":              true,
	"qwk":              true,
	"auroc":            true,
	"nll":              true,
	"init":             true,
	"zero_shot":        true,
	"macro_f1":         true,
	"per_option":       true,
	"confusion_matrix": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DecisionHeadReport) MarshalJSON() ([]byte, error) {
	type plain DecisionHeadReport
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DecisionHeadReport) UnmarshalJSON(data []byte) error {
	type plain DecisionHeadReport
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDecisionHeadReportFields)
	if err != nil {
		return err
	}
	*m = DecisionHeadReport(p)
	m.AdditionalProperties = extra
	return nil
}

// DecisionHeadReportConfusionMatrix is generated from the OpenAPI schema.
type DecisionHeadReportConfusionMatrix struct {
	Labels []string `json:"labels"`
	Matrix [][]int  `json:"matrix"`
}

// DecisionHeadReportInit is an enumeration of allowed values.
type DecisionHeadReportInit string

// Values of DecisionHeadReportInit.
const (
	DecisionHeadReportInitResidual DecisionHeadReportInit = "residual"
	DecisionHeadReportInitCold     DecisionHeadReportInit = "cold"
)

// DecisionHeadReportPerOptionValue is generated from the OpenAPI schema.
type DecisionHeadReportPerOptionValue struct {
	Precision *float64 `json:"precision"`
	Recall    *float64 `json:"recall"`
	F1        *float64 `json:"f1"`
	Support   int      `json:"support"`
}

// DecisionHeadReportType is an enumeration of allowed values.
type DecisionHeadReportType string

// Values of DecisionHeadReportType.
const (
	DecisionHeadReportTypeChoice DecisionHeadReportType = "choice"
	DecisionHeadReportTypeNoul   DecisionHeadReportType = "noul"
	DecisionHeadReportTypeScore  DecisionHeadReportType = "score"
)

// DecisionQuestionReport is generated from the OpenAPI schema.
type DecisionQuestionReport struct {
	Type       DecisionQuestionReportType `json:"type"`
	Text       *string                    `json:"text"`
	Options    []string                   `json:"options"`
	OptionText map[string]string          `json:"option_text,omitempty"`
	// Levels Score questions trained from a schema: each level's native value, in order (what the SDKs check a schema's scale against).
	Levels   []any                           `json:"levels,omitzero"`
	Examples DecisionQuestionReportExamples  `json:"examples"`
	Labels   DecisionQuestionReportLabels    `json:"labels"`
	Training *DecisionQuestionReportTraining `json:"training"`
	// Calibration Reliability bins on the report fold: equal-width bins of predicted probability, with the mean observed outcome in each.
	Calibration []DecisionQuestionReportCalibrationItem `json:"calibration"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDecisionQuestionReportFields = map[string]bool{
	"type":        true,
	"text":        true,
	"options":     true,
	"option_text": true,
	"levels":      true,
	"examples":    true,
	"labels":      true,
	"training":    true,
	"calibration": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DecisionQuestionReport) MarshalJSON() ([]byte, error) {
	type plain DecisionQuestionReport
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DecisionQuestionReport) UnmarshalJSON(data []byte) error {
	type plain DecisionQuestionReport
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDecisionQuestionReportFields)
	if err != nil {
		return err
	}
	*m = DecisionQuestionReport(p)
	m.AdditionalProperties = extra
	return nil
}

// DecisionQuestionReportCalibrationItem is generated from the OpenAPI schema.
type DecisionQuestionReportCalibrationItem struct {
	Lo            float64  `json:"lo"`
	Hi            float64  `json:"hi"`
	Count         int      `json:"count"`
	MeanPredicted *float64 `json:"mean_predicted"`
	MeanObserved  *float64 `json:"mean_observed"`
}

// DecisionQuestionReportExamples is generated from the OpenAPI schema.
type DecisionQuestionReportExamples struct {
	Train     int `json:"train"`
	Selection int `json:"selection"`
	Report    int `json:"report"`
}

// DecisionQuestionReportLabels is generated from the OpenAPI schema.
type DecisionQuestionReportLabels struct {
	Train  map[string]int `json:"train"`
	Report map[string]int `json:"report"`
}

// DecisionQuestionReportTraining is generated from the OpenAPI schema.
type DecisionQuestionReportTraining struct {
	Init                  DecisionQuestionReportTrainingInit         `json:"init"`
	LR                    *float64                                   `json:"lr"`
	BestEpoch             *int                                       `json:"best_epoch"`
	EpochsRun             int                                        `json:"epochs_run"`
	Patience              *int                                       `json:"patience,omitempty"`
	EarlyStopped          bool                                       `json:"early_stopped"`
	ZeroShotSelectionLoss *float64                                   `json:"zero_shot_selection_loss"`
	SelectionLoss         *float64                                   `json:"selection_loss"`
	Curves                []DecisionQuestionReportTrainingCurvesItem `json:"curves"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDecisionQuestionReportTrainingFields = map[string]bool{
	"init":                     true,
	"lr":                       true,
	"best_epoch":               true,
	"epochs_run":               true,
	"patience":                 true,
	"early_stopped":            true,
	"zero_shot_selection_loss": true,
	"selection_loss":           true,
	"curves":                   true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DecisionQuestionReportTraining) MarshalJSON() ([]byte, error) {
	type plain DecisionQuestionReportTraining
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DecisionQuestionReportTraining) UnmarshalJSON(data []byte) error {
	type plain DecisionQuestionReportTraining
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDecisionQuestionReportTrainingFields)
	if err != nil {
		return err
	}
	*m = DecisionQuestionReportTraining(p)
	m.AdditionalProperties = extra
	return nil
}

// DecisionQuestionReportTrainingCurvesItem is generated from the OpenAPI schema.
type DecisionQuestionReportTrainingCurvesItem struct {
	Init   DecisionQuestionReportTrainingCurvesItemInit         `json:"init"`
	LR     float64                                              `json:"lr"`
	Epochs []DecisionQuestionReportTrainingCurvesItemEpochsItem `json:"epochs"`
}

// DecisionQuestionReportTrainingCurvesItemEpochsItem is generated from the OpenAPI schema.
type DecisionQuestionReportTrainingCurvesItemEpochsItem struct {
	Epoch         int      `json:"epoch"`
	TrainLoss     *float64 `json:"train_loss"`
	SelectionLoss *float64 `json:"selection_loss"`
}

// DecisionQuestionReportTrainingCurvesItemInit is an enumeration of allowed values.
type DecisionQuestionReportTrainingCurvesItemInit string

// Values of DecisionQuestionReportTrainingCurvesItemInit.
const (
	DecisionQuestionReportTrainingCurvesItemInitResidual DecisionQuestionReportTrainingCurvesItemInit = "residual"
	DecisionQuestionReportTrainingCurvesItemInitCold     DecisionQuestionReportTrainingCurvesItemInit = "cold"
)

// DecisionQuestionReportTrainingInit is an enumeration of allowed values.
type DecisionQuestionReportTrainingInit string

// Values of DecisionQuestionReportTrainingInit.
const (
	DecisionQuestionReportTrainingInitResidual DecisionQuestionReportTrainingInit = "residual"
	DecisionQuestionReportTrainingInitCold     DecisionQuestionReportTrainingInit = "cold"
)

// DecisionQuestionReportType is an enumeration of allowed values.
type DecisionQuestionReportType string

// Values of DecisionQuestionReportType.
const (
	DecisionQuestionReportTypeChoice DecisionQuestionReportType = "choice"
	DecisionQuestionReportTypeNoul   DecisionQuestionReportType = "noul"
	DecisionQuestionReportTypeScore  DecisionQuestionReportType = "score"
)

// DecisionReport What a decision run trained and how (run-report contract v1, docs/RUN_REPORTS.md). Written by: decision.
type DecisionReport struct {
	Version   float64                           `json:"version"`
	Backbone  DecisionReportBackbone            `json:"backbone"`
	Head      DecisionReportHead                `json:"head"`
	Data      DecisionReportData                `json:"data"`
	Questions map[string]DecisionQuestionReport `json:"questions"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDecisionReportFields = map[string]bool{
	"version":   true,
	"backbone":  true,
	"head":      true,
	"data":      true,
	"questions": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DecisionReport) MarshalJSON() ([]byte, error) {
	type plain DecisionReport
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DecisionReport) UnmarshalJSON(data []byte) error {
	type plain DecisionReport
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDecisionReportFields)
	if err != nil {
		return err
	}
	*m = DecisionReport(p)
	m.AdditionalProperties = extra
	return nil
}

// DecisionReportBackbone is generated from the OpenAPI schema.
type DecisionReportBackbone struct {
	Model           string  `json:"model"`
	Revision        *string `json:"revision,omitempty"`
	ServingRevision *string `json:"serving_revision,omitempty"`
	Layer           *int    `json:"layer,omitempty"`
	Frozen          bool    `json:"frozen"`
	MaxSeqLen       *int    `json:"max_seq_len,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDecisionReportBackboneFields = map[string]bool{
	"model":            true,
	"revision":         true,
	"serving_revision": true,
	"layer":            true,
	"frozen":           true,
	"max_seq_len":      true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DecisionReportBackbone) MarshalJSON() ([]byte, error) {
	type plain DecisionReportBackbone
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DecisionReportBackbone) UnmarshalJSON(data []byte) error {
	type plain DecisionReportBackbone
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDecisionReportBackboneFields)
	if err != nil {
		return err
	}
	*m = DecisionReportBackbone(p)
	m.AdditionalProperties = extra
	return nil
}

// DecisionReportData is generated from the OpenAPI schema.
type DecisionReportData struct {
	Records int            `json:"records"`
	Skipped map[string]int `json:"skipped"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDecisionReportDataFields = map[string]bool{
	"records": true,
	"skipped": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DecisionReportData) MarshalJSON() ([]byte, error) {
	type plain DecisionReportData
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DecisionReportData) UnmarshalJSON(data []byte) error {
	type plain DecisionReportData
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDecisionReportDataFields)
	if err != nil {
		return err
	}
	*m = DecisionReportData(p)
	m.AdditionalProperties = extra
	return nil
}

// DecisionReportHead is generated from the OpenAPI schema.
type DecisionReportHead struct {
	Kind string `json:"kind"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDecisionReportHeadFields = map[string]bool{
	"kind": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DecisionReportHead) MarshalJSON() ([]byte, error) {
	type plain DecisionReportHead
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DecisionReportHead) UnmarshalJSON(data []byte) error {
	type plain DecisionReportHead
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDecisionReportHeadFields)
	if err != nil {
		return err
	}
	*m = DecisionReportHead(p)
	m.AdditionalProperties = extra
	return nil
}

// DeleteEnvironmentResponse is generated from the OpenAPI schema.
type DeleteEnvironmentResponse struct {
	ID      string `json:"id"`
	Deleted bool   `json:"deleted"`
}

// DeployedModel A served model (the Cloud API's task record).
type DeployedModel struct {
	ID                  string  `json:"id"`
	Name                string  `json:"name"`
	ProductionVersionID *string `json:"production_version_id,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDeployedModelFields = map[string]bool{
	"id":                    true,
	"name":                  true,
	"production_version_id": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DeployedModel) MarshalJSON() ([]byte, error) {
	type plain DeployedModel
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DeployedModel) UnmarshalJSON(data []byte) error {
	type plain DeployedModel
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDeployedModelFields)
	if err != nil {
		return err
	}
	*m = DeployedModel(p)
	m.AdditionalProperties = extra
	return nil
}

// DeployedModelVersion A version of a served model. For artifact-backed LoRA publication, adapter.source.artifact_id is the immutable NAME@VERSION and adapter.source.sha256 is the lowercase hexadecimal SHA-256 of that Grad bundle. Clients must verify both before sending inference input. Older servers without these fields cannot be used for automatic chat.
type DeployedModelVersion struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDeployedModelVersionFields = map[string]bool{
	"id":   true,
	"name": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DeployedModelVersion) MarshalJSON() ([]byte, error) {
	type plain DeployedModelVersion
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DeployedModelVersion) UnmarshalJSON(data []byte) error {
	type plain DeployedModelVersion
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDeployedModelVersionFields)
	if err != nil {
		return err
	}
	*m = DeployedModelVersion(p)
	m.AdditionalProperties = extra
	return nil
}

// DeploymentIdentity is generated from the OpenAPI schema.
type DeploymentIdentity struct {
	UserID string `json:"user_id"`
	// Role `admin` or `member`.
	Role             string  `json:"role"`
	WorkspaceID      string  `json:"workspace_id"`
	WorkspaceName    *string `json:"workspace_name,omitempty"`
	OrganizationID   string  `json:"organization_id"`
	OrganizationName *string `json:"organization_name,omitempty"`
	// OrganizationSlug The organization's slug: served models are `<slug>/<model>`.
	OrganizationSlug string `json:"organization_slug"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDeploymentIdentityFields = map[string]bool{
	"user_id":           true,
	"role":              true,
	"workspace_id":      true,
	"workspace_name":    true,
	"organization_id":   true,
	"organization_name": true,
	"organization_slug": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DeploymentIdentity) MarshalJSON() ([]byte, error) {
	type plain DeploymentIdentity
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DeploymentIdentity) UnmarshalJSON(data []byte) error {
	type plain DeploymentIdentity
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDeploymentIdentityFields)
	if err != nil {
		return err
	}
	*m = DeploymentIdentity(p)
	m.AdditionalProperties = extra
	return nil
}

// DeploymentMode Whether this server is Gradiated Cloud (`cloud`) or a self-hosted deployment (`self-hosted`).
type DeploymentMode string

// Values of DeploymentMode.
const (
	DeploymentModeCloud      DeploymentMode = "cloud"
	DeploymentModeSelfHosted DeploymentMode = "self-hosted"
)

// DeploymentPlaygroundCredential is generated from the OpenAPI schema.
type DeploymentPlaygroundCredential struct {
	// Secret A one-hour hidden inference API key (`grad_…`).
	Secret string `json:"secret"`
	// ExpiresAt ISO-8601 expiry timestamp of the key.
	ExpiresAt string `json:"expires_at"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownDeploymentPlaygroundCredentialFields = map[string]bool{
	"secret":     true,
	"expires_at": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m DeploymentPlaygroundCredential) MarshalJSON() ([]byte, error) {
	type plain DeploymentPlaygroundCredential
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *DeploymentPlaygroundCredential) UnmarshalJSON(data []byte) error {
	type plain DeploymentPlaygroundCredential
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownDeploymentPlaygroundCredentialFields)
	if err != nil {
		return err
	}
	*m = DeploymentPlaygroundCredential(p)
	m.AdditionalProperties = extra
	return nil
}

// DeviceCheckpointRequest is generated from the OpenAPI schema.
type DeviceCheckpointRequest struct {
	ExecutionIdentity string `json:"execution_identity"`
	Step              int    `json:"step"`
	RunID             string `json:"run_id"`
	UploadID          string `json:"upload_id"`
}

// DeviceMetric is generated from the OpenAPI schema.
type DeviceMetric struct {
	Step         int      `json:"step"`
	Tokens       int      `json:"tokens"`
	Loss         float64  `json:"loss"`
	LR           *float64 `json:"lr,omitempty"`
	EvalLoss     *float64 `json:"eval_loss,omitempty"`
	TokensPerSec *float64 `json:"tokens_per_sec,omitempty"`
}

// DeviceModelRequest is generated from the OpenAPI schema.
type DeviceModelRequest struct {
	ExecutionIdentity string `json:"execution_identity"`
	RunID             string `json:"run_id"`
	UploadID          string `json:"upload_id"`
}

// DeviceRunAck is generated from the OpenAPI schema.
type DeviceRunAck struct {
	Offset          int    `json:"offset"`
	CancelRequested bool   `json:"cancel_requested"`
	ProjectID       string `json:"project_id"`
}

// DeviceRunReport is generated from the OpenAPI schema.
type DeviceRunReport struct {
	RunID             string                `json:"run_id"`
	ExecutionIdentity string                `json:"execution_identity"`
	Project           *string               `json:"project,omitempty"`
	DatasetSHA256     string                `json:"dataset_sha256"`
	Config            ResolvedRunConfig     `json:"config"`
	TotalSteps        int                   `json:"total_steps"`
	Status            DeviceRunReportStatus `json:"status"`
	// Offset Number of metrics already acknowledged for this execution.
	Offset  int            `json:"offset"`
	Metrics []DeviceMetric `json:"metrics"`
}

// DeviceRunReportStatus is an enumeration of allowed values.
type DeviceRunReportStatus string

// Values of DeviceRunReportStatus.
const (
	DeviceRunReportStatusRunning   DeviceRunReportStatus = "running"
	DeviceRunReportStatusCompleted DeviceRunReportStatus = "completed"
	DeviceRunReportStatusFailed    DeviceRunReportStatus = "failed"
	DeviceRunReportStatusCancelled DeviceRunReportStatus = "cancelled"
)

// DroLoss `scale * sum(w * (-r * A + 0.5 * beta * (logprob - sampling_logprob)^2))` with `r = exp(logprob - sampling_logprob)`: direct reward optimization with quadratic log-prob regularization strictly masked by `w`. Reads `weights`, `sampling_logprobs` and `advantages`.
type DroLoss struct {
	Type DroLossType `json:"type"`
	// Scale Default `1 / sum(weights)` of this call.
	Scale *float64 `json:"scale,omitempty"`
	Beta  *float64 `json:"beta,omitempty"`
}

// DroLossType is an enumeration of allowed values.
type DroLossType string

// Values of DroLossType.
const (
	DroLossTypeDro DroLossType = "dro"
)

// EmbeddingExample is generated from the OpenAPI schema.
type EmbeddingExample struct {
	Positive string `json:"positive"`
	// BaselinePositive The highest-ranked relevant document before training.
	BaselinePositive *string  `json:"baseline_positive,omitempty"`
	BaselineRank     int      `json:"baseline_rank"`
	Rank             int      `json:"rank"`
	BaselineResults  []string `json:"baseline_results"`
	Results          []string `json:"results"`
}

// Environment is generated from the OpenAPI schema.
type Environment struct {
	// ID Environment id (`env_` and 24 hex characters).
	ID              string                `json:"id"`
	WorkspaceID     string                `json:"workspace_id"`
	Name            string                `json:"name"`
	Version         string                `json:"version"`
	Format          EnvironmentFormat     `json:"format"`
	BundleSHA256    string                `json:"bundle_sha256"`
	BundleBytes     int                   `json:"bundle_bytes"`
	TaskCount       int                   `json:"task_count"`
	TasksMeta       []EnvironmentTaskMeta `json:"tasks_meta"`
	DefaultSpec     map[string]any        `json:"default_spec"`
	RequiresCompose bool                  `json:"requires_compose"`
	CreatedAt       string                `json:"created_at"`
	// BundleURL Short-lived presigned bundle download URL (returned only when `include_bundle_url=true`).
	BundleURL *string `json:"bundle_url,omitempty"`
}

// EnvironmentFormat Environment bundle format: `harbor` (Harbor task or benchmark suite) or `sandbox` (Dockerfile/Compose workspace).
type EnvironmentFormat string

// Values of EnvironmentFormat.
const (
	EnvironmentFormatHarbor  EnvironmentFormat = "harbor"
	EnvironmentFormatSandbox EnvironmentFormat = "sandbox"
)

// EnvironmentTaskMeta is generated from the OpenAPI schema.
type EnvironmentTaskMeta struct {
	Name               string  `json:"name"`
	InstructionSummary string  `json:"instruction_summary"`
	TimeoutS           float64 `json:"timeout_s"`
	Cpus               float64 `json:"cpus"`
	MemoryMb           int     `json:"memory_mb"`
	RequiresCompose    bool    `json:"requires_compose"`
}

// EvalBaselineRef is generated from the OpenAPI schema.
type EvalBaselineRef struct {
	// ID Completed eval id to pair per-task scores against.
	ID string `json:"id"`
	// Model Model label inside `id` whose scores form the baseline.
	Model string `json:"model"`
}

// EvalEnvConfig is generated from the OpenAPI schema.
type EvalEnvConfig struct {
	// Name Display name of the client environment (`module:attr`).
	Name string `json:"name"`
	// MaxTurns Maximum agent turns per rollout.
	MaxTurns int `json:"max_turns"`
	// Thinking Setting either thinking field pins both for all outputs (defaults auto and false). Omitting both creates an unverified eval that cannot be paired with a pinned baseline.
	Thinking *EvalEnvConfigThinking `json:"thinking,omitempty"`
	// PreserveThinking Whether to keep thinking from previous turns. When set, every output must confirm both thinking fields.
	PreserveThinking *bool            `json:"preserve_thinking,omitempty"`
	ReasoningEffort  *ReasoningEffort `json:"reasoning_effort,omitempty"`
	// Fingerprint Client-computed hash of tool schemas and optional environment version, checked when pairing against a baseline_eval.
	Fingerprint *string `json:"fingerprint,omitempty"`
}

// EvalEnvConfigThinking Setting either thinking field pins both for all outputs (defaults auto and false). Omitting both creates an unverified eval that cannot be paired with a pinned baseline.
type EvalEnvConfigThinking string

// Values of EvalEnvConfigThinking.
const (
	EvalEnvConfigThinkingAuto EvalEnvConfigThinking = "auto"
	EvalEnvConfigThinkingOn   EvalEnvConfigThinking = "on"
	EvalEnvConfigThinkingOff  EvalEnvConfigThinking = "off"
)

// EvalGateInput is generated from the OpenAPI schema.
type EvalGateInput struct {
	MaxDrop *float64      `json:"max_drop,omitempty"`
	Rule    *EvalGateRule `json:"rule,omitempty"`
}

// EvalGateResult is generated from the OpenAPI schema.
type EvalGateResult struct {
	MaxDrop           float64      `json:"max_drop"`
	Rule              EvalGateRule `json:"rule"`
	Passed            *bool        `json:"passed"`
	Regressed         []string     `json:"regressed"`
	PairedTasks       *int         `json:"paired_tasks"`
	MinDetectableDrop *float64     `json:"min_detectable_drop"`
}

// EvalGateRule `significant` fails when the paired 95% CI upper bound is below `-max_drop` (requires at least 30 paired tasks); `delta` fails when the point estimate is below `-max_drop` (works on any non-empty paired set).
type EvalGateRule string

// Values of EvalGateRule.
const (
	EvalGateRuleSignificant EvalGateRule = "significant"
	EvalGateRuleDelta       EvalGateRule = "delta"
)

// EvalMode `eval` generates outputs from `models`; `score` (`dataset.score()`) grades each record's own output (model `record`) and writes the scores to the dataset's next version; `env` is a client-driven agent evaluation whose rollouts post outputs via `/outputs` and `/complete`.
type EvalMode string

// Values of EvalMode.
const (
	EvalModeEval  EvalMode = "eval"
	EvalModeScore EvalMode = "score"
	EvalModeEnv   EvalMode = "env"
)

// EvalModelSummary is generated from the OpenAPI schema.
type EvalModelSummary struct {
	// Model The model this summary is for.
	Model string `json:"model"`
	// Overall Mean task score (each task's score averages its samples).
	Overall float64 `json:"overall"`
	// CILow Lower bound of the bootstrap 95% confidence interval on `overall`.
	CILow float64 `json:"ci_low"`
	// CIHigh Upper bound of the bootstrap 95% confidence interval on `overall`.
	CIHigh float64 `json:"ci_high"`
	// PassAtK Unbiased pass@k per k (`pass@1`, ...): the chance that one of k samples scores at least `pass_threshold`.
	PassAtK map[string]float64 `json:"pass_at_k"`
	// VsBaseline The mean paired difference from the baseline over the tasks both answered, with a bootstrap 95% interval; null for the baseline itself or without one.
	VsBaseline *EvalModelSummaryVsBaseline `json:"vs_baseline"`
	// Tasks Tasks this model answered.
	Tasks int `json:"tasks"`
	// Errors Model or judge calls that failed.
	Errors int `json:"errors"`
	// TokensPerTask Mean tokens per task.
	TokensPerTask float64 `json:"tokens_per_task"`
	// CostPer1kTasksUSD Cost per 1,000 tasks in USD; null when the model has no price.
	CostPer1kTasksUSD *float64 `json:"cost_per_1k_tasks_usd"`
	// ByScorer Mean score per rubric scorer over outputs carrying that scorer.
	ByScorer map[string]float64 `json:"by_scorer,omitempty"`
	// MeanTurns Mean agent turns per rollout (present when outputs include trajectories with turns).
	MeanTurns *float64 `json:"mean_turns,omitempty"`
}

// EvalModelSummaryVsBaseline The mean paired difference from the baseline over the tasks both answered, with a bootstrap 95% interval; null for the baseline itself or without one.
type EvalModelSummaryVsBaseline struct {
	Delta  float64 `json:"delta"`
	CILow  float64 `json:"ci_low"`
	CIHigh float64 `json:"ci_high"`
}

// EvalOutput is generated from the OpenAPI schema.
type EvalOutput struct {
	ID             string        `json:"id"`
	EvalID         string        `json:"eval_id"`
	TaskIndex      int           `json:"task_index"`
	TaskID         string        `json:"task_id"`
	Model          string        `json:"model"`
	SampleIndex    int           `json:"sample_index"`
	Input          []ChatMessage `json:"input"`
	Output         *string       `json:"output"`
	ExpectedOutput any           `json:"expected_output,omitempty"`
	Record         DatasetRecord `json:"record"`
	// Score Combined rubric score for this output (null until scored/finalized).
	Score         *float64           `json:"score,omitempty"`
	Scores        map[string]float64 `json:"scores"`
	Error         *string            `json:"error"`
	Usage         EvalOutputUsage    `json:"usage"`
	Trajectory    *EvalTrajectory    `json:"trajectory,omitempty"`
	TrajectoryURL *string            `json:"trajectory_url,omitempty"`
}

// EvalOutputUsage is generated from the OpenAPI schema.
type EvalOutputUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
}

// EvalReport is generated from the OpenAPI schema.
type EvalReport struct {
	// MetricName Selection metric: eval_loss (sft, router, decision, off-policy distill, pointwise-only reward), preference_accuracy (dpo, reward), eval_kl (cartridge, on-policy distill), mrr (embedding), eval_reward (grpo).
	MetricName string `json:"metric_name"`
	// MetricMode Direction of metric_name: min (lower is better: eval_loss, eval_kl) or max (higher is better: preference_accuracy, mrr, eval_reward). best_step and the pinned best checkpoint follow it.
	MetricMode   *EvalReportMetricMode `json:"metric_mode,omitempty"`
	SelectedStep int                   `json:"selected_step"`
	BestStep     *int                  `json:"best_step"`
	FinalStep    int                   `json:"final_step"`
	TrainRecords int                   `json:"train_records"`
	EvalRecords  int                   `json:"eval_records"`
	Warnings     []string              `json:"warnings"`
	// EvalLoss Written by: sft, dpo, router, decision, distill, reward.
	EvalLoss *float64 `json:"eval_loss,omitempty"`
	// EvalTokenAccuracy Written by: sft, distill.
	EvalTokenAccuracy *float64 `json:"eval_token_accuracy,omitempty"`
	// TrainedTokenFraction Written by: sft.
	TrainedTokenFraction *float64 `json:"trained_token_fraction,omitempty"`
	// TrainExamples Written by: sft, distill.
	TrainExamples *int `json:"train_examples,omitempty"`
	// EvalExamples Written by: sft, router, decision, distill.
	EvalExamples *int `json:"eval_examples,omitempty"`
	// SelectionExamples Written by: router, decision.
	SelectionExamples *int `json:"selection_examples,omitempty"`
	// Truncated Written by: sft, dpo.
	Truncated *int `json:"truncated,omitempty"`
	// PreferenceAccuracy Share of held-out pairs whose chosen answer outscores the rejected one. Written by: dpo, reward.
	PreferenceAccuracy *float64 `json:"preference_accuracy,omitempty"`
	// RewardMargin Written by: dpo, reward.
	RewardMargin *float64 `json:"reward_margin,omitempty"`
	// Beta Written by: dpo.
	Beta *float64 `json:"beta,omitempty"`
	// TrainPairs Written by: dpo, embedding, reward.
	TrainPairs *int `json:"train_pairs,omitempty"`
	// EvalPairs Written by: dpo, embedding, reward.
	EvalPairs *int `json:"eval_pairs,omitempty"`
	// DroppedRecords Written by: dpo, embedding, reward.
	DroppedRecords *int `json:"dropped_records,omitempty"`
	// TrainPoints Written by: reward (pointwise).
	TrainPoints *int `json:"train_points,omitempty"`
	// EvalPoints Written by: reward (pointwise).
	EvalPoints *int `json:"eval_points,omitempty"`
	// PointwiseBrier Mean squared error of sigmoid(reward) against the held-out scores. Written by: reward (pointwise).
	PointwiseBrier *float64 `json:"pointwise_brier,omitempty"`
	// EvalKL Written by: cartridge, distill.
	EvalKL *float64 `json:"eval_kl,omitempty"`
	// BaseKL Held-out KL of the untrained student to the teacher. Written by: distill (on-policy).
	BaseKL *float64 `json:"base_kl,omitempty"`
	// NoContextKL Written by: cartridge.
	NoContextKL *float64 `json:"no_context_kl,omitempty"`
	// KLReduction Written by: cartridge, distill.
	KLReduction *float64 `json:"kl_reduction,omitempty"`
	// NumTokens Written by: cartridge.
	NumTokens *int `json:"num_tokens,omitempty"`
	// Teacher Written by: cartridge, distill.
	Teacher *string `json:"teacher,omitempty"`
	// Rollout Written by: distill.
	Rollout *EvalReportRollout `json:"rollout,omitempty"`
	// Candidates Written by: router.
	Candidates []string `json:"candidates,omitzero"`
	// FallbackModel Written by: router.
	FallbackModel *string `json:"fallback_model,omitempty"`
	// FallbackQuality Written by: router.
	FallbackQuality *float64 `json:"fallback_quality,omitempty"`
	// RoutesAnyTraffic Written by: router.
	RoutesAnyTraffic *bool                `json:"routes_any_traffic,omitempty"`
	ParetoSummary    *RouterParetoSummary `json:"pareto_summary,omitempty"`
	// SelectionEvalLoss Written by: router.
	SelectionEvalLoss *float64 `json:"selection_eval_loss,omitempty"`
	// ParetoCurve The quality-vs-cost frontier on the report fold (at most 25 points). Written by: router.
	ParetoCurve []RouterParetoPoint `json:"pareto_curve,omitzero"`
	// CandidateBreakdown Written by: router.
	CandidateBreakdown map[string]RouterCandidateBreakdown `json:"candidate_breakdown,omitempty"`
	// Baselines fallback (always the fallback model), router and oracle (the cheapest candidate keeping the fallback's score) on the report fold. Written by: router.
	Baselines map[string]map[string]any `json:"baselines,omitempty"`
	Router    *RouterReport             `json:"router,omitempty"`
	Decision  *DecisionReport           `json:"decision,omitempty"`
	// Ece Written by: decision.
	Ece *float64 `json:"ece,omitempty"`
	// Heads Written by: decision (one entry per question).
	Heads map[string]*DecisionHeadReport `json:"heads,omitempty"`
	// RecallAt1 Written by: embedding.
	RecallAt1 *float64 `json:"recall_at_1,omitempty"`
	// RecallAt5 Written by: embedding.
	RecallAt5 *float64 `json:"recall_at_5,omitempty"`
	// RecallAt10 Written by: embedding.
	RecallAt10 *float64 `json:"recall_at_10,omitempty"`
	// NdcgAt10 Written by: embedding.
	NdcgAt10 *float64 `json:"ndcg_at_10,omitempty"`
	// Mrr Written by: embedding.
	Mrr *float64 `json:"mrr,omitempty"`
	// CorpusSize Written by: embedding.
	CorpusSize *int `json:"corpus_size,omitempty"`
	// Baseline Retrieval metrics of the untrained base encoder. Written by: embedding.
	Baseline *RetrievalMetrics `json:"baseline,omitempty"`
	// EvalReward Written by: grpo.
	EvalReward *float64 `json:"eval_reward,omitempty"`
	// EvalPassAt1 Written by: grpo.
	EvalPassAt1 *float64 `json:"eval_pass_at_1,omitempty"`
	// BaselineReward Held-out reward of the initial policy before GRPO updates. Written by: grpo.
	BaselineReward *float64 `json:"baseline_reward,omitempty"`
	// BaselinePassAt1 Held-out pass@1 of the initial policy before GRPO updates. Written by: grpo.
	BaselinePassAt1 *float64 `json:"baseline_pass_at_1,omitempty"`
	// FinalTrainReward Written by: grpo.
	FinalTrainReward *float64 `json:"final_train_reward,omitempty"`
	// MeanTrainReward Written by: grpo.
	MeanTrainReward *float64 `json:"mean_train_reward,omitempty"`
	// ZeroVarSkipRate Written by: grpo.
	ZeroVarSkipRate *float64 `json:"zero_var_skip_rate,omitempty"`
	// MeanCompletionTokens Written by: grpo.
	MeanCompletionTokens *float64 `json:"mean_completion_tokens,omitempty"`
	// MeanKLRef Written by: grpo.
	MeanKLRef *float64 `json:"mean_kl_ref,omitempty"`
	// Validator Written by: grpo.
	Validator *string `json:"validator,omitempty"`
	// Advantage Written by: grpo.
	Advantage *string `json:"advantage,omitempty"`
	// GroupSize Written by: grpo.
	GroupSize *int `json:"group_size,omitempty"`
	// KLCoef Written by: grpo.
	KLCoef *float64 `json:"kl_coef,omitempty"`
	// ClipLow Written by: grpo.
	ClipLow *float64 `json:"clip_low,omitempty"`
	// ClipHigh Written by: grpo.
	ClipHigh *float64 `json:"clip_high,omitempty"`
	// SkippedMediaOverContext Image prompts left out at encoding because they exceed the context minus max_tokens (never truncated). Written by: grpo.
	SkippedMediaOverContext *int `json:"skipped_media_over_context,omitempty"`
	// RolloutMediaSkips Training image prompts skipped because the active sampler context shrank below their length. Written by: grpo.
	RolloutMediaSkips *int `json:"rollout_media_skips,omitempty"`
	// ContextSkippedPrompts Training prompts not sampled because they no longer fit the active sampler. Written by: grpo.
	ContextSkippedPrompts *int `json:"context_skipped_prompts,omitempty"`
	// AttemptedSteps Training batches attempted, including batches that made no update. Written by: grpo.
	AttemptedSteps *int `json:"attempted_steps,omitempty"`
	// OptimizerUpdates Training steps that applied an optimizer update. Written by: grpo.
	OptimizerUpdates *int `json:"optimizer_updates,omitempty"`
	// MediaTokenGroupsSkipped Rollout groups left out of training because a completion generated an image or audio placeholder token. Written by: grpo.
	MediaTokenGroupsSkipped *int `json:"media_token_groups_skipped,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownEvalReportFields = map[string]bool{
	"metric_name":                true,
	"metric_mode":                true,
	"selected_step":              true,
	"best_step":                  true,
	"final_step":                 true,
	"train_records":              true,
	"eval_records":               true,
	"warnings":                   true,
	"eval_loss":                  true,
	"eval_token_accuracy":        true,
	"trained_token_fraction":     true,
	"train_examples":             true,
	"eval_examples":              true,
	"selection_examples":         true,
	"truncated":                  true,
	"preference_accuracy":        true,
	"reward_margin":              true,
	"beta":                       true,
	"train_pairs":                true,
	"eval_pairs":                 true,
	"dropped_records":            true,
	"train_points":               true,
	"eval_points":                true,
	"pointwise_brier":            true,
	"eval_kl":                    true,
	"base_kl":                    true,
	"no_context_kl":              true,
	"kl_reduction":               true,
	"num_tokens":                 true,
	"teacher":                    true,
	"rollout":                    true,
	"candidates":                 true,
	"fallback_model":             true,
	"fallback_quality":           true,
	"routes_any_traffic":         true,
	"pareto_summary":             true,
	"selection_eval_loss":        true,
	"pareto_curve":               true,
	"candidate_breakdown":        true,
	"baselines":                  true,
	"router":                     true,
	"decision":                   true,
	"ece":                        true,
	"heads":                      true,
	"recall_at_1":                true,
	"recall_at_5":                true,
	"recall_at_10":               true,
	"ndcg_at_10":                 true,
	"mrr":                        true,
	"corpus_size":                true,
	"baseline":                   true,
	"eval_reward":                true,
	"eval_pass_at_1":             true,
	"baseline_reward":            true,
	"baseline_pass_at_1":         true,
	"final_train_reward":         true,
	"mean_train_reward":          true,
	"zero_var_skip_rate":         true,
	"mean_completion_tokens":     true,
	"mean_kl_ref":                true,
	"validator":                  true,
	"advantage":                  true,
	"group_size":                 true,
	"kl_coef":                    true,
	"clip_low":                   true,
	"clip_high":                  true,
	"skipped_media_over_context": true,
	"rollout_media_skips":        true,
	"context_skipped_prompts":    true,
	"attempted_steps":            true,
	"optimizer_updates":          true,
	"media_token_groups_skipped": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m EvalReport) MarshalJSON() ([]byte, error) {
	type plain EvalReport
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *EvalReport) UnmarshalJSON(data []byte) error {
	type plain EvalReport
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownEvalReportFields)
	if err != nil {
		return err
	}
	*m = EvalReport(p)
	m.AdditionalProperties = extra
	return nil
}

// EvalReportMetricMode Direction of metric_name: min (lower is better: eval_loss, eval_kl) or max (higher is better: preference_accuracy, mrr, eval_reward). best_step and the pinned best checkpoint follow it.
type EvalReportMetricMode string

// Values of EvalReportMetricMode.
const (
	EvalReportMetricModeMin EvalReportMetricMode = "min"
	EvalReportMetricModeMax EvalReportMetricMode = "max"
)

// EvalReportRollout Written by: distill.
type EvalReportRollout string

// Values of EvalReportRollout.
const (
	EvalReportRolloutOnPolicy  EvalReportRollout = "on_policy"
	EvalReportRolloutOffPolicy EvalReportRollout = "off_policy"
)

// EvalRubricItem is generated from the OpenAPI schema.
type EvalRubricItem struct {
	Name      string                   `json:"name"`
	Kind      EvalRubricItemKind       `json:"kind"`
	Weight    *float64                 `json:"weight,omitempty"`
	Pattern   *string                  `json:"pattern,omitempty"`
	Flags     *string                  `json:"flags,omitempty"`
	Validator *EvalRubricItemValidator `json:"validator,omitempty"`
	Model     *string                  `json:"model,omitempty"`
	Prompt    *string                  `json:"prompt,omitempty"`
	// Runtime Code scorers always run in the SDK process (`local`); the eval waits in `awaiting_scores` until the SDK posts their scores.
	Runtime *EvalRubricItemRuntime `json:"runtime,omitempty"`
}

// EvalRubricItemKind is an enumeration of allowed values.
type EvalRubricItemKind string

// Values of EvalRubricItemKind.
const (
	EvalRubricItemKindRegex     EvalRubricItemKind = "regex"
	EvalRubricItemKindValidator EvalRubricItemKind = "validator"
	EvalRubricItemKindCode      EvalRubricItemKind = "code"
	EvalRubricItemKindJudge     EvalRubricItemKind = "judge"
)

// EvalRubricItemRuntime Code scorers always run in the SDK process (`local`); the eval waits in `awaiting_scores` until the SDK posts their scores.
type EvalRubricItemRuntime string

// Values of EvalRubricItemRuntime.
const (
	EvalRubricItemRuntimeLocal EvalRubricItemRuntime = "local"
)

// EvalRubricItemValidator is an enumeration of allowed values.
type EvalRubricItemValidator string

// Values of EvalRubricItemValidator.
const (
	EvalRubricItemValidatorJSON            EvalRubricItemValidator = "json"
	EvalRubricItemValidatorJSONFenced      EvalRubricItemValidator = "json_fenced"
	EvalRubricItemValidatorNonEmpty        EvalRubricItemValidator = "non_empty"
	EvalRubricItemValidatorExactMatch      EvalRubricItemValidator = "exact_match"
	EvalRubricItemValidatorFinalNumber     EvalRubricItemValidator = "final_number"
	EvalRubricItemValidatorChoice          EvalRubricItemValidator = "choice"
	EvalRubricItemValidatorMathEquivalence EvalRubricItemValidator = "math_equivalence"
	EvalRubricItemValidatorIfeval          EvalRubricItemValidator = "ifeval"
)

// EvalRun is generated from the OpenAPI schema.
type EvalRun struct {
	// ID Eval id (`eval_` and 24 hex characters).
	ID          string     `json:"id"`
	WorkspaceID string     `json:"workspace_id"`
	Name        string     `json:"name"`
	Status      EvalStatus `json:"status"`
	Mode        EvalMode   `json:"mode"`
	// Models The models evaluated: catalog ids, artifacts (`name@version`), models the inference endpoint serves, or policy labels in `env` mode.
	Models []string `json:"models"`
	// Baseline The model the summary compares the others with (`vs_baseline`); null for none.
	Baseline     *string           `json:"baseline"`
	BaselineEval *EvalBaselineRef  `json:"baseline_eval"`
	Env          *EvalEnvConfig    `json:"env"`
	Gate         *EvalGateResult   `json:"gate"`
	TaskSource   EvalRunTaskSource `json:"task_source"`
	Rubric       []EvalRubricItem  `json:"rubric"`
	// Samples Answers generated per task and model.
	Samples int `json:"samples"`
	// Temperature Sampling temperature of the model calls.
	Temperature float64 `json:"temperature"`
	// MaxTokens The most tokens each answer may have.
	MaxTokens int `json:"max_tokens"`
	// PassThreshold Score at or above which a task passes.
	PassThreshold float64 `json:"pass_threshold"`
	// JudgeModels The judge models the rubric calls.
	JudgeModels []string `json:"judge_models"`
	// LocalScorers Code scorers that run in the SDK process; the eval waits in `awaiting_scores` until they post their scores.
	LocalScorers []string           `json:"local_scorers"`
	Progress     EvalRunProgress    `json:"progress"`
	Summary      []EvalModelSummary `json:"summary"`
	// TotalCostUSD Cost of the model and judge calls so far, in USD.
	TotalCostUSD float64 `json:"total_cost_usd"`
	// ScoredDatasetVersion Scoring jobs: the dataset version holding the new scores (the source version when every record was already scored); null until completed.
	ScoredDatasetVersion *int `json:"scored_dataset_version"`
	// Error Why the eval failed; null otherwise.
	Error *string `json:"error"`
	// WaitingReason Reason model calls are delayed, or null. A queued eval waiting for an endpoint's Retry-After interval reports rate_limited until it becomes eligible for another attempt.
	WaitingReason *EvalRunWaitingReason `json:"waiting_reason"`
	// LastOutputAt When the last client output was received in `env` mode; null otherwise.
	LastOutputAt *string `json:"last_output_at"`
	CreatedAt    string  `json:"created_at"`
	UpdatedAt    string  `json:"updated_at"`
	// CompletedAt When the eval reached a final status; null until then.
	CompletedAt *string `json:"completed_at"`
	// ConsoleURL Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
	ConsoleURL *string `json:"console_url,omitempty"`
}

// EvalRunProgress is generated from the OpenAPI schema.
type EvalRunProgress struct {
	TotalOutputs       int `json:"total_outputs"`
	Generated          int `json:"generated"`
	PendingLocalScores int `json:"pending_local_scores"`
}

// EvalRunTaskSource is generated from the OpenAPI schema.
type EvalRunTaskSource struct {
	Kind    EvalRunTaskSourceKind `json:"kind"`
	Dataset string                `json:"dataset"`
	Version int                   `json:"version"`
}

// EvalRunTaskSourceKind is an enumeration of allowed values.
type EvalRunTaskSourceKind string

// Values of EvalRunTaskSourceKind.
const (
	EvalRunTaskSourceKindDataset EvalRunTaskSourceKind = "dataset"
)

// EvalRunWaitingReason is an enumeration of allowed values.
type EvalRunWaitingReason string

// Values of EvalRunWaitingReason.
const (
	EvalRunWaitingReasonCapacityUnavailable  EvalRunWaitingReason = "capacity_unavailable"
	EvalRunWaitingReasonRateLimited          EvalRunWaitingReason = "rate_limited"
	EvalRunWaitingReasonInferenceUnavailable EvalRunWaitingReason = "inference_unavailable"
)

// EvalStatus is an enumeration of allowed values.
type EvalStatus string

// Values of EvalStatus.
const (
	EvalStatusQueued          EvalStatus = "queued"
	EvalStatusRunning         EvalStatus = "running"
	EvalStatusAwaitingOutputs EvalStatus = "awaiting_outputs"
	EvalStatusAwaitingScores  EvalStatus = "awaiting_scores"
	EvalStatusCompleted       EvalStatus = "completed"
	EvalStatusFailed          EvalStatus = "failed"
	EvalStatusCancelled       EvalStatus = "cancelled"
)

// EvalTaskOutcome is generated from the OpenAPI schema.
type EvalTaskOutcome struct {
	TaskID       string        `json:"task_id"`
	Model        string        `json:"model"`
	Score        float64       `json:"score"`
	Passed       bool          `json:"passed"`
	SampleScores []float64     `json:"sample_scores"`
	JudgeModel   *string       `json:"judge_model"`
	Record       DatasetRecord `json:"record"`
}

// EvalTrajectory is generated from the OpenAPI schema.
type EvalTrajectory struct {
	Messages     []map[string]any `json:"messages"`
	Turns        int              `json:"turns"`
	FinishReason string           `json:"finish_reason"`
	Policy       map[string]any   `json:"policy,omitempty"`
	Error        *string          `json:"error,omitempty"`
}

// ExampleMessage is generated from the OpenAPI schema.
type ExampleMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ExportResult is generated from the OpenAPI schema.
type ExportResult struct {
	Type     ExportResultType `json:"type"`
	Artifact Artifact         `json:"artifact"`
}

// ExportResultType is an enumeration of allowed values.
type ExportResultType string

// Values of ExportResultType.
const (
	ExportResultTypeExport ExportResultType = "export"
)

// FilterDatasetRequest is generated from the OpenAPI schema.
type FilterDatasetRequest struct {
	// Scores Conditions on stored scores, `{name: "<op><number>"}` with op one of >=, <=, >, <, ==, != (a bare number means ==). A record without the score does not match.
	Scores map[string]any `json:"scores,omitempty"`
	// Metadata Exact matches on `metadata` fields.
	Metadata map[string]any `json:"metadata,omitempty"`
	// CreatedAfter Records whose `timestamp` is at or after this time (a timestamp with offset, or a UTC date `YYYY-MM-DD`).
	CreatedAfter any `json:"created_after,omitempty"`
	// CreatedBefore Records whose `timestamp` is before this time.
	CreatedBefore any `json:"created_before,omitempty"`
	// IDs Keep only these record ids (what the SDKs send for a filter function they ran locally).
	IDs []string `json:"ids,omitzero"`
	// Sample Keep a deterministic random sample of `size` of the matching records (the same `seed` always picks the same ones).
	Sample *FilterDatasetRequestSample `json:"sample,omitempty"`
	// Version Source version to filter (default: the current version).
	Version *int `json:"version,omitempty"`
	// Name Name of the view. Default: `<dataset>-f-<hash of source, version and filter>`, so the same filter returns the same view.
	Name *string `json:"name,omitempty"`
}

// FilterDatasetRequestSample Keep a deterministic random sample of `size` of the matching records (the same `seed` always picks the same ones).
type FilterDatasetRequestSample struct {
	Size int  `json:"size"`
	Seed *int `json:"seed,omitempty"`
}

// ForwardBackwardRequest is generated from the OpenAPI schema.
type ForwardBackwardRequest struct {
	// Seq This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.
	Seq  int         `json:"seq"`
	Data []Datum     `json:"data"`
	Loss TrainerLoss `json:"loss"`
	// Temperature Divides the (soft-capped) logits before the log-softmax: the log-probs are those of the distribution sampled at this temperature. The RL losses need the sampling temperature here.
	Temperature *float64 `json:"temperature,omitempty"`
}

// ForwardBackwardResult is generated from the OpenAPI schema.
type ForwardBackwardResult struct {
	Type ForwardBackwardResultType `json:"type"`
	// Loss `scale * loss_sum`.
	Loss float64 `json:"loss"`
	// LossSum `sum(w * term)` before scale.
	LossSum float64 `json:"loss_sum"`
	// WeightSum `sum(w)`: the weights (or coefficients) the loss read.
	WeightSum float64            `json:"weight_sum"`
	Metrics   TrainerLossMetrics `json:"metrics"`
}

// ForwardBackwardResultType is an enumeration of allowed values.
type ForwardBackwardResultType string

// Values of ForwardBackwardResultType.
const (
	ForwardBackwardResultTypeForwardBackward ForwardBackwardResultType = "forward_backward"
)

// ForwardRequest is generated from the OpenAPI schema.
type ForwardRequest struct {
	// Seq This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.
	Seq  int     `json:"seq"`
	Data []Datum `json:"data"`
	// Weights current: the trained adapter; base: the base model (the LoRA disabled in place); initial: the adapter the trainer started from (a from_artifact's; a fresh LoRA's is the base); `snapshot:<seq>`: a live snapshot's frozen weights (exact PPO ratios against the weights that sampled). Reference log-probs without a second model.
	Weights *string `json:"weights,omitempty"`
	// Temperature Divides the (soft-capped) logits before the log-softmax: the log-probs are those of the distribution sampled at this temperature. The RL losses need the sampling temperature here.
	Temperature *float64 `json:"temperature,omitempty"`
}

// ForwardResult `logprobs`: per datum, float32 length T, the log-prob of `tokens[i]` given `tokens[:i]` (`[0]` is 0). The loss fields and metrics are cross_entropy over the weights when every datum has them, else null.
type ForwardResult struct {
	Type       ForwardResultType   `json:"type"`
	Embeddings [][]float64         `json:"embeddings,omitzero"`
	Logprobs   []Tensor            `json:"logprobs"`
	Loss       *float64            `json:"loss"`
	LossSum    *float64            `json:"loss_sum"`
	WeightSum  *float64            `json:"weight_sum"`
	Metrics    *TrainerLossMetrics `json:"metrics"`
}

// ForwardResultType is an enumeration of allowed values.
type ForwardResultType string

// Values of ForwardResultType.
const (
	ForwardResultTypeForward ForwardResultType = "forward"
)

// GPUInfo is generated from the OpenAPI schema.
type GPUInfo struct {
	Name     string  `json:"name"`
	MemoryGb float64 `json:"memory_gb"`
}

// GetEnvironmentParams holds the query and header parameters of GetEnvironment.
type GetEnvironmentParams struct {
	// IncludeBundleURL When true, include a short-lived presigned S3 download URL (`bundle_url`) for the `.tar.gz` bundle.
	IncludeBundleURL *bool
}

// GetTrainerOpParams holds the query and header parameters of GetTrainerOp.
type GetTrainerOpParams struct {
	// Wait Seconds to wait for the op to finish (long-poll, at most 30); it answers as soon as it is done or failed.
	Wait *float64
}

// GetUsageSummaryParams holds the query and header parameters of GetUsageSummary.
type GetUsageSummaryParams struct {
	// From Start of the period (inclusive): YYYY-MM-DD (UTC) or an ISO 8601 timestamp.
	From *string
	// To End of the period: a date YYYY-MM-DD covers that whole UTC day; a timestamp is exclusive.
	To      *string
	GroupBy *GetUsageSummaryParamsGroupBy
}

// GetUsageSummaryParamsGroupBy is an enumeration of allowed values.
type GetUsageSummaryParamsGroupBy string

// Values of GetUsageSummaryParamsGroupBy.
const (
	GetUsageSummaryParamsGroupByDay    GetUsageSummaryParamsGroupBy = "day"
	GetUsageSummaryParamsGroupByWeek   GetUsageSummaryParamsGroupBy = "week"
	GetUsageSummaryParamsGroupByMonth  GetUsageSummaryParamsGroupBy = "month"
	GetUsageSummaryParamsGroupByModel  GetUsageSummaryParamsGroupBy = "model"
	GetUsageSummaryParamsGroupByRecipe GetUsageSummaryParamsGroupBy = "recipe"
	GetUsageSummaryParamsGroupByKind   GetUsageSummaryParamsGroupBy = "kind"
)

// HFColumnMapping is generated from the OpenAPI schema.
type HFColumnMapping struct {
	Messages *string `json:"messages,omitempty"`
	// System System prompt column; prepended to messages or combined with prompt/completion into messages.
	System     *string `json:"system,omitempty"`
	Prompt     *string `json:"prompt,omitempty"`
	Completion *string `json:"completion,omitempty"`
	// Input Alpaca-style secondary input (appended to prompt when both are strings, or mapped to prompt/record input).
	Input *string `json:"input,omitempty"`
	// Output Output column (mapped to completion unless completion is also set, or preserved as structured record output).
	Output         *string `json:"output,omitempty"`
	Chosen         *string `json:"chosen,omitempty"`
	Rejected       *string `json:"rejected,omitempty"`
	Answer         *string `json:"answer,omitempty"`
	ExpectedOutput *string `json:"expected_output,omitempty"`
	Tools          *string `json:"tools,omitempty"`
	Query          *string `json:"query,omitempty"`
	Positive       *string `json:"positive,omitempty"`
	Negatives      *string `json:"negatives,omitempty"`
	Scores         *string `json:"scores,omitempty"`
	// Label Numeric or boolean label column mapped into scores.label when scores is not explicitly set.
	Label     *string `json:"label,omitempty"`
	ID        *string `json:"id,omitempty"`
	GroupID   *string `json:"group_id,omitempty"`
	SessionID *string `json:"session_id,omitempty"`
}

// ImportJob is generated from the OpenAPI schema.
type ImportJob struct {
	// ID Import job id (`imp_` and 24 hex characters).
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	// Dataset The dataset the records go into.
	Dataset string       `json:"dataset"`
	Status  ImportStatus `json:"status"`
	// Source Where the records come from: an upload, a Hugging Face dataset, a benchmark, or a source sync.
	Source map[string]any `json:"source"`
	// Connector The parser requested for the records (`auto` detects it from the file).
	Connector ImportJobConnector `json:"connector"`
	// Attempt Attempts started so far.
	Attempt int `json:"attempt"`
	// ImportedCount Records this import added to the dataset (score updates for existing records add none).
	ImportedCount int                   `json:"imported_count"`
	Sync          *SourceSyncStats      `json:"sync,omitempty"`
	SyncRequest   *SourceSyncInvocation `json:"sync_request,omitempty"`
	// DroppedCount Rows that couldn't be imported; `drop_reasons` says why.
	DroppedCount int `json:"dropped_count"`
	// DetectedScores Score names found on the imported records.
	DetectedScores []string `json:"detected_scores"`
	// DropReasons Why rows were dropped, one line per row (`line 12: invalid JSON`), capped at 100 entries. A JSONL record (one line) over 256 MiB is dropped.
	DropReasons []string `json:"drop_reasons"`
	// DatasetVersion The dataset version this import produced; null until then.
	DatasetVersion *int `json:"dataset_version"`
	// Error Why the import failed; null otherwise.
	Error     *string `json:"error"`
	CreatedAt string  `json:"created_at"`
	UpdatedAt string  `json:"updated_at"`
}

// ImportJobConnector The parser requested for the records (`auto` detects it from the file).
type ImportJobConnector string

// Values of ImportJobConnector.
const (
	ImportJobConnectorAuto             ImportJobConnector = "auto"
	ImportJobConnectorGradTrajectories ImportJobConnector = "grad_trajectories"
	ImportJobConnectorOpenaiChat       ImportJobConnector = "openai_chat"
	ImportJobConnectorGradiated        ImportJobConnector = "gradiated"
	ImportJobConnectorOTEL             ImportJobConnector = "otel"
	ImportJobConnectorLangfuse         ImportJobConnector = "langfuse"
	ImportJobConnectorPosthog          ImportJobConnector = "posthog"
	ImportJobConnectorBraintrust       ImportJobConnector = "braintrust"
	ImportJobConnectorLangsmith        ImportJobConnector = "langsmith"
)

// ImportSource is a union of object shapes; set the fields of exactly one variant.
type ImportSource struct {
	Kind     ImportSourceKind    `json:"kind"`
	UploadID *string             `json:"upload_id,omitempty"`
	Format   *ImportSourceFormat `json:"format,omitempty"`
	Repo     *string             `json:"repo,omitempty"`
	Split    *string             `json:"split,omitempty"`
	Config   *string             `json:"config,omitempty"`
	Revision *string             `json:"revision,omitempty"`
	Columns  *HFColumnMapping    `json:"columns,omitempty"`
	// MetadataColumns Map of metadata key to Hugging Face column name (or dotted nested path) to preserve in each record's `metadata` object.
	MetadataColumns map[string]string `json:"metadata_columns,omitempty"`
	// KeepExtraMetadata Preserve all unmapped Hugging Face columns in each record's `metadata` object.
	KeepExtraMetadata *bool `json:"keep_extra_metadata,omitempty"`
	Limit             *int  `json:"limit,omitempty"`
	// Integration A huggingface integration whose token reads gated or private datasets. Default: the workspace's only huggingface integration; with none, public access.
	Integration *string                `json:"integration,omitempty"`
	Benchmark   *ImportSourceBenchmark `json:"benchmark,omitempty"`
}

// ImportSourceBenchmark is an enumeration of allowed values.
type ImportSourceBenchmark string

// Values of ImportSourceBenchmark.
const (
	ImportSourceBenchmarkGsm8k         ImportSourceBenchmark = "gsm8k"
	ImportSourceBenchmarkMmlu          ImportSourceBenchmark = "mmlu"
	ImportSourceBenchmarkMmluPro       ImportSourceBenchmark = "mmlu_pro"
	ImportSourceBenchmarkArcChallenge  ImportSourceBenchmark = "arc_challenge"
	ImportSourceBenchmarkArcEasy       ImportSourceBenchmark = "arc_easy"
	ImportSourceBenchmarkHellaswag     ImportSourceBenchmark = "hellaswag"
	ImportSourceBenchmarkWinogrande    ImportSourceBenchmark = "winogrande"
	ImportSourceBenchmarkTruthfulqaMc1 ImportSourceBenchmark = "truthfulqa_mc1"
	ImportSourceBenchmarkBoolq         ImportSourceBenchmark = "boolq"
	ImportSourceBenchmarkOpenbookqa    ImportSourceBenchmark = "openbookqa"
	ImportSourceBenchmarkCommonsenseQa ImportSourceBenchmark = "commonsense_qa"
	ImportSourceBenchmarkMath500       ImportSourceBenchmark = "math500"
	ImportSourceBenchmarkAime24        ImportSourceBenchmark = "aime24"
	ImportSourceBenchmarkAime25        ImportSourceBenchmark = "aime25"
	ImportSourceBenchmarkIfeval        ImportSourceBenchmark = "ifeval"
)

// ImportSourceFormat is an enumeration of allowed values.
type ImportSourceFormat string

// Values of ImportSourceFormat.
const (
	ImportSourceFormatAuto    ImportSourceFormat = "auto"
	ImportSourceFormatJsonl   ImportSourceFormat = "jsonl"
	ImportSourceFormatJSON    ImportSourceFormat = "json"
	ImportSourceFormatParquet ImportSourceFormat = "parquet"
)

// ImportSourceKind is an enumeration of allowed values.
type ImportSourceKind string

// Values of ImportSourceKind.
const (
	ImportSourceKindUpload    ImportSourceKind = "upload"
	ImportSourceKindHF        ImportSourceKind = "hf"
	ImportSourceKindBenchmark ImportSourceKind = "benchmark"
)

// ImportStatus is an enumeration of allowed values.
type ImportStatus string

// Values of ImportStatus.
const (
	ImportStatusQueued    ImportStatus = "queued"
	ImportStatusRunning   ImportStatus = "running"
	ImportStatusCompleted ImportStatus = "completed"
	ImportStatusFailed    ImportStatus = "failed"
)

// ImportableArtifactFormat is an enumeration of allowed values.
type ImportableArtifactFormat string

// Values of ImportableArtifactFormat.
const (
	ImportableArtifactFormatPeftLora           ImportableArtifactFormat = "peft_lora"
	ImportableArtifactFormatMergedSafetensors  ImportableArtifactFormat = "merged_safetensors"
	ImportableArtifactFormatCartridge          ImportableArtifactFormat = "cartridge"
	ImportableArtifactFormatEncoderSafetensors ImportableArtifactFormat = "encoder_safetensors"
	ImportableArtifactFormatRouterBundle       ImportableArtifactFormat = "router_bundle"
	ImportableArtifactFormatDecisionBundle     ImportableArtifactFormat = "decision_bundle"
	ImportableArtifactFormatRewardBundle       ImportableArtifactFormat = "reward_bundle"
)

// ImportanceSamplingLoss `scale * sum(w * -(r * A))` with `r = exp(logprob - sampling_logprob)`: the off-policy policy gradient. Reads token datums' `weights`, `sampling_logprobs` and `advantages`; send `temperature` equal to the sampling temperature.
type ImportanceSamplingLoss struct {
	Type ImportanceSamplingLossType `json:"type"`
	// Scale Default `1 / sum(weights)` of this call.
	Scale *float64 `json:"scale,omitempty"`
}

// ImportanceSamplingLossType is an enumeration of allowed values.
type ImportanceSamplingLossType string

// Values of ImportanceSamplingLossType.
const (
	ImportanceSamplingLossTypeImportanceSampling ImportanceSamplingLossType = "importance_sampling"
)

// InfoNceLoss is generated from the OpenAPI schema.
type InfoNceLoss struct {
	Type InfoNceLossType `json:"type"`
	Temp float64         `json:"temp"`
}

// InfoNceLossType is an enumeration of allowed values.
type InfoNceLossType string

// Values of InfoNceLossType.
const (
	InfoNceLossTypeInfonce InfoNceLossType = "infonce"
)

// Integration A connection to a provider (Langfuse, Hugging Face, W&B, ...), used by sources, HF imports and training loggers. Its credentials are write-only.
type Integration struct {
	// ID Opaque id: `int_…` on a self-hosted server, a UUID on Gradiated Cloud. Never parse it.
	ID          string              `json:"id"`
	WorkspaceID string              `json:"workspace_id"`
	Name        string              `json:"name"`
	Provider    IntegrationProvider `json:"provider"`
	// Host Where its credentials go: the provider's base URL.
	Host   string            `json:"host"`
	Status IntegrationStatus `json:"status"`
	// LastError Why the last connection test failed (null otherwise).
	LastError *string `json:"last_error"`
	// LastCheckedAt When the connection was last tested.
	LastCheckedAt *string          `json:"last_checked_at"`
	UsedBy        IntegrationUsage `json:"used_by"`
	CreatedAt     string           `json:"created_at"`
	UpdatedAt     string           `json:"updated_at"`
}

// IntegrationCredentials Write-only: stored encrypted and never returned. Each provider takes its own fields: langfuse `public_key` + `secret_key`; langsmith, braintrust and wandb `api_key`; posthog `personal_api_key`; huggingface `token`; mlflow `token` (optional). Any other field is 422 integration_credentials_invalid.
type IntegrationCredentials struct {
	// PublicKey Langfuse public key (`pk-lf-...`).
	PublicKey *string `json:"public_key,omitempty"`
	// SecretKey Langfuse secret key (`sk-lf-...`).
	SecretKey *string `json:"secret_key,omitempty"`
	// APIKey LangSmith, Braintrust or W&B API key.
	APIKey *string `json:"api_key,omitempty"`
	// PersonalAPIKey PostHog personal API key (`phx_...`).
	PersonalAPIKey *string `json:"personal_api_key,omitempty"`
	// Token Hugging Face access token; MLflow tracking-server bearer token (optional).
	Token *string `json:"token,omitempty"`
}

// IntegrationProvider is an enumeration of allowed values.
type IntegrationProvider string

// Values of IntegrationProvider.
const (
	IntegrationProviderLangfuse    IntegrationProvider = "langfuse"
	IntegrationProviderLangsmith   IntegrationProvider = "langsmith"
	IntegrationProviderBraintrust  IntegrationProvider = "braintrust"
	IntegrationProviderPosthog     IntegrationProvider = "posthog"
	IntegrationProviderHuggingface IntegrationProvider = "huggingface"
	IntegrationProviderWandb       IntegrationProvider = "wandb"
	IntegrationProviderMlflow      IntegrationProvider = "mlflow"
)

// IntegrationStatus `pending`: not verified yet (created or changed since its last connection test). `active`: the last connection test passed. `failing`: it failed (`last_error` says why).
type IntegrationStatus string

// Values of IntegrationStatus.
const (
	IntegrationStatusPending IntegrationStatus = "pending"
	IntegrationStatusActive  IntegrationStatus = "active"
	IntegrationStatusFailing IntegrationStatus = "failing"
)

// IntegrationUsage is generated from the OpenAPI schema.
type IntegrationUsage struct {
	// Count Everything that uses the integration: sources, plus imports and runs that have not finished. At most 100 of each kind are listed.
	Count int `json:"count"`
	// Sources Sources syncing through it.
	Sources []IntegrationUsageSourcesItem `json:"sources"`
	// Imports Queued or running HF imports.
	Imports []IntegrationUsageImportsItem `json:"imports"`
	// Runs Queued or running runs logging through it.
	Runs []IntegrationUsageRunsItem `json:"runs"`
}

// IntegrationUsageImportsItem is generated from the OpenAPI schema.
type IntegrationUsageImportsItem struct {
	ID string `json:"id"`
}

// IntegrationUsageRunsItem is generated from the OpenAPI schema.
type IntegrationUsageRunsItem struct {
	ID   string `json:"id"`
	Name string `json:"name"`
}

// IntegrationUsageSourcesItem is generated from the OpenAPI schema.
type IntegrationUsageSourcesItem struct {
	ID      string `json:"id"`
	Dataset string `json:"dataset"`
}

// InterruptionReason Why an attempt ended without a result: lease_lost (the worker was lost: it stopped heartbeating after a crash, kill or network failure), compute_reclaimed (the GPU was reclaimed; the worker saved a checkpoint when it had time and handed the run back), worker_error (the worker hit an unexpected error and handed the run back), oom (CUDA out of memory).
type InterruptionReason string

// Values of InterruptionReason.
const (
	InterruptionReasonLeaseLost        InterruptionReason = "lease_lost"
	InterruptionReasonComputeReclaimed InterruptionReason = "compute_reclaimed"
	InterruptionReasonWorkerError      InterruptionReason = "worker_error"
	InterruptionReasonOom              InterruptionReason = "oom"
)

// KLAnchorLoss KL-anchored SFT/retain loss (`scale * sum(w * (-lp + beta * kl(lp, ref_lp)))`) on datums carrying `weights` and `ref_logprobs`, with `mode='k3'` (Schulman non-negative `exp(ref - lp) - (ref - lp) - 1`) or `mode='mse'` (`(lp - ref)^2`).
type KLAnchorLoss struct {
	Type KLAnchorLossType `json:"type"`
	// Scale Default `1 / sum(weights)` of this call.
	Scale *float64          `json:"scale,omitempty"`
	Beta  *float64          `json:"beta,omitempty"`
	Mode  *KLAnchorLossMode `json:"mode,omitempty"`
}

// KLAnchorLossMode is an enumeration of allowed values.
type KLAnchorLossMode string

// Values of KLAnchorLossMode.
const (
	KLAnchorLossModeK3  KLAnchorLossMode = "k3"
	KLAnchorLossModeMse KLAnchorLossMode = "mse"
)

// KLAnchorLossType is an enumeration of allowed values.
type KLAnchorLossType string

// Values of KLAnchorLossType.
const (
	KLAnchorLossTypeKLAnchor KLAnchorLossType = "kl_anchor"
)

// KtoLoss Kahneman-Tversky Optimization on unpaired single datums carrying `weights`, `ref_logprobs`, and binary desirability in `advantages` (`+1` desirable / `-1` undesirable) with batch-wide KL baseline `z_ref`.
type KtoLoss struct {
	Type KtoLossType `json:"type"`
	// Scale Default `1 / num_active_datums` of this call.
	Scale             *float64 `json:"scale,omitempty"`
	Beta              *float64 `json:"beta,omitempty"`
	DesirableWeight   *float64 `json:"desirable_weight,omitempty"`
	UndesirableWeight *float64 `json:"undesirable_weight,omitempty"`
}

// KtoLossType is an enumeration of allowed values.
type KtoLossType string

// Values of KtoLossType.
const (
	KtoLossTypeKto KtoLossType = "kto"
)

// LinearLoss `scale * sum(coefficients * logprobs)` over token datums' `coefficients`: exact for any loss of the tokens' log-probs (not of entropy or other vocabulary-wide outputs).
type LinearLoss struct {
	Type LinearLossType `json:"type"`
	// Scale Multiplies `sum(coefficients * logprobs)` (default 1).
	Scale *float64 `json:"scale,omitempty"`
}

// LinearLossType is an enumeration of allowed values.
type LinearLossType string

// Values of LinearLossType.
const (
	LinearLossTypeLinear LinearLossType = "linear"
)

// ListAPIKeysParams holds the query and header parameters of ListAPIKeys.
type ListAPIKeysParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
}

// ListAPIKeysResponse is generated from the OpenAPI schema.
type ListAPIKeysResponse struct {
	Data []APIKey `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListArtifactImportsParams holds the query and header parameters of ListArtifactImports.
type ListArtifactImportsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	// Status Only these statuses, comma-separated: queued, running, completed, failed.
	Status *string
}

// ListArtifactImportsResponse is generated from the OpenAPI schema.
type ListArtifactImportsResponse struct {
	Data []ArtifactImport `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListArtifactsParams holds the query and header parameters of ListArtifacts.
type ListArtifactsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	Name   *string
	// Q Only items whose name contains this text (any case), or whose id is exactly this.
	Q *string
}

// ListArtifactsResponse is generated from the OpenAPI schema.
type ListArtifactsResponse struct {
	Data []Artifact `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListBaseModelsResponse is generated from the OpenAPI schema.
type ListBaseModelsResponse struct {
	Data []TrainableModel `json:"data"`
}

// ListDatasetRecordsParams holds the query and header parameters of ListDatasetRecords.
type ListDatasetRecordsParams struct {
	Version *int
	// Limit Page size (default 100). Values above 1000 are clamped to 1000.
	Limit  *int
	Cursor *string
	// ID Return just this exact record ID from the selected version.
	ID *string
	// IncludeRaw Include original provider objects when present.
	IncludeRaw *bool
}

// ListDatasetVersionsParams holds the query and header parameters of ListDatasetVersions.
type ListDatasetVersionsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
}

// ListDatasetVersionsResponse is generated from the OpenAPI schema.
type ListDatasetVersionsResponse struct {
	Data []DatasetVersionSummary `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListDatasetsParams holds the query and header parameters of ListDatasets.
type ListDatasetsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	// Q Only items whose name contains this text (any case), or whose id is exactly this.
	Q *string
}

// ListDatasetsResponse is generated from the OpenAPI schema.
type ListDatasetsResponse struct {
	Data []Dataset `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListEnvironmentsParams holds the query and header parameters of ListEnvironments.
type ListEnvironmentsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	Name   *string
	// Q Only items whose name contains this text (any case), or whose id is exactly this.
	Q *string
}

// ListEnvironmentsResponse is generated from the OpenAPI schema.
type ListEnvironmentsResponse struct {
	Data []Environment `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListEvalFailuresParams holds the query and header parameters of ListEvalFailures.
type ListEvalFailuresParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit     *int
	Cursor    *string
	Model     *string
	Threshold *float64
}

// ListEvalFailuresResponse is generated from the OpenAPI schema.
type ListEvalFailuresResponse struct {
	EvalID string            `json:"eval_id"`
	Data   []EvalTaskOutcome `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListEvalOutputsParams holds the query and header parameters of ListEvalOutputs.
type ListEvalOutputsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit         *int
	Cursor        *string
	Model         *string
	MissingScorer *string
	Fields        *ListEvalOutputsParamsFields
}

// ListEvalOutputsParamsFields is an enumeration of allowed values.
type ListEvalOutputsParamsFields string

// Values of ListEvalOutputsParamsFields.
const (
	ListEvalOutputsParamsFieldsKey ListEvalOutputsParamsFields = "key"
)

// ListEvalOutputsResponse is generated from the OpenAPI schema.
type ListEvalOutputsResponse struct {
	Data []EvalOutput `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListEvalResultsParams holds the query and header parameters of ListEvalResults.
type ListEvalResultsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	Model  *string
}

// ListEvalResultsResponse is generated from the OpenAPI schema.
type ListEvalResultsResponse struct {
	Data []EvalTaskOutcome `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListEvalsParams holds the query and header parameters of ListEvals.
type ListEvalsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	// Status Only these statuses, comma-separated: queued, running, awaiting_outputs, awaiting_scores, completed, failed, cancelled.
	Status *string
	// Q Only items whose name contains this text (any case), or whose id is exactly this.
	Q *string
}

// ListEvalsResponse is generated from the OpenAPI schema.
type ListEvalsResponse struct {
	Data []EvalRun `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListImportsParams holds the query and header parameters of ListImports.
type ListImportsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	// Status Only these statuses, comma-separated: queued, running, completed, failed.
	Status *string
	// Dataset Only imports into this dataset.
	Dataset *string
}

// ListImportsResponse is generated from the OpenAPI schema.
type ListImportsResponse struct {
	Data []ImportJob `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListIntegrationsParams holds the query and header parameters of ListIntegrations.
type ListIntegrationsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit    *int
	Cursor   *string
	Provider *ListIntegrationsParamsProvider
}

// ListIntegrationsParamsProvider is an enumeration of allowed values.
type ListIntegrationsParamsProvider string

// Values of ListIntegrationsParamsProvider.
const (
	ListIntegrationsParamsProviderLangfuse    ListIntegrationsParamsProvider = "langfuse"
	ListIntegrationsParamsProviderLangsmith   ListIntegrationsParamsProvider = "langsmith"
	ListIntegrationsParamsProviderBraintrust  ListIntegrationsParamsProvider = "braintrust"
	ListIntegrationsParamsProviderPosthog     ListIntegrationsParamsProvider = "posthog"
	ListIntegrationsParamsProviderHuggingface ListIntegrationsParamsProvider = "huggingface"
	ListIntegrationsParamsProviderWandb       ListIntegrationsParamsProvider = "wandb"
	ListIntegrationsParamsProviderMlflow      ListIntegrationsParamsProvider = "mlflow"
)

// ListIntegrationsResponse is generated from the OpenAPI schema.
type ListIntegrationsResponse struct {
	Data []Integration `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListProjectsParams holds the query and header parameters of ListProjects.
type ListProjectsParams struct {
	// Name Match this exact project slug in the workspace. Legacy names that are not slugs match no projects.
	Name *string
}

// ListRunCheckpointsParams holds the query and header parameters of ListRunCheckpoints.
type ListRunCheckpointsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
}

// ListRunCheckpointsResponse is generated from the OpenAPI schema.
type ListRunCheckpointsResponse struct {
	Data []Checkpoint `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListRunEventsParams holds the query and header parameters of ListRunEvents.
type ListRunEventsParams struct {
	Cursor *string
	// Limit Page size (default 1000). Values above 5000 are clamped to 5000.
	Limit *int
}

// ListRunExamplesParams holds the query and header parameters of ListRunExamples.
type ListRunExamplesParams struct {
	Limit  *int
	Cursor *string
	// Fold Only the tuning (selection) or final evaluation (report) fold.
	Fold *ListRunExamplesParamsFold
	// ExampleID Only the example with this exact ID from a previous page.
	ExampleID *string
	// Q Case-insensitive text in a message or the record id.
	Q *string
	// Filter Router: disagree (the pick isn't the oracle's), cheap (not sent to the fallback), strong (sent to the fallback), quality_lost. Decision: wrong, low_confidence (confidence below 0.6); with `question`, only that question's answer counts.
	Filter *ListRunExamplesParamsFilter
	// Pick Router runs: only examples the router sent to this model. Combines with `filter`.
	Pick *string
	// Question Decision runs: only examples answering this question.
	Question *string
	// Class With `question`: only examples whose label is this option.
	Class *string
}

// ListRunExamplesParamsFilter Router: disagree (the pick isn't the oracle's), cheap (not sent to the fallback), strong (sent to the fallback), quality_lost. Decision: wrong, low_confidence (confidence below 0.6); with `question`, only that question's answer counts.
type ListRunExamplesParamsFilter string

// Values of ListRunExamplesParamsFilter.
const (
	ListRunExamplesParamsFilterDisagree      ListRunExamplesParamsFilter = "disagree"
	ListRunExamplesParamsFilterCheap         ListRunExamplesParamsFilter = "cheap"
	ListRunExamplesParamsFilterStrong        ListRunExamplesParamsFilter = "strong"
	ListRunExamplesParamsFilterQualityLost   ListRunExamplesParamsFilter = "quality_lost"
	ListRunExamplesParamsFilterWrong         ListRunExamplesParamsFilter = "wrong"
	ListRunExamplesParamsFilterLowConfidence ListRunExamplesParamsFilter = "low_confidence"
	ListRunExamplesParamsFilterImproved      ListRunExamplesParamsFilter = "improved"
	ListRunExamplesParamsFilterRegressed     ListRunExamplesParamsFilter = "regressed"
	ListRunExamplesParamsFilterUnchanged     ListRunExamplesParamsFilter = "unchanged"
)

// ListRunExamplesParamsFold Only the tuning (selection) or final evaluation (report) fold.
type ListRunExamplesParamsFold string

// Values of ListRunExamplesParamsFold.
const (
	ListRunExamplesParamsFoldSelection ListRunExamplesParamsFold = "selection"
	ListRunExamplesParamsFoldReport    ListRunExamplesParamsFold = "report"
)

// ListRunMetricsParams holds the query and header parameters of ListRunMetrics.
type ListRunMetricsParams struct {
	Cursor    *string
	AfterStep *int
	// Limit Page size (default 1000). Values above 5000 are clamped to 5000.
	Limit *int
	// MaxPoints Return the whole curve after `cursor` as one page, thinned to at most this many points spaced evenly from the newest (plus as many eval points, thinned the same way). Points a resumed attempt replayed are left out, so steps only increase. `limit` is ignored and `next_cursor` is null. Compare runs or draw a long run without paging every point.
	MaxPoints *int
}

// ListRunsParams holds the query and header parameters of ListRuns.
type ListRunsParams struct {
	// ProjectID Restrict results to this project ID before pagination.
	ProjectID *string
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	// Status Only these statuses, comma-separated: queued, running, completed, failed, cancelled, stopped_budget, stopped_balance.
	Status *string
	// Q Only items whose name contains this text (any case), or whose id is exactly this.
	Q *string
}

// ListRunsResponse is generated from the OpenAPI schema.
type ListRunsResponse struct {
	Data []Run `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListSourcesParams holds the query and header parameters of ListSources.
type ListSourcesParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit   *int
	Cursor  *string
	Dataset *string
}

// ListSourcesResponse is generated from the OpenAPI schema.
type ListSourcesResponse struct {
	Data []Source `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListTrainerOpsParams holds the query and header parameters of ListTrainerOps.
type ListTrainerOpsParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	// AfterSeq Only finished ops after this seq, ascending; with `wait`, answers once the first is done (one long-poll resolves every future).
	AfterSeq *int
	// Wait Seconds to wait for the op to finish (long-poll, at most 30); it answers as soon as it is done or failed.
	Wait *float64
}

// ListTrainerOpsResponse is generated from the OpenAPI schema.
type ListTrainerOpsResponse struct {
	Data []TrainerOp `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListTrainerSessionTrajectoriesParams holds the query and header parameters of ListTrainerSessionTrajectories.
type ListTrainerSessionTrajectoriesParams struct {
	Session *string
}

// ListTrainerSnapshotsResponse is generated from the OpenAPI schema.
type ListTrainerSnapshotsResponse struct {
	Data []Snapshot `json:"data"`
}

// ListTrainersParams holds the query and header parameters of ListTrainers.
type ListTrainersParams struct {
	// ProjectID Restrict results to this project ID before pagination.
	ProjectID *string
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	// Q Only items whose name contains this text (any case), or whose id is exactly this.
	Q *string
}

// ListTrainersResponse is generated from the OpenAPI schema.
type ListTrainersResponse struct {
	Data []Trainer `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// ListUsageParams holds the query and header parameters of ListUsage.
type ListUsageParams struct {
	// Limit Page size (default 50). Values above 200 are clamped to 200.
	Limit  *int
	Cursor *string
	// From Start of the period (inclusive): YYYY-MM-DD (UTC) or an ISO 8601 timestamp.
	From *string
	// To End of the period: a date YYYY-MM-DD covers that whole UTC day; a timestamp is exclusive.
	To *string
	// RunID Only usage billed for this run (its training and the evals it started: labeling, teacher answers, checkpoint evals) or trainer (`trn_...`).
	RunID  *string
	EvalID *string
	Kind   *ListUsageParamsKind
}

// ListUsageParamsKind is an enumeration of allowed values.
type ListUsageParamsKind string

// Values of ListUsageParamsKind.
const (
	ListUsageParamsKindTraining ListUsageParamsKind = "training"
	ListUsageParamsKindTrainer  ListUsageParamsKind = "trainer"
	ListUsageParamsKindEval     ListUsageParamsKind = "eval"
	ListUsageParamsKindScoring  ListUsageParamsKind = "scoring"
	ListUsageParamsKindLabeling ListUsageParamsKind = "labeling"
	ListUsageParamsKindTeacher  ListUsageParamsKind = "teacher"
)

// ListUsageResponse is generated from the OpenAPI schema.
type ListUsageResponse struct {
	Data []UsageRecord `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// LogEvent is generated from the OpenAPI schema.
type LogEvent struct {
	Type  LogEventType `json:"type"`
	RunID string       `json:"run_id"`
	// Seq Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq.
	Seq       int    `json:"seq"`
	Attempt   int    `json:"attempt"`
	Timestamp string `json:"timestamp"`
	Step      *int   `json:"step"`
	Message   string `json:"message"`
}

// LogEventType is an enumeration of allowed values.
type LogEventType string

// Values of LogEventType.
const (
	LogEventTypeLog LogEventType = "log"
)

// LogTrainerMetricsRequest is generated from the OpenAPI schema.
type LogTrainerMetricsRequest struct {
	Step      int                `json:"step"`
	Metrics   map[string]float64 `json:"metrics"`
	Timestamp *string            `json:"timestamp,omitempty"`
}

// LoggerSpec is a union of object shapes; set the fields of exactly one variant.
type LoggerSpec struct {
	Kind    LoggerSpecKind `json:"kind"`
	Project *string        `json:"project,omitempty"`
	Entity  *string        `json:"entity,omitempty"`
	// Integration The wandb integration (API key and host). Default: the workspace's only wandb integration.
	Integration *string `json:"integration,omitempty"`
	// RunName Tracker run name (default: the grad run name).
	RunName    *string `json:"run_name,omitempty"`
	Experiment *string `json:"experiment,omitempty"`
}

// LoggerSpecKind is an enumeration of allowed values.
type LoggerSpecKind string

// Values of LoggerSpecKind.
const (
	LoggerSpecKindWandb  LoggerSpecKind = "wandb"
	LoggerSpecKindMlflow LoggerSpecKind = "mlflow"
)

// LossSpec is a union of object shapes; set the fields of exactly one variant.
type LossSpec struct {
	Kind      LossSpecKind       `json:"kind"`
	Reduction *LossSpecReduction `json:"reduction,omitempty"`
	Beta      *float64           `json:"beta,omitempty"`
	Temp      *float64           `json:"temp,omitempty"`
	TopK      *int               `json:"top_k,omitempty"`
	ClipLow   *float64           `json:"clip_low,omitempty"`
	ClipHigh  *float64           `json:"clip_high,omitempty"`
}

// LossSpecKind is an enumeration of allowed values.
type LossSpecKind string

// Values of LossSpecKind.
const (
	LossSpecKindCrossEntropy  LossSpecKind = "cross_entropy"
	LossSpecKindDpo           LossSpecKind = "dpo"
	LossSpecKindInfonce       LossSpecKind = "infonce"
	LossSpecKindTopKKLDistill LossSpecKind = "top_k_kl_distill"
	LossSpecKindGrpo          LossSpecKind = "grpo"
)

// LossSpecReduction is an enumeration of allowed values.
type LossSpecReduction string

// Values of LossSpecReduction.
const (
	LossSpecReductionPerExample LossSpecReduction = "per_example"
	LossSpecReductionPerToken   LossSpecReduction = "per_token"
)

// MediaItem Inline base64-encoded (`data`) or uploaded (`media_id`) image (`image/png`, `image/jpeg`, `image/webp`) or WAV audio (`audio/wav`) payload aligned with expanded media placeholder tokens in `tokens`.
type MediaItem struct {
	Kind MediaItemKind `json:"kind"`
	Mime MediaItemMime `json:"mime"`
	Data *string       `json:"data,omitempty"`
	// MediaID Content-addressed media upload id (`med_...` from `POST /v1/media`); mutually exclusive with `data`.
	MediaID *string `json:"media_id,omitempty"`
}

// MediaItemKind is an enumeration of allowed values.
type MediaItemKind string

// Values of MediaItemKind.
const (
	MediaItemKindImage MediaItemKind = "image"
	MediaItemKindAudio MediaItemKind = "audio"
)

// MediaItemMime is an enumeration of allowed values.
type MediaItemMime string

// Values of MediaItemMime.
const (
	MediaItemMimeImagePng  MediaItemMime = "image/png"
	MediaItemMimeImageJpeg MediaItemMime = "image/jpeg"
	MediaItemMimeImageWebp MediaItemMime = "image/webp"
	MediaItemMimeAudioWav  MediaItemMime = "audio/wav"
)

// MediaKind is an enumeration of allowed values.
type MediaKind string

// Values of MediaKind.
const (
	MediaKindImage MediaKind = "image"
	MediaKindAudio MediaKind = "audio"
)

// MediaMime is an enumeration of allowed values.
type MediaMime string

// Values of MediaMime.
const (
	MediaMimeImagePng  MediaMime = "image/png"
	MediaMimeImageJpeg MediaMime = "image/jpeg"
	MediaMimeImageWebp MediaMime = "image/webp"
	MediaMimeAudioWav  MediaMime = "audio/wav"
)

// MediaObject Content-addressed uploaded media blob scoped to the caller's workspace; reference as `grad://media/<id>` in `image_url.url` or `media_id` in `input_audio` / `MediaItem`.
type MediaObject struct {
	// ID `med_` and 24 hex.
	ID        string    `json:"id"`
	Kind      MediaKind `json:"kind"`
	Mime      MediaMime `json:"mime"`
	SizeBytes int       `json:"size_bytes"`
	SHA256    string    `json:"sha256"`
	CreatedAt string    `json:"created_at"`
}

// MetricEvent is generated from the OpenAPI schema.
type MetricEvent struct {
	Type  MetricEventType `json:"type"`
	RunID string          `json:"run_id"`
	// Seq Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq.
	Seq       int         `json:"seq"`
	Attempt   int         `json:"attempt"`
	Timestamp string      `json:"timestamp"`
	Step      int         `json:"step"`
	Metric    MetricPoint `json:"metric"`
}

// MetricEventType is an enumeration of allowed values.
type MetricEventType string

// Values of MetricEventType.
const (
	MetricEventTypeMetric MetricEventType = "metric"
)

// MetricPoint is generated from the OpenAPI schema.
type MetricPoint struct {
	Seq      int      `json:"seq"`
	Attempt  int      `json:"attempt"`
	Step     int      `json:"step"`
	Loss     float64  `json:"loss"`
	EvalLoss *float64 `json:"eval_loss,omitempty"`
	// EvalMetrics Held-out metrics of an eval step by name (including the recipe's selection metric, eval_report.metric_name); absent on steps without an eval.
	EvalMetrics  map[string]*float64 `json:"eval_metrics,omitempty"`
	GradNorm     *float64            `json:"grad_norm,omitempty"`
	LR           *float64            `json:"lr,omitempty"`
	TokensPerSec *float64            `json:"tokens_per_sec,omitempty"`
	Tokens       int                 `json:"tokens"`
	CostUSD      float64             `json:"cost_usd"`
	Timestamp    string              `json:"timestamp"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownMetricPointFields = map[string]bool{
	"seq":            true,
	"attempt":        true,
	"step":           true,
	"loss":           true,
	"eval_loss":      true,
	"eval_metrics":   true,
	"grad_norm":      true,
	"lr":             true,
	"tokens_per_sec": true,
	"tokens":         true,
	"cost_usd":       true,
	"timestamp":      true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m MetricPoint) MarshalJSON() ([]byte, error) {
	type plain MetricPoint
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *MetricPoint) UnmarshalJSON(data []byte) error {
	type plain MetricPoint
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownMetricPointFields)
	if err != nil {
		return err
	}
	*m = MetricPoint(p)
	m.AdditionalProperties = extra
	return nil
}

// MetricsPage is generated from the OpenAPI schema.
type MetricsPage struct {
	RunID  string        `json:"run_id"`
	Status RunStatus     `json:"status"`
	Data   []MetricPoint `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
	// TailCursor Cursor after the newest point returned so far; pass it back as `cursor` to poll for points written later (tailing a running run).
	TailCursor string `json:"tail_cursor"`
}

// Modality Input modality supported by a model (`text`, `image`, `audio`).
type Modality string

// Values of Modality.
const (
	ModalityText  Modality = "text"
	ModalityImage Modality = "image"
	ModalityAudio Modality = "audio"
)

// NpoLoss Negative Preference Optimization for unlearning on forget datums carrying `weights` and `ref_logprobs`: `-(2 / beta) * log_sigmoid(-beta * sum(w * (lp - ref_lp)))`.
type NpoLoss struct {
	Type NpoLossType `json:"type"`
	// Scale Default `1 / num_active_datums` of this call.
	Scale *float64 `json:"scale,omitempty"`
	Beta  *float64 `json:"beta,omitempty"`
}

// NpoLossType is an enumeration of allowed values.
type NpoLossType string

// Values of NpoLossType.
const (
	NpoLossTypeNpo NpoLossType = "npo"
)

// OptimStepObjective Training objective used to resolve `lr: "auto"` (omit for encoders to use the embedding rate, defaults to `sft` for language models).
type OptimStepObjective string

// Values of OptimStepObjective.
const (
	OptimStepObjectiveSft OptimStepObjective = "sft"
	OptimStepObjectiveRl  OptimStepObjective = "rl"
	OptimStepObjectiveDpo OptimStepObjective = "dpo"
)

// OptimStepRequest One AdamW step from the gradients accumulated since the last; every field applies to this step (the defaults are the recipes'). With no gradients pending it is skipped.
type OptimStepRequest struct {
	// Seq This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.
	Seq int `json:"seq"`
	// LR Positive learning rate (<= 1), or `"auto"` to resolve from the base model's calibrated learning rate for `objective` (refused with `422 uncalibrated_model` when uncalibrated).
	LR          any                 `json:"lr"`
	Objective   *OptimStepObjective `json:"objective,omitempty"`
	Beta1       *float64            `json:"beta1,omitempty"`
	Beta2       *float64            `json:"beta2,omitempty"`
	Eps         *float64            `json:"eps,omitempty"`
	WeightDecay *float64            `json:"weight_decay,omitempty"`
	// GradClipNorm Clip the gradient's global norm to this (0: no clipping).
	GradClipNorm *float64 `json:"grad_clip_norm,omitempty"`
}

// OptimStepResult is generated from the OpenAPI schema.
type OptimStepResult struct {
	Type     OptimStepResultType `json:"type"`
	Step     int                 `json:"step"`
	GradNorm *float64            `json:"grad_norm"`
	// Skipped No gradients were pending: nothing changed.
	Skipped bool `json:"skipped"`
	// LR The numeric learning rate applied (resolved when `lr: "auto"` was requested).
	LR *float64 `json:"lr,omitempty"`
}

// OptimStepResultType is an enumeration of allowed values.
type OptimStepResultType string

// Values of OptimStepResultType.
const (
	OptimStepResultTypeOptimStep OptimStepResultType = "optim_step"
)

// OptimizerSpec is generated from the OpenAPI schema.
type OptimizerSpec struct {
	Kind        *OptimizerSpecKind `json:"kind,omitempty"`
	Betas       []any              `json:"betas,omitzero"`
	WeightDecay *float64           `json:"weight_decay,omitempty"`
	// GradClip Max global gradient norm; 0 disables clipping.
	GradClip *float64 `json:"grad_clip,omitempty"`
}

// OptimizerSpecKind is an enumeration of allowed values.
type OptimizerSpecKind string

// Values of OptimizerSpecKind.
const (
	OptimizerSpecKindAdamw OptimizerSpecKind = "adamw"
)

// OrpoLoss Odds-Ratio Preference Optimization over paired chosen/rejected datums (`[chosen_0, rejected_0, ...]`). Combines length-normalized SFT NLL on chosen (`-avg_lp_chosen`) with `beta * -log_sigmoid(log_odds_chosen - log_odds_rejected)`. Reads `weights` (or chat datums).
type OrpoLoss struct {
	Type OrpoLossType `json:"type"`
	// Scale Default `1 / num_pairs` of this call.
	Scale *float64 `json:"scale,omitempty"`
	Beta  *float64 `json:"beta,omitempty"`
}

// OrpoLossType is an enumeration of allowed values.
type OrpoLossType string

// Values of OrpoLossType.
const (
	OrpoLossTypeOrpo OrpoLossType = "orpo"
)

// PhaseEvent is generated from the OpenAPI schema.
type PhaseEvent struct {
	Type  PhaseEventType `json:"type"`
	RunID string         `json:"run_id"`
	// Seq Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq.
	Seq       int      `json:"seq"`
	Attempt   int      `json:"attempt"`
	Timestamp string   `json:"timestamp"`
	Phase     RunPhase `json:"phase"`
	// Step Training step when the phase began (0 before training; the resume step on a resumed attempt).
	Step int `json:"step"`
	// WorkersOnline queued and waiting_for_compute: workers of this job kind holding a lease (all busy; an idle worker would have claimed the run).
	WorkersOnline *int `json:"workers_online"`
	// Autoscaling queued and waiting_for_compute: true when workers scale from zero (KEDA), so one is starting rather than missing.
	Autoscaling *bool `json:"autoscaling"`
	// QueuePosition queued and waiting_for_compute: about how many runs start before this one when the phase began (fair share across workspaces). Run.queue_position is the live value.
	QueuePosition *int `json:"queue_position"`
	// Message queued and waiting_for_compute: why the run waits, ready to show ("Queued behind 3 runs", "Queued: workspace concurrency limit (8 running)", "Waiting for a GPU with ≥46 GB; online workers have 24 GB"); null when it is next in line. stopping: what the run waits for. Null for other phases.
	Message *string `json:"message"`
	// GPU starting: the claiming worker's GPU (null without one, e.g. the reference backend). Never the worker id or host.
	GPU *GPUInfo `json:"gpu"`
}

// PhaseEventType is an enumeration of allowed values.
type PhaseEventType string

// Values of PhaseEventType.
const (
	PhaseEventTypePhase PhaseEventType = "phase"
)

// PlanCostBreakdown estimated_cost_usd split by what bills it; the parts sum to it (to rounding).
type PlanCostBreakdown struct {
	// TrainUSD The base model's tokens on every training step: each record (or both sides of a preference pair) once per epoch, at price_per_million_tokens. Held-out evaluation during training is not billed.
	TrainUSD float64 `json:"train_usd"`
	// TeacherUSD The teacher's tokens (on-policy distill), at its price.
	TeacherUSD float64 `json:"teacher_usd"`
	// EvalUSD Evals the run starts, billed as evals: the labeling eval before training and recipe.evals on every checkpoint.
	EvalUSD float64 `json:"eval_usd"`
}

// PlanEvalRequest is generated from the OpenAPI schema.
type PlanEvalRequest struct {
	Name *string `json:"name,omitempty"`
	// Models The models to evaluate: catalog ids, artifacts (`name@version`), models your inference endpoint serves, or policy labels when `env` is set.
	Models []string `json:"models"`
	// Baseline One of `models`; the summary reports every other model's difference from it. Mutually exclusive with `baseline_eval`.
	Baseline     *string          `json:"baseline,omitempty"`
	BaselineEval *EvalBaselineRef `json:"baseline_eval,omitempty"`
	Gate         *EvalGateInput   `json:"gate,omitempty"`
	Env          *EvalEnvConfig   `json:"env,omitempty"`
	// Dataset The dataset whose records are the tasks.
	Dataset string `json:"dataset"`
	// DatasetVersion The version to evaluate. Default: the current one, pinned when the eval is created.
	DatasetVersion *int `json:"dataset_version,omitempty"`
	// Rubric Default: the dataset's own rubric (a benchmark's answer check), else a non_empty validator.
	Rubric []EvalRubricItem `json:"rubric,omitzero"`
	// Samples Answers per task and model; 3 or more for decisions you will act on.
	Samples *int `json:"samples,omitempty"`
	// Temperature Sampling temperature of the model calls.
	Temperature *float64 `json:"temperature,omitempty"`
	// MaxTokens The most tokens each answer may have.
	MaxTokens *int `json:"max_tokens,omitempty"`
	// Limit Evaluate only the first `limit` tasks.
	Limit *int `json:"limit,omitempty"`
	// PassThreshold Defaults to 1.0 when every rubric item is binary (regex/validator) and 0.5 otherwise.
	PassThreshold *float64 `json:"pass_threshold,omitempty"`
}

// PlanEvalResponse is generated from the OpenAPI schema.
type PlanEvalResponse struct {
	TaskSourceKind      PlanEvalResponseTaskSourceKind `json:"task_source_kind"`
	DatasetVersion      int                            `json:"dataset_version"`
	EstimatedTasks      int                            `json:"estimated_tasks"`
	EstimatedModelCalls int                            `json:"estimated_model_calls"`
	EstimatedJudgeCalls int                            `json:"estimated_judge_calls"`
	EstimatedCostUSD    float64                        `json:"estimated_cost_usd"`
	JudgeModels         []string                       `json:"judge_models"`
	LocalScorers        []string                       `json:"local_scorers"`
	PassThreshold       float64                        `json:"pass_threshold"`
	Warnings            []string                       `json:"warnings"`
}

// PlanEvalResponseTaskSourceKind is an enumeration of allowed values.
type PlanEvalResponseTaskSourceKind string

// Values of PlanEvalResponseTaskSourceKind.
const (
	PlanEvalResponseTaskSourceKindDataset PlanEvalResponseTaskSourceKind = "dataset"
)

// PlanRunRequest is generated from the OpenAPI schema.
type PlanRunRequest struct {
	// Project Workspace project slug. Required when several projects exist.
	Project *string `json:"project,omitempty"`
	// Dataset Dataset to train on. Defaults to its current version.
	Dataset         string           `json:"dataset"`
	DatasetSnapshot *DatasetSnapshot `json:"dataset_snapshot,omitempty"`
	// Name Run name; the artifact it produces is released as `name@version`.
	Name   string     `json:"name"`
	Recipe RecipeSpec `json:"recipe"`
	Split  *SplitSpec `json:"split,omitempty"`
	// MaxCostUSD Hard spend cap in USD. The run stops with `stopped_budget` and keeps its checkpoint when it reaches the cap, and is never billed past it. Default: no cap.
	MaxCostUSD *float64 `json:"max_cost_usd,omitempty"`
}

// PlanRunResponse is generated from the OpenAPI schema.
type PlanRunResponse struct {
	ResolvedConfig ResolvedRunConfig `json:"resolved_config"`
	// ExistingRunConfig Saved settings of the run that POST /v1/runs would replay for this request and Idempotency-Key. Unless replay_only is true, resolved_config and estimates describe a new run.
	ExistingRunConfig *ResolvedRunConfig `json:"existing_run_config,omitempty"`
	// ReplayOnly True when the accepted run's pinned dataset has expired or been deleted. Both configuration fields contain the saved settings. No new training is possible. Counts and estimates are zero for the additional work, pricing and resource fields are zero or null, and warnings explain why. Use the run's cost_usd for historical cost.
	ReplayOnly *bool `json:"replay_only,omitempty"`
	// DatasetVersion The dataset version the run would pin.
	DatasetVersion int `json:"dataset_version"`
	// UsableRecords Records eligible for the recipe. For SFT, this counts records with a trained target before truncation. Warnings identify uncertain estimates. The trainer checks the actual tokenized context.
	UsableRecords int `json:"usable_records"`
	// TotalRecords Records in the dataset version.
	TotalRecords int `json:"total_records"`
	// EstimatedSteps Optimizer steps the run would take.
	EstimatedSteps int `json:"estimated_steps"`
	// EstimatedTokens Tokens the run would process (billed tokens).
	EstimatedTokens int `json:"estimated_tokens"`
	// EstimatedCostUSD Everything the run is expected to bill: training (and teacher) tokens, plus the evals it starts (labeling, recipe.evals). See cost_breakdown.
	EstimatedCostUSD float64 `json:"estimated_cost_usd"`
	// EstimatedDurationS Estimated wall-clock seconds on one H100 80 GB including setup, training, evaluations and export. Excludes queueing and labeling. Zero means no estimate is available, including for local workspaces.
	EstimatedDurationS int `json:"estimated_duration_s"`
	// MinGPUMemoryGb GPU memory (GB) this run needs: the base's min_gpu_memory_gb plus a teacher loaded beside it. Null when the base's requirement is unknown.
	MinGPUMemoryGb *float64 `json:"min_gpu_memory_gb"`
	// PricePerMillionTokens The base model's price, USD per million tokens. Zero for the local workspace.
	PricePerMillionTokens float64 `json:"price_per_million_tokens"`
	// TrainedTokenFraction The share of tokens that are trained on (the loss mask), the rest being prompt context.
	TrainedTokenFraction float64 `json:"trained_token_fraction"`
	// Labeling The labeling eval that runs before training (billed as an eval, included in estimated_cost_usd): router runs with a Judge/validator rubric replay prompts against the candidates; off-policy distill runs have the teacher answer each prompt.
	Labeling *PlanRunResponseLabeling `json:"labeling"`
	// Teacher On-policy distill runs: the teacher's scoring tokens at the teacher's price (included in estimated_tokens as student-price tokens, and in estimated_cost_usd).
	Teacher       *PlanRunResponseTeacher `json:"teacher"`
	CostBreakdown PlanCostBreakdown       `json:"cost_breakdown"`
	// RouterSummary Pre-flight router data health summary (populated for router recipes; null otherwise).
	RouterSummary *RouterPlanSummary `json:"router_summary,omitempty"`
	Warnings      []string           `json:"warnings"`
}

// PlanRunResponseLabeling The labeling eval that runs before training (billed as an eval, included in estimated_cost_usd): router runs with a Judge/validator rubric replay prompts against the candidates; off-policy distill runs have the teacher answer each prompt.
type PlanRunResponseLabeling struct {
	EstimatedModelCalls int     `json:"estimated_model_calls"`
	EstimatedJudgeCalls int     `json:"estimated_judge_calls"`
	EstimatedCostUSD    float64 `json:"estimated_cost_usd"`
}

// PlanRunResponseTeacher On-policy distill runs: the teacher's scoring tokens at the teacher's price (included in estimated_tokens as student-price tokens, and in estimated_cost_usd).
type PlanRunResponseTeacher struct {
	Model                 string  `json:"model"`
	PricePerMillionTokens float64 `json:"price_per_million_tokens"`
	EstimatedTokens       int     `json:"estimated_tokens"`
	EstimatedCostUSD      float64 `json:"estimated_cost_usd"`
}

// PoolingSpec is generated from the OpenAPI schema.
type PoolingSpec struct {
	Kind PoolingSpecKind `json:"kind"`
}

// PoolingSpecKind is an enumeration of allowed values.
type PoolingSpecKind string

// Values of PoolingSpecKind.
const (
	PoolingSpecKindMean      PoolingSpecKind = "mean"
	PoolingSpecKindCls       PoolingSpecKind = "cls"
	PoolingSpecKindLastToken PoolingSpecKind = "last_token"
)

// PostEvalOutputsRequest is generated from the OpenAPI schema.
type PostEvalOutputsRequest struct {
	Outputs []ClientEvalOutputInput `json:"outputs"`
}

// PostEvalOutputsResponse is generated from the OpenAPI schema.
type PostEvalOutputsResponse struct {
	Accepted  int `json:"accepted"`
	Generated int `json:"generated"`
}

// PostEvalScoresRequest is generated from the OpenAPI schema.
type PostEvalScoresRequest struct {
	Scores []PostEvalScoresRequestScoresItem `json:"scores"`
}

// PostEvalScoresRequestScoresItem is generated from the OpenAPI schema.
type PostEvalScoresRequestScoresItem struct {
	OutputID string  `json:"output_id"`
	Scorer   string  `json:"scorer"`
	Score    float64 `json:"score"`
}

// PostEvalScoresResponse is generated from the OpenAPI schema.
type PostEvalScoresResponse struct {
	Accepted           int        `json:"accepted"`
	Status             EvalStatus `json:"status"`
	PendingLocalScores int        `json:"pending_local_scores"`
}

// PpoLoss `scale * sum(w * -min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A))` with `r = exp(logprob - sampling_logprob)`: PPO's clipped surrogate. Reads `weights`, `sampling_logprobs` and `advantages`.
type PpoLoss struct {
	Type PpoLossType `json:"type"`
	// Scale Default `1 / sum(weights)` of this call.
	Scale    *float64 `json:"scale,omitempty"`
	ClipLow  *float64 `json:"clip_low,omitempty"`
	ClipHigh *float64 `json:"clip_high,omitempty"`
}

// PpoLossType is an enumeration of allowed values.
type PpoLossType string

// Values of PpoLossType.
const (
	PpoLossTypePpo PpoLossType = "ppo"
)

// Project is generated from the OpenAPI schema.
type Project struct {
	ID   string `json:"id"`
	Name string `json:"name"`
}

// ProjectList is generated from the OpenAPI schema.
type ProjectList struct {
	// MatchedName The requested slug when Grad applied the name filter.
	MatchedName *string   `json:"matched_name,omitempty"`
	Projects    []Project `json:"projects"`
}

// PromoteCheckpointRequest is generated from the OpenAPI schema.
type PromoteCheckpointRequest struct {
	Name *string `json:"name,omitempty"`
}

// PromoteModelVersion is generated from the OpenAPI schema.
type PromoteModelVersion struct {
	// VersionID The version's name or id.
	VersionID string `json:"version_id"`
}

// PublishModelVersion is generated from the OpenAPI schema.
type PublishModelVersion struct {
	// Artifact The grad artifact to publish: `name@version`.
	Artifact string `json:"artifact"`
	// Name Version name. Defaults to the artifact's.
	Name *string `json:"name,omitempty"`
}

// PushDatasetFormat Format of the staged upload (`jsonl` or `jsonl.gz`); only valid with `upload_id`. Defaults to auto-detection via gzip magic bytes.
type PushDatasetFormat string

// Values of PushDatasetFormat.
const (
	PushDatasetFormatJsonl   PushDatasetFormat = "jsonl"
	PushDatasetFormatJsonlGz PushDatasetFormat = "jsonl.gz"
)

// PushDatasetRequest is generated from the OpenAPI schema.
type PushDatasetRequest struct {
	// Records Records to append inline; together they become the next dataset version. Mutually exclusive with `upload_id`.
	Records []DatasetRecord `json:"records,omitzero"`
	// UploadID Staged JSONL or gzipped JSONL uploaded via `POST /v1/uploads` (`purpose: "dataset_import"`). Commits all records atomically as one dataset version. Mutually exclusive with `records`. For the configured Cloud encryption canary, send inline `records` instead. Committing an `upload_id` returns HTTP 422 even if staging succeeded.
	UploadID *string            `json:"upload_id,omitempty"`
	Format   *PushDatasetFormat `json:"format,omitempty"`
	// Metadata Keys merged into the dataset's metadata. A custom rubric must be a nonempty list of valid evaluation rubric items.
	Metadata map[string]any `json:"metadata,omitempty"`
}

// ReasoningEffort Reasoning effort level for chat templates that support it (e.g. `qwen3.8@1`: `low`, `medium`, `xhigh`; template default when omitted).
type ReasoningEffort string

// Values of ReasoningEffort.
const (
	ReasoningEffortLow    ReasoningEffort = "low"
	ReasoningEffortMedium ReasoningEffort = "medium"
	ReasoningEffortXhigh  ReasoningEffort = "xhigh"
)

// RecipeEval is generated from the OpenAPI schema.
type RecipeEval struct {
	Dataset string `json:"dataset"`
	// Version Dataset version (default: the current one, pinned at plan time).
	Version *int `json:"version,omitempty"`
	// Rubric Judges, regexes and validators (default: the dataset's own rubric, such as a benchmark's answer check). Code scorers can't run during training.
	Rubric []EvalRubricItem `json:"rubric,omitzero"`
	// Limit Evaluate the first N tasks at each checkpoint.
	Limit *int `json:"limit,omitempty"`
	// Name Name of this eval in the report (default: the dataset name).
	Name *string `json:"name,omitempty"`
}

// RecipeKind is an enumeration of allowed values.
type RecipeKind string

// Values of RecipeKind.
const (
	RecipeKindSft       RecipeKind = "sft"
	RecipeKindDpo       RecipeKind = "dpo"
	RecipeKindRouter    RecipeKind = "router"
	RecipeKindDecision  RecipeKind = "decision"
	RecipeKindCartridge RecipeKind = "cartridge"
	RecipeKindEmbedding RecipeKind = "embedding"
	RecipeKindDistill   RecipeKind = "distill"
	RecipeKindReward    RecipeKind = "reward"
	RecipeKindGrpo      RecipeKind = "grpo"
	RecipeKindRl        RecipeKind = "rl"
	RecipeKindTrainer   RecipeKind = "trainer"
)

// RecipeSpec is generated from the OpenAPI schema.
type RecipeSpec struct {
	Kind  RecipeKind `json:"kind"`
	Model *string    `json:"model,omitempty"`
	// Seed Controls training randomness such as example order. Defaults to split.seed. Setting it leaves the train/eval split unchanged.
	Seed    *int64       `json:"seed,omitempty"`
	Adapter *AdapterSpec `json:"adapter,omitempty"`
	LR      any          `json:"lr,omitempty"`
	LRScale *float64     `json:"lr_scale,omitempty"`
	// BatchSize Examples per optimizer step. When omitted, SFT uses the largest multiple of 8 up to 128 that gives at least 100 steps over usable training examples across the requested epochs, or 8 if none does.
	BatchSize *int                `json:"batch_size,omitempty"`
	Epochs    *int                `json:"epochs,omitempty"`
	Schedule  *RecipeSpecSchedule `json:"schedule,omitempty"`
	Warmup    *float64            `json:"warmup,omitempty"`
	// TrainOn Which assistant turns are trained (default 'last'; LLM recipes only).
	TrainOn *RecipeSpecTrainOn `json:"train_on,omitempty"`
	// Thinking Thinking mode for chat rendering (default 'auto'; LLM recipes only).
	Thinking *RecipeSpecThinking `json:"thinking,omitempty"`
	// PreserveThinking Whether earlier assistant turns keep their reasoning in the prompt (default false; LLM recipes only).
	PreserveThinking *bool            `json:"preserve_thinking,omitempty"`
	ReasoningEffort  *ReasoningEffort `json:"reasoning_effort,omitempty"`
	// Reduction Default per_example (LLM recipes only).
	Reduction         *RecipeSpecReduction `json:"reduction,omitempty"`
	Select            *RecipeSpecSelect    `json:"select,omitempty"`
	CheckpointTTLDays *int                 `json:"checkpoint_ttl_days,omitempty"`
	Beta              *float64             `json:"beta,omitempty"`
	// Candidates RouterRecipe: the candidate models the router chooses between (default: those scored in your records).
	Candidates []string `json:"candidates,omitzero"`
	// Models RouterRecipe: deprecated alias of candidates (the same list; sending both with different values is a 422).
	Models         []string `json:"models,omitzero"`
	MaxQualityDrop *float64 `json:"max_quality_drop,omitempty"`
	// ScoreRange RouterRecipe: the [min, max] your router scores use, for example [1, 5] or [1, 10]. Scores must lie in it and are rescaled to [0, 1] as (score - min) / (max - min). Default [0, 1].
	ScoreRange  []float64 `json:"score_range,omitzero"`
	ContextText *string   `json:"context_text,omitempty"`
	NumTokens   *int      `json:"num_tokens,omitempty"`
	Temp        *float64  `json:"temp,omitempty"`
	// Teacher CartridgeRecipe and DistillRecipe: the model to learn from. DistillRecipe also takes an artifact (name@version) with rollout off_policy.
	Teacher   *string        `json:"teacher,omitempty"`
	Rollout   *RolloutSpec   `json:"rollout,omitempty"`
	Optimizer *OptimizerSpec `json:"optimizer,omitempty"`
	// EvalEvery Optimizer steps between held-out evaluations; auto = every 25% of the run, at most every 20 steps; each eval step is also a checkpoint.
	EvalEvery any          `json:"eval_every,omitempty"`
	Loss      *LossSpec    `json:"loss,omitempty"`
	Pool      *PoolingSpec `json:"pool,omitempty"`
	// MatryoshkaDims EmbeddingRecipe: Matryoshka Representation Learning truncation dimensions (e.g. [64, 128, 256, 512]).
	MatryoshkaDims []int `json:"matryoshka_dims,omitzero"`
	// QueryPrefix EmbeddingRecipe: text prepended to every query before tokenization.
	QueryPrefix *string `json:"query_prefix,omitempty"`
	// DocPrefix EmbeddingRecipe: text prepended to every positive and negative document before tokenization.
	DocPrefix *string `json:"doc_prefix,omitempty"`
	// Questions DecisionModelRecipe: the questions to train (at most 64), in SystemOne's shape: `{name: {type: choice|noul|score, instructions?, criteria}}` (choice criteria name the options; score criteria list the ordered levels; noul criteria may describe true and false). Every SDK's `DecisionModelRecipe(schema=...)` sends them from your schema. Records without their own `questions` are asked these, and `expected_output` keys are the question names; answers are checked against them at plan time.
	Questions map[string]RecipeSpecQuestionsValue `json:"questions,omitempty"`
	// MaxSeqLen EmbeddingRecipe: maximum token length per text (capped at the encoder's context window). RouterRecipe: prompt tokens the router reads, keeping the last ones (default 8192). DecisionModelRecipe: maximum tokens of one question's prompt (default 8192); longer records are skipped.
	MaxSeqLen *int `json:"max_seq_len,omitempty"`
	// Rubric RouterRecipe: a score name on your records (scores[rubric]), or Judge/validator items: the server then replays each prompt against recipe.models and scores the answers in a labeling eval before training. RewardModelRecipe: a score name in [0, 1] on records ending in an assistant turn, trained pointwise next to the chosen/rejected pairs.
	Rubric any `json:"rubric,omitempty"`
	// Pricing RouterRecipe: USD per request for each candidate; overrides metrics.cost_usd on your records.
	Pricing map[string]float64 `json:"pricing,omitempty"`
	// Fallback RouterRecipe: the candidate that gets every request the router does not offload (default: the best-scoring candidate).
	Fallback *string `json:"fallback,omitempty"`
	// MaxNewTokens CartridgeRecipe: teacher answer length per prompt during distillation (default 256).
	MaxNewTokens *int `json:"max_new_tokens,omitempty"`
	// SlotToken CartridgeRecipe: a reserved token that marks where the cartridge goes (default: the first reserved token that tokenizes atomically).
	SlotToken *string `json:"slot_token,omitempty"`
	// Validator GRPORecipe: built-in deterministic reward validator (default 'exact_match'; 'math' aliases 'math_equivalence', 'json_valid' aliases 'json').
	Validator *RecipeSpecValidator `json:"validator,omitempty"`
	// ValidatorPattern GRPORecipe: regular expression pattern used when validator is 'regex'.
	ValidatorPattern *string `json:"validator_pattern,omitempty"`
	// SystemPrompt GRPORecipe: optional system prompt prepended to every prompt before rollout generation.
	SystemPrompt *string `json:"system_prompt,omitempty"`
	// GroupSize GRPORecipe: completions sampled per prompt in each rollout group (default 8, min 2).
	GroupSize *int `json:"group_size,omitempty"`
	// MaxTokens GRPORecipe: maximum generated tokens per sampled completion (default 1024).
	MaxTokens *int `json:"max_tokens,omitempty"`
	// Temperature GRPORecipe: rollout sampling temperature in (0, 2] (default 1.0; top_p is fixed at 1.0 for exact importance sampling).
	Temperature *float64 `json:"temperature,omitempty"`
	// Advantage GRPORecipe: group advantage estimator: 'group_std' (GRPO, default), 'dr_grpo' (mean-centered without std division), or 'rloo' (leave-one-out).
	Advantage *RecipeSpecAdvantage `json:"advantage,omitempty"`
	// KLCoef GRPORecipe: Schulman k3 KL penalty coefficient against initial/base weights (default 0.04; 0 disables KL).
	KLCoef *float64 `json:"kl_coef,omitempty"`
	// ClipLow GRPORecipe: lower PPO/GRPO importance-ratio clip epsilon (default 0.2).
	ClipLow *float64 `json:"clip_low,omitempty"`
	// ClipHigh GRPORecipe: upper PPO/GRPO importance-ratio clip epsilon (default 0.2; e.g. 0.28 for DAPO Clip-Higher).
	ClipHigh *float64 `json:"clip_high,omitempty"`
	// SkipZeroVar GRPORecipe: skip prompt groups whose rollout rewards have near-zero variance (default true).
	SkipZeroVar *bool `json:"skip_zero_var,omitempty"`
	// MaxSteps GRPORecipe: optional maximum number of optimizer steps (caps epochs * steps_per_epoch).
	MaxSteps *int `json:"max_steps,omitempty"`
	// Evals Extra evals on each checkpoint during training (the eval executor, billed like any eval). Results are in run.checkpoint_evals, the run's checkpoint_eval events and eval_report.checkpoint_evals.
	Evals []RecipeEval `json:"evals,omitzero"`
	// Loggers Self-hosted managed workers export metrics to these trackers. Tracker failures do not fail training. Cloud still validates integration references and warns that export is paused. Metrics remain available in Grad.
	Loggers []LoggerSpec `json:"loggers,omitzero"`
}

// RecipeSpecAdvantage GRPORecipe: group advantage estimator: 'group_std' (GRPO, default), 'dr_grpo' (mean-centered without std division), or 'rloo' (leave-one-out).
type RecipeSpecAdvantage string

// Values of RecipeSpecAdvantage.
const (
	RecipeSpecAdvantageGroupStd RecipeSpecAdvantage = "group_std"
	RecipeSpecAdvantageDrGrpo   RecipeSpecAdvantage = "dr_grpo"
	RecipeSpecAdvantageRloo     RecipeSpecAdvantage = "rloo"
)

// RecipeSpecQuestionsValue is generated from the OpenAPI schema.
type RecipeSpecQuestionsValue struct {
	Type         RecipeSpecQuestionsValueType `json:"type"`
	Instructions any                          `json:"instructions,omitempty"`
	Criteria     any                          `json:"criteria,omitempty"`
	// Levels score only: each level's native value in level order, as your schema gives them (a bounded int's [1, 2, 3], ordinal strings). Labels map to levels by value, and the trained model's contract carries them so the SDKs map answers back.
	Levels []any `json:"levels,omitzero"`
}

// RecipeSpecQuestionsValueType is an enumeration of allowed values.
type RecipeSpecQuestionsValueType string

// Values of RecipeSpecQuestionsValueType.
const (
	RecipeSpecQuestionsValueTypeChoice RecipeSpecQuestionsValueType = "choice"
	RecipeSpecQuestionsValueTypeNoul   RecipeSpecQuestionsValueType = "noul"
	RecipeSpecQuestionsValueTypeScore  RecipeSpecQuestionsValueType = "score"
)

// RecipeSpecReduction Default per_example (LLM recipes only).
type RecipeSpecReduction string

// Values of RecipeSpecReduction.
const (
	RecipeSpecReductionPerExample RecipeSpecReduction = "per_example"
	RecipeSpecReductionPerToken   RecipeSpecReduction = "per_token"
)

// RecipeSpecSchedule is an enumeration of allowed values.
type RecipeSpecSchedule string

// Values of RecipeSpecSchedule.
const (
	RecipeSpecScheduleLinear   RecipeSpecSchedule = "linear"
	RecipeSpecScheduleCosine   RecipeSpecSchedule = "cosine"
	RecipeSpecScheduleConstant RecipeSpecSchedule = "constant"
)

// RecipeSpecSelect is an enumeration of allowed values.
type RecipeSpecSelect string

// Values of RecipeSpecSelect.
const (
	RecipeSpecSelectBest RecipeSpecSelect = "best"
	RecipeSpecSelectLast RecipeSpecSelect = "last"
)

// RecipeSpecThinking Thinking mode for chat rendering (default 'auto'; LLM recipes only).
type RecipeSpecThinking string

// Values of RecipeSpecThinking.
const (
	RecipeSpecThinkingAuto RecipeSpecThinking = "auto"
	RecipeSpecThinkingOn   RecipeSpecThinking = "on"
	RecipeSpecThinkingOff  RecipeSpecThinking = "off"
)

// RecipeSpecTrainOn Which assistant turns are trained (default 'last'; LLM recipes only).
type RecipeSpecTrainOn string

// Values of RecipeSpecTrainOn.
const (
	RecipeSpecTrainOnLast         RecipeSpecTrainOn = "last"
	RecipeSpecTrainOnAllAssistant RecipeSpecTrainOn = "all_assistant"
)

// RecipeSpecValidator GRPORecipe: built-in deterministic reward validator (default 'exact_match'; 'math' aliases 'math_equivalence', 'json_valid' aliases 'json').
type RecipeSpecValidator string

// Values of RecipeSpecValidator.
const (
	RecipeSpecValidatorExactMatch      RecipeSpecValidator = "exact_match"
	RecipeSpecValidatorContains        RecipeSpecValidator = "contains"
	RecipeSpecValidatorMath            RecipeSpecValidator = "math"
	RecipeSpecValidatorMathEquivalence RecipeSpecValidator = "math_equivalence"
	RecipeSpecValidatorFinalNumber     RecipeSpecValidator = "final_number"
	RecipeSpecValidatorChoice          RecipeSpecValidator = "choice"
	RecipeSpecValidatorJSON            RecipeSpecValidator = "json"
	RecipeSpecValidatorJSONValid       RecipeSpecValidator = "json_valid"
	RecipeSpecValidatorJSONFenced      RecipeSpecValidator = "json_fenced"
	RecipeSpecValidatorNonEmpty        RecipeSpecValidator = "non_empty"
	RecipeSpecValidatorRegex           RecipeSpecValidator = "regex"
)

// RegisteredWorker is generated from the OpenAPI schema.
type RegisteredWorker struct {
	ID          string  `json:"id"`
	Name        string  `json:"name"`
	WorkspaceID string  `json:"workspace_id"`
	CreatedAt   string  `json:"created_at"`
	LastSeenAt  *string `json:"last_seen_at,omitempty"`
	// ActiveRunID The training run with an unexpired lease on this registration, when listed.
	ActiveRunID *string `json:"active_run_id,omitempty"`
}

// RenderDatasetRequest is generated from the OpenAPI schema.
type RenderDatasetRequest struct {
	Model            *string                       `json:"model,omitempty"`
	TrainOn          *RenderDatasetRequestTrainOn  `json:"train_on,omitempty"`
	Thinking         *RenderDatasetRequestThinking `json:"thinking,omitempty"`
	PreserveThinking *bool                         `json:"preserve_thinking,omitempty"`
	ReasoningEffort  *ReasoningEffort              `json:"reasoning_effort,omitempty"`
	Limit            *int                          `json:"limit,omitempty"`
}

// RenderDatasetRequestThinking is an enumeration of allowed values.
type RenderDatasetRequestThinking string

// Values of RenderDatasetRequestThinking.
const (
	RenderDatasetRequestThinkingAuto RenderDatasetRequestThinking = "auto"
	RenderDatasetRequestThinkingOn   RenderDatasetRequestThinking = "on"
	RenderDatasetRequestThinkingOff  RenderDatasetRequestThinking = "off"
)

// RenderDatasetRequestTrainOn is an enumeration of allowed values.
type RenderDatasetRequestTrainOn string

// Values of RenderDatasetRequestTrainOn.
const (
	RenderDatasetRequestTrainOnLast         RenderDatasetRequestTrainOn = "last"
	RenderDatasetRequestTrainOnAllAssistant RenderDatasetRequestTrainOn = "all_assistant"
)

// RenderDatasetResponse is generated from the OpenAPI schema.
type RenderDatasetResponse struct {
	Dataset          string `json:"dataset"`
	Model            string `json:"model"`
	TemplateRevision string `json:"template_revision"`
	// TokenCounts Token counts (total, trained and per span) are estimates (about 4 characters per token); the trainer tokenizes with the model's pinned tokenizer, and the run's metrics report the exact tokens.
	TokenCounts RenderDatasetResponseTokenCounts    `json:"token_counts"`
	Examples    []RenderDatasetResponseExamplesItem `json:"examples"`
}

// RenderDatasetResponseExamplesItem is generated from the OpenAPI schema.
type RenderDatasetResponseExamplesItem struct {
	RecordID         string                                       `json:"record_id"`
	TemplateRevision string                                       `json:"template_revision"`
	TotalTokens      int                                          `json:"total_tokens"`
	TrainedTokens    int                                          `json:"trained_tokens"`
	TrainedFraction  float64                                      `json:"trained_fraction"`
	Spans            []RenderDatasetResponseExamplesItemSpansItem `json:"spans"`
}

// RenderDatasetResponseExamplesItemSpansItem is generated from the OpenAPI schema.
type RenderDatasetResponseExamplesItemSpansItem struct {
	Text    string `json:"text"`
	Trained bool   `json:"trained"`
	Tokens  int    `json:"tokens"`
}

// RenderDatasetResponseTokenCounts Token counts (total, trained and per span) are estimates (about 4 characters per token); the trainer tokenizes with the model's pinned tokenizer, and the run's metrics report the exact tokens.
type RenderDatasetResponseTokenCounts string

// Values of RenderDatasetResponseTokenCounts.
const (
	RenderDatasetResponseTokenCountsEstimated RenderDatasetResponseTokenCounts = "estimated"
)

// RenderResult is generated from the OpenAPI schema.
type RenderResult struct {
	Type RenderResultType `json:"type"`
	Data []RenderedDatum  `json:"data"`
}

// RenderResultType is an enumeration of allowed values.
type RenderResultType string

// Values of RenderResultType.
const (
	RenderResultTypeRender RenderResultType = "render"
)

// RenderedDatum is generated from the OpenAPI schema.
type RenderedDatum struct {
	Tokens    Tensor      `json:"tokens"`
	Weights   Tensor      `json:"weights"`
	Truncated bool        `json:"truncated"`
	Media     []MediaItem `json:"media,omitzero"`
}

// ResolvedRunConfig is generated from the OpenAPI schema.
type ResolvedRunConfig struct {
	// RuleVersion Version of the automatic defaults. New DPO plans use `auto@5` to exclude blank preference responses and use dimension-aware image estimates. Other new image plans use `auto@4`. Without images, SFT uses `auto@3` and other recipes use `auto@2`. Resumed runs keep their original rule.
	RuleVersion string `json:"rule_version"`
	Dataset     string `json:"dataset"`
	// DatasetVersion The pinned dataset version.
	DatasetVersion int        `json:"dataset_version"`
	Name           string     `json:"name"`
	RecipeKind     RecipeKind `json:"recipe_kind"`
	// Model The base model trained.
	Model string `json:"model"`
	// Seed Explicit training seed. When absent, training uses the resolved split seed.
	Seed *int64 `json:"seed,omitempty"`
	// TemplateRevision The pinned chat template (`qwen3@3`); evals of the run's checkpoints use it too.
	TemplateRevision string                   `json:"template_revision"`
	Adapter          ResolvedRunConfigAdapter `json:"adapter"`
	// LR The resolved learning rate.
	LR float64 `json:"lr"`
	// LRSource Where `lr` came from: the versioned calibration rule with square-root batch scaling or the value you passed.
	LRSource string `json:"lr_source"`
	// BatchSize Training examples per optimizer step.
	BatchSize int `json:"batch_size"`
	// Epochs Passes over the training split.
	Epochs int `json:"epochs"`
	// Schedule Learning-rate schedule after warmup.
	Schedule ResolvedRunConfigSchedule `json:"schedule"`
	// Warmup The fraction of steps spent warming up the learning rate.
	Warmup float64 `json:"warmup"`
	// TrainOn Which assistant turns are trained: the last one, or every one.
	TrainOn ResolvedRunConfigTrainOn `json:"train_on"`
	// Thinking Thinking mode the records are rendered with.
	Thinking ResolvedRunConfigThinking `json:"thinking"`
	// PreserveThinking Whether earlier assistant turns keep their reasoning in the prompt.
	PreserveThinking bool             `json:"preserve_thinking"`
	ReasoningEffort  *ReasoningEffort `json:"reasoning_effort,omitempty"`
	// Reduction How the loss averages: per example, then across the batch, or per token.
	Reduction ResolvedRunConfigReduction `json:"reduction"`
	// Select Which checkpoint becomes the artifact: the best by the held-out metric, or the last.
	Select ResolvedRunConfigSelect `json:"select"`
	// CheckpointEverySteps Steps between checkpoints.
	CheckpointEverySteps int `json:"checkpoint_every_steps"`
	// EvalEverySteps Steps between held-out evaluations.
	EvalEverySteps int           `json:"eval_every_steps"`
	Optimizer      OptimizerSpec `json:"optimizer"`
	// CheckpointTTLDays Days an intermediate checkpoint is kept; the best and final never expire.
	CheckpointTTLDays int                    `json:"checkpoint_ttl_days"`
	Split             ResolvedRunConfigSplit `json:"split"`
	// LabelEvalID The labeling eval whose answers the run trains on: router runs with a Judge/validator rubric, and off-policy distill runs (the teacher's answers).
	LabelEvalID *string `json:"label_eval_id"`
	// BaseArtifact Continued training: the artifact whose adapter the run starts from (recipe.model was an artifact reference).
	BaseArtifact *BaseArtifact `json:"base_artifact"`
	// RecipeParams The recipe's own settings (router candidates, DPO `beta`, a cartridge's context, ...).
	RecipeParams map[string]any `json:"recipe_params"`
	// CheckpointEvals recipe.evals, with the dataset version and rubric pinned.
	CheckpointEvals []ResolvedRunConfigCheckpointEvalsItem `json:"checkpoint_evals,omitzero"`
	Loggers         []LoggerSpec                           `json:"loggers,omitzero"`
	// MaxSeqLen Effective sequence length cap passed to the trainer worker so truncation matches the planner's catalog context limit.
	MaxSeqLen *int `json:"max_seq_len,omitempty"`
}

// ResolvedRunConfigAdapter is a union of object shapes; set the fields of exactly one variant.
type ResolvedRunConfigAdapter struct {
	Kind          ResolvedRunConfigAdapterKind `json:"kind"`
	Rank          *int                         `json:"rank,omitempty"`
	Alpha         *int                         `json:"alpha,omitempty"`
	MergeOnExport *bool                        `json:"merge_on_export,omitempty"`
	// TrainMultimodalProjector Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false).
	TrainMultimodalProjector *bool `json:"train_multimodal_projector,omitempty"`
	NumTokens                *int  `json:"num_tokens,omitempty"`
}

// ResolvedRunConfigAdapterKind is an enumeration of allowed values.
type ResolvedRunConfigAdapterKind string

// Values of ResolvedRunConfigAdapterKind.
const (
	ResolvedRunConfigAdapterKindLora        ResolvedRunConfigAdapterKind = "lora"
	ResolvedRunConfigAdapterKindPrefixKv    ResolvedRunConfigAdapterKind = "prefix_kv"
	ResolvedRunConfigAdapterKindFrozenHead  ResolvedRunConfigAdapterKind = "frozen_head"
	ResolvedRunConfigAdapterKindEncoderFull ResolvedRunConfigAdapterKind = "encoder_full"
)

// ResolvedRunConfigCheckpointEvalsItem is generated from the OpenAPI schema.
type ResolvedRunConfigCheckpointEvalsItem struct {
	Name           string           `json:"name"`
	Dataset        string           `json:"dataset"`
	DatasetVersion int              `json:"dataset_version"`
	Rubric         []EvalRubricItem `json:"rubric"`
	Limit          *int             `json:"limit"`
}

// ResolvedRunConfigReduction How the loss averages: per example, then across the batch, or per token.
type ResolvedRunConfigReduction string

// Values of ResolvedRunConfigReduction.
const (
	ResolvedRunConfigReductionPerExample ResolvedRunConfigReduction = "per_example"
	ResolvedRunConfigReductionPerToken   ResolvedRunConfigReduction = "per_token"
)

// ResolvedRunConfigSchedule Learning-rate schedule after warmup.
type ResolvedRunConfigSchedule string

// Values of ResolvedRunConfigSchedule.
const (
	ResolvedRunConfigScheduleLinear   ResolvedRunConfigSchedule = "linear"
	ResolvedRunConfigScheduleCosine   ResolvedRunConfigSchedule = "cosine"
	ResolvedRunConfigScheduleConstant ResolvedRunConfigSchedule = "constant"
)

// ResolvedRunConfigSelect Which checkpoint becomes the artifact: the best by the held-out metric, or the last.
type ResolvedRunConfigSelect string

// Values of ResolvedRunConfigSelect.
const (
	ResolvedRunConfigSelectBest ResolvedRunConfigSelect = "best"
	ResolvedRunConfigSelectLast ResolvedRunConfigSelect = "last"
)

// ResolvedRunConfigSplit is generated from the OpenAPI schema.
type ResolvedRunConfigSplit struct {
	Strategy     ResolvedRunConfigSplitStrategy `json:"strategy"`
	EvalFraction float64                        `json:"eval_fraction"`
	Seed         int                            `json:"seed"`
	TrainRecords int                            `json:"train_records"`
	EvalRecords  int                            `json:"eval_records"`
}

// ResolvedRunConfigSplitStrategy is an enumeration of allowed values.
type ResolvedRunConfigSplitStrategy string

// Values of ResolvedRunConfigSplitStrategy.
const (
	ResolvedRunConfigSplitStrategyBySession ResolvedRunConfigSplitStrategy = "by_session"
	ResolvedRunConfigSplitStrategyByGroup   ResolvedRunConfigSplitStrategy = "by_group"
	ResolvedRunConfigSplitStrategyRandom    ResolvedRunConfigSplitStrategy = "random"
)

// ResolvedRunConfigThinking Thinking mode the records are rendered with.
type ResolvedRunConfigThinking string

// Values of ResolvedRunConfigThinking.
const (
	ResolvedRunConfigThinkingAuto ResolvedRunConfigThinking = "auto"
	ResolvedRunConfigThinkingOn   ResolvedRunConfigThinking = "on"
	ResolvedRunConfigThinkingOff  ResolvedRunConfigThinking = "off"
)

// ResolvedRunConfigTrainOn Which assistant turns are trained: the last one, or every one.
type ResolvedRunConfigTrainOn string

// Values of ResolvedRunConfigTrainOn.
const (
	ResolvedRunConfigTrainOnLast         ResolvedRunConfigTrainOn = "last"
	ResolvedRunConfigTrainOnAllAssistant ResolvedRunConfigTrainOn = "all_assistant"
)

// ResumeRunRequest is generated from the OpenAPI schema.
type ResumeRunRequest struct {
	MaxCostUSD *float64 `json:"max_cost_usd,omitempty"`
}

// RetrievalMetrics is generated from the OpenAPI schema.
type RetrievalMetrics struct {
	RecallAt1  *float64 `json:"recall_at_1"`
	RecallAt5  *float64 `json:"recall_at_5"`
	RecallAt10 *float64 `json:"recall_at_10"`
	NdcgAt10   *float64 `json:"ndcg_at_10,omitempty"`
	Mrr        *float64 `json:"mrr"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRetrievalMetricsFields = map[string]bool{
	"recall_at_1":  true,
	"recall_at_5":  true,
	"recall_at_10": true,
	"ndcg_at_10":   true,
	"mrr":          true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RetrievalMetrics) MarshalJSON() ([]byte, error) {
	type plain RetrievalMetrics
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RetrievalMetrics) UnmarshalJSON(data []byte) error {
	type plain RetrievalMetrics
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRetrievalMetricsFields)
	if err != nil {
		return err
	}
	*m = RetrievalMetrics(p)
	m.AdditionalProperties = extra
	return nil
}

// RolloutSpec is a union of object shapes; set the fields of exactly one variant.
type RolloutSpec struct {
	Kind RolloutSpecKind `json:"kind"`
	// MaxNewTokens Length of each student answer; auto (default) sizes it from the assistant turns in your records (256 without any).
	MaxNewTokens any `json:"max_new_tokens,omitempty"`
}

// RolloutSpecKind is an enumeration of allowed values.
type RolloutSpecKind string

// Values of RolloutSpecKind.
const (
	RolloutSpecKindOnPolicy  RolloutSpecKind = "on_policy"
	RolloutSpecKindOffPolicy RolloutSpecKind = "off_policy"
)

// RouterCandidateBreakdown is generated from the OpenAPI schema.
type RouterCandidateBreakdown struct {
	RoutedShare       *float64 `json:"routed_share"`
	RoutedCount       int      `json:"routed_count"`
	MeanQuality       *float64 `json:"mean_quality"`
	RoutedQuality     *float64 `json:"routed_quality"`
	MeanCostUSD       *float64 `json:"mean_cost_usd"`
	MeanPredictedProb *float64 `json:"mean_predicted_prob"`
	Temperature       float64  `json:"temperature"`
	Ece               *float64 `json:"ece"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRouterCandidateBreakdownFields = map[string]bool{
	"routed_share":        true,
	"routed_count":        true,
	"mean_quality":        true,
	"routed_quality":      true,
	"mean_cost_usd":       true,
	"mean_predicted_prob": true,
	"temperature":         true,
	"ece":                 true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RouterCandidateBreakdown) MarshalJSON() ([]byte, error) {
	type plain RouterCandidateBreakdown
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RouterCandidateBreakdown) UnmarshalJSON(data []byte) error {
	type plain RouterCandidateBreakdown
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRouterCandidateBreakdownFields)
	if err != nil {
		return err
	}
	*m = RouterCandidateBreakdown(p)
	m.AdditionalProperties = extra
	return nil
}

// RouterExample is generated from the OpenAPI schema.
type RouterExample struct {
	// Scores Each candidate's recorded score (the label); a candidate left out was not scored and was masked.
	Scores map[string]float64 `json:"scores"`
	// Probabilities Calibrated predicted success probability per candidate.
	Probabilities map[string]float64 `json:"probabilities"`
	// Pick The candidate the router picks at the run's threshold or lambda.
	Pick string `json:"pick"`
	// Oracle The cheapest candidate keeping the fallback's score (null unless every candidate was scored).
	Oracle *string `json:"oracle"`
	// QualityKept scores[pick] >= scores[fallback] (null when either is unscored).
	QualityKept *bool `json:"quality_kept"`
	// Cheaper The pick costs less than the fallback (null without prices).
	Cheaper *bool `json:"cheaper"`
}

// RouterModelSummary is generated from the OpenAPI schema.
type RouterModelSummary struct {
	Records            int      `json:"records"`
	Groups             int      `json:"groups"`
	MeanScore          *float64 `json:"mean_score"`
	MissingCostRecords int      `json:"missing_cost_records"`
}

// RouterParetoPoint is generated from the OpenAPI schema.
type RouterParetoPoint struct {
	Policy         *string            `json:"policy,omitempty"`
	Lambda         *float64           `json:"lambda,omitempty"`
	Threshold      *float64           `json:"threshold,omitempty"`
	RoutedQuality  *float64           `json:"routed_quality"`
	QualityDrop    *float64           `json:"quality_drop"`
	OffloadRate    *float64           `json:"offload_rate"`
	CostSavingsPct *float64           `json:"cost_savings_pct"`
	RoutedShares   map[string]float64 `json:"routed_shares,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRouterParetoPointFields = map[string]bool{
	"policy":           true,
	"lambda":           true,
	"threshold":        true,
	"routed_quality":   true,
	"quality_drop":     true,
	"offload_rate":     true,
	"cost_savings_pct": true,
	"routed_shares":    true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RouterParetoPoint) MarshalJSON() ([]byte, error) {
	type plain RouterParetoPoint
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RouterParetoPoint) UnmarshalJSON(data []byte) error {
	type plain RouterParetoPoint
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRouterParetoPointFields)
	if err != nil {
		return err
	}
	*m = RouterParetoPoint(p)
	m.AdditionalProperties = extra
	return nil
}

// RouterParetoSummary Router quality vs. cost on the held-out report fold, against the fallback model. Values are null when no report prompt was scored for every candidate.
type RouterParetoSummary struct {
	TargetMaxDrop float64  `json:"target_max_drop"`
	RoutedQuality *float64 `json:"routed_quality"`
	QualityDrop   *float64 `json:"quality_drop"`
	// QualityDropCi95 95% bootstrap interval [low, high].
	QualityDropCi95 []float64 `json:"quality_drop_ci95"`
	OffloadRate     *float64  `json:"offload_rate"`
	CostSavingsPct  *float64  `json:"cost_savings_pct"`
	Ece             *float64  `json:"ece"`
	Threshold       *float64  `json:"threshold"`
	Temperature     float64   `json:"temperature"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRouterParetoSummaryFields = map[string]bool{
	"target_max_drop":   true,
	"routed_quality":    true,
	"quality_drop":      true,
	"quality_drop_ci95": true,
	"offload_rate":      true,
	"cost_savings_pct":  true,
	"ece":               true,
	"threshold":         true,
	"temperature":       true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RouterParetoSummary) MarshalJSON() ([]byte, error) {
	type plain RouterParetoSummary
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RouterParetoSummary) UnmarshalJSON(data []byte) error {
	type plain RouterParetoSummary
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRouterParetoSummaryFields)
	if err != nil {
		return err
	}
	*m = RouterParetoSummary(p)
	m.AdditionalProperties = extra
	return nil
}

// RouterPlanSummary is generated from the OpenAPI schema.
type RouterPlanSummary struct {
	// Sampled True when the plan inspected a bounded sample of the dataset version (counts are scaled to the dataset size).
	Sampled               bool                          `json:"sampled"`
	TotalGroups           int                           `json:"total_groups"`
	CompleteGroups        int                           `json:"complete_groups"`
	PartialGroups         int                           `json:"partial_groups"`
	FallbackModel         string                        `json:"fallback_model"`
	MissingFallbackGroups int                           `json:"missing_fallback_groups"`
	MissingCostRecords    int                           `json:"missing_cost_records"`
	AllCandidatesPriced   bool                          `json:"all_candidates_priced"`
	PerModel              map[string]RouterModelSummary `json:"per_model"`
	SplitCounts           RouterSplitCounts             `json:"split_counts"`
	SessionSkew           *RouterSessionSkew            `json:"session_skew"`
	EstimatedPromptTokens RouterPromptTokensSummary     `json:"estimated_prompt_tokens"`
}

// RouterPromptTokensSummary is generated from the OpenAPI schema.
type RouterPromptTokensSummary struct {
	P50                      int                                       `json:"p50"`
	P95                      int                                       `json:"p95"`
	Max                      int                                       `json:"max"`
	EstimatedTruncatedGroups int                                       `json:"estimated_truncated_groups"`
	MaxSeqLen                int                                       `json:"max_seq_len"`
	TruncationSide           RouterPromptTokensSummaryTruncationSide   `json:"truncation_side"`
	EstimationMethod         RouterPromptTokensSummaryEstimationMethod `json:"estimation_method"`
}

// RouterPromptTokensSummaryEstimationMethod is an enumeration of allowed values.
type RouterPromptTokensSummaryEstimationMethod string

// Values of RouterPromptTokensSummaryEstimationMethod.
const (
	RouterPromptTokensSummaryEstimationMethodCharsDiv4 RouterPromptTokensSummaryEstimationMethod = "chars_div_4"
)

// RouterPromptTokensSummaryTruncationSide is an enumeration of allowed values.
type RouterPromptTokensSummaryTruncationSide string

// Values of RouterPromptTokensSummaryTruncationSide.
const (
	RouterPromptTokensSummaryTruncationSideLeft RouterPromptTokensSummaryTruncationSide = "left"
)

// RouterReport What a router run trained and how (run-report contract v1, docs/RUN_REPORTS.md). Written by: router.
type RouterReport struct {
	Version     float64                  `json:"version"`
	Backbone    RouterReportBackbone     `json:"backbone"`
	Head        RouterReportHead         `json:"head"`
	Data        RouterReportData         `json:"data"`
	Training    RouterReportTraining     `json:"training"`
	Calibration *RouterReportCalibration `json:"calibration"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRouterReportFields = map[string]bool{
	"version":     true,
	"backbone":    true,
	"head":        true,
	"data":        true,
	"training":    true,
	"calibration": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RouterReport) MarshalJSON() ([]byte, error) {
	type plain RouterReport
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RouterReport) UnmarshalJSON(data []byte) error {
	type plain RouterReport
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRouterReportFields)
	if err != nil {
		return err
	}
	*m = RouterReport(p)
	m.AdditionalProperties = extra
	return nil
}

// RouterReportBackbone is generated from the OpenAPI schema.
type RouterReportBackbone struct {
	Model           string  `json:"model"`
	Revision        *string `json:"revision,omitempty"`
	ServingRevision *string `json:"serving_revision,omitempty"`
	Layer           *int    `json:"layer,omitempty"`
	Frozen          bool    `json:"frozen"`
	MaxSeqLen       *int    `json:"max_seq_len,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRouterReportBackboneFields = map[string]bool{
	"model":            true,
	"revision":         true,
	"serving_revision": true,
	"layer":            true,
	"frozen":           true,
	"max_seq_len":      true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RouterReportBackbone) MarshalJSON() ([]byte, error) {
	type plain RouterReportBackbone
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RouterReportBackbone) UnmarshalJSON(data []byte) error {
	type plain RouterReportBackbone
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRouterReportBackboneFields)
	if err != nil {
		return err
	}
	*m = RouterReportBackbone(p)
	m.AdditionalProperties = extra
	return nil
}

// RouterReportCalibration is generated from the OpenAPI schema.
type RouterReportCalibration struct {
	// All Reliability bins on the report fold: equal-width bins of predicted probability, with the mean observed outcome in each.
	All        []RouterReportCalibrationAllItem                        `json:"all"`
	Candidates map[string][]RouterReportCalibrationCandidatesValueItem `json:"candidates"`
}

// RouterReportCalibrationAllItem is generated from the OpenAPI schema.
type RouterReportCalibrationAllItem struct {
	Lo            float64  `json:"lo"`
	Hi            float64  `json:"hi"`
	Count         int      `json:"count"`
	MeanPredicted *float64 `json:"mean_predicted"`
	MeanObserved  *float64 `json:"mean_observed"`
}

// RouterReportCalibrationCandidatesValueItem is generated from the OpenAPI schema.
type RouterReportCalibrationCandidatesValueItem struct {
	Lo            float64  `json:"lo"`
	Hi            float64  `json:"hi"`
	Count         int      `json:"count"`
	MeanPredicted *float64 `json:"mean_predicted"`
	MeanObserved  *float64 `json:"mean_observed"`
}

// RouterReportData is generated from the OpenAPI schema.
type RouterReportData struct {
	Records int                     `json:"records"`
	Prompts RouterReportDataPrompts `json:"prompts"`
	// Skipped Records dropped by reason: no_prompt, unscored (no usable score), not_a_candidate (scores only for other models).
	Skipped map[string]int `json:"skipped"`
	// MaskedPairs (prompt, candidate) pairs without a score: masked out of the loss, not failures.
	MaskedPairs           int `json:"masked_pairs"`
	CompleteReportPrompts int `json:"complete_report_prompts"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRouterReportDataFields = map[string]bool{
	"records":                 true,
	"prompts":                 true,
	"skipped":                 true,
	"masked_pairs":            true,
	"complete_report_prompts": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RouterReportData) MarshalJSON() ([]byte, error) {
	type plain RouterReportData
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RouterReportData) UnmarshalJSON(data []byte) error {
	type plain RouterReportData
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRouterReportDataFields)
	if err != nil {
		return err
	}
	*m = RouterReportData(p)
	m.AdditionalProperties = extra
	return nil
}

// RouterReportDataPrompts is generated from the OpenAPI schema.
type RouterReportDataPrompts struct {
	Train     int `json:"train"`
	Selection int `json:"selection"`
	Report    int `json:"report"`
}

// RouterReportHead is generated from the OpenAPI schema.
type RouterReportHead struct {
	Kind string `json:"kind"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRouterReportHeadFields = map[string]bool{
	"kind": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RouterReportHead) MarshalJSON() ([]byte, error) {
	type plain RouterReportHead
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RouterReportHead) UnmarshalJSON(data []byte) error {
	type plain RouterReportHead
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRouterReportHeadFields)
	if err != nil {
		return err
	}
	*m = RouterReportHead(p)
	m.AdditionalProperties = extra
	return nil
}

// RouterReportTraining is generated from the OpenAPI schema.
type RouterReportTraining struct {
	LRGrid       []float64                        `json:"lr_grid"`
	LR           *float64                         `json:"lr"`
	BestEpoch    *int                             `json:"best_epoch"`
	EpochsRun    int                              `json:"epochs_run"`
	MaxEpochs    *int                             `json:"max_epochs,omitempty"`
	Patience     *int                             `json:"patience,omitempty"`
	EarlyStopped bool                             `json:"early_stopped"`
	Curves       []RouterReportTrainingCurvesItem `json:"curves"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownRouterReportTrainingFields = map[string]bool{
	"lr_grid":       true,
	"lr":            true,
	"best_epoch":    true,
	"epochs_run":    true,
	"max_epochs":    true,
	"patience":      true,
	"early_stopped": true,
	"curves":        true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m RouterReportTraining) MarshalJSON() ([]byte, error) {
	type plain RouterReportTraining
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *RouterReportTraining) UnmarshalJSON(data []byte) error {
	type plain RouterReportTraining
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownRouterReportTrainingFields)
	if err != nil {
		return err
	}
	*m = RouterReportTraining(p)
	m.AdditionalProperties = extra
	return nil
}

// RouterReportTrainingCurvesItem is generated from the OpenAPI schema.
type RouterReportTrainingCurvesItem struct {
	LR     float64                                    `json:"lr"`
	Epochs []RouterReportTrainingCurvesItemEpochsItem `json:"epochs"`
}

// RouterReportTrainingCurvesItemEpochsItem is generated from the OpenAPI schema.
type RouterReportTrainingCurvesItemEpochsItem struct {
	Epoch         int      `json:"epoch"`
	TrainLoss     *float64 `json:"train_loss"`
	SelectionLoss *float64 `json:"selection_loss"`
}

// RouterSessionSkew is generated from the OpenAPI schema.
type RouterSessionSkew struct {
	UniqueSessions    int     `json:"unique_sessions"`
	TopSessionShare   float64 `json:"top_session_share"`
	MaxSessionRecords int     `json:"max_session_records"`
}

// RouterSplitCounts is generated from the OpenAPI schema.
type RouterSplitCounts struct {
	TrainGroups     int `json:"train_groups"`
	SelectionGroups int `json:"selection_groups"`
	HeldoutGroups   int `json:"heldout_groups"`
}

// Run is generated from the OpenAPI schema.
type Run struct {
	// LocalWorkspace True for runs queued in the SQLite workspace. Workspace IDs alone do not identify the execution environment.
	LocalWorkspace *bool `json:"local_workspace,omitempty"`
	// Compute Execution origin. Local for a device reporting progress.
	Compute *string `json:"compute,omitempty"`
	// CancelRequested The device has been asked to cancel and has not confirmed yet.
	CancelRequested *bool `json:"cancel_requested,omitempty"`
	// DatasetSHA256 Digest of the local input snapshot, when reported.
	DatasetSHA256 *string `json:"dataset_sha256,omitempty"`
	// ProjectID Project containing this run in its workspace.
	ProjectID *string `json:"project_id,omitempty"`
	// ID Run id (`run_` and 24 hex characters).
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	// Name Run name; its artifact is released as `name@version`.
	Name string `json:"name"`
	// DatasetID Id of the dataset trained on.
	DatasetID string `json:"dataset_id"`
	// DatasetName Name of the dataset trained on.
	DatasetName string `json:"dataset_name"`
	// DatasetVersion The dataset version the run pinned when it was created.
	DatasetVersion int               `json:"dataset_version"`
	RecipeKind     RecipeKind        `json:"recipe_kind"`
	Status         RunStatus         `json:"status"`
	ResolvedConfig ResolvedRunConfig `json:"resolved_config"`
	// MaxCostUSD Hard spend cap in USD (null: none). The run is never billed past it.
	MaxCostUSD *float64 `json:"max_cost_usd"`
	// PricePerMillionTokens USD per million tokens processed, fixed when the run was created. Zero for the local workspace.
	PricePerMillionTokens float64 `json:"price_per_million_tokens"`
	// TokensProcessed Training tokens processed so far, over every attempt.
	TokensProcessed int `json:"tokens_processed"`
	// CostUSD Cost of the tokens processed so far, in USD. It counts the whole step that crossed max_cost_usd; billing stops at the cap.
	CostUSD float64 `json:"cost_usd"`
	// CurrentStep Last optimizer step reported.
	CurrentStep int `json:"current_step"`
	// TotalSteps Planned optimizer steps.
	TotalSteps int `json:"total_steps"`
	// Attempt Attempts started so far (every start on a worker counts, including ones whose GPU was reclaimed).
	Attempt int `json:"attempt"`
	// MaxAttempts The run fails once this many attempts end without a result (lost worker, worker error, OOM). Attempts whose GPU was reclaimed don't count toward it.
	MaxAttempts int `json:"max_attempts"`
	// Phase What the run is doing now; null once it has finished (finished_at is set). A cancelled run whose worker hasn't stopped yet reads stopping. The run's events keep every phase it went through.
	Phase *RunPhaseType `json:"phase"`
	// PhaseSince When the run entered its phase; null with phase.
	PhaseSince       *string          `json:"phase_since"`
	LastInterruption *RunInterruption `json:"last_interruption"`
	// WorkersOnline While queued: workers of this kind holding a lease (all busy). Null otherwise.
	WorkersOnline *int `json:"workers_online"`
	// Autoscaling While queued: true when workers scale from zero (KEDA), so a worker is starting. Null otherwise.
	Autoscaling *bool `json:"autoscaling"`
	// QueuePosition While queued for a worker: about how many runs start before this one. Claims are fair across workspaces (the workspace with the fewest running runs goes next), so this counts other workspaces' runs too. Approximate; null otherwise.
	QueuePosition *int `json:"queue_position"`
	// QueueMessage While queued for a worker: why it waits, ready to show: "Queued behind 3 runs", "Queued: workspace concurrency limit (8 running)" (the workspace runs as many as it may at once), or "Waiting for a GPU with ≥46 GB; online workers have 24 GB". Also explains a hold for secure checkpoint delivery. Null when it is next in line, and once it is claimed.
	QueueMessage *string `json:"queue_message"`
	// MinGPUMemoryGb GPU memory (GB) the run needs (its plan's min_gpu_memory_gb): only workers with at least this much claim it. Null when unknown.
	MinGPUMemoryGb *float64     `json:"min_gpu_memory_gb"`
	LatestMetric   *MetricPoint `json:"latest_metric"`
	EvalReport     *EvalReport  `json:"eval_report"`
	// CheckpointEvals recipe.evals results, one per finished eval: a checkpoint (step) on a dataset.
	CheckpointEvals []CheckpointEvalResult `json:"checkpoint_evals"`
	// ArtifactID The released artifact (`name@version`). Null until publication succeeds.
	ArtifactID *string `json:"artifact_id"`
	// Error Why the run failed or stopped. On a completed device or registered run this can report a later model publication failure. Null otherwise.
	Error *string `json:"error"`
	// CreatedAt When the run was created.
	CreatedAt string `json:"created_at"`
	// UpdatedAt When the run last changed.
	UpdatedAt string `json:"updated_at"`
	// FinishedAt When the run reached a final status; null while it is queued or running.
	FinishedAt *string `json:"finished_at"`
	// Warnings Only on the response that created the run (POST /v1/runs): the plan's warnings, such as another queued or running run with the same name. They're also the run's first warning events.
	Warnings []string `json:"warnings,omitzero"`
	// ConsoleURL Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
	ConsoleURL *string `json:"console_url,omitempty"`
}

// RunCounts is generated from the OpenAPI schema.
type RunCounts struct {
	Total int `json:"total"`
	// ByStatus Runs per status (0 when none).
	ByStatus RunCountsByStatus `json:"by_status"`
}

// RunCountsByStatus Runs per status (0 when none).
type RunCountsByStatus struct {
	Queued         int `json:"queued"`
	Running        int `json:"running"`
	Completed      int `json:"completed"`
	Failed         int `json:"failed"`
	Cancelled      int `json:"cancelled"`
	StoppedBudget  int `json:"stopped_budget"`
	StoppedBalance int `json:"stopped_balance"`
}

// RunEvent is a union of object shapes; set the fields of exactly one variant.
type RunEvent struct {
	Type  RunEventType `json:"type"`
	RunID string       `json:"run_id"`
	// Seq Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq.
	Seq       int       `json:"seq"`
	Attempt   int       `json:"attempt"`
	Timestamp string    `json:"timestamp"`
	Phase     *RunPhase `json:"phase,omitempty"`
	// Step Training step when the phase began (0 before training; the resume step on a resumed attempt).
	Step *int `json:"step,omitempty"`
	// WorkersOnline queued and waiting_for_compute: workers of this job kind holding a lease (all busy; an idle worker would have claimed the run).
	WorkersOnline *int `json:"workers_online,omitempty"`
	// Autoscaling queued and waiting_for_compute: true when workers scale from zero (KEDA), so one is starting rather than missing.
	Autoscaling *bool `json:"autoscaling,omitempty"`
	// QueuePosition queued and waiting_for_compute: about how many runs start before this one when the phase began (fair share across workspaces). Run.queue_position is the live value.
	QueuePosition *int `json:"queue_position,omitempty"`
	// Message queued and waiting_for_compute: why the run waits, ready to show ("Queued behind 3 runs", "Queued: workspace concurrency limit (8 running)", "Waiting for a GPU with ≥46 GB; online workers have 24 GB"); null when it is next in line. stopping: what the run waits for. Null for other phases.
	Message *string `json:"message,omitempty"`
	// GPU starting: the claiming worker's GPU (null without one, e.g. the reference backend). Never the worker id or host.
	GPU          *GPUInfo     `json:"gpu,omitempty"`
	Metric       *MetricPoint `json:"metric,omitempty"`
	CheckpointID *string      `json:"checkpoint_id,omitempty"`
	EvalScore    *float64     `json:"eval_score,omitempty"`
	// Format Artifact format when this checkpoint is exportable (promotable); `trainer_state` for an interactive trainer's optimizer-bearing saved state (export weights via `trainer.export()`), or null for training state only.
	Format *CheckpointFormat   `json:"format,omitempty"`
	Event  *RunEventEvent      `json:"event,omitempty"`
	Reason *InterruptionReason `json:"reason,omitempty"`
	// ResumeStep Checkpoint step to resume from; null starts from scratch.
	ResumeStep  *int       `json:"resume_step,omitempty"`
	MaxAttempts *int       `json:"max_attempts,omitempty"`
	Status      *RunStatus `json:"status,omitempty"`
	Run         *Run       `json:"run,omitempty"`
}

// RunEventEvent is an enumeration of allowed values.
type RunEventEvent string

// Values of RunEventEvent.
const (
	RunEventEventStarted     RunEventEvent = "started"
	RunEventEventInterrupted RunEventEvent = "interrupted"
	RunEventEventGaveUp      RunEventEvent = "gave_up"
)

// RunEventType is an enumeration of allowed values.
type RunEventType string

// Values of RunEventType.
const (
	RunEventTypePhase      RunEventType = "phase"
	RunEventTypeMetric     RunEventType = "metric"
	RunEventTypeCheckpoint RunEventType = "checkpoint"
	RunEventTypeAttempt    RunEventType = "attempt"
	RunEventTypeWarning    RunEventType = "warning"
	RunEventTypeLog        RunEventType = "log"
	RunEventTypeCompleted  RunEventType = "completed"
)

// RunEventsPage is generated from the OpenAPI schema.
type RunEventsPage struct {
	RunID  string     `json:"run_id"`
	Status RunStatus  `json:"status"`
	Data   []RunEvent `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
	// TailCursor Cursor after the newest event returned so far; pass it back as `cursor` to poll for later events.
	TailCursor string `json:"tail_cursor"`
}

// RunExample One held-out example with the trained model's prediction (router, decision and embedding runs), bounded in size: long messages are shortened.
type RunExample struct {
	ID        string           `json:"id"`
	RecordID  *string          `json:"record_id"`
	SessionID *string          `json:"session_id,omitempty"`
	Fold      RunExampleFold   `json:"fold"`
	Messages  []ExampleMessage `json:"messages"`
	// Truncated Messages were dropped or shortened to fit the bounds.
	Truncated *bool             `json:"truncated,omitempty"`
	Embedding *EmbeddingExample `json:"embedding,omitempty"`
	Router    *RouterExample    `json:"router,omitempty"`
	Decision  *DecisionExample  `json:"decision,omitempty"`
}

// RunExampleFold is an enumeration of allowed values.
type RunExampleFold string

// Values of RunExampleFold.
const (
	RunExampleFoldReport    RunExampleFold = "report"
	RunExampleFoldSelection RunExampleFold = "selection"
)

// RunExamplesPage is generated from the OpenAPI schema.
type RunExamplesPage struct {
	RunID string `json:"run_id"`
	// Available Whether the run recorded examples: false for other recipes, unfinished runs and runs from before examples existed.
	Available bool `json:"available"`
	// Total Examples matching the filters (all pages).
	Total int          `json:"total"`
	Data  []RunExample `json:"data"`
	// NextCursor Pass back as `cursor` for the next page; null on the last page (every list endpoint).
	NextCursor *string `json:"next_cursor"`
}

// RunInterruption is generated from the OpenAPI schema.
type RunInterruption struct {
	Attempt    int                `json:"attempt"`
	Reason     InterruptionReason `json:"reason"`
	Step       int                `json:"step"`
	ResumeStep *int               `json:"resume_step"`
	At         string             `json:"at"`
	Message    string             `json:"message"`
}

// RunPhase Where a run is in its lifecycle. queued, waiting_for_compute (queued for longer than the server's threshold with no worker claiming it), starting (a worker claimed it) and stopping (cancelled while a worker holds it: the run ends once the worker stops, or once its lease expires if the worker is gone) come from the server; the worker reports the rest. training, evaluating and checkpointing repeat.
type RunPhase string

// Values of RunPhase.
const (
	RunPhaseQueued            RunPhase = "queued"
	RunPhaseWaitingForCompute RunPhase = "waiting_for_compute"
	RunPhaseStarting          RunPhase = "starting"
	RunPhaseLoadingModel      RunPhase = "loading_model"
	RunPhaseTraining          RunPhase = "training"
	RunPhaseEvaluating        RunPhase = "evaluating"
	RunPhaseCheckpointing     RunPhase = "checkpointing"
	RunPhaseUploading         RunPhase = "uploading"
	RunPhaseCompleting        RunPhase = "completing"
	RunPhaseStopping          RunPhase = "stopping"
)

// RunPhaseType is an enumeration of allowed values.
type RunPhaseType string

// Values of RunPhaseType.
const (
	RunPhaseTypeQueued            RunPhaseType = "queued"
	RunPhaseTypeWaitingForCompute RunPhaseType = "waiting_for_compute"
	RunPhaseTypeStarting          RunPhaseType = "starting"
	RunPhaseTypeLoadingModel      RunPhaseType = "loading_model"
	RunPhaseTypeTraining          RunPhaseType = "training"
	RunPhaseTypeEvaluating        RunPhaseType = "evaluating"
	RunPhaseTypeCheckpointing     RunPhaseType = "checkpointing"
	RunPhaseTypeUploading         RunPhaseType = "uploading"
	RunPhaseTypeCompleting        RunPhaseType = "completing"
	RunPhaseTypeStopping          RunPhaseType = "stopping"
)

// RunProject is generated from the OpenAPI schema.
type RunProject struct {
	Project string `json:"project"`
}

// RunStatus stopped_budget: the run reached its max_cost_usd (resume with a higher cap). stopped_balance: the workspace ran out of balance on Cloud (top up, then resume; the cap is unchanged). Both keep their checkpoints.
type RunStatus string

// Values of RunStatus.
const (
	RunStatusQueued         RunStatus = "queued"
	RunStatusRunning        RunStatus = "running"
	RunStatusCompleted      RunStatus = "completed"
	RunStatusFailed         RunStatus = "failed"
	RunStatusCancelled      RunStatus = "cancelled"
	RunStatusStoppedBudget  RunStatus = "stopped_budget"
	RunStatusStoppedBalance RunStatus = "stopped_balance"
)

// SampleContinuation The next turn of a multi-turn rollout: `tokens` is the trajectory so far (prompt and sampled tokens, ending with the last sampled turn's end-of-turn token), `messages` the whole conversation ending with the environment's new messages. The worker renders the conversation with the pinned template; when it starts with `decode(tokens)` the prompt is `tokens` plus the rendered rest (sampled tokens are never re-tokenized), else the template rewrote history and the prompt is a fresh render (`reset: true`). Inkling compares complete assistant turns, ignoring display names filtered from the response. A prefix ending inside an edited turn resets even if its text matches. Later complete turns can follow the matched history. `max_tokens` is clamped to what fits `max_seq_len`; no room at all is `finish_reason: context_full` with no tokens.
type SampleContinuation struct {
	Tokens   Tensor                      `json:"tokens"`
	Messages []ChatMessage               `json:"messages"`
	Tools    []map[string]any            `json:"tools,omitzero"`
	Thinking *SampleContinuationThinking `json:"thinking,omitempty"`
	// PreserveThinking Keep earlier turns' reasoning in the render, so a new user turn doesn't rewrite history (no reset) on templates that drop it.
	PreserveThinking *bool            `json:"preserve_thinking,omitempty"`
	ReasoningEffort  *ReasoningEffort `json:"reasoning_effort,omitempty"`
}

// SampleContinuationThinking is an enumeration of allowed values.
type SampleContinuationThinking string

// Values of SampleContinuationThinking.
const (
	SampleContinuationThinkingAuto SampleContinuationThinking = "auto"
	SampleContinuationThinkingOn   SampleContinuationThinking = "on"
	SampleContinuationThinkingOff  SampleContinuationThinking = "off"
)

// SamplePrompt is a union of object shapes; set the fields of exactly one variant.
type SamplePrompt struct {
	Tokens          *Tensor               `json:"tokens,omitempty"`
	Media           []MediaItem           `json:"media,omitzero"`
	Messages        []ChatMessage         `json:"messages,omitzero"`
	Tools           []map[string]any      `json:"tools,omitzero"`
	Thinking        *SamplePromptThinking `json:"thinking,omitempty"`
	ReasoningEffort *ReasoningEffort      `json:"reasoning_effort,omitempty"`
	Continue        *SampleContinuation   `json:"continue,omitempty"`
}

// SamplePromptThinking is an enumeration of allowed values.
type SamplePromptThinking string

// Values of SamplePromptThinking.
const (
	SamplePromptThinkingAuto SamplePromptThinking = "auto"
	SamplePromptThinkingOn   SamplePromptThinking = "on"
	SamplePromptThinkingOff  SamplePromptThinking = "off"
)

// SampleRequest is generated from the OpenAPI schema.
type SampleRequest struct {
	// Seq This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.
	Seq         int            `json:"seq"`
	Prompts     []SamplePrompt `json:"prompts"`
	NumSamples  *int           `json:"num_samples,omitempty"`
	MaxTokens   int            `json:"max_tokens"`
	Temperature *float64       `json:"temperature,omitempty"`
	TopP        *float64       `json:"top_p,omitempty"`
	// TopK Keep only the top K tokens before sampling (omitted or null: disabled).
	TopK *int `json:"top_k,omitempty"`
	// TopLogprobs Number of highest-probability `(token_id, logprob)` pairs to return per generated token from the processed distribution (default 0: omitted).
	TopLogprobs *int `json:"top_logprobs,omitempty"`
	// PromptLogprobs Return per-prompt-token logprobs under the active weights (`float32` length `len(prompt_tokens)`, index 0 is `0.0`; default false).
	PromptLogprobs *bool `json:"prompt_logprobs,omitempty"`
	// Stop Stop strings and token ids; they replace the base's stop tokens (the trainer's `stop_token_ids`). `[]`: run to `max_tokens`. A stop token is kept in `tokens`.
	Stop []any `json:"stop,omitzero"`
	// Seed Reproducible sampling for the same request. On a snapshot, a seeded op runs alone (not batched with others).
	Seed *int `json:"seed,omitempty"`
	// Stream Emit incremental token deltas to `GET /v1/trainers/{id}/ops/{op_id}/stream` (SSE) while generating. Streaming snapshot samples run alone (never coalesced) for minimal time-to-first-token.
	Stream *bool `json:"stream,omitempty"`
	// Weights Weights to sample with (default `"current"`). `"base"` disables the LoRA; `"initial"` uses the starting adapter; `"checkpoint:<id>"` or `"artifact:<id>"` hot-swaps a compatible PEFT LoRA adapter on a `mode: "sample"` session.
	Weights *string `json:"weights,omitempty"`
}

// SampleResult Per prompt: `prompt_tokens` (int32; a chat prompt as rendered with its generation header, a `continue` as `tokens` plus the rendered rest), optional `prompt_logprobs` (float32, length `len(prompt_tokens)`, index 0 is `0.0`, present when `prompt_logprobs: true`), and its samples. Train on `prompt_tokens + tokens`, never on re-rendered messages.
type SampleResult struct {
	Type    SampleResultType          `json:"type"`
	Results []SampleResultResultsItem `json:"results"`
}

// SampleResultResultsItem is generated from the OpenAPI schema.
type SampleResultResultsItem struct {
	PromptTokens   Tensor  `json:"prompt_tokens"`
	PromptLogprobs *Tensor `json:"prompt_logprobs,omitempty"`
	// Reset A `continue` whose template rewrote history: `prompt_tokens` are a fresh render, not `tokens` plus a delta (the trajectory starts a new segment). False for other prompts.
	Reset   bool            `json:"reset"`
	Samples []TrainerSample `json:"samples"`
}

// SampleResultType is an enumeration of allowed values.
type SampleResultType string

// Values of SampleResultType.
const (
	SampleResultTypeSample SampleResultType = "sample"
)

// SampledAssistantMessage The sample parsed with the base's template (reasoning and OpenAI-style tool calls, `arguments` a JSON string), from its tokens decoded with special tokens kept. Unparseable markup stays in `content` and `parsed` is false.
type SampledAssistantMessage struct {
	Role             SampledAssistantMessageRole            `json:"role"`
	Content          string                                 `json:"content"`
	ReasoningContent *string                                `json:"reasoning_content,omitempty"`
	ToolCalls        []SampledAssistantMessageToolCallsItem `json:"tool_calls,omitzero"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownSampledAssistantMessageFields = map[string]bool{
	"role":              true,
	"content":           true,
	"reasoning_content": true,
	"tool_calls":        true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m SampledAssistantMessage) MarshalJSON() ([]byte, error) {
	type plain SampledAssistantMessage
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *SampledAssistantMessage) UnmarshalJSON(data []byte) error {
	type plain SampledAssistantMessage
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownSampledAssistantMessageFields)
	if err != nil {
		return err
	}
	*m = SampledAssistantMessage(p)
	m.AdditionalProperties = extra
	return nil
}

// SampledAssistantMessageRole is an enumeration of allowed values.
type SampledAssistantMessageRole string

// Values of SampledAssistantMessageRole.
const (
	SampledAssistantMessageRoleAssistant SampledAssistantMessageRole = "assistant"
)

// SampledAssistantMessageToolCallsItem is generated from the OpenAPI schema.
type SampledAssistantMessageToolCallsItem struct {
	ID       string                                       `json:"id"`
	Type     SampledAssistantMessageToolCallsItemType     `json:"type"`
	Function SampledAssistantMessageToolCallsItemFunction `json:"function"`
}

// SampledAssistantMessageToolCallsItemFunction is generated from the OpenAPI schema.
type SampledAssistantMessageToolCallsItemFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// SampledAssistantMessageToolCallsItemType is an enumeration of allowed values.
type SampledAssistantMessageToolCallsItemType string

// Values of SampledAssistantMessageToolCallsItemType.
const (
	SampledAssistantMessageToolCallsItemTypeFunction SampledAssistantMessageToolCallsItemType = "function"
)

// SaveStateRequest is generated from the OpenAPI schema.
type SaveStateRequest struct {
	// Seq This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.
	Seq  int     `json:"seq"`
	Name *string `json:"name,omitempty"`
	// TTLS Optional TTL in seconds (300 to 7776000). Omitted or null keeps this checkpoint permanent.
	TTLS *int `json:"ttl_s,omitempty"`
	// Metadata Optional user metadata JSON object (at most 16 KiB serialized UTF-8) stored on the checkpoint.
	Metadata map[string]any `json:"metadata,omitempty"`
}

// SaveStateResult is generated from the OpenAPI schema.
type SaveStateResult struct {
	Type       SaveStateResultType       `json:"type"`
	Checkpoint SaveStateResultCheckpoint `json:"checkpoint"`
}

// SaveStateResultCheckpoint is generated from the OpenAPI schema.
type SaveStateResultCheckpoint struct {
	ID        string         `json:"id"`
	Step      int            `json:"step"`
	Name      *string        `json:"name,omitempty"`
	ExpiresAt *string        `json:"expires_at,omitempty"`
	Metadata  map[string]any `json:"metadata,omitempty"`
}

// SaveStateResultType is an enumeration of allowed values.
type SaveStateResultType string

// Values of SaveStateResultType.
const (
	SaveStateResultTypeSaveState SaveStateResultType = "save_state"
)

// ScoreDatasetRequest is generated from the OpenAPI schema.
type ScoreDatasetRequest struct {
	Rubric []EvalRubricItem `json:"rubric"`
	// Version Dataset version to score (default: the current version).
	Version *int `json:"version,omitempty"`
	// Name Name of the scoring job (default `<dataset>-score`).
	Name  *string `json:"name,omitempty"`
	Limit *int    `json:"limit,omitempty"`
}

// SimpoLoss Simple Preference Optimization over paired chosen/rejected datums (`[chosen_0, rejected_0, ...]`). Uses length-normalized average log-probs `avg_lp = sum(w * lp) / sum(w)` with per-pair loss `-log_sigmoid(beta * (avg_lp_chosen - avg_lp_rejected) - gamma)`. Reads `weights` (or chat datums).
type SimpoLoss struct {
	Type SimpoLossType `json:"type"`
	// Scale Default `1 / num_pairs` of this call.
	Scale *float64 `json:"scale,omitempty"`
	Beta  *float64 `json:"beta,omitempty"`
	Gamma *float64 `json:"gamma,omitempty"`
}

// SimpoLossType is an enumeration of allowed values.
type SimpoLossType string

// Values of SimpoLossType.
const (
	SimpoLossTypeSimpo SimpoLossType = "simpo"
)

// Snapshot is generated from the OpenAPI schema.
type Snapshot struct {
	TrainerID string `json:"trainer_id"`
	// Seq The snapshot op's seq: its id within the trainer.
	Seq int `json:"seq"`
	// Step The optimizer step it froze (null while pending).
	Step         *int           `json:"step"`
	Status       SnapshotStatus `json:"status"`
	CreatedAt    string         `json:"created_at"`
	LastSampleAt *string        `json:"last_sample_at"`
	ReleasedAt   *string        `json:"released_at"`
}

// SnapshotRequest Freeze the adapter as it is after the ops before this one: a snapshot to sample from (`/snapshots/{seq}/sample`) while training goes on.
type SnapshotRequest struct {
	// Seq This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.
	Seq int `json:"seq"`
}

// SnapshotResult is generated from the OpenAPI schema.
type SnapshotResult struct {
	Type     SnapshotResultType     `json:"type"`
	Snapshot SnapshotResultSnapshot `json:"snapshot"`
}

// SnapshotResultSnapshot is generated from the OpenAPI schema.
type SnapshotResultSnapshot struct {
	Seq  int `json:"seq"`
	Step int `json:"step"`
}

// SnapshotResultType is an enumeration of allowed values.
type SnapshotResultType string

// Values of SnapshotResultType.
const (
	SnapshotResultTypeSnapshot SnapshotResultType = "snapshot"
)

// SnapshotSampleRequest is generated from the OpenAPI schema.
type SnapshotSampleRequest struct {
	Prompts     []SamplePrompt `json:"prompts"`
	NumSamples  *int           `json:"num_samples,omitempty"`
	MaxTokens   int            `json:"max_tokens"`
	Temperature *float64       `json:"temperature,omitempty"`
	TopP        *float64       `json:"top_p,omitempty"`
	// TopK Keep only the top K tokens before sampling (omitted or null: disabled).
	TopK *int `json:"top_k,omitempty"`
	// TopLogprobs Number of highest-probability `(token_id, logprob)` pairs to return per generated token from the processed distribution (default 0: omitted).
	TopLogprobs *int `json:"top_logprobs,omitempty"`
	// PromptLogprobs Return per-prompt-token logprobs under the active weights (`float32` length `len(prompt_tokens)`, index 0 is `0.0`; default false).
	PromptLogprobs *bool `json:"prompt_logprobs,omitempty"`
	// Stop Stop strings and token ids; they replace the base's stop tokens (the trainer's `stop_token_ids`). `[]`: run to `max_tokens`. A stop token is kept in `tokens`.
	Stop []any `json:"stop,omitzero"`
	// Seed Reproducible sampling for the same request. On a snapshot, a seeded op runs alone (not batched with others).
	Seed *int `json:"seed,omitempty"`
	// Stream Emit incremental token deltas to `GET /v1/trainers/{id}/ops/{op_id}/stream` (SSE) while generating. Streaming snapshot samples run alone (never coalesced) for minimal time-to-first-token.
	Stream *bool `json:"stream,omitempty"`
	// RequestKey Makes the POST idempotent: a resend with the same key and body returns the op it created (200); the same key with another body is `409 request_key_conflict`.
	RequestKey string `json:"request_key"`
	// DeadlineS A sample still queued this long after its POST fails `deadline_exceeded`, unrun and unbilled (a crashed client's turns don't run).
	DeadlineS *int `json:"deadline_s,omitempty"`
}

// SnapshotStatus pending: its op has not run yet (samples queue and run once it has); live: frozen weights on the worker; released: gone (its queued samples failed `snapshot_released`).
type SnapshotStatus string

// Values of SnapshotStatus.
const (
	SnapshotStatusPending  SnapshotStatus = "pending"
	SnapshotStatusLive     SnapshotStatus = "live"
	SnapshotStatusReleased SnapshotStatus = "released"
)

// Source An observability provider synced into one dataset. A source feeds exactly one dataset; a dataset can have several sources. Deleting the dataset deletes its sources; removing a source keeps the dataset.
type Source struct {
	// ID Source id (`src_` and 24 hex characters).
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	// Dataset The dataset the source syncs into (one per source).
	Dataset  string             `json:"dataset"`
	Provider SourceProviderType `json:"provider"`
	// Schedule Five-field UTC cron; null when the source syncs only on request.
	Schedule *string `json:"schedule"`
	// SampleRate The share of traces synced (1: all).
	SampleRate float64 `json:"sample_rate"`
	// MaxRecordsPerSync At most this many new traces per sync; null for no cap.
	MaxRecordsPerSync *int `json:"max_records_per_sync"`
	// MaxRecordsPerDay At most this many new traces per UTC day; null for no cap.
	MaxRecordsPerDay *int `json:"max_records_per_day"`
	// RecordsToday New traces synced so far this UTC day (what max_records_per_day counts).
	RecordsToday int `json:"records_today"`
	// VersionInterval Legacy scheduled-worker publish interval in seconds. Current workers publish their changes on every sync.
	VersionInterval int `json:"version_interval"`
	// PendingRecords Records scheduled syncs fetched that wait for the next dataset version.
	PendingRecords int `json:"pending_records"`
	// NextSyncAt When the schedule fires next (null without a schedule or while paused). After a failed sync the schedule backs off: twice its interval per consecutive failure, at most an hour.
	NextSyncAt *string `json:"next_sync_at"`
	// Status `paused` after 10 consecutive failed syncs: the schedule stops firing. A manual sync, or rotating its integration's credentials, resumes it.
	Status SourceStatus `json:"status"`
	// PausedReason Why the source is paused (null while active).
	PausedReason *string `json:"paused_reason"`
	// LastError The error of the last failed sync (provider keys redacted); cleared by a successful sync.
	LastError *string `json:"last_error"`
	// LastErrorAt When the last sync failed; null if none has.
	LastErrorAt *string `json:"last_error_at"`
	// ConsecutiveFailures Failed syncs since the last successful one.
	ConsecutiveFailures int `json:"consecutive_failures"`
	// PendingFull A full sync was requested while another sync ran; it is queued as soon as that one ends.
	PendingFull bool `json:"pending_full"`
	// LastSyncedAt When the last successful sync finished.
	LastSyncedAt *string `json:"last_synced_at"`
	// ReconciliationSeconds How far back incremental syncs periodically reread time-ordered streams. Zero for providers with change cursors.
	ReconciliationSeconds *int `json:"reconciliation_seconds,omitempty"`
	// LastSync The most recent sync, running or finished.
	LastSync  *SourceSync `json:"last_sync"`
	CreatedAt string      `json:"created_at"`
	UpdatedAt string      `json:"updated_at"`
}

// SourceManifest Import a completed Langfuse blob export. Stage its JSON manifest and data files through POST /v1/uploads with purpose dataset_import. Repeat the same manifest to continue a bounded batch.
type SourceManifest struct {
	// Key The original Langfuse manifest object key.
	Key      string `json:"key"`
	UploadID string `json:"upload_id"`
	// Files Staged uploads of the manifest's nonempty enriched observation and score files, matched by exact object key.
	Files []SourceManifestFile `json:"files"`
}

// SourceManifestFile is generated from the OpenAPI schema.
type SourceManifestFile struct {
	Key      string `json:"key"`
	UploadID string `json:"upload_id"`
}

// SourceProvider is generated from the OpenAPI schema.
type SourceProvider struct {
	// Kind One of langfuse, langsmith, braintrust, posthog, gradiated; anything else is 422 source_provider_unsupported. Optional with `integration` (the integration's provider); one of the two is required.
	Kind *string `json:"kind,omitempty"`
	// Integration Name of the integration to read through (its host and credentials). Optional when the workspace has exactly one integration of this provider; with several, 422 integration_ambiguous lists them. Not used by 'gradiated'.
	Integration *string `json:"integration,omitempty"`
	// Project The provider project to read. Required for braintrust (project id or name) and posthog (numeric project id); optional elsewhere (LangSmith project).
	Project *string `json:"project,omitempty"`
	// Filters Which traces to sync; a trace must match every key. Values are a string or a list (any of which matches) unless noted: `tags` (list: every tag), `environment`, `model`, `version`, `release`, `name` (trace name or route), `user_id`, `session_id`, `metadata` (`{key: value}`, each equal), `from`/`to` (ISO 8601: the trace started in [from, to)), `has_feedback` (true: a score or a correction) and `min_score` (a number every score must reach, or `{name: number}`). Score filters are judged on the merged dataset, so feedback that arrives later still counts. LangSmith also takes `filter` (a LangSmith filter expression, AND-ed); gradiated takes `models`, `tasks` and `versions`. Any other key is 422 source_filter_unsupported. The response holds the effective filters (single values as lists).
	Filters map[string]any `json:"filters,omitempty"`
}

// SourceProviderType is generated from the OpenAPI schema.
type SourceProviderType struct {
	Kind SourceProviderTypeKind `json:"kind"`
	// Integration The integration it reads through (null for 'gradiated').
	Integration *string `json:"integration"`
	Project     *string `json:"project"`
	// Filters The effective filters: validated, with single values as lists.
	Filters map[string]any `json:"filters"`
}

// SourceProviderTypeKind is an enumeration of allowed values.
type SourceProviderTypeKind string

// Values of SourceProviderTypeKind.
const (
	SourceProviderTypeKindLangfuse   SourceProviderTypeKind = "langfuse"
	SourceProviderTypeKindLangsmith  SourceProviderTypeKind = "langsmith"
	SourceProviderTypeKindBraintrust SourceProviderTypeKind = "braintrust"
	SourceProviderTypeKindPosthog    SourceProviderTypeKind = "posthog"
	SourceProviderTypeKindGradiated  SourceProviderTypeKind = "gradiated"
)

// SourceStatus `paused` after 10 consecutive failed syncs: the schedule stops firing. A manual sync, or rotating its integration's credentials, resumes it.
type SourceStatus string

// Values of SourceStatus.
const (
	SourceStatusActive SourceStatus = "active"
	SourceStatusPaused SourceStatus = "paused"
)

// SourceSync is generated from the OpenAPI schema.
type SourceSync struct {
	ImportID       string           `json:"import_id"`
	Status         SourceSyncStatus `json:"status"`
	Full           bool             `json:"full"`
	DatasetVersion *int             `json:"dataset_version"`
	Error          *string          `json:"error"`
	CreatedAt      string           `json:"created_at"`
	FinishedAt     *string          `json:"finished_at"`
	Sync           *SourceSyncStats `json:"sync,omitempty"`
}

// SourceSyncInvocation is generated from the OpenAPI schema.
type SourceSyncInvocation struct {
	Disposition       SourceSyncInvocationDisposition `json:"disposition"`
	RetryAfterSeconds *int                            `json:"retry_after_seconds"`
}

// SourceSyncInvocationDisposition is an enumeration of allowed values.
type SourceSyncInvocationDisposition string

// Values of SourceSyncInvocationDisposition.
const (
	SourceSyncInvocationDispositionQueued SourceSyncInvocationDisposition = "queued"
	SourceSyncInvocationDispositionActive SourceSyncInvocationDisposition = "active"
	SourceSyncInvocationDispositionReused SourceSyncInvocationDisposition = "reused"
)

// SourceSyncStats is generated from the OpenAPI schema.
type SourceSyncStats struct {
	FetchedTraces  int     `json:"fetched_traces"`
	FetchedScores  int     `json:"fetched_scores"`
	NewRows        int     `json:"new_rows"`
	UpdatedRows    int     `json:"updated_rows"`
	FilteredRows   int     `json:"filtered_rows"`
	DeferredRows   int     `json:"deferred_rows"`
	SampledOutRows int     `json:"sampled_out_rows"`
	CappedRows     int     `json:"capped_rows"`
	ErrorCount     int     `json:"error_count"`
	From           *string `json:"from"`
	To             *string `json:"to"`
	ReconciledFrom *string `json:"reconciled_from"`
	HasMore        bool    `json:"has_more"`
}

// SourceSyncStatus is an enumeration of allowed values.
type SourceSyncStatus string

// Values of SourceSyncStatus.
const (
	SourceSyncStatusQueued    SourceSyncStatus = "queued"
	SourceSyncStatusRunning   SourceSyncStatus = "running"
	SourceSyncStatusCompleted SourceSyncStatus = "completed"
	SourceSyncStatusFailed    SourceSyncStatus = "failed"
)

// SplitSpec is generated from the OpenAPI schema.
type SplitSpec struct {
	Strategy     *SplitSpecStrategy `json:"strategy,omitempty"`
	EvalFraction *float64           `json:"eval_fraction,omitempty"`
	Seed         *int               `json:"seed,omitempty"`
}

// SplitSpecStrategy is an enumeration of allowed values.
type SplitSpecStrategy string

// Values of SplitSpecStrategy.
const (
	SplitSpecStrategyBySession SplitSpecStrategy = "by_session"
	SplitSpecStrategyByGroup   SplitSpecStrategy = "by_group"
	SplitSpecStrategyRandom    SplitSpecStrategy = "random"
)

// StableReinforceLoss `scale * sum(w * (-min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A) + kl_coef * k3))` with asymmetric clipping (default `clip_low=0.2`, `clip_high=0.28`) and optional non-negative Schulman k3 KL penalty. Reads `weights`, `sampling_logprobs` and `advantages`.
type StableReinforceLoss struct {
	Type StableReinforceLossType `json:"type"`
	// Scale Default `1 / sum(weights)` of this call.
	Scale    *float64 `json:"scale,omitempty"`
	ClipLow  *float64 `json:"clip_low,omitempty"`
	ClipHigh *float64 `json:"clip_high,omitempty"`
	KLCoef   *float64 `json:"kl_coef,omitempty"`
}

// StableReinforceLossType is an enumeration of allowed values.
type StableReinforceLossType string

// Values of StableReinforceLossType.
const (
	StableReinforceLossTypeStableReinforce StableReinforceLossType = "stable_reinforce"
)

// SyncSourceRequest is generated from the OpenAPI schema.
type SyncSourceRequest struct {
	// Full Rescan the entire provider history using the same merge rules, applying the source's current filters and sample rate to every record it rereads. A record that no longer matches is hidden in the new version; a missing provider object does not remove a dataset record.
	Full *bool `json:"full,omitempty"`
	// From Repair events with provider query timestamps at or after this time. Requires to; does not move the forward checkpoint.
	From *string `json:"from,omitempty"`
	// To Exclusive end of a repair range. Requires from.
	To *string `json:"to,omitempty"`
	// Replay Remap raw provider objects stored in the dataset without fetching them from the provider.
	Replay   *bool           `json:"replay,omitempty"`
	Manifest *SourceManifest `json:"manifest,omitempty"`
}

// Tensor A 1-D array: `dtype` (int32 or float32, little-endian) and its bytes in standard base64. The SDKs take and return numpy/torch arrays (Python) or typed arrays.
type Tensor struct {
	Dtype TensorDtype `json:"dtype"`
	B64   string      `json:"b64"`
}

// TensorDtype is an enumeration of allowed values.
type TensorDtype string

// Values of TensorDtype.
const (
	TensorDtypeInt32   TensorDtype = "int32"
	TensorDtypeFloat32 TensorDtype = "float32"
)

// TopLogprob is generated from the OpenAPI schema.
type TopLogprob struct {
	TokenID int     `json:"token_id"`
	Logprob float64 `json:"logprob"`
}

// TrainableModel is generated from the OpenAPI schema.
type TrainableModel struct {
	ID     string               `json:"id"`
	HFRepo *string              `json:"hf_repo"`
	Family TrainableModelFamily `json:"family"`
	// Modalities Input modalities the model accepts (`text`, `image`, `audio`).
	Modalities               []Modality                   `json:"modalities"`
	Adapters                 []TrainableModelAdaptersItem `json:"adapters"`
	Recipes                  []RecipeKind                 `json:"recipes"`
	DefaultFor               []RecipeKind                 `json:"default_for"`
	PricePerMillionTokensUSD float64                      `json:"price_per_million_tokens_usd"`
	MaxContextTokens         int                          `json:"max_context_tokens"`
	TemplateRevision         string                       `json:"template_revision"`
	CalibratedLrs            map[string]float64           `json:"calibrated_lrs"`
	// MinGPUMemoryGb GPU memory (GB) training this base needs at the recipe defaults, measured on an H100 80 GB. v0 trains on one GPU, and runs.plan refuses (422 model_exceeds_gpu_memory) a run that needs more than 80 GB. Null when unknown.
	MinGPUMemoryGb *float64 `json:"min_gpu_memory_gb"`
	// DefaultPooling Encoder models only: native pooling mode used when recipe.pool is omitted ('cls' for BGE, 'mean' for mean-pooled encoders, 'last_token' for causal-architecture encoders).
	DefaultPooling *TrainableModelDefaultPooling `json:"default_pooling,omitempty"`
}

// TrainableModelAdaptersItem is an enumeration of allowed values.
type TrainableModelAdaptersItem string

// Values of TrainableModelAdaptersItem.
const (
	TrainableModelAdaptersItemLora        TrainableModelAdaptersItem = "lora"
	TrainableModelAdaptersItemPrefixKv    TrainableModelAdaptersItem = "prefix_kv"
	TrainableModelAdaptersItemFrozenHead  TrainableModelAdaptersItem = "frozen_head"
	TrainableModelAdaptersItemEncoderFull TrainableModelAdaptersItem = "encoder_full"
)

// TrainableModelDefaultPooling Encoder models only: native pooling mode used when recipe.pool is omitted ('cls' for BGE, 'mean' for mean-pooled encoders, 'last_token' for causal-architecture encoders).
type TrainableModelDefaultPooling string

// Values of TrainableModelDefaultPooling.
const (
	TrainableModelDefaultPoolingMean      TrainableModelDefaultPooling = "mean"
	TrainableModelDefaultPoolingCls       TrainableModelDefaultPooling = "cls"
	TrainableModelDefaultPoolingLastToken TrainableModelDefaultPooling = "last_token"
)

// TrainableModelFamily is an enumeration of allowed values.
type TrainableModelFamily string

// Values of TrainableModelFamily.
const (
	TrainableModelFamilyLlm     TrainableModelFamily = "llm"
	TrainableModelFamilyEncoder TrainableModelFamily = "encoder"
)

// Trainer is generated from the OpenAPI schema.
type Trainer struct {
	// ProjectID Project containing this run in its workspace.
	ProjectID *string `json:"project_id,omitempty"`
	// ID `trn_` and 24 hex.
	ID   string `json:"id"`
	Name string `json:"name"`
	// Model The base model.
	Model string `json:"model"`
	// Modalities Input modalities accepted by this trainer's base model (`text`, `image`, `audio`).
	Modalities []Modality         `json:"modalities"`
	Mode       TrainerMode        `json:"mode"`
	Task       *TrainerTask       `json:"task,omitempty"`
	Adapter    TrainerAdapterType `json:"adapter"`
	Status     TrainerStatus      `json:"status"`
	// Step Optimizer steps taken.
	Step int `json:"step"`
	// TotalSteps Optional target optimizer step count configured at creation (null if unset).
	TotalSteps *int `json:"total_steps,omitempty"`
	// NextSeq The `seq` the next op must carry.
	NextSeq int `json:"next_seq"`
	// PendingOps Train-lane ops (the seq-ordered ones) submitted and not finished yet.
	PendingOps int `json:"pending_ops"`
	// Closing `close` was called: the ops already submitted run (with abort, the ones the worker has not taken fail), then it closes. It takes no new op.
	Closing      bool `json:"closing"`
	MaxSnapshots int  `json:"max_snapshots"`
	SnapshotTTLS int  `json:"snapshot_ttl_s"`
	// CheckpointTTLS Configured TTL in seconds for automatic `autosave`/`park` checkpoints (null: server default retention).
	CheckpointTTLS *int `json:"checkpoint_ttl_s,omitempty"`
	// SampleQueue Sample-lane ops (snapshot samples) waiting and running. At most 1024 together (`429 sample_queue_full`).
	SampleQueue TrainerSampleQueue `json:"sample_queue"`
	// Utilization Cumulative worker compute time per lane (`train_s`: train-lane ops, `sample_s`: sample-lane batches) and wall time spent loaded (`ready_s`). The GPU's busy fraction over an interval is the change in `train_s + sample_s` over the change in `ready_s`.
	Utilization TrainerUtilization `json:"utilization"`
	Usage       TrainerUsage       `json:"usage"`
	MaxCostUSD  float64            `json:"max_cost_usd"`
	// ReservedCostUSD The worst-case cost of the pending ops. An op is refused (`budget_exceeded`) when spent + reserved + its worst case would pass `max_cost_usd`.
	ReservedCostUSD       float64 `json:"reserved_cost_usd"`
	PricePerMillionTokens float64 `json:"price_per_million_tokens"`
	// CalibratedLrs Calibrated learning rates for this trainer's base model by objective (`sft`, `rl`, `dpo`, ...); empty when uncalibrated.
	CalibratedLrs map[string]float64 `json:"calibrated_lrs"`
	IdleTimeoutS  int                `json:"idle_timeout_s"`
	// MaxSeqLen The longest datum (and sample prompt + max_tokens) it takes.
	MaxSeqLen int `json:"max_seq_len"`
	// Tokenizer The base's tokenizer (Hugging Face repo and revision) for raw-token clients; null until a worker has loaded the trainer once.
	Tokenizer        *TrainerTokenizer `json:"tokenizer"`
	TemplateRevision *string           `json:"template_revision"`
	// StopTokenIDs Where `sample` stops by default (end of turn, end of text).
	StopTokenIDs []int `json:"stop_token_ids"`
	// QueueMessage While queued: why it waits (GPU capacity, the workspace's limit).
	QueueMessage   *string `json:"queue_message"`
	FromArtifact   *string `json:"from_artifact"`
	FromCheckpoint *string `json:"from_checkpoint"`
	// LastCheckpoint The latest saved state (a save_state, an autosave, a park or the close): what `from_checkpoint` resumes after a failure.
	LastCheckpoint *string `json:"last_checkpoint"`
	Error          *string `json:"error"`
	CreatedAt      string  `json:"created_at"`
	ClosedAt       *string `json:"closed_at"`
	// LoggedMetrics Recent client-logged scalar metrics series, ordered oldest to newest (included on GET /v1/trainers/{id}).
	LoggedMetrics []TrainerMetricPoint `json:"logged_metrics,omitzero"`
	// ConsoleURL Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
	ConsoleURL *string `json:"console_url,omitempty"`
}

// TrainerAdapter Which weights to update. Language models use LoRA. Encoders update all weights with encoder_full. A trainer from an artifact or checkpoint inherits those settings.
type TrainerAdapter struct {
	Kind *TrainerAdapterKind `json:"kind,omitempty"`
	// Rank LoRA rank. Inkling 2 Mini supports ranks up to 32.
	Rank  *int `json:"rank,omitempty"`
	Alpha *int `json:"alpha,omitempty"`
	// TrainMultimodalProjector Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false).
	TrainMultimodalProjector *bool `json:"train_multimodal_projector,omitempty"`
}

// TrainerAdapterKind is an enumeration of allowed values.
type TrainerAdapterKind string

// Values of TrainerAdapterKind.
const (
	TrainerAdapterKindLora        TrainerAdapterKind = "lora"
	TrainerAdapterKindEncoderFull TrainerAdapterKind = "encoder_full"
)

// TrainerAdapterType is generated from the OpenAPI schema.
type TrainerAdapterType struct {
	Kind                     TrainerAdapterTypeKind `json:"kind"`
	Rank                     *int                   `json:"rank,omitempty"`
	Alpha                    *int                   `json:"alpha,omitempty"`
	TrainMultimodalProjector *bool                  `json:"train_multimodal_projector,omitempty"`
	Pooling                  *string                `json:"pooling,omitempty"`
}

// TrainerAdapterTypeKind is an enumeration of allowed values.
type TrainerAdapterTypeKind string

// Values of TrainerAdapterTypeKind.
const (
	TrainerAdapterTypeKindLora        TrainerAdapterTypeKind = "lora"
	TrainerAdapterTypeKindEncoderFull TrainerAdapterTypeKind = "encoder_full"
)

// TrainerEndpointTokenResponse is generated from the OpenAPI schema.
type TrainerEndpointTokenResponse struct {
	// Token Short-lived bearer / x-api-key token scoped strictly to OpenAI/Anthropic sampling on this trainer (and optional snapshot).
	Token       string `json:"token"`
	ExpiresAt   string `json:"expires_at"`
	TrainerID   string `json:"trainer_id"`
	SnapshotSeq *int   `json:"snapshot_seq"`
	// OpenaiBaseURL OpenAI-compatible base URL (pass as OPENAI_BASE_URL; SDK appends /chat/completions).
	OpenaiBaseURL string `json:"openai_base_url"`
	// AnthropicBaseURL Anthropic-compatible base URL (pass as ANTHROPIC_BASE_URL; SDK appends /v1/messages).
	AnthropicBaseURL string `json:"anthropic_base_url"`
}

// TrainerExportRequest is generated from the OpenAPI schema.
type TrainerExportRequest struct {
	// Seq This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.
	Seq int `json:"seq"`
	// Name The artifact's name (default: the trainer's).
	Name *string `json:"name,omitempty"`
}

// TrainerLoss is a union of object shapes; set the fields of exactly one variant.
type TrainerLoss struct {
	Type TrainerLossType `json:"type"`
	Temp *float64        `json:"temp,omitempty"`
	// Scale Multiplies `sum(weights * -logprobs)`. Default `1 / sum(weights)` of this call (the mean over trained tokens, SFTRecipe's per_token). Splitting one batch across calls: pass `1 / sum(weights)` of the whole batch.
	Scale             *float64         `json:"scale,omitempty"`
	ClipLow           *float64         `json:"clip_low,omitempty"`
	ClipHigh          *float64         `json:"clip_high,omitempty"`
	Beta              *float64         `json:"beta,omitempty"`
	KLCoef            *float64         `json:"kl_coef,omitempty"`
	Gamma             *float64         `json:"gamma,omitempty"`
	DesirableWeight   *float64         `json:"desirable_weight,omitempty"`
	UndesirableWeight *float64         `json:"undesirable_weight,omitempty"`
	Mode              *TrainerLossMode `json:"mode,omitempty"`
}

// TrainerLossMetrics Token accuracy is only available for language models. Over the tokens or datums the loss reads. The RL fields come with `importance_sampling`, `ppo`, `cispo`, `dro` and `stable_reinforce`; preference and reference diagnostics come with `simpo`, `orpo`, `kto`, `npo` and `kl_anchor`.
type TrainerLossMetrics struct {
	Tokens int `json:"tokens"`
	// TrainedTokens Tokens the loss reads (nonzero weight or coefficient).
	TrainedTokens int      `json:"trained_tokens"`
	TokenAccuracy *float64 `json:"token_accuracy,omitempty"`
	Truncated     *int     `json:"truncated,omitempty"`
	// KLSampleTrain RL losses: mean(sampling_logprob - logprob) over the trained tokens (k1; it can cancel to about 0).
	KLSampleTrain *float64 `json:"kl_sample_train,omitempty"`
	// KLSampleTrainV2 RL losses: 0.5 * mean((sampling_logprob - logprob)^2).
	KLSampleTrainV2 *float64 `json:"kl_sample_train_v2,omitempty"`
	// SampleTrainMaxDiff RL losses: max |sampling_logprob - logprob|.
	SampleTrainMaxDiff *float64 `json:"sample_train_max_diff,omitempty"`
	// Entropy RL losses: mean token-level Shannon entropy (`-sum(p * log p)`) of the current policy over the trained tokens.
	Entropy   *float64 `json:"entropy,omitempty"`
	RatioMean *float64 `json:"ratio_mean,omitempty"`
	RatioMax  *float64 `json:"ratio_max,omitempty"`
	// ClipFraction ppo, cispo, and stable_reinforce: the share of trained tokens whose ratio was clipped.
	ClipFraction *float64 `json:"clip_fraction,omitempty"`
	// PreferenceAccuracy simpo and orpo: fraction of preference pairs where chosen has higher length-normalized log-prob than rejected.
	PreferenceAccuracy *float64 `json:"preference_accuracy,omitempty"`
	// MarginMean simpo and orpo: mean reward margin (`beta * (avg_lp_chosen - avg_lp_rejected)`) or log-odds ratio (`log_odds_chosen - log_odds_rejected`).
	MarginMean *float64 `json:"margin_mean,omitempty"`
	// ChosenRewardMean simpo and kto: mean implicit reward on chosen / desirable sequences.
	ChosenRewardMean *float64 `json:"chosen_reward_mean,omitempty"`
	// RejectedRewardMean simpo and kto: mean implicit reward on rejected / undesirable sequences.
	RejectedRewardMean *float64 `json:"rejected_reward_mean,omitempty"`
	// SftLossMean orpo and kl_anchor: mean SFT negative log-likelihood component.
	SftLossMean *float64 `json:"sft_loss_mean,omitempty"`
	// OrLossMean orpo: mean odds-ratio preference loss component.
	OrLossMean *float64 `json:"or_loss_mean,omitempty"`
	// KLRef kto, npo and kl_anchor: reference divergence diagnostic (batch `z_ref` for kto, mean log-ratio for npo, mean KL penalty for kl_anchor).
	KLRef *float64 `json:"kl_ref,omitempty"`
	// RefDiffMax kto, npo and kl_anchor: max |logprob - ref_logprob| over trained tokens.
	RefDiffMax *float64 `json:"ref_diff_max,omitempty"`
}

// TrainerLossMode is an enumeration of allowed values.
type TrainerLossMode string

// Values of TrainerLossMode.
const (
	TrainerLossModeK3  TrainerLossMode = "k3"
	TrainerLossModeMse TrainerLossMode = "mse"
)

// TrainerLossType is an enumeration of allowed values.
type TrainerLossType string

// Values of TrainerLossType.
const (
	TrainerLossTypeInfonce            TrainerLossType = "infonce"
	TrainerLossTypeCrossEntropy       TrainerLossType = "cross_entropy"
	TrainerLossTypeLinear             TrainerLossType = "linear"
	TrainerLossTypeImportanceSampling TrainerLossType = "importance_sampling"
	TrainerLossTypePpo                TrainerLossType = "ppo"
	TrainerLossTypeCispo              TrainerLossType = "cispo"
	TrainerLossTypeDro                TrainerLossType = "dro"
	TrainerLossTypeStableReinforce    TrainerLossType = "stable_reinforce"
	TrainerLossTypeSimpo              TrainerLossType = "simpo"
	TrainerLossTypeOrpo               TrainerLossType = "orpo"
	TrainerLossTypeKto                TrainerLossType = "kto"
	TrainerLossTypeNpo                TrainerLossType = "npo"
	TrainerLossTypeKLAnchor           TrainerLossType = "kl_anchor"
)

// TrainerMetricPoint A client-logged scalar metrics snapshot (e.g. `mean_reward`, `mean_turns`, custom RL metrics) at a training step.
type TrainerMetricPoint struct {
	Step      int                `json:"step"`
	Metrics   map[string]float64 `json:"metrics"`
	Timestamp string             `json:"timestamp"`
}

// TrainerMode `train` (default): training and supported inference operations; `sample`: inference-only sampling session (no optimizer/gradients, higher vLLM KV-cache headroom, allows sampling any catalog LLM).
type TrainerMode string

// Values of TrainerMode.
const (
	TrainerModeTrain  TrainerMode = "train"
	TrainerModeSample TrainerMode = "sample"
)

// TrainerOp is generated from the OpenAPI schema.
type TrainerOp struct {
	// ID `op_` and 24 hex.
	ID        string `json:"id"`
	TrainerID string `json:"trainer_id"`
	// Seq Its place in the train lane; null on the sample lane.
	Seq  *int          `json:"seq"`
	Lane TrainerOpLane `json:"lane"`
	// SnapshotSeq A snapshot sample: the snapshot it samples from.
	SnapshotSeq *int `json:"snapshot_seq"`
	// RequestKey A snapshot sample's idempotency key.
	RequestKey *string          `json:"request_key"`
	Type       TrainerOpType    `json:"type"`
	Status     TrainerOpStatus  `json:"status"`
	Result     *TrainerOpResult `json:"result,omitempty"`
	// ResultURL A result over 256 KiB (forward log-probs, samples): a presigned GET of its JSON, valid 15 minutes. Results are kept 24 hours.
	ResultURL *string `json:"result_url"`
	// Error Why it failed: `invalid_datum`, `invalid_continuation`, `trainer_lost` (the worker died; ops after its last saved state are gone), `trainer_closed`, `op_failed`, `result_expired`, `snapshot_released`, `deadline_exceeded`, `result_too_large`.
	Error *TrainerOpError `json:"error"`
	Usage TrainerUsage    `json:"usage"`
	// ComputeMs Worker compute time (a sample-lane op: its batch's, shared by the ops batched together). `started_at` is when the worker took the op, which may be before it ran (prefetch).
	ComputeMs  *int    `json:"compute_ms"`
	CreatedAt  string  `json:"created_at"`
	StartedAt  *string `json:"started_at"`
	FinishedAt *string `json:"finished_at"`
}

// TrainerOpError `trainer_lost` also carries `checkpoint_id`, `step` and `last_applied_seq`: what to resume from and how many ops that loses.
type TrainerOpError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownTrainerOpErrorFields = map[string]bool{
	"code":    true,
	"message": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m TrainerOpError) MarshalJSON() ([]byte, error) {
	type plain TrainerOpError
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *TrainerOpError) UnmarshalJSON(data []byte) error {
	type plain TrainerOpError
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownTrainerOpErrorFields)
	if err != nil {
		return err
	}
	*m = TrainerOpError(p)
	m.AdditionalProperties = extra
	return nil
}

// TrainerOpLane train: the seq-ordered ops; sample: samples from a snapshot, which take no seq and run between train ops.
type TrainerOpLane string

// Values of TrainerOpLane.
const (
	TrainerOpLaneTrain  TrainerOpLane = "train"
	TrainerOpLaneSample TrainerOpLane = "sample"
)

// TrainerOpResult is a union of object shapes; set the fields of exactly one variant.
type TrainerOpResult struct {
	Type TrainerOpResultType `json:"type"`
	// Loss `scale * loss_sum`.
	Loss *float64 `json:"loss,omitempty"`
	// LossSum `sum(w * term)` before scale.
	LossSum *float64 `json:"loss_sum,omitempty"`
	// WeightSum `sum(w)`: the weights (or coefficients) the loss read.
	WeightSum  *float64            `json:"weight_sum,omitempty"`
	Metrics    *TrainerLossMetrics `json:"metrics,omitempty"`
	Embeddings [][]float64         `json:"embeddings,omitzero"`
	Logprobs   []Tensor            `json:"logprobs,omitzero"`
	Step       *int                `json:"step,omitempty"`
	GradNorm   *float64            `json:"grad_norm,omitempty"`
	// Skipped No gradients were pending: nothing changed.
	Skipped *bool `json:"skipped,omitempty"`
	// LR The numeric learning rate applied (resolved when `lr: "auto"` was requested).
	LR         *float64                     `json:"lr,omitempty"`
	Results    []TrainerOpResultResultsItem `json:"results,omitzero"`
	Checkpoint *TrainerOpResultCheckpoint   `json:"checkpoint,omitempty"`
	Artifact   *Artifact                    `json:"artifact,omitempty"`
	Data       []RenderedDatum              `json:"data,omitzero"`
	Snapshot   *TrainerOpResultSnapshot     `json:"snapshot,omitempty"`
}

// TrainerOpResultCheckpoint is generated from the OpenAPI schema.
type TrainerOpResultCheckpoint struct {
	ID        string         `json:"id"`
	Step      int            `json:"step"`
	Name      *string        `json:"name,omitempty"`
	ExpiresAt *string        `json:"expires_at,omitempty"`
	Metadata  map[string]any `json:"metadata,omitempty"`
}

// TrainerOpResultResultsItem is generated from the OpenAPI schema.
type TrainerOpResultResultsItem struct {
	PromptTokens   Tensor  `json:"prompt_tokens"`
	PromptLogprobs *Tensor `json:"prompt_logprobs,omitempty"`
	// Reset A `continue` whose template rewrote history: `prompt_tokens` are a fresh render, not `tokens` plus a delta (the trajectory starts a new segment). False for other prompts.
	Reset   bool            `json:"reset"`
	Samples []TrainerSample `json:"samples"`
}

// TrainerOpResultSnapshot is generated from the OpenAPI schema.
type TrainerOpResultSnapshot struct {
	Seq  int `json:"seq"`
	Step int `json:"step"`
}

// TrainerOpResultType is an enumeration of allowed values.
type TrainerOpResultType string

// Values of TrainerOpResultType.
const (
	TrainerOpResultTypeForwardBackward TrainerOpResultType = "forward_backward"
	TrainerOpResultTypeForward         TrainerOpResultType = "forward"
	TrainerOpResultTypeOptimStep       TrainerOpResultType = "optim_step"
	TrainerOpResultTypeSample          TrainerOpResultType = "sample"
	TrainerOpResultTypeSaveState       TrainerOpResultType = "save_state"
	TrainerOpResultTypeExport          TrainerOpResultType = "export"
	TrainerOpResultTypeRender          TrainerOpResultType = "render"
	TrainerOpResultTypeSnapshot        TrainerOpResultType = "snapshot"
)

// TrainerOpStatus is an enumeration of allowed values.
type TrainerOpStatus string

// Values of TrainerOpStatus.
const (
	TrainerOpStatusQueued  TrainerOpStatus = "queued"
	TrainerOpStatusRunning TrainerOpStatus = "running"
	TrainerOpStatusDone    TrainerOpStatus = "done"
	TrainerOpStatusFailed  TrainerOpStatus = "failed"
)

// TrainerOpType is an enumeration of allowed values.
type TrainerOpType string

// Values of TrainerOpType.
const (
	TrainerOpTypeForwardBackward TrainerOpType = "forward_backward"
	TrainerOpTypeForward         TrainerOpType = "forward"
	TrainerOpTypeOptimStep       TrainerOpType = "optim_step"
	TrainerOpTypeSample          TrainerOpType = "sample"
	TrainerOpTypeSaveState       TrainerOpType = "save_state"
	TrainerOpTypeExport          TrainerOpType = "export"
	TrainerOpTypeRender          TrainerOpType = "render"
	TrainerOpTypeSnapshot        TrainerOpType = "snapshot"
)

// TrainerRenderRequest is generated from the OpenAPI schema.
type TrainerRenderRequest struct {
	// Seq This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.
	Seq  int                            `json:"seq"`
	Data []TrainerRenderRequestDataItem `json:"data"`
}

// TrainerRenderRequestDataItem A chat the trainer renders with the base's pinned template into tokens, weight 1 on the trained assistant tokens and 0 elsewhere (`render` shows the result).
type TrainerRenderRequestDataItem struct {
	Messages []ChatMessage    `json:"messages"`
	Tools    []map[string]any `json:"tools,omitzero"`
	// TrainOn Which assistant turns get weight 1 (the rest of the chat is context), as in recipes.
	TrainOn         *TrainerRenderRequestDataItemTrainOn  `json:"train_on,omitempty"`
	Thinking        *TrainerRenderRequestDataItemThinking `json:"thinking,omitempty"`
	ReasoningEffort *ReasoningEffort                      `json:"reasoning_effort,omitempty"`
}

// TrainerRenderRequestDataItemThinking is an enumeration of allowed values.
type TrainerRenderRequestDataItemThinking string

// Values of TrainerRenderRequestDataItemThinking.
const (
	TrainerRenderRequestDataItemThinkingAuto TrainerRenderRequestDataItemThinking = "auto"
	TrainerRenderRequestDataItemThinkingOn   TrainerRenderRequestDataItemThinking = "on"
	TrainerRenderRequestDataItemThinkingOff  TrainerRenderRequestDataItemThinking = "off"
)

// TrainerRenderRequestDataItemTrainOn Which assistant turns get weight 1 (the rest of the chat is context), as in recipes.
type TrainerRenderRequestDataItemTrainOn string

// Values of TrainerRenderRequestDataItemTrainOn.
const (
	TrainerRenderRequestDataItemTrainOnLast         TrainerRenderRequestDataItemTrainOn = "last"
	TrainerRenderRequestDataItemTrainOnAllAssistant TrainerRenderRequestDataItemTrainOn = "all_assistant"
)

// TrainerSample `tokens` (int32): the sampled tokens, a stop token included. `logprobs` (float32, aligned with them): each token's log-prob in the distribution it was sampled from (the logits over `temperature`, truncated by `top_k` and renormalised over the `top_p` nucleus; at `temperature` 0, the plain log-probs), so importance ratios are exact. At temperature 1, top_p 1 and no top_k it is what `forward` scores, close but not bit-equal.
type TrainerSample struct {
	Tokens   Tensor `json:"tokens"`
	Logprobs Tensor `json:"logprobs"`
	// TopLogprobs Present when `top_logprobs > 0`: for each sampled token, up to K `(token_id, logprob)` pairs ordered highest logprob first.
	TopLogprobs [][]TopLogprob `json:"top_logprobs,omitzero"`
	Text        string         `json:"text"`
	// FinishReason stop: a stop token or string; length: `max_tokens` (or, on a `continue`, the room left in `max_seq_len`); context_full: a `continue` with no room left, no tokens.
	FinishReason TrainerSampleFinishReason `json:"finish_reason"`
	Message      SampledAssistantMessage   `json:"message"`
	// Parsed The reply parsed cleanly (no malformed tool call). False: `message.content` holds the raw text, which an environment gets as text.
	Parsed bool `json:"parsed"`
}

// TrainerSampleFinishReason stop: a stop token or string; length: `max_tokens` (or, on a `continue`, the room left in `max_seq_len`); context_full: a `continue` with no room left, no tokens.
type TrainerSampleFinishReason string

// Values of TrainerSampleFinishReason.
const (
	TrainerSampleFinishReasonStop        TrainerSampleFinishReason = "stop"
	TrainerSampleFinishReasonLength      TrainerSampleFinishReason = "length"
	TrainerSampleFinishReasonContextFull TrainerSampleFinishReason = "context_full"
)

// TrainerSampleQueue Sample-lane ops (snapshot samples) waiting and running. At most 1024 together (`429 sample_queue_full`).
type TrainerSampleQueue struct {
	Queued  int `json:"queued"`
	Running int `json:"running"`
}

// TrainerSessionSegment One contiguous token segment captured on the trainer's OpenAI/Anthropic sampling endpoint.
type TrainerSessionSegment struct {
	Tokens           Tensor      `json:"tokens"`
	Weights          Tensor      `json:"weights"`
	SamplingLogprobs Tensor      `json:"sampling_logprobs"`
	TurnIDs          Tensor      `json:"turn_ids"`
	Media            []MediaItem `json:"media,omitzero"`
}

// TrainerSessionTrajectory Token-aligned trajectory captured automatically from OpenAI/Anthropic endpoint turns for a trainer session.
type TrainerSessionTrajectory struct {
	RolloutID    string                        `json:"rollout_id"`
	SessionID    string                        `json:"session_id"`
	Messages     []map[string]any              `json:"messages"`
	Tools        []map[string]any              `json:"tools,omitzero"`
	Segments     []TrainerSessionSegment       `json:"segments"`
	Turns        int                           `json:"turns"`
	FinishReason string                        `json:"finish_reason"`
	Policy       map[string]any                `json:"policy"`
	Sampling     map[string]any                `json:"sampling"`
	Usage        TrainerSessionTrajectoryUsage `json:"usage"`
	Metrics      map[string]float64            `json:"metrics"`
}

// TrainerSessionTrajectoryUsage is generated from the OpenAPI schema.
type TrainerSessionTrajectoryUsage struct {
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	CostUSD          float64 `json:"cost_usd"`
}

// TrainerSessionsResponse is generated from the OpenAPI schema.
type TrainerSessionsResponse struct {
	Data []TrainerSessionTrajectory `json:"data"`
}

// TrainerStatus queued (waiting for a GPU), loading (a worker is loading the base and adapter), ready (running ops), parked (idle: its state is saved and no GPU is held; the next op resumes it), closed, failed (see `error`).
type TrainerStatus string

// Values of TrainerStatus.
const (
	TrainerStatusQueued  TrainerStatus = "queued"
	TrainerStatusLoading TrainerStatus = "loading"
	TrainerStatusReady   TrainerStatus = "ready"
	TrainerStatusParked  TrainerStatus = "parked"
	TrainerStatusClosed  TrainerStatus = "closed"
	TrainerStatusFailed  TrainerStatus = "failed"
)

// TrainerTask The model operations available in this session, determined by the base model.
type TrainerTask string

// Values of TrainerTask.
const (
	TrainerTaskLanguage  TrainerTask = "language"
	TrainerTaskEmbedding TrainerTask = "embedding"
)

// TrainerTokenizer is generated from the OpenAPI schema.
type TrainerTokenizer struct {
	Repo     *string `json:"repo"`
	Revision *string `json:"revision"`
}

// TrainerUsage is generated from the OpenAPI schema.
type TrainerUsage struct {
	Tokens        int     `json:"tokens"`
	CostUSD       float64 `json:"cost_usd"`
	PromptTokens  *int    `json:"prompt_tokens,omitempty"`
	SampledTokens *int    `json:"sampled_tokens,omitempty"`
}

// TrainerUtilization Cumulative worker compute time per lane (`train_s`: train-lane ops, `sample_s`: sample-lane batches) and wall time spent loaded (`ready_s`). The GPU's busy fraction over an interval is the change in `train_s + sample_s` over the change in `ready_s`.
type TrainerUtilization struct {
	TrainS  float64 `json:"train_s"`
	SampleS float64 `json:"sample_s"`
	ReadyS  float64 `json:"ready_s"`
}

// TrainingInputRequest is generated from the OpenAPI schema.
type TrainingInputRequest struct {
	// SHA256 Digest of the validated UTF-8 JSONL snapshot.
	SHA256 string `json:"sha256"`
	// Commit If absent in this workspace, consume the existing staged upload with this digest.
	Commit bool `json:"commit"`
}

// TrainingInputResult is generated from the OpenAPI schema.
type TrainingInputResult struct {
	UploadRequired bool     `json:"upload_required"`
	Dataset        *Dataset `json:"dataset,omitempty"`
}

// TrajectoryInput is generated from the OpenAPI schema.
type TrajectoryInput struct {
	Messages []ChatMessage    `json:"messages,omitzero"`
	Tools    []map[string]any `json:"tools,omitzero"`
	Media    []map[string]any `json:"media,omitzero"`
	Features map[string]any   `json:"features,omitempty"`
	Payload  any              `json:"payload,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownTrajectoryInputFields = map[string]bool{
	"messages": true,
	"tools":    true,
	"media":    true,
	"features": true,
	"payload":  true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m TrajectoryInput) MarshalJSON() ([]byte, error) {
	type plain TrajectoryInput
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *TrajectoryInput) UnmarshalJSON(data []byte) error {
	type plain TrajectoryInput
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownTrajectoryInputFields)
	if err != nil {
		return err
	}
	*m = TrajectoryInput(p)
	m.AdditionalProperties = extra
	return nil
}

// TrajectoryOutput is generated from the OpenAPI schema.
type TrajectoryOutput struct {
	Turns   []ChatMessage `json:"turns,omitzero"`
	Payload any           `json:"payload,omitempty"`
	// AdditionalProperties holds members not declared in the schema (round-tripped verbatim).
	AdditionalProperties map[string]any `json:"-"`
}

var knownTrajectoryOutputFields = map[string]bool{
	"turns":   true,
	"payload": true,
}

// MarshalJSON encodes declared fields plus AdditionalProperties.
func (m TrajectoryOutput) MarshalJSON() ([]byte, error) {
	type plain TrajectoryOutput
	return MarshalWithAdditional(plain(m), m.AdditionalProperties)
}

// UnmarshalJSON decodes declared fields and keeps the rest in AdditionalProperties.
func (m *TrajectoryOutput) UnmarshalJSON(data []byte) error {
	type plain TrajectoryOutput
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := AdditionalFields(data, knownTrajectoryOutputFields)
	if err != nil {
		return err
	}
	*m = TrajectoryOutput(p)
	m.AdditionalProperties = extra
	return nil
}

// UpdateCheckpointRequest is generated from the OpenAPI schema.
type UpdateCheckpointRequest struct {
	// TTLS New TTL in seconds (300 to 7776000) from now, or null to make the checkpoint permanent (never expires).
	TTLS *int `json:"ttl_s,omitempty"`
	// Metadata Replacement user metadata JSON object (at most 16 KiB serialized UTF-8).
	Metadata map[string]any `json:"metadata,omitempty"`
}

// UpdateIntegrationRequest Changes the host or rotates credentials; the status returns to `pending`. Credential fields left out keep their value (send only `secret_key` to rotate a Langfuse secret key). Rotating resumes every paused source that uses the integration.
type UpdateIntegrationRequest struct {
	// Host The provider's base URL (https). Defaults to its public host: https://cloud.langfuse.com, https://api.smith.langchain.com, https://api.braintrust.dev, https://us.posthog.com, https://huggingface.co, https://api.wandb.ai. Required for mlflow (the tracking URI). Credentials are only ever sent to this host. Null resets it to the provider's public host. Changing the host of an integration that holds credentials needs every credential again, in this request.
	Host        *string                 `json:"host,omitempty"`
	Credentials *IntegrationCredentials `json:"credentials,omitempty"`
}

// UpdateSourceRequest Fields left out keep their value. Changes apply from the next sync. A full rescan merges provider history with the new settings.
type UpdateSourceRequest struct {
	// Filters Replaces the source's filters ({} clears them). Which traces to sync; a trace must match every key. Values are a string or a list (any of which matches) unless noted: `tags` (list: every tag), `environment`, `model`, `version`, `release`, `name` (trace name or route), `user_id`, `session_id`, `metadata` (`{key: value}`, each equal), `from`/`to` (ISO 8601: the trace started in [from, to)), `has_feedback` (true: a score or a correction) and `min_score` (a number every score must reach, or `{name: number}`). Score filters are judged on the merged dataset, so feedback that arrives later still counts. LangSmith also takes `filter` (a LangSmith filter expression, AND-ed); gradiated takes `models`, `tasks` and `versions`. Any other key is 422 source_filter_unsupported. The response holds the effective filters (single values as lists).
	Filters map[string]any `json:"filters,omitempty"`
	// Schedule Five-field cron in UTC (`*/15 * * * *`); minute resolution, so it fires at most once a minute (a seconds field is rejected). Leave it out to sync only on request.
	Schedule *string `json:"schedule,omitempty"`
	// SampleRate The share of traces to sync, chosen by a hash of the trace id: re-syncs keep the same sample, and a trace's feedback follows it. Default 1.
	SampleRate *float64 `json:"sample_rate,omitempty"`
	// MaxRecordsPerSync At most this many new visible records per sync. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap.
	MaxRecordsPerSync *int `json:"max_records_per_sync,omitempty"`
	// MaxRecordsPerDay At most this many new visible records per UTC day. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap.
	MaxRecordsPerDay *int `json:"max_records_per_day,omitempty"`
	// VersionInterval Legacy scheduled-worker publish interval in seconds (default 900). Current source workers publish changes together with their checkpoint on every sync.
	VersionInterval *int `json:"version_interval,omitempty"`
}

// UploadMediaRequest Content-addressed image (<= 5 MiB: PNG, JPEG, WebP) or WAV audio (<= 10 MiB) upload. Also accepts raw binary bodies with Content-Type image/png, image/jpeg, image/webp, or audio/wav.
type UploadMediaRequest struct {
	Kind MediaKind `json:"kind"`
	Mime MediaMime `json:"mime"`
	Data string    `json:"data"`
}

// UploadTicket is generated from the OpenAPI schema.
type UploadTicket struct {
	// UploadID The file's sha256: uploads are content-addressed, so re-uploading the same bytes is harmless.
	UploadID string             `json:"upload_id"`
	Method   UploadTicketMethod `json:"method"`
	// URL Presigned S3 PUT URL; send exactly `headers` (they bind the length and sha256).
	URL       string            `json:"url"`
	Headers   map[string]string `json:"headers"`
	ExpiresAt string            `json:"expires_at"`
}

// UploadTicketMethod is an enumeration of allowed values.
type UploadTicketMethod string

// Values of UploadTicketMethod.
const (
	UploadTicketMethodPut UploadTicketMethod = "PUT"
)

// UsageGroup is generated from the OpenAPI schema.
type UsageGroup struct {
	// Key The group: a UTC day or week start (YYYY-MM-DD), a month (YYYY-MM), a model, a recipe or a kind. Null for usage with no recipe (plain evals, scoring).
	Key     *string `json:"key"`
	CostUSD float64 `json:"cost_usd"`
	Tokens  int     `json:"tokens"`
	Records int     `json:"records"`
}

// UsageGroupBy is an enumeration of allowed values.
type UsageGroupBy string

// Values of UsageGroupBy.
const (
	UsageGroupByDay    UsageGroupBy = "day"
	UsageGroupByWeek   UsageGroupBy = "week"
	UsageGroupByMonth  UsageGroupBy = "month"
	UsageGroupByModel  UsageGroupBy = "model"
	UsageGroupByRecipe UsageGroupBy = "recipe"
	UsageGroupByKind   UsageGroupBy = "kind"
)

// UsageKind What the tokens paid for: `training` (a run's attempts), `trainer` (a trainer's ops), `eval` (evals, including a run's checkpoint evals), `scoring` (dataset.score), `labeling` (a router run's labeling eval) or `teacher` (an off-policy distill run's teacher answers).
type UsageKind string

// Values of UsageKind.
const (
	UsageKindTraining UsageKind = "training"
	UsageKindTrainer  UsageKind = "trainer"
	UsageKindEval     UsageKind = "eval"
	UsageKindScoring  UsageKind = "scoring"
	UsageKindLabeling UsageKind = "labeling"
	UsageKindTeacher  UsageKind = "teacher"
)

// UsageKindTotal is generated from the OpenAPI schema.
type UsageKindTotal struct {
	Kind    UsageKind `json:"kind"`
	CostUSD float64   `json:"cost_usd"`
	Tokens  int       `json:"tokens"`
	Records int       `json:"records"`
}

// UsageRecord is generated from the OpenAPI schema.
type UsageRecord struct {
	// ID Usage row id.
	ID   string    `json:"id"`
	Kind UsageKind `json:"kind"`
	// RefID The run (kind `training`) or eval this usage belongs to.
	RefID string `json:"ref_id"`
	// RefName The run's or eval's name.
	RefName *string `json:"ref_name"`
	// RunID The run the usage was billed for: the run itself, or the run whose labeling, teacher or checkpoint eval it is.
	RunID *string `json:"run_id"`
	// Attempt The attempt the tokens belong to.
	Attempt int `json:"attempt"`
	// TokensFrom The attempt's tokens this row starts after (usage is billed in increments while an attempt runs).
	TokensFrom int `json:"tokens_from"`
	// TokensThrough The attempt's tokens this row ends at; `tokens` is the difference from `tokens_from`.
	TokensThrough int `json:"tokens_through"`
	// Tokens Tokens billed in this row.
	Tokens int `json:"tokens"`
	// PromptTokens Prompt tokens processed by sample ops in this row (0 for non-sample usage).
	PromptTokens *int `json:"prompt_tokens,omitempty"`
	// SampledTokens Generated/completion tokens produced by sample ops in this row (0 for non-sample usage).
	SampledTokens *int `json:"sampled_tokens,omitempty"`
	// CostUSD The charge, in USD.
	CostUSD float64 `json:"cost_usd"`
	// PriceVersion The version of the catalog price the charge was computed with.
	PriceVersion string `json:"price_version"`
	// BilledBy Who bills this usage: `grad` (training, and evals on a self-hosted server) or `gateway` (on Gradiated Cloud, eval model and judge tokens are billed once by the inference gateway; shown here, not charged twice).
	BilledBy UsageRecordBilledBy `json:"billed_by"`
	// IdempotencyKey `run-usage:{id}:{attempt}:{tokens_through}` (`eval-usage:` for evals); unique, so an increment is never billed twice.
	IdempotencyKey string `json:"idempotency_key"`
	// CreatedAt When the increment was billed.
	CreatedAt string `json:"created_at"`
}

// UsageRecordBilledBy Who bills this usage: `grad` (training, and evals on a self-hosted server) or `gateway` (on Gradiated Cloud, eval model and judge tokens are billed once by the inference gateway; shown here, not charged twice).
type UsageRecordBilledBy string

// Values of UsageRecordBilledBy.
const (
	UsageRecordBilledByGrad    UsageRecordBilledBy = "grad"
	UsageRecordBilledByGateway UsageRecordBilledBy = "gateway"
)

// UsageRefTotal is generated from the OpenAPI schema.
type UsageRefTotal struct {
	ID      string    `json:"id"`
	Name    *string   `json:"name"`
	Kind    UsageKind `json:"kind"`
	CostUSD float64   `json:"cost_usd"`
	Tokens  int       `json:"tokens"`
}

// UsageSummary is generated from the OpenAPI schema.
type UsageSummary struct {
	// From Start of the period (inclusive).
	From string `json:"from"`
	// To End of the period (exclusive).
	To      string  `json:"to"`
	CostUSD float64 `json:"cost_usd"`
	Tokens  int     `json:"tokens"`
	// SampledTokens Generated/completion tokens produced by trainer sample ops in this period.
	SampledTokens int `json:"sampled_tokens"`
	Records       int `json:"records"`
	// ByKind One entry per kind with usage, costliest first.
	ByKind []UsageKindTotal `json:"by_kind"`
	// TopRuns The costliest runs' training in the period (up to 5).
	TopRuns []UsageRefTotal `json:"top_runs"`
	// TopEvals The costliest evals, scoring, labeling and teacher jobs in the period (up to 5).
	TopEvals []UsageRefTotal `json:"top_evals"`
	GroupBy  *UsageGroupBy   `json:"group_by"`
	// Groups With group_by: one entry per group with usage, oldest first for time groups and costliest first otherwise.
	Groups []UsageGroup `json:"groups"`
}

// WaitTrainerOpsRequest Long-poll many ops of either lane: answers with the finished ones among `ids` as soon as there is one (or none after `wait_s`).
type WaitTrainerOpsRequest struct {
	IDs   []string `json:"ids"`
	WaitS *float64 `json:"wait_s,omitempty"`
}

// WaitTrainerOpsResponse is generated from the OpenAPI schema.
type WaitTrainerOpsResponse struct {
	Data []TrainerOp `json:"data"`
}

// WarningEvent is generated from the OpenAPI schema.
type WarningEvent struct {
	Type  WarningEventType `json:"type"`
	RunID string           `json:"run_id"`
	// Seq Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq.
	Seq       int    `json:"seq"`
	Attempt   int    `json:"attempt"`
	Timestamp string `json:"timestamp"`
	Step      *int   `json:"step"`
	Message   string `json:"message"`
}

// WarningEventType is an enumeration of allowed values.
type WarningEventType string

// Values of WarningEventType.
const (
	WarningEventTypeWarning WarningEventType = "warning"
)

// WhoamiResponse is generated from the OpenAPI schema.
type WhoamiResponse struct {
	// DeviceCheckpointUpload This identity can save recovery checkpoints through the device run API.
	DeviceCheckpointUpload *bool `json:"device_checkpoint_upload,omitempty"`
	// DeviceModelUpload This identity can save trained LoRA bundles through the device run API.
	DeviceModelUpload *bool `json:"device_model_upload,omitempty"`
	// ExecutionIdentity Opaque binding of the authenticated principal and workspace for reporting device runs. Never a credential.
	ExecutionIdentity *string `json:"execution_identity,omitempty"`
	// WorkspaceID Authenticated workspace id.
	WorkspaceID string `json:"workspace_id"`
	// WorkspaceName Workspace display name when available, else null.
	WorkspaceName *string `json:"workspace_name"`
	// AuthKind How the request authenticated (e.g. `"api_key"`, `"session"`, `"dev"`, `"worker"`).
	AuthKind       string         `json:"auth_kind"`
	DeploymentMode DeploymentMode `json:"deployment_mode"`
	// ConsoleURL The web console's runs page for this workspace when GRAD_CONSOLE_URL is configured; null otherwise. `grad ui` opens it on Gradiated Cloud.
	ConsoleURL *string `json:"console_url,omitempty"`
}

// WorkerList is generated from the OpenAPI schema.
type WorkerList struct {
	Data []RegisteredWorker `json:"data"`
}

// WorkerRegistration is generated from the OpenAPI schema.
type WorkerRegistration struct {
	Name        string `json:"name"`
	TokenSHA256 string `json:"token_sha256"`
}
