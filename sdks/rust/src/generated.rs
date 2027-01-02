// AUTO-GENERATED from spec/openapi.yaml by scripts/generate-sdks.mjs. DO NOT EDIT.
//! Request and response models of the schemas the SDK uses (see `RUST_MODELS` in scripts/codegen/rust.mjs).
//! Structs decode leniently (missing fields take their defaults) and string enums keep unknown values in `Other`.
#![allow(clippy::all, clippy::pedantic)]

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// A string enum that keeps values from newer servers in `Other` (default: the first variant).
macro_rules! string_enum {
    ($(#[$meta:meta])* $name:ident { $first:ident => $first_wire:literal $(, $variant:ident => $wire:literal)* $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
        pub enum $name {
            #[default]
            $first,
            $($variant,)*
            /// A value this SDK version does not know.
            Other(String),
        }

        impl $name {
            /// The wire value.
            pub fn as_str(&self) -> &str {
                match self {
                    Self::$first => $first_wire,
                    $(Self::$variant => $wire,)*
                    Self::Other(s) => s.as_str(),
                }
            }
        }

        impl From<&str> for $name {
            fn from(s: &str) -> Self {
                match s {
                    $first_wire => Self::$first,
                    $($wire => Self::$variant,)*
                    other => Self::Other(other.to_string()),
                }
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                Ok(Self::from(String::deserialize(d)?.as_str()))
            }
        }
    };
}

pub(crate) const LOGIN_REDIRECTS: &[(bool, &str)] = &[
    (true, "^(v1/artifact-imports|v1/artifacts|v1/base-models|v1/datasets|v1/environments|v1/evals|v1/imports|v1/projects|v1/runs|v1/trainers|v1/usage|v1/whoami|v1/workers)$"),
    (false, "^(v1/evals/plan)$"),
    (true, "^(v1/runs/counts)$"),
    (false, "^(v1/runs/plan)$"),
    (true, "^(v1/usage/summary|v1/artifact-imports/[A-Za-z0-9._~-]+|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?|v1/checkpoints/[A-Za-z0-9._~-]+|v1/datasets/[A-Za-z0-9._~-]+|v1/environments/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?|v1/evals/[A-Za-z0-9._~-]+|v1/imports/[A-Za-z0-9._~-]+|v1/media/[A-Za-z0-9._~-]+|v1/runs/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?/download|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?/download-url|v1/datasets/[A-Za-z0-9._~-]+/records|v1/datasets/[A-Za-z0-9._~-]+/versions|v1/device-checkpoints/[A-Za-z0-9._~-]+/download|v1/evals/[A-Za-z0-9._~-]+/failures|v1/evals/[A-Za-z0-9._~-]+/outputs|v1/evals/[A-Za-z0-9._~-]+/results|v1/runs/[A-Za-z0-9._~-]+/checkpoints|v1/runs/[A-Za-z0-9._~-]+/events|v1/runs/[A-Za-z0-9._~-]+/examples|v1/runs/[A-Za-z0-9._~-]+/metrics|v1/trainers/[A-Za-z0-9._~-]+/ops|v1/trainers/[A-Za-z0-9._~-]+/sessions|v1/trainers/[A-Za-z0-9._~-]+/snapshots)$"),
    (false, "^(v1/trainers/[A-Za-z0-9._~-]+/ops/wait)$"),
    (true, "^(v1/datasets/[A-Za-z0-9._~-]+/exports/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+/ops/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+/ops/[A-Za-z0-9._~-]+/stream|v1/trainers/[A-Za-z0-9._~-]+/sessions/[A-Za-z0-9._~-]+/trajectories)$"),
];

/// A union of object shapes: set the fields of exactly one variant.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AdapterSpec {
    pub kind: AdapterSpecKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub merge_on_export: Option<bool>,
    /// Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_multimodal_projector: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_tokens: Option<i64>,
}

impl AdapterSpec {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["kind", "rank", "alpha", "merge_on_export", "train_multimodal_projector", "num_tokens"];
}

string_enum! {
    /// Allowed values of `AdapterSpecKind`.
    AdapterSpecKind {
        Lora => "lora",
        PrefixKv => "prefix_kv",
        FrozenHead => "frozen_head",
    }
}

/// Generated from the OpenAPI schema `ApiKey`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ApiKey {
    /// Key id (`key_` and 24 hex characters).
    pub id: String,
    pub workspace_id: String,
    /// Key name.
    pub name: String,
    /// The first 12 characters of the secret, to tell keys apart (`grad_` on Gradiated Cloud, which keeps no prefix).
    pub prefix: String,
    /// What the key may do; a `:write` scope includes its `:read`, and `admin` includes every workspace scope. Empty on Gradiated Cloud, where a key has its creator's role.
    pub scopes: Vec<ApiKeyScope>,
    pub created_at: String,
    /// When the key was revoked; null while it works.
    pub revoked_at: Option<String>,
    /// Gradiated Cloud: when the key stops working; null if it does not expire.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
}

string_enum! {
    /// `x:write` implies `x:read`; `admin` implies every workspace scope. `artifacts:pin`, `deployments:write`, `feedback:write` and `env:serve` are Gradiated Cloud or compatibility scopes: grad-server accepts them on a key but none of its public endpoints checks them.
    ApiKeyScope {
        Admin => "admin",
        DatasetsRead => "datasets:read",
        DatasetsWrite => "datasets:write",
        RunsRead => "runs:read",
        RunsWrite => "runs:write",
        ArtifactsRead => "artifacts:read",
        ArtifactsWrite => "artifacts:write",
        ArtifactsPin => "artifacts:pin",
        IntegrationsRead => "integrations:read",
        IntegrationsWrite => "integrations:write",
        SourcesRead => "sources:read",
        SourcesWrite => "sources:write",
        DeploymentsWrite => "deployments:write",
        FeedbackWrite => "feedback:write",
        EnvServe => "env:serve",
    }
}

/// Generated from the OpenAPI schema `Artifact`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Artifact {
    /// Artifact id: `name@version`.
    pub id: String,
    pub workspace_id: String,
    /// Artifact name, usually the run name.
    pub name: String,
    /// Version, `YYYY-MM-DD-N`: the release date and its sequence that day.
    pub version: String,
    /// The run that trained it; null for uploads and imports.
    pub run_id: Option<String>,
    /// The checkpoint it was promoted from; null when it is a run's final artifact or was uploaded or imported.
    pub checkpoint_id: Option<String>,
    /// The base model the weights apply to.
    pub base_model: String,
    pub recipe_kind: RecipeKind,
    pub format: ArtifactFormat,
    /// SHA-256 of the bundle; downloads verify it.
    pub sha256: String,
    /// Bundle size in bytes.
    pub size_bytes: i64,
    /// The bundle's manifest.json: format, base model, adapter and training settings.
    pub manifest: BTreeMap<String, Value>,
    pub provenance: ArtifactProvenance,
    pub eval_report: Option<EvalReport>,
    /// When it was released.
    pub created_at: String,
    /// Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub console_url: Option<String>,
}

/// Generated from the OpenAPI schema `ArtifactDownloadUrl`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactDownloadUrl {
    /// A presigned GET of the bundle (.grad.tar.gz) straight from storage; no Authorization header. Verify its SHA-256.
    pub url: String,
    pub expires_at: String,
    pub sha256: String,
    pub size_bytes: i64,
    pub filename: String,
}

string_enum! {
    /// Allowed values of `ArtifactFormat`.
    ArtifactFormat {
        PeftLora => "peft_lora",
        MergedSafetensors => "merged_safetensors",
        PrefixKv => "prefix_kv",
        Cartridge => "cartridge",
        EncoderSafetensors => "encoder_safetensors",
        RouterBundle => "router_bundle",
        DecisionBundle => "decision_bundle",
        RewardBundle => "reward_bundle",
        Reference => "reference",
    }
}

/// Generated from the OpenAPI schema `ArtifactImport`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactImport {
    pub id: String,
    pub workspace_id: String,
    pub status: ArtifactImportStatus,
    pub name: String,
    pub base_model: String,
    pub format: ArtifactFormat,
    pub source: ArtifactImportSourceType,
    /// The artifact (name@version) once the import completed.
    pub artifact_id: Option<String>,
    /// Why it failed. Validation failures name the file and the problem (`adapter_config.json: ...`).
    pub error: Option<String>,
    /// invalid_artifact (the files don't match the format spec or the base model), source_unavailable, or null.
    pub error_code: Option<String>,
    pub attempt: i64,
    pub created_at: String,
    pub updated_at: String,
}

/// A union of object shapes: set the fields of exactly one variant.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactImportSource {
    pub kind: ArtifactImportSourceKind,
    /// A tar (optionally gzip) of the artifact's files, uploaded with POST /v1/uploads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upload_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// Branch, tag or commit (default main). The import pins the commit it resolves.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// A huggingface integration whose token reads gated or private repos. Default: the workspace's only huggingface integration; with none, public access.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integration: Option<String>,
}

string_enum! {
    /// Allowed values of `ArtifactImportSourceKind`.
    ArtifactImportSourceKind {
        Upload => "upload",
        Hf => "hf",
    }
}

/// Generated from the OpenAPI schema `ArtifactImportSourceType`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactImportSourceType {
    pub kind: ArtifactImportSourceTypeKind,
    pub upload_id: Option<String>,
    pub repo: Option<String>,
    /// HF imports: the requested revision, then the pinned commit once imported.
    pub revision: Option<String>,
    /// HF imports: the huggingface integration used, if any.
    pub integration: Option<String>,
}

string_enum! {
    /// Allowed values of `ArtifactImportSourceTypeKind`.
    ArtifactImportSourceTypeKind {
        Upload => "upload",
        Hf => "hf",
    }
}

string_enum! {
    /// Allowed values of `ArtifactImportStatus`.
    ArtifactImportStatus {
        Queued => "queued",
        Running => "running",
        Completed => "completed",
        Failed => "failed",
    }
}

/// Generated from the OpenAPI schema `ArtifactProvenance`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactProvenance {
    /// Project of the producing run or trainer at artifact creation. Unset for external models.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    /// run: trained by a grad run; trainer: exported by a trainer (`trainer.export`); upload: files uploaded with `grad artifacts upload`; import: pulled from the Hugging Face Hub with `grad artifacts import`.
    pub source: ArtifactProvenanceSource,
    /// source=run: the run that trained it.
    pub run_id: Option<String>,
    /// source=trainer: the trainer that exported it.
    pub trainer_id: Option<String>,
    /// source=upload: the API key (principal) that uploaded it.
    pub uploader: Option<String>,
    /// source=import: `hf://owner/name@<40-hex commit>`, the pinned revision it was imported from.
    pub uri: Option<String>,
}

string_enum! {
    /// run: trained by a grad run; trainer: exported by a trainer (`trainer.export`); upload: files uploaded with `grad artifacts upload`; import: pulled from the Hugging Face Hub with `grad artifacts import`.
    ArtifactProvenanceSource {
        Run => "run",
        Trainer => "trainer",
        Upload => "upload",
        Import => "import",
    }
}

/// Generated from the OpenAPI schema `BaseArtifact`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BaseArtifact {
    pub id: String,
    pub recipe_kind: RecipeKind,
    pub format: BaseArtifactFormat,
    pub sha256: String,
}

string_enum! {
    /// Allowed values of `BaseArtifactFormat`.
    BaseArtifactFormat {
        PeftLora => "peft_lora",
        EncoderSafetensors => "encoder_safetensors",
    }
}

/// Generated from the OpenAPI schema `ChatMessage`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatMessage {
    pub role: ChatMessageRole,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<BTreeMap<String, Value>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train: Option<bool>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

string_enum! {
    /// Allowed values of `ChatMessageRole`.
    ChatMessageRole {
        System => "system",
        User => "user",
        Assistant => "assistant",
        Tool => "tool",
    }
}

/// Generated from the OpenAPI schema `Checkpoint`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Checkpoint {
    /// Checkpoint id (`ckpt_` and 24 hex characters).
    pub id: String,
    pub workspace_id: String,
    /// The run that saved it (null for a trainer's).
    pub run_id: Option<String>,
    /// The trainer that saved it (a save_state, autosave, park or close); null for a run's.
    pub trainer_id: Option<String>,
    /// Optional human-readable label passed to `trainer.save_state(name=...)`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The attempt that saved it.
    pub attempt: i64,
    /// Optimizer step it was saved at.
    pub step: i64,
    /// Held-out score at this step; null when it wasn't evaluated.
    pub eval_score: Option<f64>,
    /// Artifact format when this checkpoint is exportable (promotable); `trainer_state` for an interactive trainer's optimizer-bearing saved state (export weights via `trainer.export()`), or null for training state only.
    pub format: Option<CheckpointFormat>,
    /// SHA-256 of the checkpoint bundle.
    pub sha256: String,
    /// Bundle size in bytes.
    pub size_bytes: i64,
    pub metadata: BTreeMap<String, Value>,
    /// True for the checkpoint `select="best"` picks; it never expires.
    pub best: bool,
    /// True for the run's last checkpoint; it never expires.
    pub r#final: bool,
    /// When it expires (after `checkpoint_ttl_days`, 30 by default); null for checkpoints that never expire, such as the best and final.
    pub expires_at: Option<String>,
    pub created_at: String,
    /// Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub console_url: Option<String>,
}

/// Generated from the OpenAPI schema `CheckpointEvalResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CheckpointEvalResult {
    pub name: String,
    pub step: i64,
    pub checkpoint_id: String,
    pub eval_id: Option<String>,
    pub dataset: String,
    pub dataset_version: i64,
    pub status: CheckpointEvalResultStatus,
    /// The checkpoint's overall rubric score (null unless completed).
    pub score: Option<f64>,
    pub cost_usd: f64,
    pub error: Option<String>,
}

string_enum! {
    /// Allowed values of `CheckpointEvalResultStatus`.
    CheckpointEvalResultStatus {
        Completed => "completed",
        Failed => "failed",
        Cancelled => "cancelled",
    }
}

string_enum! {
    /// Allowed values of `CheckpointFormat`.
    CheckpointFormat {
        PeftLora => "peft_lora",
        MergedSafetensors => "merged_safetensors",
        PrefixKv => "prefix_kv",
        Cartridge => "cartridge",
        EncoderSafetensors => "encoder_safetensors",
        RouterBundle => "router_bundle",
        DecisionBundle => "decision_bundle",
        RewardBundle => "reward_bundle",
        Reference => "reference",
        TrainerState => "trainer_state",
    }
}

/// Generated from the OpenAPI schema `CreateArtifactImportRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CreateArtifactImportRequest {
    pub source: ArtifactImportSource,
    /// The catalog base model (GET /v1/base-models) the files were trained on.
    pub base_model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<ImportableArtifactFormat>,
    /// The artifact name (name@YYYY-MM-DD-n). Required for uploads; HF imports default to the repo's name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Generated from the OpenAPI schema `CreateDatasetExportRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CreateDatasetExportRequest {
    /// Version to export (default: the latest ready version).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<DatasetExportFormat>,
    /// Include the original provider objects when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_raw: Option<bool>,
}

/// Generated from the OpenAPI schema `CreateEnvironmentRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CreateEnvironmentRequest {
    /// Environment name slug (unique per workspace with version).
    pub name: String,
    /// Optional version tag; auto-increments `v1`, `v2`, ... when omitted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<EnvironmentFormat>,
    /// Staged `.tar.gz` bundle uploaded via `POST /v1/uploads` (`purpose: "environment_bundle"`, max 64 MiB). Mutually exclusive with `bundle_tar_gz_b64`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upload_id: Option<String>,
    /// Base64-encoded gzipped tar archive for small inline uploads (max 2 MiB decoded). Prefer `upload_id` for larger bundles; mutually exclusive with `upload_id`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bundle_tar_gz_b64: Option<String>,
    /// Optional default sandbox spec overrides (cpus, memory_mb, network, env, workdir, etc.).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_spec: Option<BTreeMap<String, Value>>,
}

/// Generated from the OpenAPI schema `CreateImportRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CreateImportRequest {
    /// Fields merged on success. A new key can update metadata on a completed upload without adding rows. Replaying the same key leaves metadata unchanged. Grad reserves view and benchmark. Custom rubrics must be valid evaluation rubrics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, Value>>,
    pub source: ImportSource,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub connector: Option<CreateImportRequestConnector>,
}

string_enum! {
    /// Allowed values of `CreateImportRequestConnector`.
    CreateImportRequestConnector {
        Auto => "auto",
        GradTrajectories => "grad_trajectories",
        OpenaiChat => "openai_chat",
        Gradiated => "gradiated",
        Otel => "otel",
        Langfuse => "langfuse",
        Posthog => "posthog",
        Braintrust => "braintrust",
        Langsmith => "langsmith",
    }
}

/// Generated from the OpenAPI schema `Dataset`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Dataset {
    /// Dataset id (`ds_` and 24 hex characters).
    pub id: String,
    pub workspace_id: String,
    /// Dataset name, unique in the workspace.
    pub name: String,
    /// Current version. Every push, import, score or sync that changes records adds one; runs and evals pin a version.
    pub version: i64,
    /// The latest readable version. A new version is pending until the dataset's fold job merges it (seconds for a small dataset, a few minutes for a large or constantly syncing one); reads, runs and evals use ready versions.
    pub ready_version: i64,
    /// Records in the current version after merging: score updates fold into their records, and a full source sync restarts the count. Exact once the version is ready for a dataset without a base; for a dataset with one, exact at each major fold and otherwise an upper bound (a record re-sent since then counts twice).
    pub record_count: i64,
    /// Free-form metadata you set at creation.
    pub metadata: BTreeMap<String, Value>,
    pub created_at: String,
    pub updated_at: String,
    /// Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub console_url: Option<String>,
}

/// Generated from the OpenAPI schema `DatasetExport`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetExport {
    pub id: String,
    pub dataset: String,
    pub version: i64,
    pub format: DatasetExportFormat,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_raw: Option<bool>,
    pub status: DatasetExportStatus,
    /// Set once completed, in record order.
    pub files: Vec<DatasetExportFilesItem>,
    pub error: Option<String>,
    pub created_at: String,
    pub finished_at: Option<String>,
}

/// Generated from the OpenAPI schema `DatasetExportFilesItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetExportFilesItem {
    /// Presigned download URL (valid for an hour).
    pub url: String,
    pub bytes: i64,
    pub rows: i64,
}

string_enum! {
    /// jsonl: gzip-compressed JSON Lines, one record per line as `GET /records` returns it. parquet: the grad.dataset/2 columns (docs/DATASET_STORAGE.md) without `seq` and `kind`.
    DatasetExportFormat {
        Jsonl => "jsonl",
        Parquet => "parquet",
    }
}

string_enum! {
    /// Allowed values of `DatasetExportStatus`.
    DatasetExportStatus {
        Queued => "queued",
        Running => "running",
        Completed => "completed",
        Failed => "failed",
        Cancelled => "cancelled",
    }
}

/// Generated from the OpenAPI schema `DatasetRecord`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetRecord {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<DatasetRecordSchema>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<DatasetRecordRole>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<ChatMessage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<BTreeMap<String, Value>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<TrajectoryInput>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<TrajectoryOutput>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chosen: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub positive: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negatives: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub questions: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_output: Option<Value>,
    /// Named scores, numbers (routers and reward models read them in [0, 1], or rescale them with recipe.score_range). Booleans are stored as 1 and 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scores: Option<BTreeMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<BTreeMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, Value>>,
    /// Versioned provider objects and mapping provenance. Omitted from record listings and exports unless include_raw is requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<BTreeMap<String, Value>>,
}

string_enum! {
    /// Allowed values of `DatasetRecordRole`.
    DatasetRecordRole {
        Chosen => "chosen",
        Rejected => "rejected",
        Anchor => "anchor",
        Positive => "positive",
        Negative => "negative",
        Desirable => "desirable",
        Undesirable => "undesirable",
        Rollout => "rollout",
    }
}

string_enum! {
    /// Allowed values of `DatasetRecordSchema`.
    DatasetRecordSchema {
        GradTrajectory1 => "grad.trajectory/1",
    }
}

/// Generated from the OpenAPI schema `DatasetRecordsPage`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetRecordsPage {
    pub dataset: String,
    pub version: i64,
    pub total: i64,
    pub data: Vec<DatasetRecord>,
    /// Pass back as `cursor` for the next page; null on the last page (every list endpoint).
    pub next_cursor: Option<String>,
}

/// Generated from the OpenAPI schema `DatasetSnapshot`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetSnapshot {
    pub id: String,
    pub version: i64,
}

/// Generated from the OpenAPI schema `DatasetVersionSummary`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetVersionSummary {
    pub version: i64,
    pub state: DatasetVersionSummaryState,
    pub created_at: String,
    pub ready_at: Option<String>,
    /// Total after folding, or null when the version never folded.
    pub record_count: Option<i64>,
    pub record_count_exact: bool,
    pub kind: DatasetVersionSummaryKind,
    /// The import, sync or filter job that wrote the version, or null.
    pub job_id: Option<String>,
    /// The eval whose scores wrote the version, or null.
    pub eval_id: Option<String>,
    pub provider: Option<String>,
    pub counts: Option<DatasetVersionSummaryCounts>,
}

/// Generated from the OpenAPI schema `DatasetVersionSummaryCounts`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetVersionSummaryCounts {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_rows: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_rows: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub written_rows: Option<i64>,
}

string_enum! {
    /// Allowed values of `DatasetVersionSummaryKind`.
    DatasetVersionSummaryKind {
        Created => "created",
        Push => "push",
        Import => "import",
        Sync => "sync",
        Score => "score",
        Filter => "filter",
        Unknown => "unknown",
    }
}

string_enum! {
    /// Allowed values of `DatasetVersionSummaryState`.
    DatasetVersionSummaryState {
        Pending => "pending",
        Ready => "ready",
        Superseded => "superseded",
    }
}

/// Generated from the OpenAPI schema `DecisionAnswer`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionAnswer {
    pub gold: Value,
    /// Yes/no questions with a soft label: the label itself.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gold_soft: Option<f64>,
    pub predicted: Value,
    pub probabilities: BTreeMap<String, f64>,
    pub confidence: f64,
    /// Score questions: the expected level index, sum(i * p_i).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<f64>,
    pub correct: bool,
}

/// Generated from the OpenAPI schema `DecisionExample`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionExample {
    /// The questions this record answered.
    pub answers: BTreeMap<String, DecisionAnswer>,
}

/// Generated from the OpenAPI schema `DecisionHeadReport`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionHeadReport {
    pub r#type: DecisionHeadReportType,
    pub examples: i64,
    pub accuracy: Option<f64>,
    pub ece: Option<f64>,
    pub temperature: f64,
    /// Written by: noul heads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brier: Option<f64>,
    /// Written by: score heads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mae: Option<f64>,
    /// Quadratic weighted kappa of the rounded expected score. Written by: score heads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qwk: Option<f64>,
    /// Written by: noul heads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auroc: Option<f64>,
    /// Negative log-likelihood at the fitted temperature.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// The head's start: residual (from zero-shot linden-1) or cold (linden-1's logits unused), whichever was better on the selection fold.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub init: Option<DecisionHeadReportInit>,
    /// The same metrics for zero-shot linden-1 on the report fold, as it serves (for comparison).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zero_shot: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub macro_f1: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub per_option: Option<BTreeMap<String, DecisionHeadReportPerOptionValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confusion_matrix: Option<DecisionHeadReportConfusionMatrix>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `DecisionHeadReportConfusionMatrix`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionHeadReportConfusionMatrix {
    pub labels: Vec<String>,
    pub matrix: Vec<Vec<i64>>,
}

string_enum! {
    /// Allowed values of `DecisionHeadReportInit`.
    DecisionHeadReportInit {
        Residual => "residual",
        Cold => "cold",
    }
}

/// Generated from the OpenAPI schema `DecisionHeadReportPerOptionValue`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionHeadReportPerOptionValue {
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub f1: Option<f64>,
    pub support: i64,
}

string_enum! {
    /// Allowed values of `DecisionHeadReportType`.
    DecisionHeadReportType {
        Choice => "choice",
        Noul => "noul",
        Score => "score",
    }
}

/// Generated from the OpenAPI schema `DecisionQuestionReport`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionQuestionReport {
    pub r#type: DecisionQuestionReportType,
    pub text: Option<String>,
    pub options: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub option_text: Option<BTreeMap<String, String>>,
    /// Score questions trained from a schema: each level's native value, in order (what the SDKs check a schema's scale against).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub levels: Option<Vec<Value>>,
    pub examples: DecisionQuestionReportExamples,
    pub labels: DecisionQuestionReportLabels,
    pub training: Option<DecisionQuestionReportTraining>,
    /// Reliability bins on the report fold: equal-width bins of predicted probability, with the mean observed outcome in each.
    pub calibration: Option<Vec<DecisionQuestionReportCalibrationItem>>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `DecisionQuestionReportCalibrationItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionQuestionReportCalibrationItem {
    pub lo: f64,
    pub hi: f64,
    pub count: i64,
    pub mean_predicted: Option<f64>,
    pub mean_observed: Option<f64>,
}

/// Generated from the OpenAPI schema `DecisionQuestionReportExamples`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionQuestionReportExamples {
    pub train: i64,
    pub selection: i64,
    pub report: i64,
}

/// Generated from the OpenAPI schema `DecisionQuestionReportLabels`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionQuestionReportLabels {
    pub train: BTreeMap<String, i64>,
    pub report: BTreeMap<String, i64>,
}

/// Generated from the OpenAPI schema `DecisionQuestionReportTraining`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionQuestionReportTraining {
    pub init: DecisionQuestionReportTrainingInit,
    pub lr: Option<f64>,
    pub best_epoch: Option<i64>,
    pub epochs_run: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patience: Option<i64>,
    pub early_stopped: bool,
    pub zero_shot_selection_loss: Option<f64>,
    pub selection_loss: Option<f64>,
    pub curves: Vec<DecisionQuestionReportTrainingCurvesItem>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `DecisionQuestionReportTrainingCurvesItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionQuestionReportTrainingCurvesItem {
    pub init: DecisionQuestionReportTrainingCurvesItemInit,
    pub lr: f64,
    pub epochs: Vec<DecisionQuestionReportTrainingCurvesItemEpochsItem>,
}

/// Generated from the OpenAPI schema `DecisionQuestionReportTrainingCurvesItemEpochsItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionQuestionReportTrainingCurvesItemEpochsItem {
    pub epoch: i64,
    pub train_loss: Option<f64>,
    pub selection_loss: Option<f64>,
}

string_enum! {
    /// Allowed values of `DecisionQuestionReportTrainingCurvesItemInit`.
    DecisionQuestionReportTrainingCurvesItemInit {
        Residual => "residual",
        Cold => "cold",
    }
}

string_enum! {
    /// Allowed values of `DecisionQuestionReportTrainingInit`.
    DecisionQuestionReportTrainingInit {
        Residual => "residual",
        Cold => "cold",
    }
}

string_enum! {
    /// Allowed values of `DecisionQuestionReportType`.
    DecisionQuestionReportType {
        Choice => "choice",
        Noul => "noul",
        Score => "score",
    }
}

/// What a decision run trained and how (run-report contract v1, docs/RUN_REPORTS.md). Written by: decision.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionReport {
    pub version: f64,
    pub backbone: DecisionReportBackbone,
    pub head: DecisionReportHead,
    pub data: DecisionReportData,
    pub questions: BTreeMap<String, DecisionQuestionReport>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `DecisionReportBackbone`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionReportBackbone {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serving_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer: Option<i64>,
    pub frozen: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<i64>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `DecisionReportData`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionReportData {
    pub records: i64,
    pub skipped: BTreeMap<String, i64>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `DecisionReportHead`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionReportHead {
    pub kind: String,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `DeleteEnvironmentResponse`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DeleteEnvironmentResponse {
    pub id: String,
    pub deleted: bool,
}

string_enum! {
    /// Whether this server is Gradiated Cloud (`cloud`) or a self-hosted deployment (`self-hosted`).
    DeploymentMode {
        Cloud => "cloud",
        SelfHosted => "self-hosted",
    }
}

/// Generated from the OpenAPI schema `DeviceCheckpointRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceCheckpointRequest {
    pub execution_identity: String,
    pub step: i64,
    pub run_id: String,
    pub upload_id: String,
}

/// Generated from the OpenAPI schema `DeviceMetric`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceMetric {
    pub step: i64,
    pub tokens: i64,
    pub loss: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
}

/// Generated from the OpenAPI schema `DeviceModelRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceModelRequest {
    pub execution_identity: String,
    pub run_id: String,
    pub upload_id: String,
}

/// Generated from the OpenAPI schema `DeviceRunAck`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceRunAck {
    pub offset: i64,
    pub cancel_requested: bool,
    pub project_id: String,
}

/// Generated from the OpenAPI schema `DeviceRunReport`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceRunReport {
    pub run_id: String,
    pub execution_identity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    pub dataset_sha256: String,
    pub config: ResolvedRunConfig,
    pub total_steps: i64,
    pub status: DeviceRunReportStatus,
    /// Number of metrics already acknowledged for this execution.
    pub offset: i64,
    pub metrics: Vec<DeviceMetric>,
}

string_enum! {
    /// Allowed values of `DeviceRunReportStatus`.
    DeviceRunReportStatus {
        Running => "running",
        Completed => "completed",
        Failed => "failed",
        Cancelled => "cancelled",
    }
}

/// Generated from the OpenAPI schema `EmbeddingExample`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbeddingExample {
    pub positive: String,
    /// The highest-ranked relevant document before training.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_positive: Option<String>,
    pub baseline_rank: i64,
    pub rank: i64,
    pub baseline_results: Vec<String>,
    pub results: Vec<String>,
}

/// Generated from the OpenAPI schema `Environment`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Environment {
    /// Environment id (`env_` and 24 hex characters).
    pub id: String,
    pub workspace_id: String,
    pub name: String,
    pub version: String,
    pub format: EnvironmentFormat,
    pub bundle_sha256: String,
    pub bundle_bytes: i64,
    pub task_count: i64,
    pub tasks_meta: Vec<EnvironmentTaskMeta>,
    pub default_spec: BTreeMap<String, Value>,
    pub requires_compose: bool,
    pub created_at: String,
    /// Short-lived presigned bundle download URL (returned only when `include_bundle_url=true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bundle_url: Option<String>,
}

string_enum! {
    /// Environment bundle format: `harbor` (Harbor task or benchmark suite) or `sandbox` (Dockerfile/Compose workspace).
    EnvironmentFormat {
        Harbor => "harbor",
        Sandbox => "sandbox",
    }
}

/// Generated from the OpenAPI schema `EnvironmentTaskMeta`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvironmentTaskMeta {
    pub name: String,
    pub instruction_summary: String,
    pub timeout_s: f64,
    pub cpus: f64,
    pub memory_mb: i64,
    pub requires_compose: bool,
}

/// Generated from the OpenAPI schema `EvalBaselineRef`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalBaselineRef {
    /// Completed eval id to pair per-task scores against.
    pub id: String,
    /// Model label inside `id` whose scores form the baseline.
    pub model: String,
}

/// Generated from the OpenAPI schema `EvalEnvConfig`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalEnvConfig {
    /// Display name of the client environment (`module:attr`).
    pub name: String,
    /// Maximum agent turns per rollout.
    pub max_turns: i64,
    /// Setting either thinking field pins both for all outputs (defaults auto and false). Omitting both creates an unverified eval that cannot be paired with a pinned baseline.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<EvalEnvConfigThinking>,
    /// Whether to keep thinking from previous turns. When set, every output must confirm both thinking fields.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Client-computed hash of tool schemas and optional environment version, checked when pairing against a baseline_eval.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
}

string_enum! {
    /// Setting either thinking field pins both for all outputs (defaults auto and false). Omitting both creates an unverified eval that cannot be paired with a pinned baseline.
    EvalEnvConfigThinking {
        Auto => "auto",
        On => "on",
        Off => "off",
    }
}

/// Generated from the OpenAPI schema `EvalGateInput`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalGateInput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_drop: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rule: Option<EvalGateRule>,
}

/// Generated from the OpenAPI schema `EvalGateResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalGateResult {
    pub max_drop: f64,
    pub rule: EvalGateRule,
    pub passed: Option<bool>,
    pub regressed: Vec<String>,
    pub paired_tasks: Option<i64>,
    pub min_detectable_drop: Option<f64>,
}

string_enum! {
    /// `significant` fails when the paired 95% CI upper bound is below `-max_drop` (requires at least 30 paired tasks); `delta` fails when the point estimate is below `-max_drop` (works on any non-empty paired set).
    EvalGateRule {
        Significant => "significant",
        Delta => "delta",
    }
}

string_enum! {
    /// `eval` generates outputs from `models`; `score` (`dataset.score()`) grades each record's own output (model `record`) and writes the scores to the dataset's next version; `env` is a client-driven agent evaluation whose rollouts post outputs via `/outputs` and `/complete`.
    EvalMode {
        Eval => "eval",
        Score => "score",
        Env => "env",
    }
}

/// Generated from the OpenAPI schema `EvalModelSummary`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalModelSummary {
    /// The model this summary is for.
    pub model: String,
    /// Mean task score (each task's score averages its samples).
    pub overall: f64,
    /// Lower bound of the bootstrap 95% confidence interval on `overall`.
    pub ci_low: f64,
    /// Upper bound of the bootstrap 95% confidence interval on `overall`.
    pub ci_high: f64,
    /// Unbiased pass@k per k (`pass@1`, ...): the chance that one of k samples scores at least `pass_threshold`.
    pub pass_at_k: BTreeMap<String, f64>,
    /// The mean paired difference from the baseline over the tasks both answered, with a bootstrap 95% interval; null for the baseline itself or without one.
    pub vs_baseline: Option<EvalModelSummaryVsBaseline>,
    /// Tasks this model answered.
    pub tasks: i64,
    /// Model or judge calls that failed.
    pub errors: i64,
    /// Mean tokens per task.
    pub tokens_per_task: f64,
    /// Cost per 1,000 tasks in USD; null when the model has no price.
    pub cost_per_1k_tasks_usd: Option<f64>,
    /// Mean score per rubric scorer over outputs carrying that scorer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub by_scorer: Option<BTreeMap<String, f64>>,
    /// Mean agent turns per rollout (present when outputs include trajectories with turns).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_turns: Option<f64>,
}

/// The mean paired difference from the baseline over the tasks both answered, with a bootstrap 95% interval; null for the baseline itself or without one.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalModelSummaryVsBaseline {
    pub delta: f64,
    pub ci_low: f64,
    pub ci_high: f64,
}

/// Generated from the OpenAPI schema `EvalOutput`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalOutput {
    pub id: String,
    pub eval_id: String,
    pub task_index: i64,
    pub task_id: String,
    pub model: String,
    pub sample_index: i64,
    pub input: Vec<ChatMessage>,
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_output: Option<Value>,
    pub record: DatasetRecord,
    /// Combined rubric score for this output (null until scored/finalized).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    pub scores: BTreeMap<String, f64>,
    pub error: Option<String>,
    pub usage: EvalOutputUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<EvalTrajectory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory_url: Option<String>,
}

/// Generated from the OpenAPI schema `EvalOutputUsage`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalOutputUsage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
}

/// Generated from the OpenAPI schema `EvalReport`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalReport {
    /// Selection metric: eval_loss (sft, router, decision, off-policy distill, pointwise-only reward), preference_accuracy (dpo, reward), eval_kl (cartridge, on-policy distill), mrr (embedding), eval_reward (grpo).
    pub metric_name: String,
    /// Direction of metric_name: min (lower is better: eval_loss, eval_kl) or max (higher is better: preference_accuracy, mrr, eval_reward). best_step and the pinned best checkpoint follow it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metric_mode: Option<EvalReportMetricMode>,
    pub selected_step: i64,
    pub best_step: Option<i64>,
    pub final_step: i64,
    pub train_records: i64,
    pub eval_records: i64,
    pub warnings: Vec<String>,
    /// Written by: sft, dpo, router, decision, distill, reward.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_loss: Option<f64>,
    /// Written by: sft, distill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_token_accuracy: Option<f64>,
    /// Written by: sft.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trained_token_fraction: Option<f64>,
    /// Written by: sft, distill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_examples: Option<i64>,
    /// Written by: sft, router, decision, distill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_examples: Option<i64>,
    /// Written by: router, decision.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selection_examples: Option<i64>,
    /// Written by: sft, dpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<i64>,
    /// Share of held-out pairs whose chosen answer outscores the rejected one. Written by: dpo, reward.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preference_accuracy: Option<f64>,
    /// Written by: dpo, reward.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_margin: Option<f64>,
    /// Written by: dpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// Written by: dpo, embedding, reward.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_pairs: Option<i64>,
    /// Written by: dpo, embedding, reward.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_pairs: Option<i64>,
    /// Written by: dpo, embedding, reward.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dropped_records: Option<i64>,
    /// Written by: reward (pointwise).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_points: Option<i64>,
    /// Written by: reward (pointwise).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_points: Option<i64>,
    /// Mean squared error of sigmoid(reward) against the held-out scores. Written by: reward (pointwise).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pointwise_brier: Option<f64>,
    /// Written by: cartridge, distill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_kl: Option<f64>,
    /// Held-out KL of the untrained student to the teacher. Written by: distill (on-policy).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_kl: Option<f64>,
    /// Written by: cartridge.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_context_kl: Option<f64>,
    /// Written by: cartridge, distill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_reduction: Option<f64>,
    /// Written by: cartridge.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_tokens: Option<i64>,
    /// Written by: cartridge, distill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub teacher: Option<String>,
    /// Written by: distill.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout: Option<EvalReportRollout>,
    /// Written by: router.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidates: Option<Vec<String>>,
    /// Written by: router.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_model: Option<String>,
    /// Written by: router.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_quality: Option<f64>,
    /// Written by: router.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routes_any_traffic: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pareto_summary: Option<RouterParetoSummary>,
    /// Written by: router.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selection_eval_loss: Option<f64>,
    /// The quality-vs-cost frontier on the report fold (at most 25 points). Written by: router.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pareto_curve: Option<Vec<RouterParetoPoint>>,
    /// Written by: router.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_breakdown: Option<BTreeMap<String, RouterCandidateBreakdown>>,
    /// fallback (always the fallback model), router and oracle (the cheapest candidate keeping the fallback's score) on the report fold. Written by: router.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baselines: Option<BTreeMap<String, BTreeMap<String, Value>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router: Option<RouterReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionReport>,
    /// Written by: decision.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ece: Option<f64>,
    /// Written by: decision (one entry per question).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heads: Option<BTreeMap<String, Option<DecisionHeadReport>>>,
    /// Written by: embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recall_at_1: Option<f64>,
    /// Written by: embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recall_at_5: Option<f64>,
    /// Written by: embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recall_at_10: Option<f64>,
    /// Written by: embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ndcg_at_10: Option<f64>,
    /// Written by: embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mrr: Option<f64>,
    /// Written by: embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corpus_size: Option<i64>,
    /// Retrieval metrics of the untrained base encoder. Written by: embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline: Option<RetrievalMetrics>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_reward: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_pass_at_1: Option<f64>,
    /// Held-out reward of the initial policy before GRPO updates. Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_reward: Option<f64>,
    /// Held-out pass@1 of the initial policy before GRPO updates. Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_pass_at_1: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_train_reward: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_train_reward: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zero_var_skip_rate: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_completion_tokens: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_kl_ref: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validator: Option<String>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub advantage: Option<String>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_size: Option<i64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_coef: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_low: Option<f64>,
    /// Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_high: Option<f64>,
    /// Image prompts left out at encoding because they exceed the context minus max_tokens (never truncated). Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_media_over_context: Option<i64>,
    /// Training image prompts skipped because the active sampler context shrank below their length. Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout_media_skips: Option<i64>,
    /// Training prompts not sampled because they no longer fit the active sampler. Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_skipped_prompts: Option<i64>,
    /// Training batches attempted, including batches that made no update. Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attempted_steps: Option<i64>,
    /// Training steps that applied an optimizer update. Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimizer_updates: Option<i64>,
    /// Rollout groups left out of training because a completion generated an image or audio placeholder token. Written by: grpo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_token_groups_skipped: Option<i64>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

string_enum! {
    /// Direction of metric_name: min (lower is better: eval_loss, eval_kl) or max (higher is better: preference_accuracy, mrr, eval_reward). best_step and the pinned best checkpoint follow it.
    EvalReportMetricMode {
        Min => "min",
        Max => "max",
    }
}

string_enum! {
    /// Written by: distill.
    EvalReportRollout {
        OnPolicy => "on_policy",
        OffPolicy => "off_policy",
    }
}

/// Generated from the OpenAPI schema `EvalRubricItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalRubricItem {
    pub name: String,
    pub kind: EvalRubricItemKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flags: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validator: Option<EvalRubricItemValidator>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Code scorers always run in the SDK process (`local`); the eval waits in `awaiting_scores` until the SDK posts their scores.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime: Option<EvalRubricItemRuntime>,
}

impl EvalRubricItem {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["name", "kind", "weight", "pattern", "flags", "validator", "model", "prompt", "runtime"];
}

string_enum! {
    /// Allowed values of `EvalRubricItemKind`.
    EvalRubricItemKind {
        Regex => "regex",
        Validator => "validator",
        Code => "code",
        Judge => "judge",
    }
}

string_enum! {
    /// Code scorers always run in the SDK process (`local`); the eval waits in `awaiting_scores` until the SDK posts their scores.
    EvalRubricItemRuntime {
        Local => "local",
    }
}

string_enum! {
    /// Allowed values of `EvalRubricItemValidator`.
    EvalRubricItemValidator {
        Json => "json",
        JsonFenced => "json_fenced",
        NonEmpty => "non_empty",
        ExactMatch => "exact_match",
        FinalNumber => "final_number",
        Choice => "choice",
        MathEquivalence => "math_equivalence",
        Ifeval => "ifeval",
    }
}

/// Generated from the OpenAPI schema `EvalRun`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalRun {
    /// Eval id (`eval_` and 24 hex characters).
    pub id: String,
    pub workspace_id: String,
    pub name: String,
    pub status: EvalStatus,
    pub mode: EvalMode,
    /// The models evaluated: catalog ids, artifacts (`name@version`), models the inference endpoint serves, or policy labels in `env` mode.
    pub models: Vec<String>,
    /// The model the summary compares the others with (`vs_baseline`); null for none.
    pub baseline: Option<String>,
    pub baseline_eval: Option<EvalBaselineRef>,
    pub env: Option<EvalEnvConfig>,
    pub gate: Option<EvalGateResult>,
    pub task_source: EvalRunTaskSource,
    pub rubric: Vec<EvalRubricItem>,
    /// Answers generated per task and model.
    pub samples: i64,
    /// Sampling temperature of the model calls.
    pub temperature: f64,
    /// The most tokens each answer may have.
    pub max_tokens: i64,
    /// Score at or above which a task passes.
    pub pass_threshold: f64,
    /// The judge models the rubric calls.
    pub judge_models: Vec<String>,
    /// Code scorers that run in the SDK process; the eval waits in `awaiting_scores` until they post their scores.
    pub local_scorers: Vec<String>,
    pub progress: EvalRunProgress,
    pub summary: Vec<EvalModelSummary>,
    /// Cost of the model and judge calls so far, in USD.
    pub total_cost_usd: f64,
    /// Scoring jobs: the dataset version holding the new scores (the source version when every record was already scored); null until completed.
    pub scored_dataset_version: Option<i64>,
    /// Why the eval failed; null otherwise.
    pub error: Option<String>,
    /// Reason model calls are delayed, or null. A queued eval waiting for an endpoint's Retry-After interval reports rate_limited until it becomes eligible for another attempt.
    pub waiting_reason: Option<EvalRunWaitingReason>,
    /// When the last client output was received in `env` mode; null otherwise.
    pub last_output_at: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    /// When the eval reached a final status; null until then.
    pub completed_at: Option<String>,
    /// Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub console_url: Option<String>,
}

/// Generated from the OpenAPI schema `EvalRunProgress`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalRunProgress {
    pub total_outputs: i64,
    pub generated: i64,
    pub pending_local_scores: i64,
}

/// Generated from the OpenAPI schema `EvalRunTaskSource`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalRunTaskSource {
    pub kind: EvalRunTaskSourceKind,
    pub dataset: String,
    pub version: i64,
}

string_enum! {
    /// Allowed values of `EvalRunTaskSourceKind`.
    EvalRunTaskSourceKind {
        Dataset => "dataset",
    }
}

string_enum! {
    /// Allowed values of `EvalRunWaitingReason`.
    EvalRunWaitingReason {
        CapacityUnavailable => "capacity_unavailable",
        RateLimited => "rate_limited",
        InferenceUnavailable => "inference_unavailable",
    }
}

string_enum! {
    /// Allowed values of `EvalStatus`.
    EvalStatus {
        Queued => "queued",
        Running => "running",
        AwaitingOutputs => "awaiting_outputs",
        AwaitingScores => "awaiting_scores",
        Completed => "completed",
        Failed => "failed",
        Cancelled => "cancelled",
    }
}

/// Generated from the OpenAPI schema `EvalTaskOutcome`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalTaskOutcome {
    pub task_id: String,
    pub model: String,
    pub score: f64,
    pub passed: bool,
    pub sample_scores: Vec<f64>,
    pub judge_model: Option<String>,
    pub record: DatasetRecord,
}

/// Generated from the OpenAPI schema `EvalTrajectory`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalTrajectory {
    pub messages: Vec<BTreeMap<String, Value>>,
    pub turns: i64,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Generated from the OpenAPI schema `ExampleMessage`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ExampleMessage {
    pub role: String,
    pub content: String,
}

/// Generated from the OpenAPI schema `ExportResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportResult {
    pub r#type: ExportResultType,
    pub artifact: Artifact,
}

string_enum! {
    /// Allowed values of `ExportResultType`.
    ExportResultType {
        Export => "export",
    }
}

/// Generated from the OpenAPI schema `FilterDatasetRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FilterDatasetRequest {
    /// Conditions on stored scores, `{name: "<op><number>"}` with op one of >=, <=, >, <, ==, != (a bare number means ==). A record without the score does not match.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scores: Option<BTreeMap<String, Value>>,
    /// Exact matches on `metadata` fields.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, Value>>,
    /// Records whose `timestamp` is at or after this time (a timestamp with offset, or a UTC date `YYYY-MM-DD`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_after: Option<Value>,
    /// Records whose `timestamp` is before this time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_before: Option<Value>,
    /// Keep only these record ids (what the SDKs send for a filter function they ran locally).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ids: Option<Vec<String>>,
    /// Keep a deterministic random sample of `size` of the matching records (the same `seed` always picks the same ones).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample: Option<FilterDatasetRequestSample>,
    /// Source version to filter (default: the current version).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<i64>,
    /// Name of the view. Default: `<dataset>-f-<hash of source, version and filter>`, so the same filter returns the same view.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Keep a deterministic random sample of `size` of the matching records (the same `seed` always picks the same ones).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FilterDatasetRequestSample {
    pub size: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
}

/// Generated from the OpenAPI schema `ForwardBackwardResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ForwardBackwardResult {
    pub r#type: ForwardBackwardResultType,
    /// `scale * loss_sum`.
    pub loss: f64,
    /// `sum(w * term)` before scale.
    pub loss_sum: f64,
    /// `sum(w)`: the weights (or coefficients) the loss read.
    pub weight_sum: f64,
    pub metrics: TrainerLossMetrics,
}

string_enum! {
    /// Allowed values of `ForwardBackwardResultType`.
    ForwardBackwardResultType {
        ForwardBackward => "forward_backward",
    }
}

/// `logprobs`: per datum, float32 length T, the log-prob of `tokens[i]` given `tokens[:i]` (`[0]` is 0). The loss fields and metrics are cross_entropy over the weights when every datum has them, else null.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ForwardResult {
    pub r#type: ForwardResultType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embeddings: Option<Vec<Vec<f64>>>,
    pub logprobs: Vec<Tensor>,
    pub loss: Option<f64>,
    pub loss_sum: Option<f64>,
    pub weight_sum: Option<f64>,
    pub metrics: Option<TrainerLossMetrics>,
}

string_enum! {
    /// Allowed values of `ForwardResultType`.
    ForwardResultType {
        Forward => "forward",
    }
}

/// Generated from the OpenAPI schema `HfColumnMapping`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HfColumnMapping {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages: Option<String>,
    /// System prompt column; prepended to messages or combined with prompt/completion into messages.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion: Option<String>,
    /// Alpaca-style secondary input (appended to prompt when both are strings, or mapped to prompt/record input).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    /// Output column (mapped to completion unless completion is also set, or preserved as structured record output).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chosen: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub positive: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negatives: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scores: Option<String>,
    /// Numeric or boolean label column mapped into scores.label when scores is not explicitly set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

/// Generated from the OpenAPI schema `ImportJob`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ImportJob {
    /// Import job id (`imp_` and 24 hex characters).
    pub id: String,
    pub workspace_id: String,
    /// The dataset the records go into.
    pub dataset: String,
    pub status: ImportStatus,
    /// Where the records come from: an upload, a Hugging Face dataset, a benchmark, or a source sync.
    pub source: BTreeMap<String, Value>,
    /// The parser requested for the records (`auto` detects it from the file).
    pub connector: ImportJobConnector,
    /// Attempts started so far.
    pub attempt: i64,
    /// Records this import added to the dataset (score updates for existing records add none).
    pub imported_count: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync: Option<SourceSyncStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync_request: Option<SourceSyncInvocation>,
    /// Rows that couldn't be imported; `drop_reasons` says why.
    pub dropped_count: i64,
    /// Score names found on the imported records.
    pub detected_scores: Vec<String>,
    /// Why rows were dropped, one line per row (`line 12: invalid JSON`), capped at 100 entries. A JSONL record (one line) over 256 MiB is dropped.
    pub drop_reasons: Vec<String>,
    /// The dataset version this import produced; null until then.
    pub dataset_version: Option<i64>,
    /// Why the import failed; null otherwise.
    pub error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

string_enum! {
    /// The parser requested for the records (`auto` detects it from the file).
    ImportJobConnector {
        Auto => "auto",
        GradTrajectories => "grad_trajectories",
        OpenaiChat => "openai_chat",
        Gradiated => "gradiated",
        Otel => "otel",
        Langfuse => "langfuse",
        Posthog => "posthog",
        Braintrust => "braintrust",
        Langsmith => "langsmith",
    }
}

/// A union of object shapes: set the fields of exactly one variant.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ImportSource {
    pub kind: ImportSourceKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upload_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<ImportSourceFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub columns: Option<HfColumnMapping>,
    /// Map of metadata key to Hugging Face column name (or dotted nested path) to preserve in each record's `metadata` object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata_columns: Option<BTreeMap<String, String>>,
    /// Preserve all unmapped Hugging Face columns in each record's `metadata` object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_extra_metadata: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<i64>,
    /// A huggingface integration whose token reads gated or private datasets. Default: the workspace's only huggingface integration; with none, public access.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integration: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub benchmark: Option<ImportSourceBenchmark>,
}

string_enum! {
    /// Allowed values of `ImportSourceBenchmark`.
    ImportSourceBenchmark {
        Gsm8k => "gsm8k",
        Mmlu => "mmlu",
        MmluPro => "mmlu_pro",
        ArcChallenge => "arc_challenge",
        ArcEasy => "arc_easy",
        Hellaswag => "hellaswag",
        Winogrande => "winogrande",
        TruthfulqaMc1 => "truthfulqa_mc1",
        Boolq => "boolq",
        Openbookqa => "openbookqa",
        CommonsenseQa => "commonsense_qa",
        Math500 => "math500",
        Aime24 => "aime24",
        Aime25 => "aime25",
        Ifeval => "ifeval",
    }
}

string_enum! {
    /// Allowed values of `ImportSourceFormat`.
    ImportSourceFormat {
        Auto => "auto",
        Jsonl => "jsonl",
        Json => "json",
        Parquet => "parquet",
    }
}

string_enum! {
    /// Allowed values of `ImportSourceKind`.
    ImportSourceKind {
        Upload => "upload",
        Hf => "hf",
        Benchmark => "benchmark",
    }
}

string_enum! {
    /// Allowed values of `ImportStatus`.
    ImportStatus {
        Queued => "queued",
        Running => "running",
        Completed => "completed",
        Failed => "failed",
    }
}

string_enum! {
    /// Allowed values of `ImportableArtifactFormat`.
    ImportableArtifactFormat {
        PeftLora => "peft_lora",
        MergedSafetensors => "merged_safetensors",
        Cartridge => "cartridge",
        EncoderSafetensors => "encoder_safetensors",
        RouterBundle => "router_bundle",
        DecisionBundle => "decision_bundle",
        RewardBundle => "reward_bundle",
    }
}

string_enum! {
    /// Why an attempt ended without a result: lease_lost (the worker was lost: it stopped heartbeating after a crash, kill or network failure), compute_reclaimed (the GPU was reclaimed; the worker saved a checkpoint when it had time and handed the run back), worker_error (the worker hit an unexpected error and handed the run back), oom (CUDA out of memory).
    InterruptionReason {
        LeaseLost => "lease_lost",
        ComputeReclaimed => "compute_reclaimed",
        WorkerError => "worker_error",
        Oom => "oom",
    }
}

/// A union of object shapes: set the fields of exactly one variant.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LoggerSpec {
    pub kind: LoggerSpecKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity: Option<String>,
    /// The wandb integration (API key and host). Default: the workspace's only wandb integration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integration: Option<String>,
    /// Tracker run name (default: the grad run name).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
}

impl LoggerSpec {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["kind", "project", "entity", "integration", "run_name", "experiment"];
}

string_enum! {
    /// Allowed values of `LoggerSpecKind`.
    LoggerSpecKind {
        Wandb => "wandb",
        Mlflow => "mlflow",
    }
}

/// A union of object shapes: set the fields of exactly one variant.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LossSpec {
    pub kind: LossSpecKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reduction: Option<LossSpecReduction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temp: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_low: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_high: Option<f64>,
}

impl LossSpec {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["kind", "reduction", "beta", "temp", "top_k", "clip_low", "clip_high"];
}

string_enum! {
    /// Allowed values of `LossSpecKind`.
    LossSpecKind {
        CrossEntropy => "cross_entropy",
        Dpo => "dpo",
        Infonce => "infonce",
        TopKKlDistill => "top_k_kl_distill",
        Grpo => "grpo",
    }
}

string_enum! {
    /// Allowed values of `LossSpecReduction`.
    LossSpecReduction {
        PerExample => "per_example",
        PerToken => "per_token",
    }
}

/// Inline base64-encoded (`data`) or uploaded (`media_id`) image (`image/png`, `image/jpeg`, `image/webp`) or WAV audio (`audio/wav`) payload aligned with expanded media placeholder tokens in `tokens`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MediaItem {
    pub kind: MediaItemKind,
    pub mime: MediaItemMime,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    /// Content-addressed media upload id (`med_...` from `POST /v1/media`); mutually exclusive with `data`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_id: Option<String>,
}

string_enum! {
    /// Allowed values of `MediaItemKind`.
    MediaItemKind {
        Image => "image",
        Audio => "audio",
    }
}

string_enum! {
    /// Allowed values of `MediaItemMime`.
    MediaItemMime {
        ImagePng => "image/png",
        ImageJpeg => "image/jpeg",
        ImageWebp => "image/webp",
        AudioWav => "audio/wav",
    }
}

/// Generated from the OpenAPI schema `MetricPoint`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricPoint {
    pub seq: i64,
    pub attempt: i64,
    pub step: i64,
    pub loss: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_loss: Option<f64>,
    /// Held-out metrics of an eval step by name (including the recipe's selection metric, eval_report.metric_name); absent on steps without an eval.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_metrics: Option<BTreeMap<String, Option<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_norm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    pub tokens: i64,
    pub cost_usd: f64,
    pub timestamp: String,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `MetricsPage`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricsPage {
    pub run_id: String,
    pub status: RunStatus,
    pub data: Vec<MetricPoint>,
    /// Pass back as `cursor` for the next page; null on the last page (every list endpoint).
    pub next_cursor: Option<String>,
    /// Cursor after the newest point returned so far; pass it back as `cursor` to poll for points written later (tailing a running run).
    pub tail_cursor: String,
}

string_enum! {
    /// Input modality supported by a model (`text`, `image`, `audio`).
    Modality {
        Text => "text",
        Image => "image",
        Audio => "audio",
    }
}

/// Generated from the OpenAPI schema `OptimStepResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OptimStepResult {
    pub r#type: OptimStepResultType,
    pub step: i64,
    pub grad_norm: Option<f64>,
    /// No gradients were pending: nothing changed.
    pub skipped: bool,
    /// The numeric learning rate applied (resolved when `lr: "auto"` was requested).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f64>,
}

string_enum! {
    /// Allowed values of `OptimStepResultType`.
    OptimStepResultType {
        OptimStep => "optim_step",
    }
}

/// Generated from the OpenAPI schema `OptimizerSpec`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OptimizerSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<OptimizerSpecKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub betas: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_decay: Option<f64>,
    /// Max global gradient norm; 0 disables clipping.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_clip: Option<f64>,
}

impl OptimizerSpec {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["kind", "betas", "weight_decay", "grad_clip"];
}

string_enum! {
    /// Allowed values of `OptimizerSpecKind`.
    OptimizerSpecKind {
        Adamw => "adamw",
    }
}

/// estimated_cost_usd split by what bills it; the parts sum to it (to rounding).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanCostBreakdown {
    /// The base model's tokens on every training step: each record (or both sides of a preference pair) once per epoch, at price_per_million_tokens. Held-out evaluation during training is not billed.
    pub train_usd: f64,
    /// The teacher's tokens (on-policy distill), at its price.
    pub teacher_usd: f64,
    /// Evals the run starts, billed as evals: the labeling eval before training and recipe.evals on every checkpoint.
    pub eval_usd: f64,
}

/// Generated from the OpenAPI schema `PlanEvalRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanEvalRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The models to evaluate: catalog ids, artifacts (`name@version`), models your inference endpoint serves, or policy labels when `env` is set.
    pub models: Vec<String>,
    /// One of `models`; the summary reports every other model's difference from it. Mutually exclusive with `baseline_eval`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_eval: Option<EvalBaselineRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gate: Option<EvalGateInput>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub env: Option<EvalEnvConfig>,
    /// The dataset whose records are the tasks.
    pub dataset: String,
    /// The version to evaluate. Default: the current one, pinned when the eval is created.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_version: Option<i64>,
    /// Default: the dataset's own rubric (a benchmark's answer check), else a non_empty validator.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rubric: Option<Vec<EvalRubricItem>>,
    /// Answers per task and model; 3 or more for decisions you will act on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples: Option<i64>,
    /// Sampling temperature of the model calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// The most tokens each answer may have.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    /// Evaluate only the first `limit` tasks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<i64>,
    /// Defaults to 1.0 when every rubric item is binary (regex/validator) and 0.5 otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pass_threshold: Option<f64>,
}

/// Generated from the OpenAPI schema `PlanEvalResponse`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanEvalResponse {
    pub task_source_kind: PlanEvalResponseTaskSourceKind,
    pub dataset_version: i64,
    pub estimated_tasks: i64,
    pub estimated_model_calls: i64,
    pub estimated_judge_calls: i64,
    pub estimated_cost_usd: f64,
    pub judge_models: Vec<String>,
    pub local_scorers: Vec<String>,
    pub pass_threshold: f64,
    pub warnings: Vec<String>,
}

string_enum! {
    /// Allowed values of `PlanEvalResponseTaskSourceKind`.
    PlanEvalResponseTaskSourceKind {
        Dataset => "dataset",
    }
}

/// Generated from the OpenAPI schema `PlanRunRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanRunRequest {
    /// Workspace project slug. Required when several projects exist.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Dataset to train on. Defaults to its current version.
    pub dataset: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_snapshot: Option<DatasetSnapshot>,
    /// Run name; the artifact it produces is released as `name@version`.
    pub name: String,
    pub recipe: RecipeSpec,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<SplitSpec>,
    /// Hard spend cap in USD. The run stops with `stopped_budget` and keeps its checkpoint when it reaches the cap, and is never billed past it. Default: no cap.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
}

/// Generated from the OpenAPI schema `PlanRunResponse`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanRunResponse {
    pub resolved_config: ResolvedRunConfig,
    /// Saved settings of the run that POST /v1/runs would replay for this request and Idempotency-Key. Unless replay_only is true, resolved_config and estimates describe a new run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub existing_run_config: Option<ResolvedRunConfig>,
    /// True when the accepted run's pinned dataset has expired or been deleted. Both configuration fields contain the saved settings. No new training is possible. Counts and estimates are zero for the additional work, pricing and resource fields are zero or null, and warnings explain why. Use the run's cost_usd for historical cost.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_only: Option<bool>,
    /// The dataset version the run would pin.
    pub dataset_version: i64,
    /// Records eligible for the recipe. For SFT, this counts records with a trained target before truncation. Warnings identify uncertain estimates. The trainer checks the actual tokenized context.
    pub usable_records: i64,
    /// Records in the dataset version.
    pub total_records: i64,
    /// Optimizer steps the run would take.
    pub estimated_steps: i64,
    /// Tokens the run would process (billed tokens).
    pub estimated_tokens: i64,
    /// Everything the run is expected to bill: training (and teacher) tokens, plus the evals it starts (labeling, recipe.evals). See cost_breakdown.
    pub estimated_cost_usd: f64,
    /// Estimated wall-clock seconds on one H100 80 GB including setup, training, evaluations and export. Excludes queueing and labeling. Zero means no estimate is available, including for local workspaces.
    pub estimated_duration_s: i64,
    /// GPU memory (GB) this run needs: the base's min_gpu_memory_gb plus a teacher loaded beside it. Null when the base's requirement is unknown.
    pub min_gpu_memory_gb: Option<f64>,
    /// The base model's price, USD per million tokens. Zero for the local workspace.
    pub price_per_million_tokens: f64,
    /// The share of tokens that are trained on (the loss mask), the rest being prompt context.
    pub trained_token_fraction: f64,
    /// The labeling eval that runs before training (billed as an eval, included in estimated_cost_usd): router runs with a Judge/validator rubric replay prompts against the candidates; off-policy distill runs have the teacher answer each prompt.
    pub labeling: Option<PlanRunResponseLabeling>,
    /// On-policy distill runs: the teacher's scoring tokens at the teacher's price (included in estimated_tokens as student-price tokens, and in estimated_cost_usd).
    pub teacher: Option<PlanRunResponseTeacher>,
    pub cost_breakdown: PlanCostBreakdown,
    /// Pre-flight router data health summary (populated for router recipes; null otherwise).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router_summary: Option<RouterPlanSummary>,
    pub warnings: Vec<String>,
}

/// The labeling eval that runs before training (billed as an eval, included in estimated_cost_usd): router runs with a Judge/validator rubric replay prompts against the candidates; off-policy distill runs have the teacher answer each prompt.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanRunResponseLabeling {
    pub estimated_model_calls: i64,
    pub estimated_judge_calls: i64,
    pub estimated_cost_usd: f64,
}

/// On-policy distill runs: the teacher's scoring tokens at the teacher's price (included in estimated_tokens as student-price tokens, and in estimated_cost_usd).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanRunResponseTeacher {
    pub model: String,
    pub price_per_million_tokens: f64,
    pub estimated_tokens: i64,
    pub estimated_cost_usd: f64,
}

/// Generated from the OpenAPI schema `PoolingSpec`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PoolingSpec {
    pub kind: PoolingSpecKind,
}

impl PoolingSpec {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["kind"];
}

string_enum! {
    /// Allowed values of `PoolingSpecKind`.
    PoolingSpecKind {
        Mean => "mean",
        Cls => "cls",
        LastToken => "last_token",
    }
}

/// Generated from the OpenAPI schema `PostEvalScoresRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PostEvalScoresRequest {
    pub scores: Vec<PostEvalScoresRequestScoresItem>,
}

/// Generated from the OpenAPI schema `PostEvalScoresRequestScoresItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PostEvalScoresRequestScoresItem {
    pub output_id: String,
    pub scorer: String,
    pub score: f64,
}

/// Generated from the OpenAPI schema `PostEvalScoresResponse`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PostEvalScoresResponse {
    pub accepted: i64,
    pub status: EvalStatus,
    pub pending_local_scores: i64,
}

string_enum! {
    /// Reasoning effort level for chat templates that support it (e.g. `qwen3.8@1`: `low`, `medium`, `xhigh`; template default when omitted).
    ReasoningEffort {
        Low => "low",
        Medium => "medium",
        Xhigh => "xhigh",
    }
}

/// Generated from the OpenAPI schema `RecipeEval`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RecipeEval {
    pub dataset: String,
    /// Dataset version (default: the current one, pinned at plan time).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<i64>,
    /// Judges, regexes and validators (default: the dataset's own rubric, such as a benchmark's answer check). Code scorers can't run during training.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rubric: Option<Vec<EvalRubricItem>>,
    /// Evaluate the first N tasks at each checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<i64>,
    /// Name of this eval in the report (default: the dataset name).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl RecipeEval {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["dataset", "version", "rubric", "limit", "name"];
}

string_enum! {
    /// Allowed values of `RecipeKind`.
    RecipeKind {
        Sft => "sft",
        Dpo => "dpo",
        Router => "router",
        Decision => "decision",
        Cartridge => "cartridge",
        Embedding => "embedding",
        Distill => "distill",
        Reward => "reward",
        Grpo => "grpo",
        Rl => "rl",
        Trainer => "trainer",
    }
}

/// Generated from the OpenAPI schema `RecipeSpec`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RecipeSpec {
    pub kind: RecipeKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Controls training randomness such as example order. Defaults to split.seed. Setting it leaves the train/eval split unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr_scale: Option<f64>,
    /// Examples per optimizer step. When omitted, SFT uses the largest multiple of 8 up to 128 that gives at least 100 steps over usable training examples across the requested epochs, or 8 if none does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub epochs: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schedule: Option<RecipeSpecSchedule>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup: Option<f64>,
    /// Which assistant turns are trained (default 'last'; LLM recipes only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_on: Option<RecipeSpecTrainOn>,
    /// Thinking mode for chat rendering (default 'auto'; LLM recipes only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<RecipeSpecThinking>,
    /// Whether earlier assistant turns keep their reasoning in the prompt (default false; LLM recipes only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Default per_example (LLM recipes only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reduction: Option<RecipeSpecReduction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select: Option<RecipeSpecSelect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_ttl_days: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// RouterRecipe: the candidate models the router chooses between (default: those scored in your records).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidates: Option<Vec<String>>,
    /// RouterRecipe: deprecated alias of candidates (the same list; sending both with different values is a 422).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_quality_drop: Option<f64>,
    /// RouterRecipe: the [min, max] your router scores use, for example [1, 5] or [1, 10]. Scores must lie in it and are rescaled to [0, 1] as (score - min) / (max - min). Default [0, 1].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_range: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temp: Option<f64>,
    /// CartridgeRecipe and DistillRecipe: the model to learn from. DistillRecipe also takes an artifact (name@version) with rollout off_policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub teacher: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout: Option<RolloutSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimizer: Option<OptimizerSpec>,
    /// Optimizer steps between held-out evaluations; auto = every 25% of the run, at most every 20 steps; each eval step is also a checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_every: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss: Option<LossSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool: Option<PoolingSpec>,
    /// EmbeddingRecipe: Matryoshka Representation Learning truncation dimensions (e.g. [64, 128, 256, 512]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matryoshka_dims: Option<Vec<i64>>,
    /// EmbeddingRecipe: text prepended to every query before tokenization.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query_prefix: Option<String>,
    /// EmbeddingRecipe: text prepended to every positive and negative document before tokenization.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub doc_prefix: Option<String>,
    /// DecisionModelRecipe: the questions to train (at most 64), in SystemOne's shape: `{name: {type: choice|noul|score, instructions?, criteria}}` (choice criteria name the options; score criteria list the ordered levels; noul criteria may describe true and false). Every SDK's `DecisionModelRecipe(schema=...)` sends them from your schema. Records without their own `questions` are asked these, and `expected_output` keys are the question names; answers are checked against them at plan time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub questions: Option<BTreeMap<String, RecipeSpecQuestionsValue>>,
    /// EmbeddingRecipe: maximum token length per text (capped at the encoder's context window). RouterRecipe: prompt tokens the router reads, keeping the last ones (default 8192). DecisionModelRecipe: maximum tokens of one question's prompt (default 8192); longer records are skipped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<i64>,
    /// RouterRecipe: a score name on your records (scores[rubric]), or Judge/validator items: the server then replays each prompt against recipe.models and scores the answers in a labeling eval before training. RewardModelRecipe: a score name in [0, 1] on records ending in an assistant turn, trained pointwise next to the chosen/rejected pairs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rubric: Option<Value>,
    /// RouterRecipe: USD per request for each candidate; overrides metrics.cost_usd on your records.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pricing: Option<BTreeMap<String, f64>>,
    /// RouterRecipe: the candidate that gets every request the router does not offload (default: the best-scoring candidate).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
    /// CartridgeRecipe: teacher answer length per prompt during distillation (default 256).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<i64>,
    /// CartridgeRecipe: a reserved token that marks where the cartridge goes (default: the first reserved token that tokenizes atomically).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slot_token: Option<String>,
    /// GRPORecipe: built-in deterministic reward validator (default 'exact_match'; 'math' aliases 'math_equivalence', 'json_valid' aliases 'json').
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validator: Option<RecipeSpecValidator>,
    /// GRPORecipe: regular expression pattern used when validator is 'regex'.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validator_pattern: Option<String>,
    /// GRPORecipe: optional system prompt prepended to every prompt before rollout generation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// GRPORecipe: completions sampled per prompt in each rollout group (default 8, min 2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_size: Option<i64>,
    /// GRPORecipe: maximum generated tokens per sampled completion (default 1024).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    /// GRPORecipe: rollout sampling temperature in (0, 2] (default 1.0; top_p is fixed at 1.0 for exact importance sampling).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// GRPORecipe: group advantage estimator: 'group_std' (GRPO, default), 'dr_grpo' (mean-centered without std division), or 'rloo' (leave-one-out).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub advantage: Option<RecipeSpecAdvantage>,
    /// GRPORecipe: Schulman k3 KL penalty coefficient against initial/base weights (default 0.04; 0 disables KL).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_coef: Option<f64>,
    /// GRPORecipe: lower PPO/GRPO importance-ratio clip epsilon (default 0.2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_low: Option<f64>,
    /// GRPORecipe: upper PPO/GRPO importance-ratio clip epsilon (default 0.2; e.g. 0.28 for DAPO Clip-Higher).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_high: Option<f64>,
    /// GRPORecipe: skip prompt groups whose rollout rewards have near-zero variance (default true).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skip_zero_var: Option<bool>,
    /// GRPORecipe: optional maximum number of optimizer steps (caps epochs * steps_per_epoch).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<i64>,
    /// Extra evals on each checkpoint during training (the eval executor, billed like any eval). Results are in run.checkpoint_evals, the run's checkpoint_eval events and eval_report.checkpoint_evals.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evals: Option<Vec<RecipeEval>>,
    /// Self-hosted managed workers export metrics to these trackers. Tracker failures do not fail training. Cloud still validates integration references and warns that export is paused. Metrics remain available in Grad.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loggers: Option<Vec<LoggerSpec>>,
}

impl RecipeSpec {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["kind", "model", "seed", "adapter", "lr", "lr_scale", "batch_size", "epochs", "schedule", "warmup", "train_on", "thinking", "preserve_thinking", "reasoning_effort", "reduction", "select", "checkpoint_ttl_days", "beta", "candidates", "models", "max_quality_drop", "score_range", "context_text", "num_tokens", "temp", "teacher", "rollout", "optimizer", "eval_every", "loss", "pool", "matryoshka_dims", "query_prefix", "doc_prefix", "questions", "max_seq_len", "rubric", "pricing", "fallback", "max_new_tokens", "slot_token", "validator", "validator_pattern", "system_prompt", "group_size", "max_tokens", "temperature", "advantage", "kl_coef", "clip_low", "clip_high", "skip_zero_var", "max_steps", "evals", "loggers"];
}

string_enum! {
    /// GRPORecipe: group advantage estimator: 'group_std' (GRPO, default), 'dr_grpo' (mean-centered without std division), or 'rloo' (leave-one-out).
    RecipeSpecAdvantage {
        GroupStd => "group_std",
        DrGrpo => "dr_grpo",
        Rloo => "rloo",
    }
}

/// Generated from the OpenAPI schema `RecipeSpecQuestionsValue`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RecipeSpecQuestionsValue {
    pub r#type: RecipeSpecQuestionsValueType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub criteria: Option<Value>,
    /// score only: each level's native value in level order, as your schema gives them (a bounded int's [1, 2, 3], ordinal strings). Labels map to levels by value, and the trained model's contract carries them so the SDKs map answers back.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub levels: Option<Vec<Value>>,
}

string_enum! {
    /// Allowed values of `RecipeSpecQuestionsValueType`.
    RecipeSpecQuestionsValueType {
        Choice => "choice",
        Noul => "noul",
        Score => "score",
    }
}

string_enum! {
    /// Default per_example (LLM recipes only).
    RecipeSpecReduction {
        PerExample => "per_example",
        PerToken => "per_token",
    }
}

string_enum! {
    /// Allowed values of `RecipeSpecSchedule`.
    RecipeSpecSchedule {
        Linear => "linear",
        Cosine => "cosine",
        Constant => "constant",
    }
}

string_enum! {
    /// Allowed values of `RecipeSpecSelect`.
    RecipeSpecSelect {
        Best => "best",
        Last => "last",
    }
}

string_enum! {
    /// Thinking mode for chat rendering (default 'auto'; LLM recipes only).
    RecipeSpecThinking {
        Auto => "auto",
        On => "on",
        Off => "off",
    }
}

string_enum! {
    /// Which assistant turns are trained (default 'last'; LLM recipes only).
    RecipeSpecTrainOn {
        Last => "last",
        AllAssistant => "all_assistant",
    }
}

string_enum! {
    /// GRPORecipe: built-in deterministic reward validator (default 'exact_match'; 'math' aliases 'math_equivalence', 'json_valid' aliases 'json').
    RecipeSpecValidator {
        ExactMatch => "exact_match",
        Contains => "contains",
        Math => "math",
        MathEquivalence => "math_equivalence",
        FinalNumber => "final_number",
        Choice => "choice",
        Json => "json",
        JsonValid => "json_valid",
        JsonFenced => "json_fenced",
        NonEmpty => "non_empty",
        Regex => "regex",
    }
}

/// Generated from the OpenAPI schema `RegisteredWorker`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RegisteredWorker {
    pub id: String,
    pub name: String,
    pub workspace_id: String,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_seen_at: Option<String>,
    /// The training run with an unexpired lease on this registration, when listed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_run_id: Option<String>,
}

/// Generated from the OpenAPI schema `RenderDatasetRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderDatasetRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_on: Option<RenderDatasetRequestTrainOn>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<RenderDatasetRequestThinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<i64>,
}

string_enum! {
    /// Allowed values of `RenderDatasetRequestThinking`.
    RenderDatasetRequestThinking {
        Auto => "auto",
        On => "on",
        Off => "off",
    }
}

string_enum! {
    /// Allowed values of `RenderDatasetRequestTrainOn`.
    RenderDatasetRequestTrainOn {
        Last => "last",
        AllAssistant => "all_assistant",
    }
}

/// Generated from the OpenAPI schema `RenderDatasetResponse`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderDatasetResponse {
    pub dataset: String,
    pub model: String,
    pub template_revision: String,
    /// Token counts (total, trained and per span) are estimates (about 4 characters per token); the trainer tokenizes with the model's pinned tokenizer, and the run's metrics report the exact tokens.
    pub token_counts: RenderDatasetResponseTokenCounts,
    pub examples: Vec<RenderDatasetResponseExamplesItem>,
}

/// Generated from the OpenAPI schema `RenderDatasetResponseExamplesItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderDatasetResponseExamplesItem {
    pub record_id: String,
    pub template_revision: String,
    pub total_tokens: i64,
    pub trained_tokens: i64,
    pub trained_fraction: f64,
    pub spans: Vec<RenderDatasetResponseExamplesItemSpansItem>,
}

/// Generated from the OpenAPI schema `RenderDatasetResponseExamplesItemSpansItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderDatasetResponseExamplesItemSpansItem {
    pub text: String,
    pub trained: bool,
    pub tokens: i64,
}

string_enum! {
    /// Token counts (total, trained and per span) are estimates (about 4 characters per token); the trainer tokenizes with the model's pinned tokenizer, and the run's metrics report the exact tokens.
    RenderDatasetResponseTokenCounts {
        Estimated => "estimated",
    }
}

/// Generated from the OpenAPI schema `RenderResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderResult {
    pub r#type: RenderResultType,
    pub data: Vec<RenderedDatum>,
}

string_enum! {
    /// Allowed values of `RenderResultType`.
    RenderResultType {
        Render => "render",
    }
}

/// Generated from the OpenAPI schema `RenderedDatum`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderedDatum {
    pub tokens: Tensor,
    pub weights: Tensor,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media: Option<Vec<MediaItem>>,
}

/// Generated from the OpenAPI schema `ResolvedRunConfig`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ResolvedRunConfig {
    /// Version of the automatic defaults. New DPO plans use `auto@5` to exclude blank preference responses and use dimension-aware image estimates. Other new image plans use `auto@4`. Without images, SFT uses `auto@3` and other recipes use `auto@2`. Resumed runs keep their original rule.
    pub rule_version: String,
    pub dataset: String,
    /// The pinned dataset version.
    pub dataset_version: i64,
    pub name: String,
    pub recipe_kind: RecipeKind,
    /// The base model trained.
    pub model: String,
    /// Explicit training seed. When absent, training uses the resolved split seed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    /// The pinned chat template (`qwen3@3`); evals of the run's checkpoints use it too.
    pub template_revision: String,
    pub adapter: ResolvedRunConfigAdapter,
    /// The resolved learning rate.
    pub lr: f64,
    /// Where `lr` came from: the versioned calibration rule with square-root batch scaling or the value you passed.
    pub lr_source: String,
    /// Training examples per optimizer step.
    pub batch_size: i64,
    /// Passes over the training split.
    pub epochs: i64,
    /// Learning-rate schedule after warmup.
    pub schedule: ResolvedRunConfigSchedule,
    /// The fraction of steps spent warming up the learning rate.
    pub warmup: f64,
    /// Which assistant turns are trained: the last one, or every one.
    pub train_on: ResolvedRunConfigTrainOn,
    /// Thinking mode the records are rendered with.
    pub thinking: ResolvedRunConfigThinking,
    /// Whether earlier assistant turns keep their reasoning in the prompt.
    pub preserve_thinking: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// How the loss averages: per example, then across the batch, or per token.
    pub reduction: ResolvedRunConfigReduction,
    /// Which checkpoint becomes the artifact: the best by the held-out metric, or the last.
    pub select: ResolvedRunConfigSelect,
    /// Steps between checkpoints.
    pub checkpoint_every_steps: i64,
    /// Steps between held-out evaluations.
    pub eval_every_steps: i64,
    pub optimizer: OptimizerSpec,
    /// Days an intermediate checkpoint is kept; the best and final never expire.
    pub checkpoint_ttl_days: i64,
    pub split: ResolvedRunConfigSplit,
    /// The labeling eval whose answers the run trains on: router runs with a Judge/validator rubric, and off-policy distill runs (the teacher's answers).
    pub label_eval_id: Option<String>,
    /// Continued training: the artifact whose adapter the run starts from (recipe.model was an artifact reference).
    pub base_artifact: Option<BaseArtifact>,
    /// The recipe's own settings (router candidates, DPO `beta`, a cartridge's context, ...).
    pub recipe_params: BTreeMap<String, Value>,
    /// recipe.evals, with the dataset version and rubric pinned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_evals: Option<Vec<ResolvedRunConfigCheckpointEvalsItem>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loggers: Option<Vec<LoggerSpec>>,
    /// Effective sequence length cap passed to the trainer worker so truncation matches the planner's catalog context limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<i64>,
}

/// A union of object shapes: set the fields of exactly one variant.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ResolvedRunConfigAdapter {
    pub kind: ResolvedRunConfigAdapterKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub merge_on_export: Option<bool>,
    /// Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_multimodal_projector: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_tokens: Option<i64>,
}

string_enum! {
    /// Allowed values of `ResolvedRunConfigAdapterKind`.
    ResolvedRunConfigAdapterKind {
        Lora => "lora",
        PrefixKv => "prefix_kv",
        FrozenHead => "frozen_head",
        EncoderFull => "encoder_full",
    }
}

/// Generated from the OpenAPI schema `ResolvedRunConfigCheckpointEvalsItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ResolvedRunConfigCheckpointEvalsItem {
    pub name: String,
    pub dataset: String,
    pub dataset_version: i64,
    pub rubric: Vec<EvalRubricItem>,
    pub limit: Option<i64>,
}

string_enum! {
    /// How the loss averages: per example, then across the batch, or per token.
    ResolvedRunConfigReduction {
        PerExample => "per_example",
        PerToken => "per_token",
    }
}

string_enum! {
    /// Learning-rate schedule after warmup.
    ResolvedRunConfigSchedule {
        Linear => "linear",
        Cosine => "cosine",
        Constant => "constant",
    }
}

string_enum! {
    /// Which checkpoint becomes the artifact: the best by the held-out metric, or the last.
    ResolvedRunConfigSelect {
        Best => "best",
        Last => "last",
    }
}

/// Generated from the OpenAPI schema `ResolvedRunConfigSplit`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ResolvedRunConfigSplit {
    pub strategy: ResolvedRunConfigSplitStrategy,
    pub eval_fraction: f64,
    pub seed: i64,
    pub train_records: i64,
    pub eval_records: i64,
}

string_enum! {
    /// Allowed values of `ResolvedRunConfigSplitStrategy`.
    ResolvedRunConfigSplitStrategy {
        BySession => "by_session",
        ByGroup => "by_group",
        Random => "random",
    }
}

string_enum! {
    /// Thinking mode the records are rendered with.
    ResolvedRunConfigThinking {
        Auto => "auto",
        On => "on",
        Off => "off",
    }
}

string_enum! {
    /// Which assistant turns are trained: the last one, or every one.
    ResolvedRunConfigTrainOn {
        Last => "last",
        AllAssistant => "all_assistant",
    }
}

/// Generated from the OpenAPI schema `RetrievalMetrics`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RetrievalMetrics {
    pub recall_at_1: Option<f64>,
    pub recall_at_5: Option<f64>,
    pub recall_at_10: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ndcg_at_10: Option<f64>,
    pub mrr: Option<f64>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// A union of object shapes: set the fields of exactly one variant.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RolloutSpec {
    pub kind: RolloutSpecKind,
    /// Length of each student answer; auto (default) sizes it from the assistant turns in your records (256 without any).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<Value>,
}

impl RolloutSpec {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["kind", "max_new_tokens"];
}

string_enum! {
    /// Allowed values of `RolloutSpecKind`.
    RolloutSpecKind {
        OnPolicy => "on_policy",
        OffPolicy => "off_policy",
    }
}

/// Generated from the OpenAPI schema `RouterCandidateBreakdown`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterCandidateBreakdown {
    pub routed_share: Option<f64>,
    pub routed_count: i64,
    pub mean_quality: Option<f64>,
    pub routed_quality: Option<f64>,
    pub mean_cost_usd: Option<f64>,
    pub mean_predicted_prob: Option<f64>,
    pub temperature: f64,
    pub ece: Option<f64>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `RouterExample`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterExample {
    /// Each candidate's recorded score (the label); a candidate left out was not scored and was masked.
    pub scores: BTreeMap<String, f64>,
    /// Calibrated predicted success probability per candidate.
    pub probabilities: BTreeMap<String, f64>,
    /// The candidate the router picks at the run's threshold or lambda.
    pub pick: String,
    /// The cheapest candidate keeping the fallback's score (null unless every candidate was scored).
    pub oracle: Option<String>,
    /// scores[pick] >= scores[fallback] (null when either is unscored).
    pub quality_kept: Option<bool>,
    /// The pick costs less than the fallback (null without prices).
    pub cheaper: Option<bool>,
}

/// Generated from the OpenAPI schema `RouterModelSummary`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterModelSummary {
    pub records: i64,
    pub groups: i64,
    pub mean_score: Option<f64>,
    pub missing_cost_records: i64,
}

/// Generated from the OpenAPI schema `RouterParetoPoint`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterParetoPoint {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    pub routed_quality: Option<f64>,
    pub quality_drop: Option<f64>,
    pub offload_rate: Option<f64>,
    pub cost_savings_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routed_shares: Option<BTreeMap<String, f64>>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Router quality vs. cost on the held-out report fold, against the fallback model. Values are null when no report prompt was scored for every candidate.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterParetoSummary {
    pub target_max_drop: f64,
    pub routed_quality: Option<f64>,
    pub quality_drop: Option<f64>,
    /// 95% bootstrap interval [low, high].
    pub quality_drop_ci95: Option<Vec<f64>>,
    pub offload_rate: Option<f64>,
    pub cost_savings_pct: Option<f64>,
    pub ece: Option<f64>,
    pub threshold: Option<f64>,
    pub temperature: f64,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `RouterPlanSummary`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterPlanSummary {
    /// True when the plan inspected a bounded sample of the dataset version (counts are scaled to the dataset size).
    pub sampled: bool,
    pub total_groups: i64,
    pub complete_groups: i64,
    pub partial_groups: i64,
    pub fallback_model: String,
    pub missing_fallback_groups: i64,
    pub missing_cost_records: i64,
    pub all_candidates_priced: bool,
    pub per_model: BTreeMap<String, RouterModelSummary>,
    pub split_counts: RouterSplitCounts,
    pub session_skew: Option<RouterSessionSkew>,
    pub estimated_prompt_tokens: RouterPromptTokensSummary,
}

/// Generated from the OpenAPI schema `RouterPromptTokensSummary`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterPromptTokensSummary {
    pub p50: i64,
    pub p95: i64,
    pub max: i64,
    pub estimated_truncated_groups: i64,
    pub max_seq_len: i64,
    pub truncation_side: RouterPromptTokensSummaryTruncationSide,
    pub estimation_method: RouterPromptTokensSummaryEstimationMethod,
}

string_enum! {
    /// Allowed values of `RouterPromptTokensSummaryEstimationMethod`.
    RouterPromptTokensSummaryEstimationMethod {
        CharsDiv4 => "chars_div_4",
    }
}

string_enum! {
    /// Allowed values of `RouterPromptTokensSummaryTruncationSide`.
    RouterPromptTokensSummaryTruncationSide {
        Left => "left",
    }
}

/// What a router run trained and how (run-report contract v1, docs/RUN_REPORTS.md). Written by: router.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReport {
    pub version: f64,
    pub backbone: RouterReportBackbone,
    pub head: RouterReportHead,
    pub data: RouterReportData,
    pub training: RouterReportTraining,
    pub calibration: Option<RouterReportCalibration>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `RouterReportBackbone`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportBackbone {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serving_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer: Option<i64>,
    pub frozen: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<i64>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `RouterReportCalibration`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportCalibration {
    /// Reliability bins on the report fold: equal-width bins of predicted probability, with the mean observed outcome in each.
    pub all: Vec<RouterReportCalibrationAllItem>,
    pub candidates: BTreeMap<String, Vec<RouterReportCalibrationCandidatesValueItem>>,
}

/// Generated from the OpenAPI schema `RouterReportCalibrationAllItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportCalibrationAllItem {
    pub lo: f64,
    pub hi: f64,
    pub count: i64,
    pub mean_predicted: Option<f64>,
    pub mean_observed: Option<f64>,
}

/// Generated from the OpenAPI schema `RouterReportCalibrationCandidatesValueItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportCalibrationCandidatesValueItem {
    pub lo: f64,
    pub hi: f64,
    pub count: i64,
    pub mean_predicted: Option<f64>,
    pub mean_observed: Option<f64>,
}

/// Generated from the OpenAPI schema `RouterReportData`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportData {
    pub records: i64,
    pub prompts: RouterReportDataPrompts,
    /// Records dropped by reason: no_prompt, unscored (no usable score), not_a_candidate (scores only for other models).
    pub skipped: BTreeMap<String, i64>,
    /// (prompt, candidate) pairs without a score: masked out of the loss, not failures.
    pub masked_pairs: i64,
    pub complete_report_prompts: i64,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `RouterReportDataPrompts`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportDataPrompts {
    pub train: i64,
    pub selection: i64,
    pub report: i64,
}

/// Generated from the OpenAPI schema `RouterReportHead`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportHead {
    pub kind: String,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `RouterReportTraining`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportTraining {
    pub lr_grid: Vec<f64>,
    pub lr: Option<f64>,
    pub best_epoch: Option<i64>,
    pub epochs_run: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_epochs: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patience: Option<i64>,
    pub early_stopped: bool,
    pub curves: Vec<RouterReportTrainingCurvesItem>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `RouterReportTrainingCurvesItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportTrainingCurvesItem {
    pub lr: f64,
    pub epochs: Vec<RouterReportTrainingCurvesItemEpochsItem>,
}

/// Generated from the OpenAPI schema `RouterReportTrainingCurvesItemEpochsItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterReportTrainingCurvesItemEpochsItem {
    pub epoch: i64,
    pub train_loss: Option<f64>,
    pub selection_loss: Option<f64>,
}

/// Generated from the OpenAPI schema `RouterSessionSkew`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterSessionSkew {
    pub unique_sessions: i64,
    pub top_session_share: f64,
    pub max_session_records: i64,
}

/// Generated from the OpenAPI schema `RouterSplitCounts`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterSplitCounts {
    pub train_groups: i64,
    pub selection_groups: i64,
    pub heldout_groups: i64,
}

/// Generated from the OpenAPI schema `Run`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Run {
    /// True for runs queued in the SQLite workspace. Workspace IDs alone do not identify the execution environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_workspace: Option<bool>,
    /// Execution origin. Local for a device reporting progress.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute: Option<String>,
    /// The device has been asked to cancel and has not confirmed yet.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancel_requested: Option<bool>,
    /// Digest of the local input snapshot, when reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_sha256: Option<String>,
    /// Project containing this run in its workspace.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    /// Run id (`run_` and 24 hex characters).
    pub id: String,
    pub workspace_id: String,
    /// Run name; its artifact is released as `name@version`.
    pub name: String,
    /// Id of the dataset trained on.
    pub dataset_id: String,
    /// Name of the dataset trained on.
    pub dataset_name: String,
    /// The dataset version the run pinned when it was created.
    pub dataset_version: i64,
    pub recipe_kind: RecipeKind,
    pub status: RunStatus,
    pub resolved_config: ResolvedRunConfig,
    /// Hard spend cap in USD (null: none). The run is never billed past it.
    pub max_cost_usd: Option<f64>,
    /// USD per million tokens processed, fixed when the run was created. Zero for the local workspace.
    pub price_per_million_tokens: f64,
    /// Training tokens processed so far, over every attempt.
    pub tokens_processed: i64,
    /// Cost of the tokens processed so far, in USD. It counts the whole step that crossed max_cost_usd; billing stops at the cap.
    pub cost_usd: f64,
    /// Last optimizer step reported.
    pub current_step: i64,
    /// Planned optimizer steps.
    pub total_steps: i64,
    /// Attempts started so far (every start on a worker counts, including ones whose GPU was reclaimed).
    pub attempt: i64,
    /// The run fails once this many attempts end without a result (lost worker, worker error, OOM). Attempts whose GPU was reclaimed don't count toward it.
    pub max_attempts: i64,
    /// What the run is doing now; null once it has finished (finished_at is set). A cancelled run whose worker hasn't stopped yet reads stopping. The run's events keep every phase it went through.
    pub phase: Option<RunPhase>,
    /// When the run entered its phase; null with phase.
    pub phase_since: Option<String>,
    pub last_interruption: Option<RunInterruption>,
    /// While queued: workers of this kind holding a lease (all busy). Null otherwise.
    pub workers_online: Option<i64>,
    /// While queued: true when workers scale from zero (KEDA), so a worker is starting. Null otherwise.
    pub autoscaling: Option<bool>,
    /// While queued for a worker: about how many runs start before this one. Claims are fair across workspaces (the workspace with the fewest running runs goes next), so this counts other workspaces' runs too. Approximate; null otherwise.
    pub queue_position: Option<i64>,
    /// While queued for a worker: why it waits, ready to show: "Queued behind 3 runs", "Queued: workspace concurrency limit (8 running)" (the workspace runs as many as it may at once), or "Waiting for a GPU with ≥46 GB; online workers have 24 GB". Also explains a hold for secure checkpoint delivery. Null when it is next in line, and once it is claimed.
    pub queue_message: Option<String>,
    /// GPU memory (GB) the run needs (its plan's min_gpu_memory_gb): only workers with at least this much claim it. Null when unknown.
    pub min_gpu_memory_gb: Option<f64>,
    pub latest_metric: Option<MetricPoint>,
    pub eval_report: Option<EvalReport>,
    /// recipe.evals results, one per finished eval: a checkpoint (step) on a dataset.
    pub checkpoint_evals: Vec<CheckpointEvalResult>,
    /// The released artifact (`name@version`). Null until publication succeeds.
    pub artifact_id: Option<String>,
    /// Why the run failed or stopped. On a completed device or registered run this can report a later model publication failure. Null otherwise.
    pub error: Option<String>,
    /// When the run was created.
    pub created_at: String,
    /// When the run last changed.
    pub updated_at: String,
    /// When the run reached a final status; null while it is queued or running.
    pub finished_at: Option<String>,
    /// Only on the response that created the run (POST /v1/runs): the plan's warnings, such as another queued or running run with the same name. They're also the run's first warning events.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warnings: Option<Vec<String>>,
    /// Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub console_url: Option<String>,
}

/// Generated from the OpenAPI schema `RunCounts`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunCounts {
    pub total: i64,
    /// Runs per status (0 when none).
    pub by_status: RunCountsByStatus,
}

/// Runs per status (0 when none).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunCountsByStatus {
    pub queued: i64,
    pub running: i64,
    pub completed: i64,
    pub failed: i64,
    pub cancelled: i64,
    pub stopped_budget: i64,
    pub stopped_balance: i64,
}

/// One held-out example with the trained model's prediction (router, decision and embedding runs), bounded in size: long messages are shortened.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunExample {
    pub id: String,
    pub record_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub fold: RunExampleFold,
    pub messages: Vec<ExampleMessage>,
    /// Messages were dropped or shortened to fit the bounds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingExample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router: Option<RouterExample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionExample>,
}

string_enum! {
    /// Allowed values of `RunExampleFold`.
    RunExampleFold {
        Report => "report",
        Selection => "selection",
    }
}

/// Generated from the OpenAPI schema `RunExamplesPage`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunExamplesPage {
    pub run_id: String,
    /// Whether the run recorded examples: false for other recipes, unfinished runs and runs from before examples existed.
    pub available: bool,
    /// Examples matching the filters (all pages).
    pub total: i64,
    pub data: Vec<RunExample>,
    /// Pass back as `cursor` for the next page; null on the last page (every list endpoint).
    pub next_cursor: Option<String>,
}

/// Generated from the OpenAPI schema `RunInterruption`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunInterruption {
    pub attempt: i64,
    pub reason: InterruptionReason,
    pub step: i64,
    pub resume_step: Option<i64>,
    pub at: String,
    pub message: String,
}

string_enum! {
    /// Allowed values of `RunPhase`.
    RunPhase {
        Queued => "queued",
        WaitingForCompute => "waiting_for_compute",
        Starting => "starting",
        LoadingModel => "loading_model",
        Training => "training",
        Evaluating => "evaluating",
        Checkpointing => "checkpointing",
        Uploading => "uploading",
        Completing => "completing",
        Stopping => "stopping",
    }
}

string_enum! {
    /// stopped_budget: the run reached its max_cost_usd (resume with a higher cap). stopped_balance: the workspace ran out of balance on Cloud (top up, then resume; the cap is unchanged). Both keep their checkpoints.
    RunStatus {
        Queued => "queued",
        Running => "running",
        Completed => "completed",
        Failed => "failed",
        Cancelled => "cancelled",
        StoppedBudget => "stopped_budget",
        StoppedBalance => "stopped_balance",
    }
}

/// Per prompt: `prompt_tokens` (int32; a chat prompt as rendered with its generation header, a `continue` as `tokens` plus the rendered rest), optional `prompt_logprobs` (float32, length `len(prompt_tokens)`, index 0 is `0.0`, present when `prompt_logprobs: true`), and its samples. Train on `prompt_tokens + tokens`, never on re-rendered messages.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SampleResult {
    pub r#type: SampleResultType,
    pub results: Vec<SampleResultResultsItem>,
}

/// Generated from the OpenAPI schema `SampleResultResultsItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SampleResultResultsItem {
    pub prompt_tokens: Tensor,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_logprobs: Option<Tensor>,
    /// A `continue` whose template rewrote history: `prompt_tokens` are a fresh render, not `tokens` plus a delta (the trajectory starts a new segment). False for other prompts.
    pub reset: bool,
    pub samples: Vec<TrainerSample>,
}

string_enum! {
    /// Allowed values of `SampleResultType`.
    SampleResultType {
        Sample => "sample",
    }
}

/// The sample parsed with the base's template (reasoning and OpenAI-style tool calls, `arguments` a JSON string), from its tokens decoded with special tokens kept. Unparseable markup stays in `content` and `parsed` is false.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SampledAssistantMessage {
    pub role: SampledAssistantMessageRole,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<SampledAssistantMessageToolCallsItem>>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

string_enum! {
    /// Allowed values of `SampledAssistantMessageRole`.
    SampledAssistantMessageRole {
        Assistant => "assistant",
    }
}

/// Generated from the OpenAPI schema `SampledAssistantMessageToolCallsItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SampledAssistantMessageToolCallsItem {
    pub id: String,
    pub r#type: SampledAssistantMessageToolCallsItemType,
    pub function: SampledAssistantMessageToolCallsItemFunction,
}

/// Generated from the OpenAPI schema `SampledAssistantMessageToolCallsItemFunction`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SampledAssistantMessageToolCallsItemFunction {
    pub name: String,
    pub arguments: String,
}

string_enum! {
    /// Allowed values of `SampledAssistantMessageToolCallsItemType`.
    SampledAssistantMessageToolCallsItemType {
        Function => "function",
    }
}

/// Generated from the OpenAPI schema `SaveStateResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SaveStateResult {
    pub r#type: SaveStateResultType,
    pub checkpoint: SaveStateResultCheckpoint,
}

/// Generated from the OpenAPI schema `SaveStateResultCheckpoint`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SaveStateResultCheckpoint {
    pub id: String,
    pub step: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, Value>>,
}

string_enum! {
    /// Allowed values of `SaveStateResultType`.
    SaveStateResultType {
        SaveState => "save_state",
    }
}

/// Generated from the OpenAPI schema `ScoreDatasetRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoreDatasetRequest {
    pub rubric: Vec<EvalRubricItem>,
    /// Dataset version to score (default: the current version).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<i64>,
    /// Name of the scoring job (default `<dataset>-score`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<i64>,
}

/// Generated from the OpenAPI schema `Snapshot`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Snapshot {
    pub trainer_id: String,
    /// The snapshot op's seq: its id within the trainer.
    pub seq: i64,
    /// The optimizer step it froze (null while pending).
    pub step: Option<i64>,
    pub status: SnapshotStatus,
    pub created_at: String,
    pub last_sample_at: Option<String>,
    pub released_at: Option<String>,
}

/// Generated from the OpenAPI schema `SnapshotResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SnapshotResult {
    pub r#type: SnapshotResultType,
    pub snapshot: SnapshotResultSnapshot,
}

/// Generated from the OpenAPI schema `SnapshotResultSnapshot`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SnapshotResultSnapshot {
    pub seq: i64,
    pub step: i64,
}

string_enum! {
    /// Allowed values of `SnapshotResultType`.
    SnapshotResultType {
        Snapshot => "snapshot",
    }
}

string_enum! {
    /// pending: its op has not run yet (samples queue and run once it has); live: frozen weights on the worker; released: gone (its queued samples failed `snapshot_released`).
    SnapshotStatus {
        Pending => "pending",
        Live => "live",
        Released => "released",
    }
}

/// Import a completed Langfuse blob export. Stage its JSON manifest and data files through POST /v1/uploads with purpose dataset_import. Repeat the same manifest to continue a bounded batch.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceManifest {
    /// The original Langfuse manifest object key.
    pub key: String,
    pub upload_id: String,
    /// Staged uploads of the manifest's nonempty enriched observation and score files, matched by exact object key.
    pub files: Vec<SourceManifestFile>,
}

/// Generated from the OpenAPI schema `SourceManifestFile`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceManifestFile {
    pub key: String,
    pub upload_id: String,
}

/// Generated from the OpenAPI schema `SourceSyncInvocation`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceSyncInvocation {
    pub disposition: SourceSyncInvocationDisposition,
    pub retry_after_seconds: Option<i64>,
}

string_enum! {
    /// Allowed values of `SourceSyncInvocationDisposition`.
    SourceSyncInvocationDisposition {
        Queued => "queued",
        Active => "active",
        Reused => "reused",
    }
}

/// Generated from the OpenAPI schema `SourceSyncStats`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceSyncStats {
    pub fetched_traces: i64,
    pub fetched_scores: i64,
    pub new_rows: i64,
    pub updated_rows: i64,
    pub filtered_rows: i64,
    pub deferred_rows: i64,
    pub sampled_out_rows: i64,
    pub capped_rows: i64,
    pub error_count: i64,
    pub from: Option<String>,
    pub to: Option<String>,
    pub reconciled_from: Option<String>,
    pub has_more: bool,
}

/// Generated from the OpenAPI schema `SplitSpec`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SplitSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<SplitSpecStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_fraction: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
}

impl SplitSpec {
    /// Every property name in the schema.
    pub const FIELDS: &'static [&'static str] = &["strategy", "eval_fraction", "seed"];
}

string_enum! {
    /// Allowed values of `SplitSpecStrategy`.
    SplitSpecStrategy {
        BySession => "by_session",
        ByGroup => "by_group",
        Random => "random",
    }
}

/// A 1-D array: `dtype` (int32 or float32, little-endian) and its bytes in standard base64. The SDKs take and return numpy/torch arrays (Python) or typed arrays.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Tensor {
    pub dtype: TensorDtype,
    pub b64: String,
}

string_enum! {
    /// Allowed values of `TensorDtype`.
    TensorDtype {
        Int32 => "int32",
        Float32 => "float32",
    }
}

/// Generated from the OpenAPI schema `TopLogprob`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TopLogprob {
    pub token_id: i64,
    pub logprob: f64,
}

/// Generated from the OpenAPI schema `TrainableModel`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainableModel {
    pub id: String,
    pub hf_repo: Option<String>,
    pub family: TrainableModelFamily,
    /// Input modalities the model accepts (`text`, `image`, `audio`).
    pub modalities: Vec<Modality>,
    pub adapters: Vec<TrainableModelAdaptersItem>,
    pub recipes: Vec<RecipeKind>,
    pub default_for: Vec<RecipeKind>,
    pub price_per_million_tokens_usd: f64,
    pub max_context_tokens: i64,
    pub template_revision: String,
    pub calibrated_lrs: BTreeMap<String, f64>,
    /// GPU memory (GB) training this base needs at the recipe defaults, measured on an H100 80 GB. v0 trains on one GPU, and runs.plan refuses (422 model_exceeds_gpu_memory) a run that needs more than 80 GB. Null when unknown.
    pub min_gpu_memory_gb: Option<f64>,
    /// Encoder models only: native pooling mode used when recipe.pool is omitted ('cls' for BGE, 'mean' for mean-pooled encoders, 'last_token' for causal-architecture encoders).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_pooling: Option<TrainableModelDefaultPooling>,
}

string_enum! {
    /// Allowed values of `TrainableModelAdaptersItem`.
    TrainableModelAdaptersItem {
        Lora => "lora",
        PrefixKv => "prefix_kv",
        FrozenHead => "frozen_head",
        EncoderFull => "encoder_full",
    }
}

string_enum! {
    /// Encoder models only: native pooling mode used when recipe.pool is omitted ('cls' for BGE, 'mean' for mean-pooled encoders, 'last_token' for causal-architecture encoders).
    TrainableModelDefaultPooling {
        Mean => "mean",
        Cls => "cls",
        LastToken => "last_token",
    }
}

string_enum! {
    /// Allowed values of `TrainableModelFamily`.
    TrainableModelFamily {
        Llm => "llm",
        Encoder => "encoder",
    }
}

/// Generated from the OpenAPI schema `Trainer`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Trainer {
    /// Project containing this run in its workspace.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    /// `trn_` and 24 hex.
    pub id: String,
    pub name: String,
    /// The base model.
    pub model: String,
    /// Input modalities accepted by this trainer's base model (`text`, `image`, `audio`).
    pub modalities: Vec<Modality>,
    pub mode: TrainerMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<TrainerTask>,
    pub adapter: TrainerAdapter,
    pub status: TrainerStatus,
    /// Optimizer steps taken.
    pub step: i64,
    /// Optional target optimizer step count configured at creation (null if unset).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<i64>,
    /// The `seq` the next op must carry.
    pub next_seq: i64,
    /// Train-lane ops (the seq-ordered ones) submitted and not finished yet.
    pub pending_ops: i64,
    /// `close` was called: the ops already submitted run (with abort, the ones the worker has not taken fail), then it closes. It takes no new op.
    pub closing: bool,
    pub max_snapshots: i64,
    pub snapshot_ttl_s: i64,
    /// Configured TTL in seconds for automatic `autosave`/`park` checkpoints (null: server default retention).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_ttl_s: Option<i64>,
    /// Sample-lane ops (snapshot samples) waiting and running. At most 1024 together (`429 sample_queue_full`).
    pub sample_queue: TrainerSampleQueue,
    /// Cumulative worker compute time per lane (`train_s`: train-lane ops, `sample_s`: sample-lane batches) and wall time spent loaded (`ready_s`). The GPU's busy fraction over an interval is the change in `train_s + sample_s` over the change in `ready_s`.
    pub utilization: TrainerUtilization,
    pub usage: TrainerUsage,
    pub max_cost_usd: f64,
    /// The worst-case cost of the pending ops. An op is refused (`budget_exceeded`) when spent + reserved + its worst case would pass `max_cost_usd`.
    pub reserved_cost_usd: f64,
    pub price_per_million_tokens: f64,
    /// Calibrated learning rates for this trainer's base model by objective (`sft`, `rl`, `dpo`, ...); empty when uncalibrated.
    pub calibrated_lrs: BTreeMap<String, f64>,
    pub idle_timeout_s: i64,
    /// The longest datum (and sample prompt + max_tokens) it takes.
    pub max_seq_len: i64,
    /// The base's tokenizer (Hugging Face repo and revision) for raw-token clients; null until a worker has loaded the trainer once.
    pub tokenizer: Option<TrainerTokenizer>,
    pub template_revision: Option<String>,
    /// Where `sample` stops by default (end of turn, end of text).
    pub stop_token_ids: Option<Vec<i64>>,
    /// While queued: why it waits (GPU capacity, the workspace's limit).
    pub queue_message: Option<String>,
    pub from_artifact: Option<String>,
    pub from_checkpoint: Option<String>,
    /// The latest saved state (a save_state, an autosave, a park or the close): what `from_checkpoint` resumes after a failure.
    pub last_checkpoint: Option<String>,
    pub error: Option<String>,
    pub created_at: String,
    pub closed_at: Option<String>,
    /// Recent client-logged scalar metrics series, ordered oldest to newest (included on GET /v1/trainers/{id}).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logged_metrics: Option<Vec<TrainerMetricPoint>>,
    /// Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub console_url: Option<String>,
}

/// Generated from the OpenAPI schema `TrainerAdapter`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerAdapter {
    pub kind: TrainerAdapterKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_multimodal_projector: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pooling: Option<String>,
}

string_enum! {
    /// Allowed values of `TrainerAdapterKind`.
    TrainerAdapterKind {
        Lora => "lora",
        EncoderFull => "encoder_full",
    }
}

/// Token accuracy is only available for language models. Over the tokens or datums the loss reads. The RL fields come with `importance_sampling`, `ppo`, `cispo`, `dro` and `stable_reinforce`; preference and reference diagnostics come with `simpo`, `orpo`, `kto`, `npo` and `kl_anchor`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerLossMetrics {
    pub tokens: i64,
    /// Tokens the loss reads (nonzero weight or coefficient).
    pub trained_tokens: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_accuracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<i64>,
    /// RL losses: mean(sampling_logprob - logprob) over the trained tokens (k1; it can cancel to about 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_sample_train: Option<f64>,
    /// RL losses: 0.5 * mean((sampling_logprob - logprob)^2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_sample_train_v2: Option<f64>,
    /// RL losses: max |sampling_logprob - logprob|.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_train_max_diff: Option<f64>,
    /// RL losses: mean token-level Shannon entropy (`-sum(p * log p)`) of the current policy over the trained tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entropy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ratio_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ratio_max: Option<f64>,
    /// ppo, cispo, and stable_reinforce: the share of trained tokens whose ratio was clipped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_fraction: Option<f64>,
    /// simpo and orpo: fraction of preference pairs where chosen has higher length-normalized log-prob than rejected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preference_accuracy: Option<f64>,
    /// simpo and orpo: mean reward margin (`beta * (avg_lp_chosen - avg_lp_rejected)`) or log-odds ratio (`log_odds_chosen - log_odds_rejected`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub margin_mean: Option<f64>,
    /// simpo and kto: mean implicit reward on chosen / desirable sequences.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chosen_reward_mean: Option<f64>,
    /// simpo and kto: mean implicit reward on rejected / undesirable sequences.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected_reward_mean: Option<f64>,
    /// orpo and kl_anchor: mean SFT negative log-likelihood component.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sft_loss_mean: Option<f64>,
    /// orpo: mean odds-ratio preference loss component.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub or_loss_mean: Option<f64>,
    /// kto, npo and kl_anchor: reference divergence diagnostic (batch `z_ref` for kto, mean log-ratio for npo, mean KL penalty for kl_anchor).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_ref: Option<f64>,
    /// kto, npo and kl_anchor: max |logprob - ref_logprob| over trained tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_diff_max: Option<f64>,
}

/// A client-logged scalar metrics snapshot (e.g. `mean_reward`, `mean_turns`, custom RL metrics) at a training step.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerMetricPoint {
    pub step: i64,
    pub metrics: BTreeMap<String, f64>,
    pub timestamp: String,
}

string_enum! {
    /// `train` (default): training and supported inference operations; `sample`: inference-only sampling session (no optimizer/gradients, higher vLLM KV-cache headroom, allows sampling any catalog LLM).
    TrainerMode {
        Train => "train",
        Sample => "sample",
    }
}

/// Generated from the OpenAPI schema `TrainerOp`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerOp {
    /// `op_` and 24 hex.
    pub id: String,
    pub trainer_id: String,
    /// Its place in the train lane; null on the sample lane.
    pub seq: Option<i64>,
    pub lane: TrainerOpLane,
    /// A snapshot sample: the snapshot it samples from.
    pub snapshot_seq: Option<i64>,
    /// A snapshot sample's idempotency key.
    pub request_key: Option<String>,
    pub r#type: TrainerOpType,
    pub status: TrainerOpStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<TrainerOpResult>,
    /// A result over 256 KiB (forward log-probs, samples): a presigned GET of its JSON, valid 15 minutes. Results are kept 24 hours.
    pub result_url: Option<String>,
    /// Why it failed: `invalid_datum`, `invalid_continuation`, `trainer_lost` (the worker died; ops after its last saved state are gone), `trainer_closed`, `op_failed`, `result_expired`, `snapshot_released`, `deadline_exceeded`, `result_too_large`.
    pub error: Option<TrainerOpError>,
    pub usage: TrainerUsage,
    /// Worker compute time (a sample-lane op: its batch's, shared by the ops batched together). `started_at` is when the worker took the op, which may be before it ran (prefetch).
    pub compute_ms: Option<i64>,
    pub created_at: String,
    pub started_at: Option<String>,
    pub finished_at: Option<String>,
}

/// `trainer_lost` also carries `checkpoint_id`, `step` and `last_applied_seq`: what to resume from and how many ops that loses.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerOpError {
    pub code: String,
    pub message: String,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

string_enum! {
    /// train: the seq-ordered ops; sample: samples from a snapshot, which take no seq and run between train ops.
    TrainerOpLane {
        Train => "train",
        Sample => "sample",
    }
}

/// A union of object shapes: set the fields of exactly one variant.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerOpResult {
    pub r#type: TrainerOpResultType,
    /// `scale * loss_sum`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss: Option<f64>,
    /// `sum(w * term)` before scale.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss_sum: Option<f64>,
    /// `sum(w)`: the weights (or coefficients) the loss read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_sum: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<TrainerLossMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embeddings: Option<Vec<Vec<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Vec<Tensor>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_norm: Option<f64>,
    /// No gradients were pending: nothing changed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped: Option<bool>,
    /// The numeric learning rate applied (resolved when `lr: "auto"` was requested).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results: Option<Vec<TrainerOpResultResultsItem>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<TrainerOpResultCheckpoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact: Option<Artifact>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Vec<RenderedDatum>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<TrainerOpResultSnapshot>,
}

/// Generated from the OpenAPI schema `TrainerOpResultCheckpoint`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerOpResultCheckpoint {
    pub id: String,
    pub step: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, Value>>,
}

/// Generated from the OpenAPI schema `TrainerOpResultResultsItem`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerOpResultResultsItem {
    pub prompt_tokens: Tensor,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_logprobs: Option<Tensor>,
    /// A `continue` whose template rewrote history: `prompt_tokens` are a fresh render, not `tokens` plus a delta (the trajectory starts a new segment). False for other prompts.
    pub reset: bool,
    pub samples: Vec<TrainerSample>,
}

/// Generated from the OpenAPI schema `TrainerOpResultSnapshot`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerOpResultSnapshot {
    pub seq: i64,
    pub step: i64,
}

string_enum! {
    /// Allowed values of `TrainerOpResultType`.
    TrainerOpResultType {
        ForwardBackward => "forward_backward",
        Forward => "forward",
        OptimStep => "optim_step",
        Sample => "sample",
        SaveState => "save_state",
        Export => "export",
        Render => "render",
        Snapshot => "snapshot",
    }
}

string_enum! {
    /// Allowed values of `TrainerOpStatus`.
    TrainerOpStatus {
        Queued => "queued",
        Running => "running",
        Done => "done",
        Failed => "failed",
    }
}

string_enum! {
    /// Allowed values of `TrainerOpType`.
    TrainerOpType {
        ForwardBackward => "forward_backward",
        Forward => "forward",
        OptimStep => "optim_step",
        Sample => "sample",
        SaveState => "save_state",
        Export => "export",
        Render => "render",
        Snapshot => "snapshot",
    }
}

/// `tokens` (int32): the sampled tokens, a stop token included. `logprobs` (float32, aligned with them): each token's log-prob in the distribution it was sampled from (the logits over `temperature`, truncated by `top_k` and renormalised over the `top_p` nucleus; at `temperature` 0, the plain log-probs), so importance ratios are exact. At temperature 1, top_p 1 and no top_k it is what `forward` scores, close but not bit-equal.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerSample {
    pub tokens: Tensor,
    pub logprobs: Tensor,
    /// Present when `top_logprobs > 0`: for each sampled token, up to K `(token_id, logprob)` pairs ordered highest logprob first.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<Vec<Vec<TopLogprob>>>,
    pub text: String,
    /// stop: a stop token or string; length: `max_tokens` (or, on a `continue`, the room left in `max_seq_len`); context_full: a `continue` with no room left, no tokens.
    pub finish_reason: TrainerSampleFinishReason,
    pub message: SampledAssistantMessage,
    /// The reply parsed cleanly (no malformed tool call). False: `message.content` holds the raw text, which an environment gets as text.
    pub parsed: bool,
}

string_enum! {
    /// stop: a stop token or string; length: `max_tokens` (or, on a `continue`, the room left in `max_seq_len`); context_full: a `continue` with no room left, no tokens.
    TrainerSampleFinishReason {
        Stop => "stop",
        Length => "length",
        ContextFull => "context_full",
    }
}

/// Sample-lane ops (snapshot samples) waiting and running. At most 1024 together (`429 sample_queue_full`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerSampleQueue {
    pub queued: i64,
    pub running: i64,
}

string_enum! {
    /// queued (waiting for a GPU), loading (a worker is loading the base and adapter), ready (running ops), parked (idle: its state is saved and no GPU is held; the next op resumes it), closed, failed (see `error`).
    TrainerStatus {
        Queued => "queued",
        Loading => "loading",
        Ready => "ready",
        Parked => "parked",
        Closed => "closed",
        Failed => "failed",
    }
}

string_enum! {
    /// The model operations available in this session, determined by the base model.
    TrainerTask {
        Language => "language",
        Embedding => "embedding",
    }
}

/// Generated from the OpenAPI schema `TrainerTokenizer`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerTokenizer {
    pub repo: Option<String>,
    pub revision: Option<String>,
}

/// Generated from the OpenAPI schema `TrainerUsage`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerUsage {
    pub tokens: i64,
    pub cost_usd: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampled_tokens: Option<i64>,
}

/// Cumulative worker compute time per lane (`train_s`: train-lane ops, `sample_s`: sample-lane batches) and wall time spent loaded (`ready_s`). The GPU's busy fraction over an interval is the change in `train_s + sample_s` over the change in `ready_s`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainerUtilization {
    pub train_s: f64,
    pub sample_s: f64,
    pub ready_s: f64,
}

/// Generated from the OpenAPI schema `TrainingInputRequest`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingInputRequest {
    /// Digest of the validated UTF-8 JSONL snapshot.
    pub sha256: String,
    /// If absent in this workspace, consume the existing staged upload with this digest.
    pub commit: bool,
}

/// Generated from the OpenAPI schema `TrainingInputResult`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingInputResult {
    pub upload_required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset: Option<Dataset>,
}

/// Generated from the OpenAPI schema `TrajectoryInput`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrajectoryInput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<ChatMessage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<BTreeMap<String, Value>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media: Option<Vec<BTreeMap<String, Value>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub features: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `TrajectoryOutput`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrajectoryOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns: Option<Vec<ChatMessage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
    /// Members not declared in the schema (round-tripped verbatim).
    #[serde(flatten)]
    pub additional_properties: BTreeMap<String, Value>,
}

/// Generated from the OpenAPI schema `UploadTicket`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UploadTicket {
    /// The file's sha256: uploads are content-addressed, so re-uploading the same bytes is harmless.
    pub upload_id: String,
    pub method: UploadTicketMethod,
    /// Presigned S3 PUT URL; send exactly `headers` (they bind the length and sha256).
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub expires_at: String,
}

string_enum! {
    /// Allowed values of `UploadTicketMethod`.
    UploadTicketMethod {
        Put => "PUT",
    }
}

/// Generated from the OpenAPI schema `UsageGroup`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageGroup {
    /// The group: a UTC day or week start (YYYY-MM-DD), a month (YYYY-MM), a model, a recipe or a kind. Null for usage with no recipe (plain evals, scoring).
    pub key: Option<String>,
    pub cost_usd: f64,
    pub tokens: i64,
    pub records: i64,
}

string_enum! {
    /// Allowed values of `UsageGroupBy`.
    UsageGroupBy {
        Day => "day",
        Week => "week",
        Month => "month",
        Model => "model",
        Recipe => "recipe",
        Kind => "kind",
    }
}

string_enum! {
    /// What the tokens paid for: `training` (a run's attempts), `trainer` (a trainer's ops), `eval` (evals, including a run's checkpoint evals), `scoring` (dataset.score), `labeling` (a router run's labeling eval) or `teacher` (an off-policy distill run's teacher answers).
    UsageKind {
        Training => "training",
        Trainer => "trainer",
        Eval => "eval",
        Scoring => "scoring",
        Labeling => "labeling",
        Teacher => "teacher",
    }
}

/// Generated from the OpenAPI schema `UsageKindTotal`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageKindTotal {
    pub kind: UsageKind,
    pub cost_usd: f64,
    pub tokens: i64,
    pub records: i64,
}

/// Generated from the OpenAPI schema `UsageRecord`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageRecord {
    /// Usage row id.
    pub id: String,
    pub kind: UsageKind,
    /// The run (kind `training`) or eval this usage belongs to.
    pub ref_id: String,
    /// The run's or eval's name.
    pub ref_name: Option<String>,
    /// The run the usage was billed for: the run itself, or the run whose labeling, teacher or checkpoint eval it is.
    pub run_id: Option<String>,
    /// The attempt the tokens belong to.
    pub attempt: i64,
    /// The attempt's tokens this row starts after (usage is billed in increments while an attempt runs).
    pub tokens_from: i64,
    /// The attempt's tokens this row ends at; `tokens` is the difference from `tokens_from`.
    pub tokens_through: i64,
    /// Tokens billed in this row.
    pub tokens: i64,
    /// Prompt tokens processed by sample ops in this row (0 for non-sample usage).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<i64>,
    /// Generated/completion tokens produced by sample ops in this row (0 for non-sample usage).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampled_tokens: Option<i64>,
    /// The charge, in USD.
    pub cost_usd: f64,
    /// The version of the catalog price the charge was computed with.
    pub price_version: String,
    /// Who bills this usage: `grad` (training, and evals on a self-hosted server) or `gateway` (on Gradiated Cloud, eval model and judge tokens are billed once by the inference gateway; shown here, not charged twice).
    pub billed_by: UsageRecordBilledBy,
    /// `run-usage:{id}:{attempt}:{tokens_through}` (`eval-usage:` for evals); unique, so an increment is never billed twice.
    pub idempotency_key: String,
    /// When the increment was billed.
    pub created_at: String,
}

string_enum! {
    /// Who bills this usage: `grad` (training, and evals on a self-hosted server) or `gateway` (on Gradiated Cloud, eval model and judge tokens are billed once by the inference gateway; shown here, not charged twice).
    UsageRecordBilledBy {
        Grad => "grad",
        Gateway => "gateway",
    }
}

/// Generated from the OpenAPI schema `UsageRefTotal`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageRefTotal {
    pub id: String,
    pub name: Option<String>,
    pub kind: UsageKind,
    pub cost_usd: f64,
    pub tokens: i64,
}

/// Generated from the OpenAPI schema `UsageSummary`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageSummary {
    /// Start of the period (inclusive).
    pub from: String,
    /// End of the period (exclusive).
    pub to: String,
    pub cost_usd: f64,
    pub tokens: i64,
    /// Generated/completion tokens produced by trainer sample ops in this period.
    pub sampled_tokens: i64,
    pub records: i64,
    /// One entry per kind with usage, costliest first.
    pub by_kind: Vec<UsageKindTotal>,
    /// The costliest runs' training in the period (up to 5).
    pub top_runs: Vec<UsageRefTotal>,
    /// The costliest evals, scoring, labeling and teacher jobs in the period (up to 5).
    pub top_evals: Vec<UsageRefTotal>,
    pub group_by: Option<UsageGroupBy>,
    /// With group_by: one entry per group with usage, oldest first for time groups and costliest first otherwise.
    pub groups: Vec<UsageGroup>,
}

/// Generated from the OpenAPI schema `WhoamiResponse`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct WhoamiResponse {
    /// This identity can save recovery checkpoints through the device run API.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_checkpoint_upload: Option<bool>,
    /// This identity can save trained LoRA bundles through the device run API.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_model_upload: Option<bool>,
    /// Opaque binding of the authenticated principal and workspace for reporting device runs. Never a credential.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_identity: Option<String>,
    /// Authenticated workspace id.
    pub workspace_id: String,
    /// Workspace display name when available, else null.
    pub workspace_name: Option<String>,
    /// How the request authenticated (e.g. `"api_key"`, `"session"`, `"dev"`, `"worker"`).
    pub auth_kind: String,
    pub deployment_mode: DeploymentMode,
    /// The web console's runs page for this workspace when GRAD_CONSOLE_URL is configured; null otherwise. `grad ui` opens it on Gradiated Cloud.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub console_url: Option<String>,
}

/// Generated from the OpenAPI schema `WorkerList`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkerList {
    pub data: Vec<RegisteredWorker>,
}

/// Generated from the OpenAPI schema `WorkerRegistration`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkerRegistration {
    pub name: String,
    pub token_sha256: String,
}

/// Largest `limit` accepted by `list_api_keys` (the server clamps larger values).
pub const LIST_API_KEYS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_artifact_imports` (the server clamps larger values).
pub const LIST_ARTIFACT_IMPORTS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_artifacts` (the server clamps larger values).
pub const LIST_ARTIFACTS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_dataset_records` (the server clamps larger values).
pub const LIST_DATASET_RECORDS_LIMIT_MAX: u32 = 1000;
/// Largest `limit` accepted by `list_dataset_versions` (the server clamps larger values).
pub const LIST_DATASET_VERSIONS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_datasets` (the server clamps larger values).
pub const LIST_DATASETS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_environments` (the server clamps larger values).
pub const LIST_ENVIRONMENTS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_eval_failures` (the server clamps larger values).
pub const LIST_EVAL_FAILURES_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_eval_outputs` (the server clamps larger values).
pub const LIST_EVAL_OUTPUTS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_eval_results` (the server clamps larger values).
pub const LIST_EVAL_RESULTS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_evals` (the server clamps larger values).
pub const LIST_EVALS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_imports` (the server clamps larger values).
pub const LIST_IMPORTS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_integrations` (the server clamps larger values).
pub const LIST_INTEGRATIONS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_run_checkpoints` (the server clamps larger values).
pub const LIST_RUN_CHECKPOINTS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_run_events` (the server clamps larger values).
pub const LIST_RUN_EVENTS_LIMIT_MAX: u32 = 5000;
/// Largest `limit` accepted by `list_run_examples` (the server clamps larger values).
pub const LIST_RUN_EXAMPLES_LIMIT_MAX: u32 = 500;
/// Largest `limit` accepted by `list_run_metrics` (the server clamps larger values).
pub const LIST_RUN_METRICS_LIMIT_MAX: u32 = 5000;
/// Largest `max_points` accepted by `list_run_metrics` (the server clamps larger values).
pub const LIST_RUN_METRICS_MAX_POINTS_MAX: u32 = 5000;
/// Largest `limit` accepted by `list_runs` (the server clamps larger values).
pub const LIST_RUNS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_sources` (the server clamps larger values).
pub const LIST_SOURCES_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_trainer_ops` (the server clamps larger values).
pub const LIST_TRAINER_OPS_LIMIT_MAX: u32 = 200;
/// Largest `after_seq` accepted by `list_trainer_ops` (the server clamps larger values).
pub const LIST_TRAINER_OPS_AFTER_SEQ_MAX: u32 = 2147483647;
/// Largest `limit` accepted by `list_trainers` (the server clamps larger values).
pub const LIST_TRAINERS_LIMIT_MAX: u32 = 200;
/// Largest `limit` accepted by `list_usage` (the server clamps larger values).
pub const LIST_USAGE_LIMIT_MAX: u32 = 200;
