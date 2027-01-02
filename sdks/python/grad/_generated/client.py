# AUTO-GENERATED from spec/openapi.yaml by scripts/generate-sdks.mjs. DO NOT EDIT.
"""Generated wire layer for the Gradiated Training & Serving API.

One method per OpenAPI operation, typed with a ``TypedDict`` per schema. The
request policy (auth, retries, redirects, typed errors) lives in ``grad._transport``.
Prefer the resource objects on ``grad.Grad``; this layer is the escape hatch
(``client.wire``) for anything the façade does not wrap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Mapping, NotRequired, TypeAlias, TypedDict, cast

from .._errors import GradAPIError as GradApiError
from .._transport import new_idempotency_key, quote_path_param

if TYPE_CHECKING:
    from httpx import Response

    from .._transport import Transport

__all__ = ["GeneratedApiClient", "GradApiError", "LIST_API_KEYS_LIMIT_MAX", "LIST_ARTIFACTS_LIMIT_MAX", "LIST_ARTIFACT_IMPORTS_LIMIT_MAX", "LIST_DATASETS_LIMIT_MAX", "LIST_DATASET_RECORDS_LIMIT_MAX", "LIST_DATASET_VERSIONS_LIMIT_MAX", "LIST_ENVIRONMENTS_LIMIT_MAX", "LIST_EVALS_LIMIT_MAX", "LIST_EVAL_FAILURES_LIMIT_MAX", "LIST_EVAL_OUTPUTS_LIMIT_MAX", "LIST_EVAL_RESULTS_LIMIT_MAX", "LIST_IMPORTS_LIMIT_MAX", "LIST_INTEGRATIONS_LIMIT_MAX", "LIST_RUNS_LIMIT_MAX", "LIST_RUN_CHECKPOINTS_LIMIT_MAX", "LIST_RUN_EVENTS_LIMIT_MAX", "LIST_RUN_EXAMPLES_LIMIT_MAX", "LIST_RUN_METRICS_LIMIT_MAX", "LIST_RUN_METRICS_MAX_POINTS_MAX", "LIST_SOURCES_LIMIT_MAX", "LIST_TRAINERS_LIMIT_MAX", "LIST_TRAINER_OPS_LIMIT_MAX", "LIST_USAGE_LIMIT_MAX", "OPERATIONS", "SCHEMA_ENUMS", "SCHEMA_FIELDS"]

AdapterSpec: TypeAlias = "dict[str, Any]"

ApiKey = TypedDict(
    "ApiKey",
    {
        "id": "str",
        "workspace_id": "str",
        "name": "str",
        "prefix": "str",
        "scopes": "list[ApiKeyScope]",
        "created_at": "str",
        "revoked_at": "str | None",
        "expires_at": "NotRequired[str | None]",
    },
)

ApiKeyScope: TypeAlias = "Literal['admin', 'datasets:read', 'datasets:write', 'runs:read', 'runs:write', 'artifacts:read', 'artifacts:write', 'artifacts:pin', 'integrations:read', 'integrations:write', 'sources:read', 'sources:write', 'deployments:write', 'feedback:write', 'env:serve']"

Artifact = TypedDict(
    "Artifact",
    {
        "id": "str",
        "workspace_id": "str",
        "name": "str",
        "version": "str",
        "run_id": "str | None",
        "checkpoint_id": "str | None",
        "base_model": "str",
        "recipe_kind": "RecipeKind",
        "format": "ArtifactFormat",
        "sha256": "str",
        "size_bytes": "int",
        "manifest": "dict[str, Any]",
        "provenance": "ArtifactProvenance",
        "eval_report": "EvalReport | None",
        "created_at": "str",
        "console_url": "NotRequired[str | None]",
    },
)

ArtifactDownloadUrl = TypedDict(
    "ArtifactDownloadUrl",
    {
        "url": "str",
        "expires_at": "str",
        "sha256": "str",
        "size_bytes": "int",
        "filename": "str",
    },
)

ArtifactFormat: TypeAlias = "Literal['peft_lora', 'merged_safetensors', 'prefix_kv', 'cartridge', 'encoder_safetensors', 'router_bundle', 'decision_bundle', 'reward_bundle', 'reference']"

ArtifactImport = TypedDict(
    "ArtifactImport",
    {
        "id": "str",
        "workspace_id": "str",
        "status": "ArtifactImportStatus",
        "name": "str",
        "base_model": "str",
        "format": "ArtifactFormat",
        "source": "dict[str, Any]",
        "artifact_id": "str | None",
        "error": "str | None",
        "error_code": "str | None",
        "attempt": "int",
        "created_at": "str",
        "updated_at": "str",
    },
)

ArtifactImportSource: TypeAlias = "dict[str, Any]"

ArtifactImportStatus: TypeAlias = "Literal['queued', 'running', 'completed', 'failed']"

ArtifactProvenance = TypedDict(
    "ArtifactProvenance",
    {
        "project_id": "NotRequired[str | None]",
        "source": "Literal['run', 'trainer', 'upload', 'import']",
        "run_id": "str | None",
        "trainer_id": "str | None",
        "uploader": "str | None",
        "uri": "str | None",
    },
)

AttemptEvent = TypedDict(
    "AttemptEvent",
    {
        "type": "Literal['attempt']",
        "run_id": "str",
        "seq": "int",
        "attempt": "int",
        "timestamp": "str",
        "event": "Literal['started', 'interrupted', 'gave_up']",
        "reason": "InterruptionReason | None",
        "step": "int | None",
        "resume_step": "int | None",
        "max_attempts": "int",
        "message": "str",
    },
)

BaseArtifact = TypedDict(
    "BaseArtifact",
    {
        "id": "str",
        "recipe_kind": "RecipeKind",
        "format": "Literal['peft_lora', 'encoder_safetensors']",
        "sha256": "str",
    },
)

ChatMessage = TypedDict(
    "ChatMessage",
    {
        "role": "Literal['system', 'user', 'assistant', 'tool']",
        "content": "NotRequired[str | list[dict[str, Any]] | None]",
        "reasoning_content": "NotRequired[str]",
        "tool_calls": "NotRequired[list[dict[str, Any]]]",
        "tool_call_id": "NotRequired[str]",
        "name": "NotRequired[str]",
        "train": "NotRequired[bool]",
    },
)

Checkpoint = TypedDict(
    "Checkpoint",
    {
        "id": "str",
        "workspace_id": "str",
        "run_id": "str | None",
        "trainer_id": "str | None",
        "name": "NotRequired[str | None]",
        "attempt": "int",
        "step": "int",
        "eval_score": "float | None",
        "format": "CheckpointFormat | None",
        "sha256": "str",
        "size_bytes": "int",
        "metadata": "dict[str, Any]",
        "best": "bool",
        "final": "bool",
        "expires_at": "str | None",
        "created_at": "str",
        "console_url": "NotRequired[str | None]",
    },
)

CheckpointEvalResult = TypedDict(
    "CheckpointEvalResult",
    {
        "name": "str",
        "step": "int",
        "checkpoint_id": "str",
        "eval_id": "str | None",
        "dataset": "str",
        "dataset_version": "int",
        "status": "Literal['completed', 'failed', 'cancelled']",
        "score": "float | None",
        "cost_usd": "float",
        "error": "str | None",
    },
)

CheckpointEvent = TypedDict(
    "CheckpointEvent",
    {
        "type": "Literal['checkpoint']",
        "run_id": "str",
        "seq": "int",
        "attempt": "int",
        "timestamp": "str",
        "step": "int",
        "checkpoint_id": "str",
        "eval_score": "float | None",
        "format": "CheckpointFormat | None",
    },
)

CheckpointFormat: TypeAlias = "Literal['peft_lora', 'merged_safetensors', 'prefix_kv', 'cartridge', 'encoder_safetensors', 'router_bundle', 'decision_bundle', 'reward_bundle', 'reference', 'trainer_state']"

CispoLoss = TypedDict(
    "CispoLoss",
    {
        "type": "Literal['cispo']",
        "scale": "NotRequired[float]",
        "clip_low": "NotRequired[float]",
        "clip_high": "NotRequired[float]",
    },
)

ClaimJobRequest = TypedDict(
    "ClaimJobRequest",
    {
        "worker_id": "str",
        "lease_seconds": "NotRequired[int]",
        "kinds": "NotRequired[list[JobKind]]",
        "recipes": "NotRequired[list[RecipeKind]]",
        "gpu": "NotRequired[GpuInfo | None]",
        "device": "NotRequired[Literal['cpu', 'gpu']]",
        "capabilities": "NotRequired[list[str]]",
    },
)

ClaimJobResponse = TypedDict(
    "ClaimJobResponse",
    {
        "protocol": "Literal['grad.trainer-protocol/1']",
        "job": "TrainerJob | None",
    },
)

ClearTrainerSessionsResponse = TypedDict(
    "ClearTrainerSessionsResponse",
    {
        "cleared": "int",
    },
)

ClientEvalOutputInput = TypedDict(
    "ClientEvalOutputInput",
    {
        "thinking": "NotRequired[Literal['auto', 'on', 'off']]",
        "preserve_thinking": "NotRequired[bool]",
        "model": "str",
        "task_index": "int",
        "task_id": "str",
        "sample_index": "int",
        "record": "dict[str, Any]",
        "input": "list[dict[str, Any]]",
        "output": "str | None",
        "expected_output": "NotRequired[Any]",
        "scores": "NotRequired[dict[str, float]]",
        "error": "NotRequired[str | None]",
        "trajectory": "NotRequired[EvalTrajectory | None]",
        "usage": "NotRequired[dict[str, Any]]",
    },
)

CloseTrainerRequest = TypedDict(
    "CloseTrainerRequest",
    {
        "abort": "NotRequired[bool]",
    },
)

CompleteEvalRequest: TypeAlias = "dict[str, Any]"

CompleteTrainerJobRequest = TypedDict(
    "CompleteTrainerJobRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "status": "Literal['completed', 'stopped_budget', 'failed', 'cancelled', 'abandoned']",
        "retry_after_seconds": "NotRequired[int]",
        "reason": "NotRequired[Literal['compute_reclaimed', 'worker_error', 'oom']]",
        "unstarted": "NotRequired[bool]",
        "upload_id": "NotRequired[str]",
        "format": "NotRequired[ArtifactFormat]",
        "manifest": "NotRequired[dict[str, Any]]",
        "eval_report": "NotRequired[CompletionEvalReport | None]",
        "examples": "NotRequired[list[Any]]",
        "tokens_processed": "NotRequired[int]",
        "error": "NotRequired[str]",
        "error_code": "NotRequired[Literal['invalid_artifact', 'source_unavailable', 'invalid_source_manifest', 'source_dataset_busy']]",
        "stop_reason": "NotRequired[Literal['budget', 'insufficient_balance']]",
        "fold": "NotRequired[dict[str, Any]]",
        "dataset_result": "NotRequired[dict[str, Any]]",
        "import_summary": "NotRequired[dict[str, Any]]",
    },
)

CompleteTrainerJobResponse = TypedDict(
    "CompleteTrainerJobResponse",
    {
        "job_id": "str",
        "kind": "JobKind",
        "status": "str",
        "run": "Run | None",
        "artifact": "Artifact | None",
        "import": "ImportJob | None",
        "eval": "NotRequired[EvalRun | None]",
        "artifact_import": "NotRequired[ArtifactImport | None]",
        "trainer": "NotRequired[Trainer | None]",
    },
)

CompletedEvent = TypedDict(
    "CompletedEvent",
    {
        "type": "Literal['completed']",
        "run_id": "str",
        "seq": "int",
        "attempt": "int",
        "timestamp": "str",
        "status": "RunStatus",
        "run": "Run",
    },
)

CompletionEvalReport: TypeAlias = "EvalReport"

CreateApiKeyRequest = TypedDict(
    "CreateApiKeyRequest",
    {
        "name": "str",
        "scopes": "NotRequired[list[ApiKeyScope]]",
        "expires_at": "NotRequired[str | None]",
    },
)

CreateArtifactImportRequest = TypedDict(
    "CreateArtifactImportRequest",
    {
        "source": "ArtifactImportSource",
        "base_model": "str",
        "format": "NotRequired[ImportableArtifactFormat]",
        "name": "NotRequired[str]",
    },
)

CreateDatasetExportRequest = TypedDict(
    "CreateDatasetExportRequest",
    {
        "version": "NotRequired[int]",
        "format": "NotRequired[DatasetExportFormat]",
        "include_raw": "NotRequired[bool]",
    },
)

CreateDatasetRequest = TypedDict(
    "CreateDatasetRequest",
    {
        "name": "str",
        "metadata": "NotRequired[dict[str, Any]]",
    },
)

CreateEnvironmentRequest = TypedDict(
    "CreateEnvironmentRequest",
    {
        "name": "str",
        "version": "NotRequired[str]",
        "format": "NotRequired[EnvironmentFormat]",
        "upload_id": "NotRequired[str]",
        "bundle_tar_gz_b64": "NotRequired[str]",
        "default_spec": "NotRequired[dict[str, Any]]",
    },
)

CreateImportRequest = TypedDict(
    "CreateImportRequest",
    {
        "metadata": "NotRequired[dict[str, Any]]",
        "source": "ImportSource",
        "connector": "NotRequired[Literal['auto', 'grad_trajectories', 'openai_chat', 'gradiated', 'otel', 'langfuse', 'posthog', 'braintrust', 'langsmith']]",
    },
)

CreateIntegrationRequest = TypedDict(
    "CreateIntegrationRequest",
    {
        "provider": "IntegrationProvider",
        "name": "NotRequired[str]",
        "host": "NotRequired[str]",
        "credentials": "NotRequired[IntegrationCredentials]",
    },
)

CreateProjectRequest = TypedDict(
    "CreateProjectRequest",
    {
        "name": "str",
    },
)

CreateSourceRequest = TypedDict(
    "CreateSourceRequest",
    {
        "provider": "SourceProvider",
        "schedule": "NotRequired[str | None]",
        "sample_rate": "NotRequired[float]",
        "max_records_per_sync": "NotRequired[int | None]",
        "max_records_per_day": "NotRequired[int | None]",
        "version_interval": "NotRequired[int]",
    },
)

CreateTrainerEndpointTokenRequest = TypedDict(
    "CreateTrainerEndpointTokenRequest",
    {
        "snapshot_seq": "NotRequired[int]",
        "ttl_s": "NotRequired[int]",
        "thinking": "NotRequired[Literal['auto', 'on', 'off']]",
        "preserve_thinking": "NotRequired[bool]",
        "reasoning_effort": "NotRequired[ReasoningEffort]",
    },
)

CreateTrainerRequest = TypedDict(
    "CreateTrainerRequest",
    {
        "project": "NotRequired[str | None]",
        "model": "NotRequired[str]",
        "task": "NotRequired[TrainerTask]",
        "mode": "NotRequired[TrainerMode]",
        "from_artifact": "NotRequired[str]",
        "from_checkpoint": "NotRequired[str]",
        "adapter": "NotRequired[TrainerAdapter]",
        "max_cost_usd": "float",
        "idle_timeout_s": "NotRequired[int]",
        "name": "NotRequired[str]",
        "autosave_every": "NotRequired[int]",
        "max_snapshots": "NotRequired[int]",
        "snapshot_ttl_s": "NotRequired[int]",
        "checkpoint_ttl_s": "NotRequired[int]",
        "total_steps": "NotRequired[int]",
    },
)

CreateUploadRequest = TypedDict(
    "CreateUploadRequest",
    {
        "execution_identity": "NotRequired[str]",
        "purpose": "Literal['dataset_import', 'artifact_import', 'environment_bundle']",
        "filename": "str",
        "size_bytes": "int",
        "sha256": "str",
    },
)

CreatedApiKey = TypedDict(
    "CreatedApiKey",
    {
        "key": "ApiKey",
        "secret": "str",
    },
)

CrossEntropyLoss = TypedDict(
    "CrossEntropyLoss",
    {
        "type": "Literal['cross_entropy']",
        "scale": "NotRequired[float]",
    },
)

Dataset = TypedDict(
    "Dataset",
    {
        "id": "str",
        "workspace_id": "str",
        "name": "str",
        "version": "int",
        "ready_version": "int",
        "record_count": "int",
        "metadata": "dict[str, Any]",
        "created_at": "str",
        "updated_at": "str",
        "console_url": "NotRequired[str | None]",
    },
)

DatasetExport = TypedDict(
    "DatasetExport",
    {
        "id": "str",
        "dataset": "str",
        "version": "int",
        "format": "DatasetExportFormat",
        "include_raw": "NotRequired[bool]",
        "status": "Literal['queued', 'running', 'completed', 'failed', 'cancelled']",
        "files": "list[dict[str, Any]]",
        "error": "str | None",
        "created_at": "str",
        "finished_at": "str | None",
    },
)

DatasetExportFormat: TypeAlias = "Literal['jsonl', 'parquet']"

DatasetFilter = TypedDict(
    "DatasetFilter",
    {
        "scores": "NotRequired[dict[str, str | float]]",
        "metadata": "NotRequired[dict[str, str | float | bool]]",
        "created_after": "NotRequired[str]",
        "created_before": "NotRequired[str]",
        "ids": "NotRequired[list[str]]",
        "sample": "NotRequired[dict[str, Any]]",
    },
)

DatasetReadPlan = TypedDict(
    "DatasetReadPlan",
    {
        "format": "Literal['grad.dataset/2']",
        "version": "int",
        "record_count": "int",
        "bucket_bits": "int",
        "base": "list[dict[str, Any]]",
        "deltas": "list[dict[str, Any]]",
    },
)

DatasetRecord = TypedDict(
    "DatasetRecord",
    {
        "schema": "NotRequired[Literal['grad.trajectory/1']]",
        "id": "NotRequired[str]",
        "session_id": "NotRequired[str | None]",
        "group_id": "NotRequired[str | None]",
        "role": "NotRequired[Literal['chosen', 'rejected', 'anchor', 'positive', 'negative', 'desirable', 'undesirable', 'rollout'] | None]",
        "source": "NotRequired[str | None]",
        "timestamp": "NotRequired[str | None]",
        "messages": "NotRequired[list[ChatMessage]]",
        "tools": "NotRequired[list[dict[str, Any]]]",
        "input": "NotRequired[TrajectoryInput]",
        "output": "NotRequired[TrajectoryOutput | None]",
        "prompt": "NotRequired[str | list[ChatMessage]]",
        "completion": "NotRequired[str | list[ChatMessage]]",
        "chosen": "NotRequired[str | list[ChatMessage]]",
        "rejected": "NotRequired[str | list[ChatMessage]]",
        "query": "NotRequired[str]",
        "positive": "NotRequired[str]",
        "negatives": "NotRequired[list[str]]",
        "state": "NotRequired[Any]",
        "questions": "NotRequired[dict[str, Any]]",
        "expected_output": "NotRequired[Any]",
        "scores": "NotRequired[dict[str, float]]",
        "metrics": "NotRequired[dict[str, float]]",
        "metadata": "NotRequired[dict[str, Any]]",
        "raw": "NotRequired[dict[str, Any]]",
    },
)

DatasetRecordsPage = TypedDict(
    "DatasetRecordsPage",
    {
        "dataset": "str",
        "version": "int",
        "total": "int",
        "data": "list[DatasetRecord]",
        "next_cursor": "str | None",
    },
)

DatasetSnapshot = TypedDict(
    "DatasetSnapshot",
    {
        "id": "str",
        "version": "int",
    },
)

DatasetVersionSummary = TypedDict(
    "DatasetVersionSummary",
    {
        "version": "int",
        "state": "Literal['pending', 'ready', 'superseded']",
        "created_at": "str",
        "ready_at": "str | None",
        "record_count": "int | None",
        "record_count_exact": "bool",
        "kind": "Literal['created', 'push', 'import', 'sync', 'score', 'filter', 'unknown']",
        "job_id": "str | None",
        "eval_id": "str | None",
        "provider": "str | None",
        "counts": "dict[str, Any] | None",
    },
)

Datum: TypeAlias = "dict[str, Any]"

DecisionAnswer = TypedDict(
    "DecisionAnswer",
    {
        "gold": "str | float | bool",
        "gold_soft": "NotRequired[float]",
        "predicted": "str | float | bool",
        "probabilities": "dict[str, float]",
        "confidence": "float",
        "expected": "NotRequired[float]",
        "correct": "bool",
    },
)

DecisionExample = TypedDict(
    "DecisionExample",
    {
        "answers": "dict[str, DecisionAnswer]",
    },
)

DecisionHeadReport = TypedDict(
    "DecisionHeadReport",
    {
        "type": "Literal['choice', 'noul', 'score']",
        "examples": "int",
        "accuracy": "float | None",
        "ece": "float | None",
        "temperature": "float",
        "brier": "NotRequired[float]",
        "mae": "NotRequired[float]",
        "qwk": "NotRequired[float | None]",
        "auroc": "NotRequired[float | None]",
        "nll": "NotRequired[float]",
        "init": "NotRequired[Literal['residual', 'cold'] | None]",
        "zero_shot": "NotRequired[dict[str, Any]]",
        "macro_f1": "NotRequired[float | None]",
        "per_option": "NotRequired[dict[str, dict[str, Any]]]",
        "confusion_matrix": "NotRequired[dict[str, Any]]",
    },
)

DecisionQuestionReport = TypedDict(
    "DecisionQuestionReport",
    {
        "type": "Literal['choice', 'noul', 'score']",
        "text": "str | None",
        "options": "list[str]",
        "option_text": "NotRequired[dict[str, str]]",
        "levels": "NotRequired[list[str | float]]",
        "examples": "dict[str, Any]",
        "labels": "dict[str, Any]",
        "training": "dict[str, Any] | None",
        "calibration": "list[dict[str, Any]] | None",
    },
)

DecisionReport = TypedDict(
    "DecisionReport",
    {
        "version": "Literal[1]",
        "backbone": "dict[str, Any]",
        "head": "dict[str, Any]",
        "data": "dict[str, Any]",
        "questions": "dict[str, DecisionQuestionReport]",
    },
)

DeleteEnvironmentResponse = TypedDict(
    "DeleteEnvironmentResponse",
    {
        "id": "str",
        "deleted": "bool",
    },
)

DeployedModel = TypedDict(
    "DeployedModel",
    {
        "id": "str",
        "name": "str",
        "production_version_id": "NotRequired[str | None]",
    },
)

DeployedModelVersion = TypedDict(
    "DeployedModelVersion",
    {
        "id": "str",
        "name": "str",
    },
)

DeploymentIdentity = TypedDict(
    "DeploymentIdentity",
    {
        "user_id": "str",
        "role": "str",
        "workspace_id": "str",
        "workspace_name": "NotRequired[str | None]",
        "organization_id": "str",
        "organization_name": "NotRequired[str | None]",
        "organization_slug": "str",
    },
)

DeploymentMode: TypeAlias = "Literal['cloud', 'self-hosted']"

DeploymentPlaygroundCredential = TypedDict(
    "DeploymentPlaygroundCredential",
    {
        "secret": "str",
        "expires_at": "str",
    },
)

DeviceCheckpointRequest = TypedDict(
    "DeviceCheckpointRequest",
    {
        "execution_identity": "str",
        "step": "int",
        "run_id": "str",
        "upload_id": "str",
    },
)

DeviceMetric = TypedDict(
    "DeviceMetric",
    {
        "step": "int",
        "tokens": "int",
        "loss": "float",
        "lr": "NotRequired[float]",
        "eval_loss": "NotRequired[float]",
        "tokens_per_sec": "NotRequired[float]",
    },
)

DeviceModelRequest = TypedDict(
    "DeviceModelRequest",
    {
        "execution_identity": "str",
        "run_id": "str",
        "upload_id": "str",
    },
)

DeviceRunAck = TypedDict(
    "DeviceRunAck",
    {
        "offset": "int",
        "cancel_requested": "bool",
        "project_id": "str",
    },
)

DeviceRunReport = TypedDict(
    "DeviceRunReport",
    {
        "run_id": "str",
        "execution_identity": "str",
        "project": "NotRequired[str]",
        "dataset_sha256": "str",
        "config": "ResolvedRunConfig",
        "total_steps": "int",
        "status": "Literal['running', 'completed', 'failed', 'cancelled']",
        "offset": "int",
        "metrics": "list[DeviceMetric]",
    },
)

DroLoss = TypedDict(
    "DroLoss",
    {
        "type": "Literal['dro']",
        "scale": "NotRequired[float]",
        "beta": "NotRequired[float]",
    },
)

EmbeddingExample = TypedDict(
    "EmbeddingExample",
    {
        "positive": "str",
        "baseline_positive": "NotRequired[str]",
        "baseline_rank": "int",
        "rank": "int",
        "baseline_results": "list[str]",
        "results": "list[str]",
    },
)

Environment = TypedDict(
    "Environment",
    {
        "id": "str",
        "workspace_id": "str",
        "name": "str",
        "version": "str",
        "format": "EnvironmentFormat",
        "bundle_sha256": "str",
        "bundle_bytes": "int",
        "task_count": "int",
        "tasks_meta": "list[EnvironmentTaskMeta]",
        "default_spec": "dict[str, Any]",
        "requires_compose": "bool",
        "created_at": "str",
        "bundle_url": "NotRequired[str | None]",
    },
)

EnvironmentFormat: TypeAlias = "Literal['harbor', 'sandbox']"

EnvironmentTaskMeta = TypedDict(
    "EnvironmentTaskMeta",
    {
        "name": "str",
        "instruction_summary": "str",
        "timeout_s": "float",
        "cpus": "float",
        "memory_mb": "int",
        "requires_compose": "bool",
    },
)

EvalBaselineRef = TypedDict(
    "EvalBaselineRef",
    {
        "id": "str",
        "model": "str",
    },
)

EvalEnvConfig = TypedDict(
    "EvalEnvConfig",
    {
        "name": "str",
        "max_turns": "int",
        "thinking": "NotRequired[Literal['auto', 'on', 'off']]",
        "preserve_thinking": "NotRequired[bool]",
        "reasoning_effort": "NotRequired[ReasoningEffort]",
        "fingerprint": "NotRequired[str]",
    },
)

EvalGateInput = TypedDict(
    "EvalGateInput",
    {
        "max_drop": "NotRequired[float]",
        "rule": "NotRequired[EvalGateRule]",
    },
)

EvalGateResult = TypedDict(
    "EvalGateResult",
    {
        "max_drop": "float",
        "rule": "EvalGateRule",
        "passed": "bool | None",
        "regressed": "list[str]",
        "paired_tasks": "int | None",
        "min_detectable_drop": "float | None",
    },
)

EvalGateRule: TypeAlias = "Literal['significant', 'delta']"

EvalMode: TypeAlias = "Literal['eval', 'score', 'env']"

EvalModelSummary = TypedDict(
    "EvalModelSummary",
    {
        "model": "str",
        "overall": "float",
        "ci_low": "float",
        "ci_high": "float",
        "pass_at_k": "dict[str, float]",
        "vs_baseline": "dict[str, Any] | None",
        "tasks": "int",
        "errors": "int",
        "tokens_per_task": "float",
        "cost_per_1k_tasks_usd": "float | None",
        "by_scorer": "NotRequired[dict[str, float]]",
        "mean_turns": "NotRequired[float | None]",
    },
)

EvalOutput = TypedDict(
    "EvalOutput",
    {
        "id": "str",
        "eval_id": "str",
        "task_index": "int",
        "task_id": "str",
        "model": "str",
        "sample_index": "int",
        "input": "list[ChatMessage]",
        "output": "str | None",
        "expected_output": "NotRequired[Any]",
        "record": "DatasetRecord",
        "score": "NotRequired[float | None]",
        "scores": "dict[str, float]",
        "error": "str | None",
        "usage": "dict[str, Any]",
        "trajectory": "NotRequired[EvalTrajectory | None]",
        "trajectory_url": "NotRequired[str | None]",
    },
)

EvalReport = TypedDict(
    "EvalReport",
    {
        "metric_name": "str",
        "metric_mode": "NotRequired[Literal['min', 'max']]",
        "selected_step": "int",
        "best_step": "int | None",
        "final_step": "int",
        "train_records": "int",
        "eval_records": "int",
        "warnings": "list[str]",
        "eval_loss": "NotRequired[float | None]",
        "eval_token_accuracy": "NotRequired[float | None]",
        "trained_token_fraction": "NotRequired[float]",
        "train_examples": "NotRequired[int]",
        "eval_examples": "NotRequired[int]",
        "selection_examples": "NotRequired[int]",
        "truncated": "NotRequired[int]",
        "preference_accuracy": "NotRequired[float | None]",
        "reward_margin": "NotRequired[float | None]",
        "beta": "NotRequired[float]",
        "train_pairs": "NotRequired[int]",
        "eval_pairs": "NotRequired[int]",
        "dropped_records": "NotRequired[int]",
        "train_points": "NotRequired[int]",
        "eval_points": "NotRequired[int]",
        "pointwise_brier": "NotRequired[float | None]",
        "eval_kl": "NotRequired[float | None]",
        "base_kl": "NotRequired[float | None]",
        "no_context_kl": "NotRequired[float | None]",
        "kl_reduction": "NotRequired[float | None]",
        "num_tokens": "NotRequired[int]",
        "teacher": "NotRequired[str]",
        "rollout": "NotRequired[Literal['on_policy', 'off_policy']]",
        "candidates": "NotRequired[list[str]]",
        "fallback_model": "NotRequired[str]",
        "fallback_quality": "NotRequired[float | None]",
        "routes_any_traffic": "NotRequired[bool]",
        "pareto_summary": "NotRequired[RouterParetoSummary]",
        "selection_eval_loss": "NotRequired[float | None]",
        "pareto_curve": "NotRequired[list[RouterParetoPoint]]",
        "candidate_breakdown": "NotRequired[dict[str, RouterCandidateBreakdown]]",
        "baselines": "NotRequired[dict[str, dict[str, Any]] | None]",
        "router": "NotRequired[RouterReport]",
        "decision": "NotRequired[DecisionReport]",
        "ece": "NotRequired[float | None]",
        "heads": "NotRequired[dict[str, DecisionHeadReport | None]]",
        "recall_at_1": "NotRequired[float | None]",
        "recall_at_5": "NotRequired[float | None]",
        "recall_at_10": "NotRequired[float | None]",
        "ndcg_at_10": "NotRequired[float | None]",
        "mrr": "NotRequired[float | None]",
        "corpus_size": "NotRequired[int]",
        "baseline": "NotRequired[RetrievalMetrics | None]",
        "eval_reward": "NotRequired[float | None]",
        "eval_pass_at_1": "NotRequired[float | None]",
        "baseline_reward": "NotRequired[float | None]",
        "baseline_pass_at_1": "NotRequired[float | None]",
        "final_train_reward": "NotRequired[float | None]",
        "mean_train_reward": "NotRequired[float | None]",
        "zero_var_skip_rate": "NotRequired[float | None]",
        "mean_completion_tokens": "NotRequired[float | None]",
        "mean_kl_ref": "NotRequired[float | None]",
        "validator": "NotRequired[str]",
        "advantage": "NotRequired[str]",
        "group_size": "NotRequired[int]",
        "kl_coef": "NotRequired[float]",
        "clip_low": "NotRequired[float]",
        "clip_high": "NotRequired[float]",
        "skipped_media_over_context": "NotRequired[int]",
        "rollout_media_skips": "NotRequired[int]",
        "context_skipped_prompts": "NotRequired[int]",
        "attempted_steps": "NotRequired[int]",
        "optimizer_updates": "NotRequired[int]",
        "media_token_groups_skipped": "NotRequired[int]",
    },
)

EvalRubricItem = TypedDict(
    "EvalRubricItem",
    {
        "name": "str",
        "kind": "Literal['regex', 'validator', 'code', 'judge']",
        "weight": "NotRequired[float]",
        "pattern": "NotRequired[str]",
        "flags": "NotRequired[str]",
        "validator": "NotRequired[Literal['json', 'json_fenced', 'non_empty', 'exact_match', 'final_number', 'choice', 'math_equivalence', 'ifeval']]",
        "model": "NotRequired[str]",
        "prompt": "NotRequired[str]",
        "runtime": "NotRequired[Literal['local']]",
    },
)

EvalRun = TypedDict(
    "EvalRun",
    {
        "id": "str",
        "workspace_id": "str",
        "name": "str",
        "status": "EvalStatus",
        "mode": "EvalMode",
        "models": "list[str]",
        "baseline": "str | None",
        "baseline_eval": "EvalBaselineRef | None",
        "env": "EvalEnvConfig | None",
        "gate": "EvalGateResult | None",
        "task_source": "dict[str, Any]",
        "rubric": "list[EvalRubricItem]",
        "samples": "int",
        "temperature": "float",
        "max_tokens": "int",
        "pass_threshold": "float",
        "judge_models": "list[str]",
        "local_scorers": "list[str]",
        "progress": "dict[str, Any]",
        "summary": "list[EvalModelSummary]",
        "total_cost_usd": "float",
        "scored_dataset_version": "int | None",
        "error": "str | None",
        "waiting_reason": "Literal['capacity_unavailable', 'rate_limited', 'inference_unavailable'] | None",
        "last_output_at": "str | None",
        "created_at": "str",
        "updated_at": "str",
        "completed_at": "str | None",
        "console_url": "NotRequired[str | None]",
    },
)

EvalStatus: TypeAlias = "Literal['queued', 'running', 'awaiting_outputs', 'awaiting_scores', 'completed', 'failed', 'cancelled']"

EvalTaskOutcome = TypedDict(
    "EvalTaskOutcome",
    {
        "task_id": "str",
        "model": "str",
        "score": "float",
        "passed": "bool",
        "sample_scores": "list[float]",
        "judge_model": "str | None",
        "record": "DatasetRecord",
    },
)

EvalTrajectory = TypedDict(
    "EvalTrajectory",
    {
        "messages": "list[dict[str, Any]]",
        "turns": "int",
        "finish_reason": "str",
        "policy": "NotRequired[dict[str, Any]]",
        "error": "NotRequired[str | None]",
    },
)

ExampleMessage = TypedDict(
    "ExampleMessage",
    {
        "role": "str",
        "content": "str",
    },
)

ExportResult = TypedDict(
    "ExportResult",
    {
        "type": "Literal['export']",
        "artifact": "Artifact",
    },
)

FilterDatasetRequest: TypeAlias = "DatasetFilter"

ForwardBackwardRequest = TypedDict(
    "ForwardBackwardRequest",
    {
        "seq": "int",
        "data": "list[Datum]",
        "loss": "TrainerLoss",
        "temperature": "NotRequired[float]",
    },
)

ForwardBackwardResult = TypedDict(
    "ForwardBackwardResult",
    {
        "type": "Literal['forward_backward']",
        "loss": "float",
        "loss_sum": "float",
        "weight_sum": "float",
        "metrics": "TrainerLossMetrics",
    },
)

ForwardRequest = TypedDict(
    "ForwardRequest",
    {
        "seq": "int",
        "data": "list[Datum]",
        "weights": "NotRequired[str]",
        "temperature": "NotRequired[float]",
    },
)

ForwardResult = TypedDict(
    "ForwardResult",
    {
        "type": "Literal['forward']",
        "embeddings": "NotRequired[list[list[float]]]",
        "logprobs": "list[Tensor]",
        "loss": "float | None",
        "loss_sum": "float | None",
        "weight_sum": "float | None",
        "metrics": "TrainerLossMetrics | None",
    },
)

GpuInfo = TypedDict(
    "GpuInfo",
    {
        "name": "str",
        "memory_gb": "float",
    },
)

HfColumnMapping = TypedDict(
    "HfColumnMapping",
    {
        "messages": "NotRequired[str]",
        "system": "NotRequired[str]",
        "prompt": "NotRequired[str]",
        "completion": "NotRequired[str]",
        "input": "NotRequired[str]",
        "output": "NotRequired[str]",
        "chosen": "NotRequired[str]",
        "rejected": "NotRequired[str]",
        "answer": "NotRequired[str]",
        "expected_output": "NotRequired[str]",
        "tools": "NotRequired[str]",
        "query": "NotRequired[str]",
        "positive": "NotRequired[str]",
        "negatives": "NotRequired[str]",
        "scores": "NotRequired[str]",
        "label": "NotRequired[str]",
        "id": "NotRequired[str]",
        "group_id": "NotRequired[str]",
        "session_id": "NotRequired[str]",
    },
)

IdempotencyKey: TypeAlias = "str"

ImportJob = TypedDict(
    "ImportJob",
    {
        "id": "str",
        "workspace_id": "str",
        "dataset": "str",
        "status": "ImportStatus",
        "source": "dict[str, Any]",
        "connector": "Literal['auto', 'grad_trajectories', 'openai_chat', 'gradiated', 'otel', 'langfuse', 'posthog', 'braintrust', 'langsmith']",
        "attempt": "int",
        "imported_count": "int",
        "sync": "NotRequired[SourceSyncStats]",
        "sync_request": "NotRequired[SourceSyncInvocation]",
        "dropped_count": "int",
        "detected_scores": "list[str]",
        "drop_reasons": "list[str]",
        "dataset_version": "int | None",
        "error": "str | None",
        "created_at": "str",
        "updated_at": "str",
    },
)

ImportSource: TypeAlias = "dict[str, Any]"

ImportStatus: TypeAlias = "Literal['queued', 'running', 'completed', 'failed']"

ImportableArtifactFormat: TypeAlias = "Literal['peft_lora', 'merged_safetensors', 'cartridge', 'encoder_safetensors', 'router_bundle', 'decision_bundle', 'reward_bundle']"

ImportanceSamplingLoss = TypedDict(
    "ImportanceSamplingLoss",
    {
        "type": "Literal['importance_sampling']",
        "scale": "NotRequired[float]",
    },
)

InfoNCELoss = TypedDict(
    "InfoNCELoss",
    {
        "type": "Literal['infonce']",
        "temp": "float",
    },
)

Integration = TypedDict(
    "Integration",
    {
        "id": "str",
        "workspace_id": "str",
        "name": "str",
        "provider": "IntegrationProvider",
        "host": "str",
        "status": "IntegrationStatus",
        "last_error": "str | None",
        "last_checked_at": "str | None",
        "used_by": "IntegrationUsage",
        "created_at": "str",
        "updated_at": "str",
    },
)

IntegrationCredentials = TypedDict(
    "IntegrationCredentials",
    {
        "public_key": "NotRequired[str]",
        "secret_key": "NotRequired[str]",
        "api_key": "NotRequired[str]",
        "personal_api_key": "NotRequired[str]",
        "token": "NotRequired[str]",
    },
)

IntegrationProvider: TypeAlias = "Literal['langfuse', 'langsmith', 'braintrust', 'posthog', 'huggingface', 'wandb', 'mlflow']"

IntegrationStatus: TypeAlias = "Literal['pending', 'active', 'failing']"

IntegrationUsage = TypedDict(
    "IntegrationUsage",
    {
        "count": "int",
        "sources": "list[dict[str, Any]]",
        "imports": "list[dict[str, Any]]",
        "runs": "list[dict[str, Any]]",
    },
)

InterruptionReason: TypeAlias = "Literal['lease_lost', 'compute_reclaimed', 'worker_error', 'oom']"

JobKind: TypeAlias = "Literal['train', 'import', 'eval', 'trainer', 'dataset']"

KlAnchorLoss = TypedDict(
    "KlAnchorLoss",
    {
        "type": "Literal['kl_anchor']",
        "scale": "NotRequired[float]",
        "beta": "NotRequired[float]",
        "mode": "NotRequired[Literal['k3', 'mse']]",
    },
)

KtoLoss = TypedDict(
    "KtoLoss",
    {
        "type": "Literal['kto']",
        "scale": "NotRequired[float]",
        "beta": "NotRequired[float]",
        "desirable_weight": "NotRequired[float]",
        "undesirable_weight": "NotRequired[float]",
    },
)

LinearLoss = TypedDict(
    "LinearLoss",
    {
        "type": "Literal['linear']",
        "scale": "NotRequired[float]",
    },
)

LogEvent = TypedDict(
    "LogEvent",
    {
        "type": "Literal['log']",
        "run_id": "str",
        "seq": "int",
        "attempt": "int",
        "timestamp": "str",
        "step": "int | None",
        "message": "str",
    },
)

LogTrainerMetricsRequest = TypedDict(
    "LogTrainerMetricsRequest",
    {
        "step": "int",
        "metrics": "dict[str, float]",
        "timestamp": "NotRequired[str]",
    },
)

LoggerSpec: TypeAlias = "dict[str, Any]"

LossSpec: TypeAlias = "dict[str, Any]"

MediaItem = TypedDict(
    "MediaItem",
    {
        "kind": "Literal['image', 'audio']",
        "mime": "Literal['image/png', 'image/jpeg', 'image/webp', 'audio/wav']",
        "data": "NotRequired[str]",
        "media_id": "NotRequired[str]",
    },
)

MediaKind: TypeAlias = "Literal['image', 'audio']"

MediaMime: TypeAlias = "Literal['image/png', 'image/jpeg', 'image/webp', 'audio/wav']"

MediaObject = TypedDict(
    "MediaObject",
    {
        "id": "str",
        "kind": "MediaKind",
        "mime": "MediaMime",
        "size_bytes": "int",
        "sha256": "str",
        "created_at": "str",
    },
)

MetricEvent = TypedDict(
    "MetricEvent",
    {
        "type": "Literal['metric']",
        "run_id": "str",
        "seq": "int",
        "attempt": "int",
        "timestamp": "str",
        "step": "int",
        "metric": "MetricPoint",
    },
)

MetricPoint = TypedDict(
    "MetricPoint",
    {
        "seq": "int",
        "attempt": "int",
        "step": "int",
        "loss": "float",
        "eval_loss": "NotRequired[float | None]",
        "eval_metrics": "NotRequired[dict[str, float | None] | None]",
        "grad_norm": "NotRequired[float | None]",
        "lr": "NotRequired[float | None]",
        "tokens_per_sec": "NotRequired[float | None]",
        "tokens": "int",
        "cost_usd": "float",
        "timestamp": "str",
    },
)

MetricPointInput = TypedDict(
    "MetricPointInput",
    {
        "step": "int",
        "loss": "float",
        "eval_loss": "NotRequired[float | None]",
        "eval_metrics": "NotRequired[dict[str, float | None] | None]",
        "grad_norm": "NotRequired[float | None]",
        "lr": "NotRequired[float | None]",
        "tokens_per_sec": "NotRequired[float | None]",
        "tokens": "int",
        "cost_usd": "NotRequired[float]",
        "timestamp": "str",
    },
)

MetricsPage = TypedDict(
    "MetricsPage",
    {
        "run_id": "str",
        "status": "RunStatus",
        "data": "list[MetricPoint]",
        "next_cursor": "str | None",
        "tail_cursor": "str",
    },
)

Modality: TypeAlias = "Literal['text', 'image', 'audio']"

NpoLoss = TypedDict(
    "NpoLoss",
    {
        "type": "Literal['npo']",
        "scale": "NotRequired[float]",
        "beta": "NotRequired[float]",
    },
)

OptimStepObjective: TypeAlias = "Literal['sft', 'rl', 'dpo']"

OptimStepRequest = TypedDict(
    "OptimStepRequest",
    {
        "seq": "int",
        "lr": "float | Literal['auto']",
        "objective": "NotRequired[OptimStepObjective]",
        "beta1": "NotRequired[float]",
        "beta2": "NotRequired[float]",
        "eps": "NotRequired[float]",
        "weight_decay": "NotRequired[float]",
        "grad_clip_norm": "NotRequired[float]",
    },
)

OptimStepResult = TypedDict(
    "OptimStepResult",
    {
        "type": "Literal['optim_step']",
        "step": "int",
        "grad_norm": "float | None",
        "skipped": "bool",
        "lr": "NotRequired[float]",
    },
)

OptimizerSpec = TypedDict(
    "OptimizerSpec",
    {
        "kind": "NotRequired[Literal['adamw']]",
        "betas": "NotRequired[list[Any]]",
        "weight_decay": "NotRequired[float]",
        "grad_clip": "NotRequired[float]",
    },
)

OrpoLoss = TypedDict(
    "OrpoLoss",
    {
        "type": "Literal['orpo']",
        "scale": "NotRequired[float]",
        "beta": "NotRequired[float]",
    },
)

PhaseEvent = TypedDict(
    "PhaseEvent",
    {
        "type": "Literal['phase']",
        "run_id": "str",
        "seq": "int",
        "attempt": "int",
        "timestamp": "str",
        "phase": "RunPhase",
        "step": "int",
        "workers_online": "int | None",
        "autoscaling": "bool | None",
        "queue_position": "int | None",
        "message": "str | None",
        "gpu": "GpuInfo | None",
    },
)

PlanCostBreakdown = TypedDict(
    "PlanCostBreakdown",
    {
        "train_usd": "float",
        "teacher_usd": "float",
        "eval_usd": "float",
    },
)

PlanEvalRequest = TypedDict(
    "PlanEvalRequest",
    {
        "name": "NotRequired[str]",
        "models": "list[str]",
        "baseline": "NotRequired[str]",
        "baseline_eval": "NotRequired[EvalBaselineRef]",
        "gate": "NotRequired[EvalGateInput]",
        "env": "NotRequired[EvalEnvConfig]",
        "dataset": "str",
        "dataset_version": "NotRequired[int]",
        "rubric": "NotRequired[list[EvalRubricItem]]",
        "samples": "NotRequired[int]",
        "temperature": "NotRequired[float]",
        "max_tokens": "NotRequired[int]",
        "limit": "NotRequired[int]",
        "pass_threshold": "NotRequired[float | None]",
    },
)

PlanEvalResponse = TypedDict(
    "PlanEvalResponse",
    {
        "task_source_kind": "Literal['dataset']",
        "dataset_version": "int",
        "estimated_tasks": "int",
        "estimated_model_calls": "int",
        "estimated_judge_calls": "int",
        "estimated_cost_usd": "float",
        "judge_models": "list[str]",
        "local_scorers": "list[str]",
        "pass_threshold": "float",
        "warnings": "list[str]",
    },
)

PlanRunRequest = TypedDict(
    "PlanRunRequest",
    {
        "project": "NotRequired[str | None]",
        "dataset": "str",
        "dataset_snapshot": "NotRequired[DatasetSnapshot]",
        "name": "str",
        "recipe": "RecipeSpec",
        "split": "NotRequired[SplitSpec]",
        "max_cost_usd": "NotRequired[float]",
    },
)

PlanRunResponse = TypedDict(
    "PlanRunResponse",
    {
        "resolved_config": "ResolvedRunConfig",
        "existing_run_config": "NotRequired[ResolvedRunConfig]",
        "replay_only": "NotRequired[bool]",
        "dataset_version": "int",
        "usable_records": "int",
        "total_records": "int",
        "estimated_steps": "int",
        "estimated_tokens": "int",
        "estimated_cost_usd": "float",
        "estimated_duration_s": "int",
        "min_gpu_memory_gb": "float | None",
        "price_per_million_tokens": "float",
        "trained_token_fraction": "float",
        "labeling": "dict[str, Any] | None",
        "teacher": "dict[str, Any] | None",
        "cost_breakdown": "PlanCostBreakdown",
        "router_summary": "NotRequired[RouterPlanSummary | None]",
        "warnings": "list[str]",
    },
)

PoolingSpec = TypedDict(
    "PoolingSpec",
    {
        "kind": "Literal['mean', 'cls', 'last_token']",
    },
)

PostEvalOutputsRequest = TypedDict(
    "PostEvalOutputsRequest",
    {
        "outputs": "list[ClientEvalOutputInput]",
    },
)

PostEvalOutputsResponse = TypedDict(
    "PostEvalOutputsResponse",
    {
        "accepted": "int",
        "generated": "int",
    },
)

PostEvalScoresRequest = TypedDict(
    "PostEvalScoresRequest",
    {
        "scores": "list[dict[str, Any]]",
    },
)

PostEvalScoresResponse = TypedDict(
    "PostEvalScoresResponse",
    {
        "accepted": "int",
        "status": "EvalStatus",
        "pending_local_scores": "int",
    },
)

PostTrainerEvalOutputsRequest = TypedDict(
    "PostTrainerEvalOutputsRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "outputs": "list[TrainerEvalOutput]",
        "calls": "NotRequired[TrainerEvalCallCounts]",
    },
)

PostTrainerEvalOutputsResponse = TypedDict(
    "PostTrainerEvalOutputsResponse",
    {
        "accepted": "int",
        "generated": "int",
        "should_stop": "bool",
    },
)

PostTrainerEvalScoresRequest = TypedDict(
    "PostTrainerEvalScoresRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "scores": "list[TrainerEvalScoreInput]",
        "calls": "NotRequired[TrainerEvalCallCounts]",
    },
)

PostTrainerEvalScoresResponse = TypedDict(
    "PostTrainerEvalScoresResponse",
    {
        "accepted": "int",
        "should_stop": "bool",
    },
)

PpoLoss = TypedDict(
    "PpoLoss",
    {
        "type": "Literal['ppo']",
        "scale": "NotRequired[float]",
        "clip_low": "NotRequired[float]",
        "clip_high": "NotRequired[float]",
    },
)

Problem = TypedDict(
    "Problem",
    {
        "type": "str",
        "title": "str",
        "status": "int",
        "detail": "str",
        "code": "str",
        "request_id": "str",
        "used_by": "NotRequired[IntegrationUsage]",
        "integrations": "NotRequired[list[str]]",
    },
)

Project = TypedDict(
    "Project",
    {
        "id": "str",
        "name": "str",
    },
)

ProjectList = TypedDict(
    "ProjectList",
    {
        "matched_name": "NotRequired[str]",
        "projects": "list[Project]",
    },
)

PromoteCheckpointRequest = TypedDict(
    "PromoteCheckpointRequest",
    {
        "name": "NotRequired[str]",
    },
)

PromoteModelVersion = TypedDict(
    "PromoteModelVersion",
    {
        "version_id": "str",
    },
)

PublishModelVersion = TypedDict(
    "PublishModelVersion",
    {
        "artifact": "str",
        "name": "NotRequired[str]",
    },
)

PushDatasetFormat: TypeAlias = "Literal['jsonl', 'jsonl.gz']"

PushDatasetRequest = TypedDict(
    "PushDatasetRequest",
    {
        "records": "NotRequired[list[DatasetRecord]]",
        "upload_id": "NotRequired[str]",
        "format": "NotRequired[PushDatasetFormat]",
        "metadata": "NotRequired[dict[str, Any]]",
    },
)

ReasoningEffort: TypeAlias = "Literal['low', 'medium', 'xhigh']"

RecipeEval = TypedDict(
    "RecipeEval",
    {
        "dataset": "str",
        "version": "NotRequired[int]",
        "rubric": "NotRequired[list[EvalRubricItem]]",
        "limit": "NotRequired[int]",
        "name": "NotRequired[str]",
    },
)

RecipeKind: TypeAlias = "Literal['sft', 'dpo', 'router', 'decision', 'cartridge', 'embedding', 'distill', 'reward', 'grpo', 'rl', 'trainer']"

RecipeSpec = TypedDict(
    "RecipeSpec",
    {
        "kind": "RecipeKind",
        "model": "NotRequired[str]",
        "seed": "NotRequired[int]",
        "adapter": "NotRequired[AdapterSpec]",
        "lr": "NotRequired[Literal['auto'] | float]",
        "lr_scale": "NotRequired[float]",
        "batch_size": "NotRequired[int]",
        "epochs": "NotRequired[int]",
        "schedule": "NotRequired[Literal['linear', 'cosine', 'constant']]",
        "warmup": "NotRequired[float]",
        "train_on": "NotRequired[Literal['last', 'all_assistant']]",
        "thinking": "NotRequired[Literal['auto', 'on', 'off']]",
        "preserve_thinking": "NotRequired[bool]",
        "reasoning_effort": "NotRequired[ReasoningEffort]",
        "reduction": "NotRequired[Literal['per_example', 'per_token']]",
        "select": "NotRequired[Literal['best', 'last']]",
        "checkpoint_ttl_days": "NotRequired[int]",
        "beta": "NotRequired[float]",
        "candidates": "NotRequired[list[str]]",
        "models": "NotRequired[list[str]]",
        "max_quality_drop": "NotRequired[float]",
        "score_range": "NotRequired[list[float]]",
        "context_text": "NotRequired[str]",
        "num_tokens": "NotRequired[int]",
        "temp": "NotRequired[float]",
        "teacher": "NotRequired[str]",
        "rollout": "NotRequired[RolloutSpec]",
        "optimizer": "NotRequired[OptimizerSpec]",
        "eval_every": "NotRequired[Literal['auto'] | int]",
        "loss": "NotRequired[LossSpec]",
        "pool": "NotRequired[PoolingSpec]",
        "matryoshka_dims": "NotRequired[list[int]]",
        "query_prefix": "NotRequired[str]",
        "doc_prefix": "NotRequired[str]",
        "questions": "NotRequired[dict[str, dict[str, Any]]]",
        "max_seq_len": "NotRequired[int]",
        "rubric": "NotRequired[str | list[EvalRubricItem]]",
        "pricing": "NotRequired[dict[str, float]]",
        "fallback": "NotRequired[str]",
        "max_new_tokens": "NotRequired[int]",
        "slot_token": "NotRequired[str]",
        "validator": "NotRequired[Literal['exact_match', 'contains', 'math', 'math_equivalence', 'final_number', 'choice', 'json', 'json_valid', 'json_fenced', 'non_empty', 'regex']]",
        "validator_pattern": "NotRequired[str]",
        "system_prompt": "NotRequired[str]",
        "group_size": "NotRequired[int]",
        "max_tokens": "NotRequired[int]",
        "temperature": "NotRequired[float]",
        "advantage": "NotRequired[Literal['group_std', 'dr_grpo', 'rloo']]",
        "kl_coef": "NotRequired[float]",
        "clip_low": "NotRequired[float]",
        "clip_high": "NotRequired[float]",
        "skip_zero_var": "NotRequired[bool]",
        "max_steps": "NotRequired[int]",
        "evals": "NotRequired[list[RecipeEval]]",
        "loggers": "NotRequired[list[LoggerSpec]]",
    },
)

RegisterImportPartRequest = TypedDict(
    "RegisterImportPartRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "seq": "int",
        "upload_id": "str",
        "sha256": "str",
        "count": "int",
        "resets": "NotRequired[bool]",
        "records": "int",
        "score_updates": "NotRequired[int]",
        "detected_scores": "NotRequired[list[str]]",
        "min_ts": "NotRequired[str | None]",
        "max_ts": "NotRequired[str | None]",
    },
)

RegisterImportPartResponse = TypedDict(
    "RegisterImportPartResponse",
    {
        "staged": "bool",
    },
)

RegisterTrainerCheckpointRequest = TypedDict(
    "RegisterTrainerCheckpointRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "tokens_processed": "NotRequired[int]",
        "step": "int",
        "eval_score": "NotRequired[float | None]",
        "upload_id": "str",
        "format": "NotRequired[ArtifactFormat | None]",
        "metadata": "NotRequired[dict[str, Any]]",
    },
)

RegisteredWorker = TypedDict(
    "RegisteredWorker",
    {
        "id": "str",
        "name": "str",
        "workspace_id": "str",
        "created_at": "str",
        "last_seen_at": "NotRequired[str | None]",
        "active_run_id": "NotRequired[str | None]",
    },
)

RenderDatasetRequest = TypedDict(
    "RenderDatasetRequest",
    {
        "model": "NotRequired[str]",
        "train_on": "NotRequired[Literal['last', 'all_assistant']]",
        "thinking": "NotRequired[Literal['auto', 'on', 'off']]",
        "preserve_thinking": "NotRequired[bool]",
        "reasoning_effort": "NotRequired[ReasoningEffort]",
        "limit": "NotRequired[int]",
    },
)

RenderDatasetResponse = TypedDict(
    "RenderDatasetResponse",
    {
        "dataset": "str",
        "model": "str",
        "template_revision": "str",
        "token_counts": "Literal['estimated']",
        "examples": "list[dict[str, Any]]",
    },
)

RenderResult = TypedDict(
    "RenderResult",
    {
        "type": "Literal['render']",
        "data": "list[RenderedDatum]",
    },
)

RenderedDatum = TypedDict(
    "RenderedDatum",
    {
        "tokens": "Tensor",
        "weights": "Tensor",
        "truncated": "bool",
        "media": "NotRequired[list[MediaItem]]",
    },
)

ReportTrainerEventRequest: TypeAlias = "dict[str, Any]"

ReportTrainerProgressRequest = TypedDict(
    "ReportTrainerProgressRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "tokens_processed": "NotRequired[int]",
        "metric": "MetricPointInput",
    },
)

ReportTrainerProgressResponse = TypedDict(
    "ReportTrainerProgressResponse",
    {
        "status": "RunStatus",
        "should_stop": "bool",
        "stop_reason": "Literal['cancelled', 'budget', 'insufficient_balance'] | None",
        "cost_usd": "float",
    },
)

ResolvedRunConfig = TypedDict(
    "ResolvedRunConfig",
    {
        "rule_version": "str",
        "dataset": "str",
        "dataset_version": "int",
        "name": "str",
        "recipe_kind": "RecipeKind",
        "model": "str",
        "seed": "NotRequired[int]",
        "template_revision": "str",
        "adapter": "dict[str, Any]",
        "lr": "float",
        "lr_source": "str",
        "batch_size": "int",
        "epochs": "int",
        "schedule": "Literal['linear', 'cosine', 'constant']",
        "warmup": "float",
        "train_on": "Literal['last', 'all_assistant']",
        "thinking": "Literal['auto', 'on', 'off']",
        "preserve_thinking": "bool",
        "reasoning_effort": "NotRequired[ReasoningEffort]",
        "reduction": "Literal['per_example', 'per_token']",
        "select": "Literal['best', 'last']",
        "checkpoint_every_steps": "int",
        "eval_every_steps": "int",
        "optimizer": "OptimizerSpec",
        "checkpoint_ttl_days": "int",
        "split": "dict[str, Any]",
        "label_eval_id": "str | None",
        "base_artifact": "BaseArtifact | None",
        "recipe_params": "dict[str, Any]",
        "checkpoint_evals": "NotRequired[list[dict[str, Any]]]",
        "loggers": "NotRequired[list[LoggerSpec]]",
        "max_seq_len": "NotRequired[int]",
    },
)

ResumeRunRequest = TypedDict(
    "ResumeRunRequest",
    {
        "max_cost_usd": "NotRequired[float]",
    },
)

RetrievalMetrics = TypedDict(
    "RetrievalMetrics",
    {
        "recall_at_1": "float | None",
        "recall_at_5": "float | None",
        "recall_at_10": "float | None",
        "ndcg_at_10": "NotRequired[float | None]",
        "mrr": "float | None",
    },
)

RolloutSpec: TypeAlias = "dict[str, Any]"

RouterCandidateBreakdown = TypedDict(
    "RouterCandidateBreakdown",
    {
        "routed_share": "float | None",
        "routed_count": "int",
        "mean_quality": "float | None",
        "routed_quality": "float | None",
        "mean_cost_usd": "float | None",
        "mean_predicted_prob": "float | None",
        "temperature": "float",
        "ece": "float | None",
    },
)

RouterExample = TypedDict(
    "RouterExample",
    {
        "scores": "dict[str, float]",
        "probabilities": "dict[str, float]",
        "pick": "str",
        "oracle": "str | None",
        "quality_kept": "bool | None",
        "cheaper": "bool | None",
    },
)

RouterModelSummary = TypedDict(
    "RouterModelSummary",
    {
        "records": "int",
        "groups": "int",
        "mean_score": "float | None",
        "missing_cost_records": "int",
    },
)

RouterParetoPoint = TypedDict(
    "RouterParetoPoint",
    {
        "policy": "NotRequired[str]",
        "lambda": "NotRequired[float | None]",
        "threshold": "NotRequired[float | None]",
        "routed_quality": "float | None",
        "quality_drop": "float | None",
        "offload_rate": "float | None",
        "cost_savings_pct": "float | None",
        "routed_shares": "NotRequired[dict[str, float]]",
    },
)

RouterParetoSummary = TypedDict(
    "RouterParetoSummary",
    {
        "target_max_drop": "float",
        "routed_quality": "float | None",
        "quality_drop": "float | None",
        "quality_drop_ci95": "list[float] | None",
        "offload_rate": "float | None",
        "cost_savings_pct": "float | None",
        "ece": "float | None",
        "threshold": "float | None",
        "temperature": "float",
    },
)

RouterPlanSummary = TypedDict(
    "RouterPlanSummary",
    {
        "sampled": "bool",
        "total_groups": "int",
        "complete_groups": "int",
        "partial_groups": "int",
        "fallback_model": "str",
        "missing_fallback_groups": "int",
        "missing_cost_records": "int",
        "all_candidates_priced": "bool",
        "per_model": "dict[str, RouterModelSummary]",
        "split_counts": "RouterSplitCounts",
        "session_skew": "RouterSessionSkew | None",
        "estimated_prompt_tokens": "RouterPromptTokensSummary",
    },
)

RouterPromptTokensSummary = TypedDict(
    "RouterPromptTokensSummary",
    {
        "p50": "int",
        "p95": "int",
        "max": "int",
        "estimated_truncated_groups": "int",
        "max_seq_len": "int",
        "truncation_side": "Literal['left']",
        "estimation_method": "Literal['chars_div_4']",
    },
)

RouterReport = TypedDict(
    "RouterReport",
    {
        "version": "Literal[1]",
        "backbone": "dict[str, Any]",
        "head": "dict[str, Any]",
        "data": "dict[str, Any]",
        "training": "dict[str, Any]",
        "calibration": "dict[str, Any] | None",
    },
)

RouterSessionSkew = TypedDict(
    "RouterSessionSkew",
    {
        "unique_sessions": "int",
        "top_session_share": "float",
        "max_session_records": "int",
    },
)

RouterSplitCounts = TypedDict(
    "RouterSplitCounts",
    {
        "train_groups": "int",
        "selection_groups": "int",
        "heldout_groups": "int",
    },
)

Run = TypedDict(
    "Run",
    {
        "local_workspace": "NotRequired[bool]",
        "compute": "NotRequired[str]",
        "cancel_requested": "NotRequired[bool]",
        "dataset_sha256": "NotRequired[str]",
        "project_id": "NotRequired[str]",
        "id": "str",
        "workspace_id": "str",
        "name": "str",
        "dataset_id": "str",
        "dataset_name": "str",
        "dataset_version": "int",
        "recipe_kind": "RecipeKind",
        "status": "RunStatus",
        "resolved_config": "ResolvedRunConfig",
        "max_cost_usd": "float | None",
        "price_per_million_tokens": "float",
        "tokens_processed": "int",
        "cost_usd": "float",
        "current_step": "int",
        "total_steps": "int",
        "attempt": "int",
        "max_attempts": "int",
        "phase": "Literal['queued', 'waiting_for_compute', 'starting', 'loading_model', 'training', 'evaluating', 'checkpointing', 'uploading', 'completing', 'stopping'] | None",
        "phase_since": "str | None",
        "last_interruption": "RunInterruption | None",
        "workers_online": "int | None",
        "autoscaling": "bool | None",
        "queue_position": "int | None",
        "queue_message": "str | None",
        "min_gpu_memory_gb": "float | None",
        "latest_metric": "MetricPoint | None",
        "eval_report": "EvalReport | None",
        "checkpoint_evals": "list[CheckpointEvalResult]",
        "artifact_id": "str | None",
        "error": "str | None",
        "created_at": "str",
        "updated_at": "str",
        "finished_at": "str | None",
        "warnings": "NotRequired[list[str]]",
        "console_url": "NotRequired[str | None]",
    },
)

RunCounts = TypedDict(
    "RunCounts",
    {
        "total": "int",
        "by_status": "dict[str, Any]",
    },
)

RunEvent: TypeAlias = "PhaseEvent | MetricEvent | CheckpointEvent | AttemptEvent | WarningEvent | LogEvent | CompletedEvent"

RunEventsPage = TypedDict(
    "RunEventsPage",
    {
        "run_id": "str",
        "status": "RunStatus",
        "data": "list[RunEvent]",
        "next_cursor": "str | None",
        "tail_cursor": "str",
    },
)

RunExample = TypedDict(
    "RunExample",
    {
        "id": "str",
        "record_id": "str | None",
        "session_id": "NotRequired[str | None]",
        "fold": "Literal['report', 'selection']",
        "messages": "list[ExampleMessage]",
        "truncated": "NotRequired[bool]",
        "embedding": "NotRequired[EmbeddingExample]",
        "router": "NotRequired[RouterExample]",
        "decision": "NotRequired[DecisionExample]",
    },
)

RunExamplesPage = TypedDict(
    "RunExamplesPage",
    {
        "run_id": "str",
        "available": "bool",
        "total": "int",
        "data": "list[RunExample]",
        "next_cursor": "str | None",
    },
)

RunInterruption = TypedDict(
    "RunInterruption",
    {
        "attempt": "int",
        "reason": "InterruptionReason",
        "step": "int",
        "resume_step": "int | None",
        "at": "str",
        "message": "str",
    },
)

RunPhase: TypeAlias = "Literal['queued', 'waiting_for_compute', 'starting', 'loading_model', 'training', 'evaluating', 'checkpointing', 'uploading', 'completing', 'stopping']"

RunProject = TypedDict(
    "RunProject",
    {
        "project": "str",
    },
)

RunStatus: TypeAlias = "Literal['queued', 'running', 'completed', 'failed', 'cancelled', 'stopped_budget', 'stopped_balance']"

SampleChunk = TypedDict(
    "SampleChunk",
    {
        "index": "int",
        "delta_tokens": "list[int]",
        "delta_text": "str",
        "delta_logprobs": "NotRequired[list[float]]",
        "done": "NotRequired[bool]",
    },
)

SampleContinuation = TypedDict(
    "SampleContinuation",
    {
        "tokens": "Tensor",
        "messages": "list[ChatMessage]",
        "tools": "NotRequired[list[dict[str, Any]]]",
        "thinking": "NotRequired[Literal['auto', 'on', 'off']]",
        "preserve_thinking": "NotRequired[bool]",
        "reasoning_effort": "NotRequired[ReasoningEffort]",
    },
)

SamplePrompt: TypeAlias = "dict[str, Any]"

SampleRequest = TypedDict(
    "SampleRequest",
    {
        "seq": "int",
        "prompts": "list[SamplePrompt]",
        "num_samples": "NotRequired[int]",
        "max_tokens": "int",
        "temperature": "NotRequired[float]",
        "top_p": "NotRequired[float]",
        "top_k": "NotRequired[int | None]",
        "top_logprobs": "NotRequired[int]",
        "prompt_logprobs": "NotRequired[bool]",
        "stop": "NotRequired[list[str | int]]",
        "seed": "NotRequired[int]",
        "stream": "NotRequired[bool]",
        "weights": "NotRequired[str]",
    },
)

SampleResult = TypedDict(
    "SampleResult",
    {
        "type": "Literal['sample']",
        "results": "list[dict[str, Any]]",
    },
)

SampledAssistantMessage = TypedDict(
    "SampledAssistantMessage",
    {
        "role": "Literal['assistant']",
        "content": "str",
        "reasoning_content": "NotRequired[str]",
        "tool_calls": "NotRequired[list[dict[str, Any]]]",
    },
)

SaveStateRequest = TypedDict(
    "SaveStateRequest",
    {
        "seq": "int",
        "name": "NotRequired[str]",
        "ttl_s": "NotRequired[int | None]",
        "metadata": "NotRequired[dict[str, Any]]",
    },
)

SaveStateResult = TypedDict(
    "SaveStateResult",
    {
        "type": "Literal['save_state']",
        "checkpoint": "dict[str, Any]",
    },
)

ScoreDatasetRequest = TypedDict(
    "ScoreDatasetRequest",
    {
        "rubric": "list[EvalRubricItem]",
        "version": "NotRequired[int]",
        "name": "NotRequired[str]",
        "limit": "NotRequired[int]",
    },
)

SimpoLoss = TypedDict(
    "SimpoLoss",
    {
        "type": "Literal['simpo']",
        "scale": "NotRequired[float]",
        "beta": "NotRequired[float]",
        "gamma": "NotRequired[float]",
    },
)

Snapshot = TypedDict(
    "Snapshot",
    {
        "trainer_id": "str",
        "seq": "int",
        "step": "int | None",
        "status": "SnapshotStatus",
        "created_at": "str",
        "last_sample_at": "str | None",
        "released_at": "str | None",
    },
)

SnapshotRequest = TypedDict(
    "SnapshotRequest",
    {
        "seq": "int",
    },
)

SnapshotResult = TypedDict(
    "SnapshotResult",
    {
        "type": "Literal['snapshot']",
        "snapshot": "dict[str, Any]",
    },
)

SnapshotSampleRequest = TypedDict(
    "SnapshotSampleRequest",
    {
        "prompts": "list[SamplePrompt]",
        "num_samples": "NotRequired[int]",
        "max_tokens": "int",
        "temperature": "NotRequired[float]",
        "top_p": "NotRequired[float]",
        "top_k": "NotRequired[int | None]",
        "top_logprobs": "NotRequired[int]",
        "prompt_logprobs": "NotRequired[bool]",
        "stop": "NotRequired[list[str | int]]",
        "seed": "NotRequired[int]",
        "stream": "NotRequired[bool]",
        "request_key": "str",
        "deadline_s": "NotRequired[int]",
    },
)

SnapshotStatus: TypeAlias = "Literal['pending', 'live', 'released']"

Source = TypedDict(
    "Source",
    {
        "id": "str",
        "workspace_id": "str",
        "dataset": "str",
        "provider": "dict[str, Any]",
        "schedule": "str | None",
        "sample_rate": "float",
        "max_records_per_sync": "int | None",
        "max_records_per_day": "int | None",
        "records_today": "int",
        "version_interval": "int",
        "pending_records": "int",
        "next_sync_at": "str | None",
        "status": "Literal['active', 'paused']",
        "paused_reason": "str | None",
        "last_error": "str | None",
        "last_error_at": "str | None",
        "consecutive_failures": "int",
        "pending_full": "bool",
        "last_synced_at": "str | None",
        "reconciliation_seconds": "NotRequired[int]",
        "last_sync": "SourceSync | None",
        "created_at": "str",
        "updated_at": "str",
    },
)

SourceManifest = TypedDict(
    "SourceManifest",
    {
        "key": "str",
        "upload_id": "str",
        "files": "list[SourceManifestFile]",
    },
)

SourceManifestFile = TypedDict(
    "SourceManifestFile",
    {
        "key": "str",
        "upload_id": "str",
    },
)

SourcePageRequest = TypedDict(
    "SourcePageRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "cursor": "NotRequired[str | None]",
    },
)

SourcePageResponse = TypedDict(
    "SourcePageResponse",
    {
        "records": "list[dict[str, Any]]",
        "cursor": "str | None",
        "has_more": "bool",
    },
)

SourceProvider = TypedDict(
    "SourceProvider",
    {
        "kind": "NotRequired[str]",
        "integration": "NotRequired[str]",
        "project": "NotRequired[str | None]",
        "filters": "NotRequired[dict[str, Any]]",
    },
)

SourceRecordsRequest = TypedDict(
    "SourceRecordsRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "version": "int",
        "replay_version": "NotRequired[int]",
        "ids": "list[str]",
        "metadata_only": "NotRequired[bool]",
        "cursor": "NotRequired[str | None]",
    },
)

SourceRecordsResponse = TypedDict(
    "SourceRecordsResponse",
    {
        "records": "list[dict[str, Any]]",
        "cursor": "str | None",
    },
)

SourceSync = TypedDict(
    "SourceSync",
    {
        "import_id": "str",
        "status": "Literal['queued', 'running', 'completed', 'failed']",
        "full": "bool",
        "dataset_version": "int | None",
        "error": "str | None",
        "created_at": "str",
        "finished_at": "str | None",
        "sync": "NotRequired[SourceSyncStats]",
    },
)

SourceSyncInvocation = TypedDict(
    "SourceSyncInvocation",
    {
        "disposition": "Literal['queued', 'active', 'reused']",
        "retry_after_seconds": "int | None",
    },
)

SourceSyncStats = TypedDict(
    "SourceSyncStats",
    {
        "fetched_traces": "int",
        "fetched_scores": "int",
        "new_rows": "int",
        "updated_rows": "int",
        "filtered_rows": "int",
        "deferred_rows": "int",
        "sampled_out_rows": "int",
        "capped_rows": "int",
        "error_count": "int",
        "from": "str | None",
        "to": "str | None",
        "reconciled_from": "str | None",
        "has_more": "bool",
    },
)

SplitSpec = TypedDict(
    "SplitSpec",
    {
        "strategy": "NotRequired[Literal['by_session', 'by_group', 'random']]",
        "eval_fraction": "NotRequired[float]",
        "seed": "NotRequired[int]",
    },
)

StableReinforceLoss = TypedDict(
    "StableReinforceLoss",
    {
        "type": "Literal['stable_reinforce']",
        "scale": "NotRequired[float]",
        "clip_low": "NotRequired[float]",
        "clip_high": "NotRequired[float]",
        "kl_coef": "NotRequired[float]",
    },
)

SyncSourceRequest = TypedDict(
    "SyncSourceRequest",
    {
        "full": "NotRequired[bool]",
        "from": "NotRequired[str]",
        "to": "NotRequired[str]",
        "replay": "NotRequired[bool]",
        "manifest": "NotRequired[SourceManifest]",
    },
)

Tensor = TypedDict(
    "Tensor",
    {
        "dtype": "Literal['int32', 'float32']",
        "b64": "str",
    },
)

TopLogprob = TypedDict(
    "TopLogprob",
    {
        "token_id": "int",
        "logprob": "float",
    },
)

TrainableModel = TypedDict(
    "TrainableModel",
    {
        "id": "str",
        "hf_repo": "str | None",
        "family": "Literal['llm', 'encoder']",
        "modalities": "list[Modality]",
        "adapters": "list[Literal['lora', 'prefix_kv', 'frozen_head', 'encoder_full']]",
        "recipes": "list[RecipeKind]",
        "default_for": "list[RecipeKind]",
        "price_per_million_tokens_usd": "float",
        "max_context_tokens": "int",
        "template_revision": "str",
        "calibrated_lrs": "dict[str, float]",
        "min_gpu_memory_gb": "float | None",
        "default_pooling": "NotRequired[Literal['mean', 'cls', 'last_token']]",
    },
)

Trainer = TypedDict(
    "Trainer",
    {
        "project_id": "NotRequired[str]",
        "id": "str",
        "name": "str",
        "model": "str",
        "modalities": "list[Modality]",
        "mode": "TrainerMode",
        "task": "NotRequired[TrainerTask]",
        "adapter": "dict[str, Any]",
        "status": "TrainerStatus",
        "step": "int",
        "total_steps": "NotRequired[int | None]",
        "next_seq": "int",
        "pending_ops": "int",
        "closing": "bool",
        "max_snapshots": "int",
        "snapshot_ttl_s": "int",
        "checkpoint_ttl_s": "NotRequired[int | None]",
        "sample_queue": "dict[str, Any]",
        "utilization": "dict[str, Any]",
        "usage": "TrainerUsage",
        "max_cost_usd": "float",
        "reserved_cost_usd": "float",
        "price_per_million_tokens": "float",
        "calibrated_lrs": "dict[str, float]",
        "idle_timeout_s": "int",
        "max_seq_len": "int",
        "tokenizer": "dict[str, Any] | None",
        "template_revision": "str | None",
        "stop_token_ids": "list[int] | None",
        "queue_message": "str | None",
        "from_artifact": "str | None",
        "from_checkpoint": "str | None",
        "last_checkpoint": "str | None",
        "error": "str | None",
        "created_at": "str",
        "closed_at": "str | None",
        "logged_metrics": "NotRequired[list[TrainerMetricPoint]]",
        "console_url": "NotRequired[str | None]",
    },
)

TrainerAdapter = TypedDict(
    "TrainerAdapter",
    {
        "kind": "NotRequired[Literal['lora', 'encoder_full']]",
        "rank": "NotRequired[int]",
        "alpha": "NotRequired[int]",
        "train_multimodal_projector": "NotRequired[bool]",
    },
)

TrainerCheckpointRequest = TypedDict(
    "TrainerCheckpointRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "seq": "int",
        "step": "int",
        "upload_id": "str",
        "reason": "Literal['save_state', 'autosave', 'park', 'close']",
        "name": "NotRequired[str]",
        "ttl_s": "NotRequired[int | None]",
        "metadata": "NotRequired[dict[str, Any]]",
    },
)

TrainerCheckpointResponse = TypedDict(
    "TrainerCheckpointResponse",
    {
        "checkpoint_id": "str",
        "step": "int",
        "expires_at": "NotRequired[str | None]",
        "metadata": "NotRequired[dict[str, Any]]",
    },
)

TrainerEndpointTokenResponse = TypedDict(
    "TrainerEndpointTokenResponse",
    {
        "token": "str",
        "expires_at": "str",
        "trainer_id": "str",
        "snapshot_seq": "int | None",
        "openai_base_url": "str",
        "anthropic_base_url": "str",
    },
)

TrainerEvalCallCounts = TypedDict(
    "TrainerEvalCallCounts",
    {
        "model_ok": "NotRequired[int]",
        "model_error": "NotRequired[int]",
        "judge_ok": "NotRequired[int]",
        "judge_error": "NotRequired[int]",
        "model_errors": "NotRequired[TrainerEvalErrorCounts]",
        "judge_errors": "NotRequired[TrainerEvalErrorCounts]",
    },
)

TrainerEvalErrorCounts = TypedDict(
    "TrainerEvalErrorCounts",
    {
        "rate_limited": "NotRequired[int]",
        "capacity_unavailable": "NotRequired[int]",
        "timeout": "NotRequired[int]",
        "unreachable": "NotRequired[int]",
        "server_error": "NotRequired[int]",
        "rejected": "NotRequired[int]",
        "malformed": "NotRequired[int]",
    },
)

TrainerEvalOutput = TypedDict(
    "TrainerEvalOutput",
    {
        "model": "str",
        "task_index": "int",
        "task_id": "str",
        "sample_index": "int",
        "record": "dict[str, Any]",
        "input": "list[dict[str, Any]]",
        "output": "str | None",
        "expected_output": "NotRequired[Any]",
        "scores": "dict[str, float]",
        "error": "str | None",
        "prompt_tokens": "int",
        "completion_tokens": "int",
        "trajectory": "NotRequired[EvalTrajectory | None]",
        "judge_tokens": "NotRequired[dict[str, int]]",
    },
)

TrainerEvalOutputForScoring = TypedDict(
    "TrainerEvalOutputForScoring",
    {
        "id": "str",
        "task_index": "int",
        "task_id": "str",
        "model": "str",
        "sample_index": "int",
        "input": "list[dict[str, Any]]",
        "output": "str | None",
        "expected_output": "NotRequired[Any]",
        "record": "dict[str, Any]",
        "scores": "dict[str, float]",
        "error": "str | None",
        "trajectory": "EvalTrajectory | None",
    },
)

TrainerEvalScoreInput = TypedDict(
    "TrainerEvalScoreInput",
    {
        "output_id": "str",
        "scores": "dict[str, float]",
        "judge_tokens": "NotRequired[dict[str, int]]",
        "error": "NotRequired[str | None]",
    },
)

TrainerExportRequest = TypedDict(
    "TrainerExportRequest",
    {
        "seq": "int",
        "name": "NotRequired[str]",
    },
)

TrainerHeartbeatRequest = TypedDict(
    "TrainerHeartbeatRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "lease_seconds": "NotRequired[int]",
        "stats": "NotRequired[TrainerWorkerStats]",
    },
)

TrainerHeartbeatResponse = TypedDict(
    "TrainerHeartbeatResponse",
    {
        "status": "str",
        "should_stop": "bool",
        "stop_reason": "Literal['cancelled', 'budget', 'insufficient_balance'] | None",
        "lease_expires_at": "str",
    },
)

TrainerJob = TypedDict(
    "TrainerJob",
    {
        "id": "str",
        "kind": "JobKind",
        "attempt": "int",
        "lease_seconds": "int",
        "lease_expires_at": "str",
        "run": "dict[str, Any] | None",
        "import": "dict[str, Any] | None",
        "artifact_import": "NotRequired[dict[str, Any] | None]",
        "dataset_job": "NotRequired[dict[str, Any] | None]",
        "price_per_million_tokens": "float | None",
        "max_cost_usd": "float | None",
        "dataset": "dict[str, Any] | None",
        "resume": "dict[str, Any] | None",
        "loggers": "NotRequired[list[dict[str, Any]]]",
        "eval": "dict[str, Any] | None",
        "base": "dict[str, Any] | None",
        "trainer": "NotRequired[dict[str, Any] | None]",
        "traceparent": "NotRequired[str | None]",
    },
)

TrainerListEvalOutputsRequest = TypedDict(
    "TrainerListEvalOutputsRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "cursor": "NotRequired[str | None]",
        "limit": "NotRequired[int]",
    },
)

TrainerListEvalOutputsResponse = TypedDict(
    "TrainerListEvalOutputsResponse",
    {
        "data": "list[TrainerEvalOutputForScoring]",
        "next_cursor": "str | None",
    },
)

TrainerLoss: TypeAlias = "InfoNCELoss | CrossEntropyLoss | LinearLoss | ImportanceSamplingLoss | PpoLoss | CispoLoss | DroLoss | StableReinforceLoss | SimpoLoss | OrpoLoss | KtoLoss | NpoLoss | KlAnchorLoss"

TrainerLossMetrics = TypedDict(
    "TrainerLossMetrics",
    {
        "tokens": "int",
        "trained_tokens": "int",
        "token_accuracy": "NotRequired[float]",
        "truncated": "NotRequired[int]",
        "kl_sample_train": "NotRequired[float]",
        "kl_sample_train_v2": "NotRequired[float]",
        "sample_train_max_diff": "NotRequired[float]",
        "entropy": "NotRequired[float]",
        "ratio_mean": "NotRequired[float]",
        "ratio_max": "NotRequired[float]",
        "clip_fraction": "NotRequired[float]",
        "preference_accuracy": "NotRequired[float]",
        "margin_mean": "NotRequired[float]",
        "chosen_reward_mean": "NotRequired[float]",
        "rejected_reward_mean": "NotRequired[float]",
        "sft_loss_mean": "NotRequired[float]",
        "or_loss_mean": "NotRequired[float]",
        "kl_ref": "NotRequired[float]",
        "ref_diff_max": "NotRequired[float]",
    },
)

TrainerMetricPoint = TypedDict(
    "TrainerMetricPoint",
    {
        "step": "int",
        "metrics": "dict[str, float]",
        "timestamp": "str",
    },
)

TrainerMode: TypeAlias = "Literal['train', 'sample']"

TrainerNextOpRequest = TypedDict(
    "TrainerNextOpRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "after_seq": "int",
        "wait_s": "NotRequired[float]",
    },
)

TrainerNextOpResponse = TypedDict(
    "TrainerNextOpResponse",
    {
        "op": "TrainerWorkerOp | None",
        "close": "bool",
        "samples": "int",
        "snapshots": "list[int]",
    },
)

TrainerOp = TypedDict(
    "TrainerOp",
    {
        "id": "str",
        "trainer_id": "str",
        "seq": "int | None",
        "lane": "TrainerOpLane",
        "snapshot_seq": "int | None",
        "request_key": "str | None",
        "type": "TrainerOpType",
        "status": "TrainerOpStatus",
        "result": "NotRequired[TrainerOpResult]",
        "result_url": "str | None",
        "error": "TrainerOpError | None",
        "usage": "TrainerUsage",
        "compute_ms": "int | None",
        "created_at": "str",
        "started_at": "str | None",
        "finished_at": "str | None",
    },
)

TrainerOpChunksRequest = TypedDict(
    "TrainerOpChunksRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "start_seq": "NotRequired[int]",
        "chunks": "list[SampleChunk]",
    },
)

TrainerOpChunksResponse = TypedDict(
    "TrainerOpChunksResponse",
    {
        "accepted": "int",
    },
)

TrainerOpError = TypedDict(
    "TrainerOpError",
    {
        "code": "str",
        "message": "str",
    },
)

TrainerOpLane: TypeAlias = "Literal['train', 'sample']"

TrainerOpResult: TypeAlias = "ForwardBackwardResult | ForwardResult | OptimStepResult | SampleResult | SaveStateResult | ExportResult | RenderResult | SnapshotResult"

TrainerOpResultRequest = TypedDict(
    "TrainerOpResultRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "status": "Literal['done', 'failed', 'requeue']",
        "result": "NotRequired[dict[str, Any]]",
        "error": "NotRequired[TrainerOpError]",
        "tokens": "NotRequired[int]",
        "prompt_tokens": "NotRequired[int]",
        "sampled_tokens": "NotRequired[int]",
        "step": "int",
        "checkpoint_id": "NotRequired[str]",
        "upload_id": "NotRequired[str]",
        "manifest": "NotRequired[dict[str, Any]]",
        "compute_ms": "NotRequired[int]",
    },
)

TrainerOpResultResponse = TypedDict(
    "TrainerOpResultResponse",
    {
        "accepted": "bool",
    },
)

TrainerOpStatus: TypeAlias = "Literal['queued', 'running', 'done', 'failed']"

TrainerOpType: TypeAlias = "Literal['forward_backward', 'forward', 'optim_step', 'sample', 'save_state', 'export', 'render', 'snapshot']"

TrainerParkRequest = TypedDict(
    "TrainerParkRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "checkpoint_id": "NotRequired[str | None]",
        "draining": "NotRequired[bool]",
    },
)

TrainerParkResponse = TypedDict(
    "TrainerParkResponse",
    {
        "parked": "bool",
    },
)

TrainerReadyRequest = TypedDict(
    "TrainerReadyRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "tokenizer_repo": "str | None",
        "tokenizer_revision": "str | None",
        "template_revision": "str",
        "stop_token_ids": "list[int]",
        "max_seq_len": "NotRequired[int]",
    },
)

TrainerRenderRequest = TypedDict(
    "TrainerRenderRequest",
    {
        "seq": "int",
        "data": "list[dict[str, Any]]",
    },
)

TrainerSample = TypedDict(
    "TrainerSample",
    {
        "tokens": "Tensor",
        "logprobs": "Tensor",
        "top_logprobs": "NotRequired[list[list[TopLogprob]]]",
        "text": "str",
        "finish_reason": "Literal['stop', 'length', 'context_full']",
        "message": "SampledAssistantMessage",
        "parsed": "bool",
    },
)

TrainerSampleClaimRequest = TypedDict(
    "TrainerSampleClaimRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "max_tokens": "int",
        "gather_ms": "NotRequired[int]",
    },
)

TrainerSampleClaimResponse = TypedDict(
    "TrainerSampleClaimResponse",
    {
        "ops": "list[TrainerWorkerSampleOp]",
    },
)

TrainerSampleResultRequest = TypedDict(
    "TrainerSampleResultRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "status": "Literal['done', 'failed', 'requeue']",
        "result": "NotRequired[dict[str, Any]]",
        "error": "NotRequired[TrainerOpError]",
        "tokens": "NotRequired[int]",
        "prompt_tokens": "NotRequired[int]",
        "sampled_tokens": "NotRequired[int]",
        "compute_ms": "NotRequired[int]",
    },
)

TrainerSessionSegment = TypedDict(
    "TrainerSessionSegment",
    {
        "tokens": "Tensor",
        "weights": "Tensor",
        "sampling_logprobs": "Tensor",
        "turn_ids": "Tensor",
        "media": "NotRequired[list[MediaItem]]",
    },
)

TrainerSessionTrajectory = TypedDict(
    "TrainerSessionTrajectory",
    {
        "rollout_id": "str",
        "session_id": "str",
        "messages": "list[dict[str, Any]]",
        "tools": "NotRequired[list[dict[str, Any]] | None]",
        "segments": "list[TrainerSessionSegment]",
        "turns": "int",
        "finish_reason": "str",
        "policy": "dict[str, Any]",
        "sampling": "dict[str, Any]",
        "usage": "dict[str, Any]",
        "metrics": "dict[str, float]",
    },
)

TrainerSessionsResponse = TypedDict(
    "TrainerSessionsResponse",
    {
        "data": "list[TrainerSessionTrajectory]",
    },
)

TrainerStatus: TypeAlias = "Literal['queued', 'loading', 'ready', 'parked', 'closed', 'failed']"

TrainerTask: TypeAlias = "Literal['language', 'embedding']"

TrainerUploadRequest = TypedDict(
    "TrainerUploadRequest",
    {
        "worker_id": "str",
        "attempt": "int",
        "kind": "Literal['checkpoint', 'artifact', 'records']",
        "sha256": "str",
        "size_bytes": "int",
    },
)

TrainerUsage = TypedDict(
    "TrainerUsage",
    {
        "tokens": "int",
        "cost_usd": "float",
        "prompt_tokens": "NotRequired[int]",
        "sampled_tokens": "NotRequired[int]",
    },
)

TrainerWorkerOp = TypedDict(
    "TrainerWorkerOp",
    {
        "id": "str",
        "seq": "int",
        "type": "TrainerOpType",
        "request": "dict[str, Any] | None",
        "request_url": "str | None",
        "media_urls": "NotRequired[dict[str, str]]",
        "adapter_url": "NotRequired[str | None]",
        "adapter_key": "NotRequired[str | None]",
        "adapter_format": "NotRequired[str | None]",
    },
)

TrainerWorkerSampleOp = TypedDict(
    "TrainerWorkerSampleOp",
    {
        "id": "str",
        "snapshot_seq": "int",
        "request": "dict[str, Any] | None",
        "request_url": "str | None",
        "media_urls": "NotRequired[dict[str, str]]",
    },
)

TrainerWorkerStats = TypedDict(
    "TrainerWorkerStats",
    {
        "phase": "NotRequired[str]",
        "tokens_per_second": "NotRequired[float]",
        "gpu_memory_used_bytes": "NotRequired[float]",
        "gpu_utilization": "NotRequired[float]",
    },
)

TrainingInputRequest = TypedDict(
    "TrainingInputRequest",
    {
        "sha256": "str",
        "commit": "bool",
    },
)

TrainingInputResult = TypedDict(
    "TrainingInputResult",
    {
        "upload_required": "bool",
        "dataset": "NotRequired[Dataset]",
    },
)

TrajectoryInput = TypedDict(
    "TrajectoryInput",
    {
        "messages": "NotRequired[list[ChatMessage]]",
        "tools": "NotRequired[list[dict[str, Any]]]",
        "media": "NotRequired[list[dict[str, Any]]]",
        "features": "NotRequired[dict[str, Any]]",
        "payload": "NotRequired[Any]",
    },
)

TrajectoryOutput = TypedDict(
    "TrajectoryOutput",
    {
        "turns": "NotRequired[list[ChatMessage]]",
        "payload": "NotRequired[Any]",
    },
)

UpdateCheckpointRequest = TypedDict(
    "UpdateCheckpointRequest",
    {
        "ttl_s": "NotRequired[int | None]",
        "metadata": "NotRequired[dict[str, Any]]",
    },
)

UpdateIntegrationRequest = TypedDict(
    "UpdateIntegrationRequest",
    {
        "host": "NotRequired[str | None]",
        "credentials": "NotRequired[IntegrationCredentials]",
    },
)

UpdateSourceRequest = TypedDict(
    "UpdateSourceRequest",
    {
        "filters": "NotRequired[dict[str, Any]]",
        "schedule": "NotRequired[str | None]",
        "sample_rate": "NotRequired[float]",
        "max_records_per_sync": "NotRequired[int | None]",
        "max_records_per_day": "NotRequired[int | None]",
        "version_interval": "NotRequired[int]",
    },
)

UploadMediaRequest = TypedDict(
    "UploadMediaRequest",
    {
        "kind": "MediaKind",
        "mime": "MediaMime",
        "data": "str",
    },
)

UploadTicket = TypedDict(
    "UploadTicket",
    {
        "upload_id": "str",
        "method": "Literal['PUT']",
        "url": "str",
        "headers": "dict[str, str]",
        "expires_at": "str",
    },
)

UsageGroup = TypedDict(
    "UsageGroup",
    {
        "key": "str | None",
        "cost_usd": "float",
        "tokens": "int",
        "records": "int",
    },
)

UsageGroupBy: TypeAlias = "Literal['day', 'week', 'month', 'model', 'recipe', 'kind']"

UsageKind: TypeAlias = "Literal['training', 'trainer', 'eval', 'scoring', 'labeling', 'teacher']"

UsageKindTotal = TypedDict(
    "UsageKindTotal",
    {
        "kind": "UsageKind",
        "cost_usd": "float",
        "tokens": "int",
        "records": "int",
    },
)

UsageRecord = TypedDict(
    "UsageRecord",
    {
        "id": "str",
        "kind": "UsageKind",
        "ref_id": "str",
        "ref_name": "str | None",
        "run_id": "str | None",
        "attempt": "int",
        "tokens_from": "int",
        "tokens_through": "int",
        "tokens": "int",
        "prompt_tokens": "NotRequired[int]",
        "sampled_tokens": "NotRequired[int]",
        "cost_usd": "float",
        "price_version": "str",
        "billed_by": "Literal['grad', 'gateway']",
        "idempotency_key": "str",
        "created_at": "str",
    },
)

UsageRefTotal = TypedDict(
    "UsageRefTotal",
    {
        "id": "str",
        "name": "str | None",
        "kind": "UsageKind",
        "cost_usd": "float",
        "tokens": "int",
    },
)

UsageSummary = TypedDict(
    "UsageSummary",
    {
        "from": "str",
        "to": "str",
        "cost_usd": "float",
        "tokens": "int",
        "sampled_tokens": "int",
        "records": "int",
        "by_kind": "list[UsageKindTotal]",
        "top_runs": "list[UsageRefTotal]",
        "top_evals": "list[UsageRefTotal]",
        "group_by": "UsageGroupBy | None",
        "groups": "list[UsageGroup]",
    },
)

WaitTrainerOpsRequest = TypedDict(
    "WaitTrainerOpsRequest",
    {
        "ids": "list[str]",
        "wait_s": "NotRequired[float]",
    },
)

WarningEvent = TypedDict(
    "WarningEvent",
    {
        "type": "Literal['warning']",
        "run_id": "str",
        "seq": "int",
        "attempt": "int",
        "timestamp": "str",
        "step": "int | None",
        "message": "str",
    },
)

WhoamiResponse = TypedDict(
    "WhoamiResponse",
    {
        "device_checkpoint_upload": "NotRequired[bool]",
        "device_model_upload": "NotRequired[bool]",
        "execution_identity": "NotRequired[str]",
        "workspace_id": "str",
        "workspace_name": "str | None",
        "auth_kind": "str",
        "deployment_mode": "DeploymentMode",
        "console_url": "NotRequired[str | None]",
    },
)

WorkerList = TypedDict(
    "WorkerList",
    {
        "data": "list[RegisteredWorker]",
    },
)

WorkerRegistration = TypedDict(
    "WorkerRegistration",
    {
        "name": "str",
        "token_sha256": "str",
    },
)

WorkerSourceSyncStats: TypeAlias = "SourceSyncStats"

ListApiKeysResponse = TypedDict(
    "ListApiKeysResponse",
    {
        "data": "list[ApiKey]",
        "next_cursor": "str | None",
    },
)

ListArtifactImportsResponse = TypedDict(
    "ListArtifactImportsResponse",
    {
        "data": "list[ArtifactImport]",
        "next_cursor": "str | None",
    },
)

ListArtifactsResponse = TypedDict(
    "ListArtifactsResponse",
    {
        "data": "list[Artifact]",
        "next_cursor": "str | None",
    },
)

ListBaseModelsResponse = TypedDict(
    "ListBaseModelsResponse",
    {
        "data": "list[TrainableModel]",
    },
)

ListDatasetVersionsResponse = TypedDict(
    "ListDatasetVersionsResponse",
    {
        "data": "list[DatasetVersionSummary]",
        "next_cursor": "str | None",
    },
)

ListDatasetsResponse = TypedDict(
    "ListDatasetsResponse",
    {
        "data": "list[Dataset]",
        "next_cursor": "str | None",
    },
)

ListEnvironmentsResponse = TypedDict(
    "ListEnvironmentsResponse",
    {
        "data": "list[Environment]",
        "next_cursor": "str | None",
    },
)

ListEvalFailuresResponse = TypedDict(
    "ListEvalFailuresResponse",
    {
        "eval_id": "str",
        "data": "list[EvalTaskOutcome]",
        "next_cursor": "str | None",
    },
)

ListEvalOutputsResponse = TypedDict(
    "ListEvalOutputsResponse",
    {
        "data": "list[EvalOutput]",
        "next_cursor": "str | None",
    },
)

ListEvalResultsResponse = TypedDict(
    "ListEvalResultsResponse",
    {
        "data": "list[EvalTaskOutcome]",
        "next_cursor": "str | None",
    },
)

ListEvalsResponse = TypedDict(
    "ListEvalsResponse",
    {
        "data": "list[EvalRun]",
        "next_cursor": "str | None",
    },
)

ListImportsResponse = TypedDict(
    "ListImportsResponse",
    {
        "data": "list[ImportJob]",
        "next_cursor": "str | None",
    },
)

ListIntegrationsResponse = TypedDict(
    "ListIntegrationsResponse",
    {
        "data": "list[Integration]",
        "next_cursor": "str | None",
    },
)

ListRunCheckpointsResponse = TypedDict(
    "ListRunCheckpointsResponse",
    {
        "data": "list[Checkpoint]",
        "next_cursor": "str | None",
    },
)

ListRunsResponse = TypedDict(
    "ListRunsResponse",
    {
        "data": "list[Run]",
        "next_cursor": "str | None",
    },
)

ListSourcesResponse = TypedDict(
    "ListSourcesResponse",
    {
        "data": "list[Source]",
        "next_cursor": "str | None",
    },
)

ListTrainerOpsResponse = TypedDict(
    "ListTrainerOpsResponse",
    {
        "data": "list[TrainerOp]",
        "next_cursor": "str | None",
    },
)

ListTrainerSnapshotsResponse = TypedDict(
    "ListTrainerSnapshotsResponse",
    {
        "data": "list[Snapshot]",
    },
)

ListTrainersResponse = TypedDict(
    "ListTrainersResponse",
    {
        "data": "list[Trainer]",
        "next_cursor": "str | None",
    },
)

ListUsageResponse = TypedDict(
    "ListUsageResponse",
    {
        "data": "list[UsageRecord]",
        "next_cursor": "str | None",
    },
)

WaitTrainerOpsResponse = TypedDict(
    "WaitTrainerOpsResponse",
    {
        "data": "list[TrainerOp]",
    },
)

SCHEMA_FIELDS: dict[str, frozenset[str]] = {
    "ApiKey": frozenset({"created_at", "expires_at", "id", "name", "prefix", "revoked_at", "scopes", "workspace_id"}),
    "Artifact": frozenset({"base_model", "checkpoint_id", "console_url", "created_at", "eval_report", "format", "id", "manifest", "name", "provenance", "recipe_kind", "run_id", "sha256", "size_bytes", "version", "workspace_id"}),
    "ArtifactDownloadUrl": frozenset({"expires_at", "filename", "sha256", "size_bytes", "url"}),
    "ArtifactImport": frozenset({"artifact_id", "attempt", "base_model", "created_at", "error", "error_code", "format", "id", "name", "source", "status", "updated_at", "workspace_id"}),
    "ArtifactProvenance": frozenset({"project_id", "run_id", "source", "trainer_id", "uploader", "uri"}),
    "AttemptEvent": frozenset({"attempt", "event", "max_attempts", "message", "reason", "resume_step", "run_id", "seq", "step", "timestamp", "type"}),
    "BaseArtifact": frozenset({"format", "id", "recipe_kind", "sha256"}),
    "ChatMessage": frozenset({"content", "name", "reasoning_content", "role", "tool_call_id", "tool_calls", "train"}),
    "Checkpoint": frozenset({"attempt", "best", "console_url", "created_at", "eval_score", "expires_at", "final", "format", "id", "metadata", "name", "run_id", "sha256", "size_bytes", "step", "trainer_id", "workspace_id"}),
    "CheckpointEvalResult": frozenset({"checkpoint_id", "cost_usd", "dataset", "dataset_version", "error", "eval_id", "name", "score", "status", "step"}),
    "CheckpointEvent": frozenset({"attempt", "checkpoint_id", "eval_score", "format", "run_id", "seq", "step", "timestamp", "type"}),
    "CispoLoss": frozenset({"clip_high", "clip_low", "scale", "type"}),
    "ClaimJobRequest": frozenset({"capabilities", "device", "gpu", "kinds", "lease_seconds", "recipes", "worker_id"}),
    "ClaimJobResponse": frozenset({"job", "protocol"}),
    "ClearTrainerSessionsResponse": frozenset({"cleared"}),
    "ClientEvalOutputInput": frozenset({"error", "expected_output", "input", "model", "output", "preserve_thinking", "record", "sample_index", "scores", "task_id", "task_index", "thinking", "trajectory", "usage"}),
    "CloseTrainerRequest": frozenset({"abort"}),
    "CompleteTrainerJobRequest": frozenset({"attempt", "dataset_result", "error", "error_code", "eval_report", "examples", "fold", "format", "import_summary", "manifest", "reason", "retry_after_seconds", "status", "stop_reason", "tokens_processed", "unstarted", "upload_id", "worker_id"}),
    "CompleteTrainerJobResponse": frozenset({"artifact", "artifact_import", "eval", "import", "job_id", "kind", "run", "status", "trainer"}),
    "CompletedEvent": frozenset({"attempt", "run", "run_id", "seq", "status", "timestamp", "type"}),
    "CreateApiKeyRequest": frozenset({"expires_at", "name", "scopes"}),
    "CreateArtifactImportRequest": frozenset({"base_model", "format", "name", "source"}),
    "CreateDatasetExportRequest": frozenset({"format", "include_raw", "version"}),
    "CreateDatasetRequest": frozenset({"metadata", "name"}),
    "CreateEnvironmentRequest": frozenset({"bundle_tar_gz_b64", "default_spec", "format", "name", "upload_id", "version"}),
    "CreateImportRequest": frozenset({"connector", "metadata", "source"}),
    "CreateIntegrationRequest": frozenset({"credentials", "host", "name", "provider"}),
    "CreateProjectRequest": frozenset({"name"}),
    "CreateSourceRequest": frozenset({"max_records_per_day", "max_records_per_sync", "provider", "sample_rate", "schedule", "version_interval"}),
    "CreateTrainerEndpointTokenRequest": frozenset({"preserve_thinking", "reasoning_effort", "snapshot_seq", "thinking", "ttl_s"}),
    "CreateTrainerRequest": frozenset({"adapter", "autosave_every", "checkpoint_ttl_s", "from_artifact", "from_checkpoint", "idle_timeout_s", "max_cost_usd", "max_snapshots", "mode", "model", "name", "project", "snapshot_ttl_s", "task", "total_steps"}),
    "CreateUploadRequest": frozenset({"execution_identity", "filename", "purpose", "sha256", "size_bytes"}),
    "CreatedApiKey": frozenset({"key", "secret"}),
    "CrossEntropyLoss": frozenset({"scale", "type"}),
    "Dataset": frozenset({"console_url", "created_at", "id", "metadata", "name", "ready_version", "record_count", "updated_at", "version", "workspace_id"}),
    "DatasetExport": frozenset({"created_at", "dataset", "error", "files", "finished_at", "format", "id", "include_raw", "status", "version"}),
    "DatasetFilter": frozenset({"created_after", "created_before", "ids", "metadata", "sample", "scores"}),
    "DatasetReadPlan": frozenset({"base", "bucket_bits", "deltas", "format", "record_count", "version"}),
    "DatasetRecord": frozenset({"chosen", "completion", "expected_output", "group_id", "id", "input", "messages", "metadata", "metrics", "negatives", "output", "positive", "prompt", "query", "questions", "raw", "rejected", "role", "schema", "scores", "session_id", "source", "state", "timestamp", "tools"}),
    "DatasetRecordsPage": frozenset({"data", "dataset", "next_cursor", "total", "version"}),
    "DatasetSnapshot": frozenset({"id", "version"}),
    "DatasetVersionSummary": frozenset({"counts", "created_at", "eval_id", "job_id", "kind", "provider", "ready_at", "record_count", "record_count_exact", "state", "version"}),
    "DecisionAnswer": frozenset({"confidence", "correct", "expected", "gold", "gold_soft", "predicted", "probabilities"}),
    "DecisionExample": frozenset({"answers"}),
    "DecisionHeadReport": frozenset({"accuracy", "auroc", "brier", "confusion_matrix", "ece", "examples", "init", "macro_f1", "mae", "nll", "per_option", "qwk", "temperature", "type", "zero_shot"}),
    "DecisionQuestionReport": frozenset({"calibration", "examples", "labels", "levels", "option_text", "options", "text", "training", "type"}),
    "DecisionReport": frozenset({"backbone", "data", "head", "questions", "version"}),
    "DeleteEnvironmentResponse": frozenset({"deleted", "id"}),
    "DeployedModel": frozenset({"id", "name", "production_version_id"}),
    "DeployedModelVersion": frozenset({"id", "name"}),
    "DeploymentIdentity": frozenset({"organization_id", "organization_name", "organization_slug", "role", "user_id", "workspace_id", "workspace_name"}),
    "DeploymentPlaygroundCredential": frozenset({"expires_at", "secret"}),
    "DeviceCheckpointRequest": frozenset({"execution_identity", "run_id", "step", "upload_id"}),
    "DeviceMetric": frozenset({"eval_loss", "loss", "lr", "step", "tokens", "tokens_per_sec"}),
    "DeviceModelRequest": frozenset({"execution_identity", "run_id", "upload_id"}),
    "DeviceRunAck": frozenset({"cancel_requested", "offset", "project_id"}),
    "DeviceRunReport": frozenset({"config", "dataset_sha256", "execution_identity", "metrics", "offset", "project", "run_id", "status", "total_steps"}),
    "DroLoss": frozenset({"beta", "scale", "type"}),
    "EmbeddingExample": frozenset({"baseline_positive", "baseline_rank", "baseline_results", "positive", "rank", "results"}),
    "Environment": frozenset({"bundle_bytes", "bundle_sha256", "bundle_url", "created_at", "default_spec", "format", "id", "name", "requires_compose", "task_count", "tasks_meta", "version", "workspace_id"}),
    "EnvironmentTaskMeta": frozenset({"cpus", "instruction_summary", "memory_mb", "name", "requires_compose", "timeout_s"}),
    "EvalBaselineRef": frozenset({"id", "model"}),
    "EvalEnvConfig": frozenset({"fingerprint", "max_turns", "name", "preserve_thinking", "reasoning_effort", "thinking"}),
    "EvalGateInput": frozenset({"max_drop", "rule"}),
    "EvalGateResult": frozenset({"max_drop", "min_detectable_drop", "paired_tasks", "passed", "regressed", "rule"}),
    "EvalModelSummary": frozenset({"by_scorer", "ci_high", "ci_low", "cost_per_1k_tasks_usd", "errors", "mean_turns", "model", "overall", "pass_at_k", "tasks", "tokens_per_task", "vs_baseline"}),
    "EvalOutput": frozenset({"error", "eval_id", "expected_output", "id", "input", "model", "output", "record", "sample_index", "score", "scores", "task_id", "task_index", "trajectory", "trajectory_url", "usage"}),
    "EvalReport": frozenset({"advantage", "attempted_steps", "base_kl", "baseline", "baseline_pass_at_1", "baseline_reward", "baselines", "best_step", "beta", "candidate_breakdown", "candidates", "clip_high", "clip_low", "context_skipped_prompts", "corpus_size", "decision", "dropped_records", "ece", "eval_examples", "eval_kl", "eval_loss", "eval_pairs", "eval_pass_at_1", "eval_points", "eval_records", "eval_reward", "eval_token_accuracy", "fallback_model", "fallback_quality", "final_step", "final_train_reward", "group_size", "heads", "kl_coef", "kl_reduction", "mean_completion_tokens", "mean_kl_ref", "mean_train_reward", "media_token_groups_skipped", "metric_mode", "metric_name", "mrr", "ndcg_at_10", "no_context_kl", "num_tokens", "optimizer_updates", "pareto_curve", "pareto_summary", "pointwise_brier", "preference_accuracy", "recall_at_1", "recall_at_10", "recall_at_5", "reward_margin", "rollout", "rollout_media_skips", "router", "routes_any_traffic", "selected_step", "selection_eval_loss", "selection_examples", "skipped_media_over_context", "teacher", "train_examples", "train_pairs", "train_points", "train_records", "trained_token_fraction", "truncated", "validator", "warnings", "zero_var_skip_rate"}),
    "EvalRubricItem": frozenset({"flags", "kind", "model", "name", "pattern", "prompt", "runtime", "validator", "weight"}),
    "EvalRun": frozenset({"baseline", "baseline_eval", "completed_at", "console_url", "created_at", "env", "error", "gate", "id", "judge_models", "last_output_at", "local_scorers", "max_tokens", "mode", "models", "name", "pass_threshold", "progress", "rubric", "samples", "scored_dataset_version", "status", "summary", "task_source", "temperature", "total_cost_usd", "updated_at", "waiting_reason", "workspace_id"}),
    "EvalTaskOutcome": frozenset({"judge_model", "model", "passed", "record", "sample_scores", "score", "task_id"}),
    "EvalTrajectory": frozenset({"error", "finish_reason", "messages", "policy", "turns"}),
    "ExampleMessage": frozenset({"content", "role"}),
    "ExportResult": frozenset({"artifact", "type"}),
    "ForwardBackwardRequest": frozenset({"data", "loss", "seq", "temperature"}),
    "ForwardBackwardResult": frozenset({"loss", "loss_sum", "metrics", "type", "weight_sum"}),
    "ForwardRequest": frozenset({"data", "seq", "temperature", "weights"}),
    "ForwardResult": frozenset({"embeddings", "logprobs", "loss", "loss_sum", "metrics", "type", "weight_sum"}),
    "GpuInfo": frozenset({"memory_gb", "name"}),
    "HfColumnMapping": frozenset({"answer", "chosen", "completion", "expected_output", "group_id", "id", "input", "label", "messages", "negatives", "output", "positive", "prompt", "query", "rejected", "scores", "session_id", "system", "tools"}),
    "ImportJob": frozenset({"attempt", "connector", "created_at", "dataset", "dataset_version", "detected_scores", "drop_reasons", "dropped_count", "error", "id", "imported_count", "source", "status", "sync", "sync_request", "updated_at", "workspace_id"}),
    "ImportanceSamplingLoss": frozenset({"scale", "type"}),
    "InfoNCELoss": frozenset({"temp", "type"}),
    "Integration": frozenset({"created_at", "host", "id", "last_checked_at", "last_error", "name", "provider", "status", "updated_at", "used_by", "workspace_id"}),
    "IntegrationCredentials": frozenset({"api_key", "personal_api_key", "public_key", "secret_key", "token"}),
    "IntegrationUsage": frozenset({"count", "imports", "runs", "sources"}),
    "KlAnchorLoss": frozenset({"beta", "mode", "scale", "type"}),
    "KtoLoss": frozenset({"beta", "desirable_weight", "scale", "type", "undesirable_weight"}),
    "LinearLoss": frozenset({"scale", "type"}),
    "LogEvent": frozenset({"attempt", "message", "run_id", "seq", "step", "timestamp", "type"}),
    "LogTrainerMetricsRequest": frozenset({"metrics", "step", "timestamp"}),
    "MediaItem": frozenset({"data", "kind", "media_id", "mime"}),
    "MediaObject": frozenset({"created_at", "id", "kind", "mime", "sha256", "size_bytes"}),
    "MetricEvent": frozenset({"attempt", "metric", "run_id", "seq", "step", "timestamp", "type"}),
    "MetricPoint": frozenset({"attempt", "cost_usd", "eval_loss", "eval_metrics", "grad_norm", "loss", "lr", "seq", "step", "timestamp", "tokens", "tokens_per_sec"}),
    "MetricPointInput": frozenset({"cost_usd", "eval_loss", "eval_metrics", "grad_norm", "loss", "lr", "step", "timestamp", "tokens", "tokens_per_sec"}),
    "MetricsPage": frozenset({"data", "next_cursor", "run_id", "status", "tail_cursor"}),
    "NpoLoss": frozenset({"beta", "scale", "type"}),
    "OptimStepRequest": frozenset({"beta1", "beta2", "eps", "grad_clip_norm", "lr", "objective", "seq", "weight_decay"}),
    "OptimStepResult": frozenset({"grad_norm", "lr", "skipped", "step", "type"}),
    "OptimizerSpec": frozenset({"betas", "grad_clip", "kind", "weight_decay"}),
    "OrpoLoss": frozenset({"beta", "scale", "type"}),
    "PhaseEvent": frozenset({"attempt", "autoscaling", "gpu", "message", "phase", "queue_position", "run_id", "seq", "step", "timestamp", "type", "workers_online"}),
    "PlanCostBreakdown": frozenset({"eval_usd", "teacher_usd", "train_usd"}),
    "PlanEvalRequest": frozenset({"baseline", "baseline_eval", "dataset", "dataset_version", "env", "gate", "limit", "max_tokens", "models", "name", "pass_threshold", "rubric", "samples", "temperature"}),
    "PlanEvalResponse": frozenset({"dataset_version", "estimated_cost_usd", "estimated_judge_calls", "estimated_model_calls", "estimated_tasks", "judge_models", "local_scorers", "pass_threshold", "task_source_kind", "warnings"}),
    "PlanRunRequest": frozenset({"dataset", "dataset_snapshot", "max_cost_usd", "name", "project", "recipe", "split"}),
    "PlanRunResponse": frozenset({"cost_breakdown", "dataset_version", "estimated_cost_usd", "estimated_duration_s", "estimated_steps", "estimated_tokens", "existing_run_config", "labeling", "min_gpu_memory_gb", "price_per_million_tokens", "replay_only", "resolved_config", "router_summary", "teacher", "total_records", "trained_token_fraction", "usable_records", "warnings"}),
    "PoolingSpec": frozenset({"kind"}),
    "PostEvalOutputsRequest": frozenset({"outputs"}),
    "PostEvalOutputsResponse": frozenset({"accepted", "generated"}),
    "PostEvalScoresRequest": frozenset({"scores"}),
    "PostEvalScoresResponse": frozenset({"accepted", "pending_local_scores", "status"}),
    "PostTrainerEvalOutputsRequest": frozenset({"attempt", "calls", "outputs", "worker_id"}),
    "PostTrainerEvalOutputsResponse": frozenset({"accepted", "generated", "should_stop"}),
    "PostTrainerEvalScoresRequest": frozenset({"attempt", "calls", "scores", "worker_id"}),
    "PostTrainerEvalScoresResponse": frozenset({"accepted", "should_stop"}),
    "PpoLoss": frozenset({"clip_high", "clip_low", "scale", "type"}),
    "Problem": frozenset({"code", "detail", "integrations", "request_id", "status", "title", "type", "used_by"}),
    "Project": frozenset({"id", "name"}),
    "ProjectList": frozenset({"matched_name", "projects"}),
    "PromoteCheckpointRequest": frozenset({"name"}),
    "PromoteModelVersion": frozenset({"version_id"}),
    "PublishModelVersion": frozenset({"artifact", "name"}),
    "PushDatasetRequest": frozenset({"format", "metadata", "records", "upload_id"}),
    "RecipeEval": frozenset({"dataset", "limit", "name", "rubric", "version"}),
    "RecipeSpec": frozenset({"adapter", "advantage", "batch_size", "beta", "candidates", "checkpoint_ttl_days", "clip_high", "clip_low", "context_text", "doc_prefix", "epochs", "eval_every", "evals", "fallback", "group_size", "kind", "kl_coef", "loggers", "loss", "lr", "lr_scale", "matryoshka_dims", "max_new_tokens", "max_quality_drop", "max_seq_len", "max_steps", "max_tokens", "model", "models", "num_tokens", "optimizer", "pool", "preserve_thinking", "pricing", "query_prefix", "questions", "reasoning_effort", "reduction", "rollout", "rubric", "schedule", "score_range", "seed", "select", "skip_zero_var", "slot_token", "system_prompt", "teacher", "temp", "temperature", "thinking", "train_on", "validator", "validator_pattern", "warmup"}),
    "RegisterImportPartRequest": frozenset({"attempt", "count", "detected_scores", "max_ts", "min_ts", "records", "resets", "score_updates", "seq", "sha256", "upload_id", "worker_id"}),
    "RegisterImportPartResponse": frozenset({"staged"}),
    "RegisterTrainerCheckpointRequest": frozenset({"attempt", "eval_score", "format", "metadata", "step", "tokens_processed", "upload_id", "worker_id"}),
    "RegisteredWorker": frozenset({"active_run_id", "created_at", "id", "last_seen_at", "name", "workspace_id"}),
    "RenderDatasetRequest": frozenset({"limit", "model", "preserve_thinking", "reasoning_effort", "thinking", "train_on"}),
    "RenderDatasetResponse": frozenset({"dataset", "examples", "model", "template_revision", "token_counts"}),
    "RenderResult": frozenset({"data", "type"}),
    "RenderedDatum": frozenset({"media", "tokens", "truncated", "weights"}),
    "ReportTrainerProgressRequest": frozenset({"attempt", "metric", "tokens_processed", "worker_id"}),
    "ReportTrainerProgressResponse": frozenset({"cost_usd", "should_stop", "status", "stop_reason"}),
    "ResolvedRunConfig": frozenset({"adapter", "base_artifact", "batch_size", "checkpoint_evals", "checkpoint_every_steps", "checkpoint_ttl_days", "dataset", "dataset_version", "epochs", "eval_every_steps", "label_eval_id", "loggers", "lr", "lr_source", "max_seq_len", "model", "name", "optimizer", "preserve_thinking", "reasoning_effort", "recipe_kind", "recipe_params", "reduction", "rule_version", "schedule", "seed", "select", "split", "template_revision", "thinking", "train_on", "warmup"}),
    "ResumeRunRequest": frozenset({"max_cost_usd"}),
    "RetrievalMetrics": frozenset({"mrr", "ndcg_at_10", "recall_at_1", "recall_at_10", "recall_at_5"}),
    "RouterCandidateBreakdown": frozenset({"ece", "mean_cost_usd", "mean_predicted_prob", "mean_quality", "routed_count", "routed_quality", "routed_share", "temperature"}),
    "RouterExample": frozenset({"cheaper", "oracle", "pick", "probabilities", "quality_kept", "scores"}),
    "RouterModelSummary": frozenset({"groups", "mean_score", "missing_cost_records", "records"}),
    "RouterParetoPoint": frozenset({"cost_savings_pct", "lambda", "offload_rate", "policy", "quality_drop", "routed_quality", "routed_shares", "threshold"}),
    "RouterParetoSummary": frozenset({"cost_savings_pct", "ece", "offload_rate", "quality_drop", "quality_drop_ci95", "routed_quality", "target_max_drop", "temperature", "threshold"}),
    "RouterPlanSummary": frozenset({"all_candidates_priced", "complete_groups", "estimated_prompt_tokens", "fallback_model", "missing_cost_records", "missing_fallback_groups", "partial_groups", "per_model", "sampled", "session_skew", "split_counts", "total_groups"}),
    "RouterPromptTokensSummary": frozenset({"estimated_truncated_groups", "estimation_method", "max", "max_seq_len", "p50", "p95", "truncation_side"}),
    "RouterReport": frozenset({"backbone", "calibration", "data", "head", "training", "version"}),
    "RouterSessionSkew": frozenset({"max_session_records", "top_session_share", "unique_sessions"}),
    "RouterSplitCounts": frozenset({"heldout_groups", "selection_groups", "train_groups"}),
    "Run": frozenset({"artifact_id", "attempt", "autoscaling", "cancel_requested", "checkpoint_evals", "compute", "console_url", "cost_usd", "created_at", "current_step", "dataset_id", "dataset_name", "dataset_sha256", "dataset_version", "error", "eval_report", "finished_at", "id", "last_interruption", "latest_metric", "local_workspace", "max_attempts", "max_cost_usd", "min_gpu_memory_gb", "name", "phase", "phase_since", "price_per_million_tokens", "project_id", "queue_message", "queue_position", "recipe_kind", "resolved_config", "status", "tokens_processed", "total_steps", "updated_at", "warnings", "workers_online", "workspace_id"}),
    "RunCounts": frozenset({"by_status", "total"}),
    "RunEventsPage": frozenset({"data", "next_cursor", "run_id", "status", "tail_cursor"}),
    "RunExample": frozenset({"decision", "embedding", "fold", "id", "messages", "record_id", "router", "session_id", "truncated"}),
    "RunExamplesPage": frozenset({"available", "data", "next_cursor", "run_id", "total"}),
    "RunInterruption": frozenset({"at", "attempt", "message", "reason", "resume_step", "step"}),
    "RunProject": frozenset({"project"}),
    "SampleChunk": frozenset({"delta_logprobs", "delta_text", "delta_tokens", "done", "index"}),
    "SampleContinuation": frozenset({"messages", "preserve_thinking", "reasoning_effort", "thinking", "tokens", "tools"}),
    "SampleRequest": frozenset({"max_tokens", "num_samples", "prompt_logprobs", "prompts", "seed", "seq", "stop", "stream", "temperature", "top_k", "top_logprobs", "top_p", "weights"}),
    "SampleResult": frozenset({"results", "type"}),
    "SampledAssistantMessage": frozenset({"content", "reasoning_content", "role", "tool_calls"}),
    "SaveStateRequest": frozenset({"metadata", "name", "seq", "ttl_s"}),
    "SaveStateResult": frozenset({"checkpoint", "type"}),
    "ScoreDatasetRequest": frozenset({"limit", "name", "rubric", "version"}),
    "SimpoLoss": frozenset({"beta", "gamma", "scale", "type"}),
    "Snapshot": frozenset({"created_at", "last_sample_at", "released_at", "seq", "status", "step", "trainer_id"}),
    "SnapshotRequest": frozenset({"seq"}),
    "SnapshotResult": frozenset({"snapshot", "type"}),
    "SnapshotSampleRequest": frozenset({"deadline_s", "max_tokens", "num_samples", "prompt_logprobs", "prompts", "request_key", "seed", "stop", "stream", "temperature", "top_k", "top_logprobs", "top_p"}),
    "Source": frozenset({"consecutive_failures", "created_at", "dataset", "id", "last_error", "last_error_at", "last_sync", "last_synced_at", "max_records_per_day", "max_records_per_sync", "next_sync_at", "paused_reason", "pending_full", "pending_records", "provider", "reconciliation_seconds", "records_today", "sample_rate", "schedule", "status", "updated_at", "version_interval", "workspace_id"}),
    "SourceManifest": frozenset({"files", "key", "upload_id"}),
    "SourceManifestFile": frozenset({"key", "upload_id"}),
    "SourcePageRequest": frozenset({"attempt", "cursor", "worker_id"}),
    "SourcePageResponse": frozenset({"cursor", "has_more", "records"}),
    "SourceProvider": frozenset({"filters", "integration", "kind", "project"}),
    "SourceRecordsRequest": frozenset({"attempt", "cursor", "ids", "metadata_only", "replay_version", "version", "worker_id"}),
    "SourceRecordsResponse": frozenset({"cursor", "records"}),
    "SourceSync": frozenset({"created_at", "dataset_version", "error", "finished_at", "full", "import_id", "status", "sync"}),
    "SourceSyncInvocation": frozenset({"disposition", "retry_after_seconds"}),
    "SourceSyncStats": frozenset({"capped_rows", "deferred_rows", "error_count", "fetched_scores", "fetched_traces", "filtered_rows", "from", "has_more", "new_rows", "reconciled_from", "sampled_out_rows", "to", "updated_rows"}),
    "SplitSpec": frozenset({"eval_fraction", "seed", "strategy"}),
    "StableReinforceLoss": frozenset({"clip_high", "clip_low", "kl_coef", "scale", "type"}),
    "SyncSourceRequest": frozenset({"from", "full", "manifest", "replay", "to"}),
    "Tensor": frozenset({"b64", "dtype"}),
    "TopLogprob": frozenset({"logprob", "token_id"}),
    "TrainableModel": frozenset({"adapters", "calibrated_lrs", "default_for", "default_pooling", "family", "hf_repo", "id", "max_context_tokens", "min_gpu_memory_gb", "modalities", "price_per_million_tokens_usd", "recipes", "template_revision"}),
    "Trainer": frozenset({"adapter", "calibrated_lrs", "checkpoint_ttl_s", "closed_at", "closing", "console_url", "created_at", "error", "from_artifact", "from_checkpoint", "id", "idle_timeout_s", "last_checkpoint", "logged_metrics", "max_cost_usd", "max_seq_len", "max_snapshots", "modalities", "mode", "model", "name", "next_seq", "pending_ops", "price_per_million_tokens", "project_id", "queue_message", "reserved_cost_usd", "sample_queue", "snapshot_ttl_s", "status", "step", "stop_token_ids", "task", "template_revision", "tokenizer", "total_steps", "usage", "utilization"}),
    "TrainerAdapter": frozenset({"alpha", "kind", "rank", "train_multimodal_projector"}),
    "TrainerCheckpointRequest": frozenset({"attempt", "metadata", "name", "reason", "seq", "step", "ttl_s", "upload_id", "worker_id"}),
    "TrainerCheckpointResponse": frozenset({"checkpoint_id", "expires_at", "metadata", "step"}),
    "TrainerEndpointTokenResponse": frozenset({"anthropic_base_url", "expires_at", "openai_base_url", "snapshot_seq", "token", "trainer_id"}),
    "TrainerEvalCallCounts": frozenset({"judge_error", "judge_errors", "judge_ok", "model_error", "model_errors", "model_ok"}),
    "TrainerEvalErrorCounts": frozenset({"capacity_unavailable", "malformed", "rate_limited", "rejected", "server_error", "timeout", "unreachable"}),
    "TrainerEvalOutput": frozenset({"completion_tokens", "error", "expected_output", "input", "judge_tokens", "model", "output", "prompt_tokens", "record", "sample_index", "scores", "task_id", "task_index", "trajectory"}),
    "TrainerEvalOutputForScoring": frozenset({"error", "expected_output", "id", "input", "model", "output", "record", "sample_index", "scores", "task_id", "task_index", "trajectory"}),
    "TrainerEvalScoreInput": frozenset({"error", "judge_tokens", "output_id", "scores"}),
    "TrainerExportRequest": frozenset({"name", "seq"}),
    "TrainerHeartbeatRequest": frozenset({"attempt", "lease_seconds", "stats", "worker_id"}),
    "TrainerHeartbeatResponse": frozenset({"lease_expires_at", "should_stop", "status", "stop_reason"}),
    "TrainerJob": frozenset({"artifact_import", "attempt", "base", "dataset", "dataset_job", "eval", "id", "import", "kind", "lease_expires_at", "lease_seconds", "loggers", "max_cost_usd", "price_per_million_tokens", "resume", "run", "traceparent", "trainer"}),
    "TrainerListEvalOutputsRequest": frozenset({"attempt", "cursor", "limit", "worker_id"}),
    "TrainerListEvalOutputsResponse": frozenset({"data", "next_cursor"}),
    "TrainerLossMetrics": frozenset({"chosen_reward_mean", "clip_fraction", "entropy", "kl_ref", "kl_sample_train", "kl_sample_train_v2", "margin_mean", "or_loss_mean", "preference_accuracy", "ratio_max", "ratio_mean", "ref_diff_max", "rejected_reward_mean", "sample_train_max_diff", "sft_loss_mean", "token_accuracy", "tokens", "trained_tokens", "truncated"}),
    "TrainerMetricPoint": frozenset({"metrics", "step", "timestamp"}),
    "TrainerNextOpRequest": frozenset({"after_seq", "attempt", "wait_s", "worker_id"}),
    "TrainerNextOpResponse": frozenset({"close", "op", "samples", "snapshots"}),
    "TrainerOp": frozenset({"compute_ms", "created_at", "error", "finished_at", "id", "lane", "request_key", "result", "result_url", "seq", "snapshot_seq", "started_at", "status", "trainer_id", "type", "usage"}),
    "TrainerOpChunksRequest": frozenset({"attempt", "chunks", "start_seq", "worker_id"}),
    "TrainerOpChunksResponse": frozenset({"accepted"}),
    "TrainerOpError": frozenset({"code", "message"}),
    "TrainerOpResultRequest": frozenset({"attempt", "checkpoint_id", "compute_ms", "error", "manifest", "prompt_tokens", "result", "sampled_tokens", "status", "step", "tokens", "upload_id", "worker_id"}),
    "TrainerOpResultResponse": frozenset({"accepted"}),
    "TrainerParkRequest": frozenset({"attempt", "checkpoint_id", "draining", "worker_id"}),
    "TrainerParkResponse": frozenset({"parked"}),
    "TrainerReadyRequest": frozenset({"attempt", "max_seq_len", "stop_token_ids", "template_revision", "tokenizer_repo", "tokenizer_revision", "worker_id"}),
    "TrainerRenderRequest": frozenset({"data", "seq"}),
    "TrainerSample": frozenset({"finish_reason", "logprobs", "message", "parsed", "text", "tokens", "top_logprobs"}),
    "TrainerSampleClaimRequest": frozenset({"attempt", "gather_ms", "max_tokens", "worker_id"}),
    "TrainerSampleClaimResponse": frozenset({"ops"}),
    "TrainerSampleResultRequest": frozenset({"attempt", "compute_ms", "error", "prompt_tokens", "result", "sampled_tokens", "status", "tokens", "worker_id"}),
    "TrainerSessionSegment": frozenset({"media", "sampling_logprobs", "tokens", "turn_ids", "weights"}),
    "TrainerSessionTrajectory": frozenset({"finish_reason", "messages", "metrics", "policy", "rollout_id", "sampling", "segments", "session_id", "tools", "turns", "usage"}),
    "TrainerSessionsResponse": frozenset({"data"}),
    "TrainerUploadRequest": frozenset({"attempt", "kind", "sha256", "size_bytes", "worker_id"}),
    "TrainerUsage": frozenset({"cost_usd", "prompt_tokens", "sampled_tokens", "tokens"}),
    "TrainerWorkerOp": frozenset({"adapter_format", "adapter_key", "adapter_url", "id", "media_urls", "request", "request_url", "seq", "type"}),
    "TrainerWorkerSampleOp": frozenset({"id", "media_urls", "request", "request_url", "snapshot_seq"}),
    "TrainerWorkerStats": frozenset({"gpu_memory_used_bytes", "gpu_utilization", "phase", "tokens_per_second"}),
    "TrainingInputRequest": frozenset({"commit", "sha256"}),
    "TrainingInputResult": frozenset({"dataset", "upload_required"}),
    "TrajectoryInput": frozenset({"features", "media", "messages", "payload", "tools"}),
    "TrajectoryOutput": frozenset({"payload", "turns"}),
    "UpdateCheckpointRequest": frozenset({"metadata", "ttl_s"}),
    "UpdateIntegrationRequest": frozenset({"credentials", "host"}),
    "UpdateSourceRequest": frozenset({"filters", "max_records_per_day", "max_records_per_sync", "sample_rate", "schedule", "version_interval"}),
    "UploadMediaRequest": frozenset({"data", "kind", "mime"}),
    "UploadTicket": frozenset({"expires_at", "headers", "method", "upload_id", "url"}),
    "UsageGroup": frozenset({"cost_usd", "key", "records", "tokens"}),
    "UsageKindTotal": frozenset({"cost_usd", "kind", "records", "tokens"}),
    "UsageRecord": frozenset({"attempt", "billed_by", "cost_usd", "created_at", "id", "idempotency_key", "kind", "price_version", "prompt_tokens", "ref_id", "ref_name", "run_id", "sampled_tokens", "tokens", "tokens_from", "tokens_through"}),
    "UsageRefTotal": frozenset({"cost_usd", "id", "kind", "name", "tokens"}),
    "UsageSummary": frozenset({"by_kind", "cost_usd", "from", "group_by", "groups", "records", "sampled_tokens", "to", "tokens", "top_evals", "top_runs"}),
    "WaitTrainerOpsRequest": frozenset({"ids", "wait_s"}),
    "WarningEvent": frozenset({"attempt", "message", "run_id", "seq", "step", "timestamp", "type"}),
    "WhoamiResponse": frozenset({"auth_kind", "console_url", "deployment_mode", "device_checkpoint_upload", "device_model_upload", "execution_identity", "workspace_id", "workspace_name"}),
    "WorkerList": frozenset({"data"}),
    "WorkerRegistration": frozenset({"name", "token_sha256"}),
}
"""Property names of every object schema (for client-side typo checks)."""

SCHEMA_ENUMS: dict[str, tuple[Any, ...]] = {
    "ApiKeyScope": ("admin", "datasets:read", "datasets:write", "runs:read", "runs:write", "artifacts:read", "artifacts:write", "artifacts:pin", "integrations:read", "integrations:write", "sources:read", "sources:write", "deployments:write", "feedback:write", "env:serve",),
    "ArtifactFormat": ("peft_lora", "merged_safetensors", "prefix_kv", "cartridge", "encoder_safetensors", "router_bundle", "decision_bundle", "reward_bundle", "reference",),
    "ArtifactImportStatus": ("queued", "running", "completed", "failed",),
    "CheckpointFormat": ("peft_lora", "merged_safetensors", "prefix_kv", "cartridge", "encoder_safetensors", "router_bundle", "decision_bundle", "reward_bundle", "reference", "trainer_state",),
    "DatasetExportFormat": ("jsonl", "parquet",),
    "DeploymentMode": ("cloud", "self-hosted",),
    "EnvironmentFormat": ("harbor", "sandbox",),
    "EvalGateRule": ("significant", "delta",),
    "EvalMode": ("eval", "score", "env",),
    "EvalStatus": ("queued", "running", "awaiting_outputs", "awaiting_scores", "completed", "failed", "cancelled",),
    "ImportStatus": ("queued", "running", "completed", "failed",),
    "ImportableArtifactFormat": ("peft_lora", "merged_safetensors", "cartridge", "encoder_safetensors", "router_bundle", "decision_bundle", "reward_bundle",),
    "IntegrationProvider": ("langfuse", "langsmith", "braintrust", "posthog", "huggingface", "wandb", "mlflow",),
    "IntegrationStatus": ("pending", "active", "failing",),
    "InterruptionReason": ("lease_lost", "compute_reclaimed", "worker_error", "oom",),
    "JobKind": ("train", "import", "eval", "trainer", "dataset",),
    "MediaKind": ("image", "audio",),
    "MediaMime": ("image/png", "image/jpeg", "image/webp", "audio/wav",),
    "Modality": ("text", "image", "audio",),
    "OptimStepObjective": ("sft", "rl", "dpo",),
    "PushDatasetFormat": ("jsonl", "jsonl.gz",),
    "ReasoningEffort": ("low", "medium", "xhigh",),
    "RecipeKind": ("sft", "dpo", "router", "decision", "cartridge", "embedding", "distill", "reward", "grpo", "rl", "trainer",),
    "RunPhase": ("queued", "waiting_for_compute", "starting", "loading_model", "training", "evaluating", "checkpointing", "uploading", "completing", "stopping",),
    "RunStatus": ("queued", "running", "completed", "failed", "cancelled", "stopped_budget", "stopped_balance",),
    "SnapshotStatus": ("pending", "live", "released",),
    "TrainerMode": ("train", "sample",),
    "TrainerOpLane": ("train", "sample",),
    "TrainerOpStatus": ("queued", "running", "done", "failed",),
    "TrainerOpType": ("forward_backward", "forward", "optim_step", "sample", "save_state", "export", "render", "snapshot",),
    "TrainerStatus": ("queued", "loading", "ready", "parked", "closed", "failed",),
    "TrainerTask": ("language", "embedding",),
    "UsageGroupBy": ("day", "week", "month", "model", "recipe", "kind",),
    "UsageKind": ("training", "trainer", "eval", "scoring", "labeling", "teacher",),
}
"""Allowed values of every enum schema."""

OPERATIONS: dict[str, tuple[str, str]] = {
    "cancel_eval": ("POST", "/v1/evals/{id}/cancel"),
    "cancel_run": ("POST", "/v1/runs/{id}/cancel"),
    "clear_trainer_sessions": ("DELETE", "/v1/trainers/{id}/sessions"),
    "close_trainer": ("POST", "/v1/trainers/{id}/close"),
    "complete_eval": ("POST", "/v1/evals/{id}/complete"),
    "count_runs": ("GET", "/v1/runs/counts"),
    "create_api_key": ("POST", "/v1/keys"),
    "create_artifact_import": ("POST", "/v1/artifact-imports"),
    "create_dataset": ("POST", "/v1/datasets"),
    "create_dataset_export": ("POST", "/v1/datasets/{name}/exports"),
    "create_dataset_import": ("POST", "/v1/datasets/{name}/imports"),
    "create_dataset_source": ("POST", "/v1/datasets/{name}/sources"),
    "create_deployment_playground_credential": ("POST", "/v1/deployments/playground-credential"),
    "create_environment": ("POST", "/v1/environments"),
    "create_eval": ("POST", "/v1/evals"),
    "create_integration": ("POST", "/v1/integrations"),
    "create_project": ("POST", "/v1/projects"),
    "create_run": ("POST", "/v1/runs"),
    "create_trainer": ("POST", "/v1/trainers"),
    "create_trainer_endpoint_token": ("POST", "/v1/trainers/{id}/endpoint-tokens"),
    "create_upload": ("POST", "/v1/uploads"),
    "create_worker_run": ("POST", "/v1/workers/{id}/runs"),
    "delete_dataset": ("DELETE", "/v1/datasets/{name}"),
    "delete_environment": ("DELETE", "/v1/environments/{id}"),
    "delete_integration": ("DELETE", "/v1/integrations/{name}"),
    "delete_source": ("DELETE", "/v1/sources/{id}"),
    "delete_trainer_session": ("DELETE", "/v1/trainers/{id}/sessions/{session_id}"),
    "download_artifact": ("GET", "/v1/artifacts/{id}/download"),
    "download_device_checkpoint": ("GET", "/v1/device-checkpoints/{id}/download"),
    "filter_dataset": ("POST", "/v1/datasets/{name}/filter"),
    "get_api_key": ("GET", "/v1/keys/{id}"),
    "get_artifact": ("GET", "/v1/artifacts/{id}"),
    "get_artifact_download_url": ("GET", "/v1/artifacts/{id}/download-url"),
    "get_artifact_import": ("GET", "/v1/artifact-imports/{id}"),
    "get_checkpoint": ("GET", "/v1/checkpoints/{id}"),
    "get_dataset": ("GET", "/v1/datasets/{name}"),
    "get_dataset_export": ("GET", "/v1/datasets/{name}/exports/{id}"),
    "get_deployed_model": ("GET", "/v1/deployments/models/{model}"),
    "get_deployed_model_version": ("GET", "/v1/deployments/models/{model}/versions/{version}"),
    "get_deployment_identity": ("GET", "/v1/deployments/identity"),
    "get_environment": ("GET", "/v1/environments/{id}"),
    "get_eval": ("GET", "/v1/evals/{id}"),
    "get_import": ("GET", "/v1/imports/{id}"),
    "get_integration": ("GET", "/v1/integrations/{name}"),
    "get_media": ("GET", "/v1/media/{id}"),
    "get_run": ("GET", "/v1/runs/{id}"),
    "get_source": ("GET", "/v1/sources/{id}"),
    "get_trainer": ("GET", "/v1/trainers/{id}"),
    "get_trainer_op": ("GET", "/v1/trainers/{id}/ops/{op_id}"),
    "get_trainer_session_trajectories": ("GET", "/v1/trainers/{id}/sessions/{session_id}/trajectories"),
    "get_usage_summary": ("GET", "/v1/usage/summary"),
    "list_api_keys": ("GET", "/v1/keys"),
    "list_artifact_imports": ("GET", "/v1/artifact-imports"),
    "list_artifacts": ("GET", "/v1/artifacts"),
    "list_base_models": ("GET", "/v1/base-models"),
    "list_dataset_records": ("GET", "/v1/datasets/{name}/records"),
    "list_dataset_versions": ("GET", "/v1/datasets/{name}/versions"),
    "list_datasets": ("GET", "/v1/datasets"),
    "list_environments": ("GET", "/v1/environments"),
    "list_eval_failures": ("GET", "/v1/evals/{id}/failures"),
    "list_eval_outputs": ("GET", "/v1/evals/{id}/outputs"),
    "list_eval_results": ("GET", "/v1/evals/{id}/results"),
    "list_evals": ("GET", "/v1/evals"),
    "list_imports": ("GET", "/v1/imports"),
    "list_integrations": ("GET", "/v1/integrations"),
    "list_projects": ("GET", "/v1/projects"),
    "list_run_checkpoints": ("GET", "/v1/runs/{id}/checkpoints"),
    "list_run_events": ("GET", "/v1/runs/{id}/events"),
    "list_run_examples": ("GET", "/v1/runs/{id}/examples"),
    "list_run_metrics": ("GET", "/v1/runs/{id}/metrics"),
    "list_runs": ("GET", "/v1/runs"),
    "list_sources": ("GET", "/v1/sources"),
    "list_trainer_ops": ("GET", "/v1/trainers/{id}/ops"),
    "list_trainer_session_trajectories": ("GET", "/v1/trainers/{id}/sessions"),
    "list_trainer_snapshots": ("GET", "/v1/trainers/{id}/snapshots"),
    "list_trainers": ("GET", "/v1/trainers"),
    "list_usage": ("GET", "/v1/usage"),
    "list_workers": ("GET", "/v1/workers"),
    "log_trainer_metrics": ("POST", "/v1/trainers/{id}/metrics"),
    "move_run_to_project": ("PUT", "/v1/run-projects/{id}"),
    "plan_eval": ("POST", "/v1/evals/plan"),
    "plan_run": ("POST", "/v1/runs/plan"),
    "post_eval_outputs": ("POST", "/v1/evals/{id}/outputs"),
    "post_eval_scores": ("POST", "/v1/evals/{id}/scores"),
    "promote_checkpoint": ("POST", "/v1/checkpoints/{id}/promote"),
    "promote_deployed_model_version": ("PUT", "/v1/deployments/models/{model}/production"),
    "publish_deployed_model_version": ("POST", "/v1/deployments/models/{model}/versions"),
    "push_dataset_records": ("POST", "/v1/datasets/{name}/records"),
    "register_worker": ("POST", "/v1/workers"),
    "release_trainer_snapshot": ("DELETE", "/v1/trainers/{id}/snapshots/{seq}"),
    "render_dataset": ("POST", "/v1/datasets/{name}/render"),
    "report_device_run": ("POST", "/v1/device-runs"),
    "resume_run": ("POST", "/v1/runs/{id}/resume"),
    "revoke_api_key": ("DELETE", "/v1/keys/{id}"),
    "revoke_worker": ("DELETE", "/v1/workers/{id}"),
    "sample_trainer_snapshot": ("POST", "/v1/trainers/{id}/snapshots/{seq}/sample"),
    "save_device_checkpoint": ("POST", "/v1/device-runs/checkpoint"),
    "save_device_model": ("POST", "/v1/device-runs/model"),
    "score_dataset": ("POST", "/v1/datasets/{name}/score"),
    "stage_training_input": ("POST", "/v1/training-inputs"),
    "stream_trainer_op": ("GET", "/v1/trainers/{id}/ops/{op_id}/stream"),
    "sync_source": ("POST", "/v1/sources/{id}/sync"),
    "test_integration": ("POST", "/v1/integrations/{name}/test"),
    "trainer_export": ("POST", "/v1/trainers/{id}/export"),
    "trainer_forward": ("POST", "/v1/trainers/{id}/forward"),
    "trainer_forward_backward": ("POST", "/v1/trainers/{id}/forward_backward"),
    "trainer_optim_step": ("POST", "/v1/trainers/{id}/optim_step"),
    "trainer_render": ("POST", "/v1/trainers/{id}/render"),
    "trainer_sample": ("POST", "/v1/trainers/{id}/sample"),
    "trainer_save_state": ("POST", "/v1/trainers/{id}/save_state"),
    "trainer_snapshot": ("POST", "/v1/trainers/{id}/snapshot"),
    "update_checkpoint": ("PATCH", "/v1/checkpoints/{id}"),
    "update_integration": ("PATCH", "/v1/integrations/{name}"),
    "update_source": ("PATCH", "/v1/sources/{id}"),
    "upload_media": ("POST", "/v1/media"),
    "wait_trainer_ops": ("POST", "/v1/trainers/{id}/ops/wait"),
    "whoami": ("GET", "/v1/whoami"),
}
"""Public operationId (snake_case) -> (HTTP method, path template)."""

# Page-size maxima from spec/openapi.yaml (the server clamps larger values).
LIST_API_KEYS_LIMIT_MAX = 200
LIST_ARTIFACT_IMPORTS_LIMIT_MAX = 200
LIST_ARTIFACTS_LIMIT_MAX = 200
LIST_DATASET_RECORDS_LIMIT_MAX = 1000
LIST_DATASET_VERSIONS_LIMIT_MAX = 200
LIST_DATASETS_LIMIT_MAX = 200
LIST_ENVIRONMENTS_LIMIT_MAX = 200
LIST_EVAL_FAILURES_LIMIT_MAX = 200
LIST_EVAL_OUTPUTS_LIMIT_MAX = 200
LIST_EVAL_RESULTS_LIMIT_MAX = 200
LIST_EVALS_LIMIT_MAX = 200
LIST_IMPORTS_LIMIT_MAX = 200
LIST_INTEGRATIONS_LIMIT_MAX = 200
LIST_RUN_CHECKPOINTS_LIMIT_MAX = 200
LIST_RUN_EVENTS_LIMIT_MAX = 5000
LIST_RUN_EXAMPLES_LIMIT_MAX = 500
LIST_RUN_METRICS_LIMIT_MAX = 5000
LIST_RUN_METRICS_MAX_POINTS_MAX = 5000
LIST_RUNS_LIMIT_MAX = 200
LIST_SOURCES_LIMIT_MAX = 200
LIST_TRAINER_OPS_LIMIT_MAX = 200
LIST_TRAINERS_LIMIT_MAX = 200
LIST_USAGE_LIMIT_MAX = 200


class GeneratedApiClient:
    """Wire client: one method per public operation in spec/openapi.yaml."""

    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def cancel_eval(self, id: str, *, idempotency_key: str | None = None, timeout: float | None = None) -> EvalRun:
        """Cancel a queued, running, awaiting_outputs or awaiting_scores evaluation."""
        return cast("EvalRun", self._t.request("POST", f"/v1/evals/{quote_path_param(id, 'id')}/cancel", headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def cancel_run(self, id: str, *, idempotency_key: str | None = None, timeout: float | None = None) -> Run:
        """Cancel a training run (a running attempt is stopped and billed)."""
        return cast("Run", self._t.request("POST", f"/v1/runs/{quote_path_param(id, 'id')}/cancel", headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def clear_trainer_sessions(self, id: str, *, session: str | None = None, timeout: float | None = None) -> ClearTrainerSessionsResponse:
        """Clear recorded trajectories for all sessions (or one ?session=...) on a trainer."""
        return cast("ClearTrainerSessionsResponse", self._t.request("DELETE", f"/v1/trainers/{quote_path_param(id, 'id')}/sessions", query={"session": session}, timeout=timeout))

    def close_trainer(self, id: str, body: CloseTrainerRequest | Mapping[str, Any] | None = None, *, idempotency_key: str | None = None, timeout: float | None = None) -> Trainer:
        """Close a trainer: run the ops already submitted (or fail them with abort), save the final state, release the GPU."""
        return cast("Trainer", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/close", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def complete_eval(self, id: str, body: CompleteEvalRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> EvalRun:
        """Finalize an env-mode eval once all expected outputs are posted (or queue it for judge scoring)."""
        return cast("EvalRun", self._t.request("POST", f"/v1/evals/{quote_path_param(id, 'id')}/complete", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def count_runs(self, *, q: str | None = None, timeout: float | None = None) -> RunCounts:
        """Count the workspace's runs per status."""
        return cast("RunCounts", self._t.request("GET", "/v1/runs/counts", query={"q": q}, timeout=timeout))

    def create_api_key(self, body: CreateApiKeyRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> CreatedApiKey:
        """Create a workspace API key (trainer worker keys are platform config, not keys)."""
        return cast("CreatedApiKey", self._t.request("POST", "/v1/keys", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_artifact_import(self, body: CreateArtifactImportRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> ArtifactImport:
        """Register uploaded files or a Hugging Face repo as an artifact (async import job)."""
        return cast("ArtifactImport", self._t.request("POST", "/v1/artifact-imports", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_dataset(self, body: CreateDatasetRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Dataset:
        """Create an empty dataset."""
        return cast("Dataset", self._t.request("POST", "/v1/datasets", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_dataset_export(self, name: str, body: CreateDatasetExportRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> DatasetExport:
        """Export a dataset version as downloadable files."""
        return cast("DatasetExport", self._t.request("POST", f"/v1/datasets/{quote_path_param(name, 'name')}/exports", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_dataset_import(self, name: str, body: CreateImportRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> ImportJob:
        """Import an uploaded file or a Hugging Face dataset into a dataset (async job)."""
        return cast("ImportJob", self._t.request("POST", f"/v1/datasets/{quote_path_param(name, 'name')}/imports", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_dataset_source(self, name: str, body: CreateSourceRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Source:
        """Connect an observability provider to a dataset."""
        return cast("Source", self._t.request("POST", f"/v1/datasets/{quote_path_param(name, 'name')}/sources", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_deployment_playground_credential(self, *, idempotency_key: str | None = None, timeout: float | None = None) -> DeploymentPlaygroundCredential:
        """Create a one-hour inference key for the CLI deploy playground."""
        return cast("DeploymentPlaygroundCredential", self._t.request("POST", "/v1/deployments/playground-credential", headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_environment(self, body: CreateEnvironmentRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Environment:
        """Register a versioned Harbor or sandbox environment bundle."""
        return cast("Environment", self._t.request("POST", "/v1/environments", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_eval(self, body: PlanEvalRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> EvalRun:
        """Queue an evaluation across models on a pinned dataset version (executed by the server)."""
        return cast("EvalRun", self._t.request("POST", "/v1/evals", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_integration(self, body: CreateIntegrationRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Integration:
        """Connect a provider (credentials are write-only)."""
        return cast("Integration", self._t.request("POST", "/v1/integrations", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_project(self, body: CreateProjectRequest | Mapping[str, Any], *, timeout: float | None = None) -> Project:
        """Create a project with a slug unique within this workspace."""
        return cast("Project", self._t.request("POST", "/v1/projects", json_body=body, timeout=timeout))

    def create_run(self, body: PlanRunRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Run:
        """Create and enqueue a training run (pins the dataset version)."""
        return cast("Run", self._t.request("POST", "/v1/runs", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_trainer(self, body: CreateTrainerRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Trainer:
        """Start an interactive language model or embedding trainer."""
        return cast("Trainer", self._t.request("POST", "/v1/trainers", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_trainer_endpoint_token(self, id: str, body: CreateTrainerEndpointTokenRequest | Mapping[str, Any] | None = None, *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerEndpointTokenResponse:
        """Mint a short-lived token scoped strictly to OpenAI/Anthropic sampling on this trainer."""
        return cast("TrainerEndpointTokenResponse", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/endpoint-tokens", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def create_upload(self, body: CreateUploadRequest | Mapping[str, Any], *, x_grad_device_checkpoint: Literal['1'] | None = None, idempotency_key: str | None = None, timeout: float | None = None) -> UploadTicket:
        """Get an upload URL for a file to import (PUT the bytes, then create a dataset import, artifact import, or environment)."""
        return cast("UploadTicket", self._t.request("POST", "/v1/uploads", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key(), **({"X-Grad-Device-Checkpoint": x_grad_device_checkpoint} if x_grad_device_checkpoint is not None else {})}, timeout=timeout))

    def create_worker_run(self, id: str, body: PlanRunRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Run:
        """Enqueue a catalog SFT run on your registered machine. No managed training charges or automatic fallback.."""
        return cast("Run", self._t.request("POST", f"/v1/workers/{quote_path_param(id, 'id')}/runs", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def delete_dataset(self, name: str, *, timeout: float | None = None) -> Any:
        """Delete a dataset and its versions, preserving finished run and evaluation history (409 while in use)."""
        return self._t.request("DELETE", f"/v1/datasets/{quote_path_param(name, 'name')}", timeout=timeout)

    def delete_environment(self, id: str, *, timeout: float | None = None) -> DeleteEnvironmentResponse:
        """Soft-delete a registered environment."""
        return cast("DeleteEnvironmentResponse", self._t.request("DELETE", f"/v1/environments/{quote_path_param(id, 'id')}", timeout=timeout))

    def delete_integration(self, name: str, *, timeout: float | None = None) -> Any:
        """Delete an integration (409 integration_in_use, with `used_by`, while anything uses it)."""
        return self._t.request("DELETE", f"/v1/integrations/{quote_path_param(name, 'name')}", timeout=timeout)

    def delete_source(self, id: str, *, timeout: float | None = None) -> Any:
        """Remove a source (its dataset and versions stay)."""
        return self._t.request("DELETE", f"/v1/sources/{quote_path_param(id, 'id')}", timeout=timeout)

    def delete_trainer_session(self, id: str, session_id: str, *, timeout: float | None = None) -> ClearTrainerSessionsResponse:
        """Clear recorded trajectories for one trainer session."""
        return cast("ClearTrainerSessionsResponse", self._t.request("DELETE", f"/v1/trainers/{quote_path_param(id, 'id')}/sessions/{quote_path_param(session_id, 'session_id')}", timeout=timeout))

    def download_artifact(self, id: str, *, timeout: float | None = None) -> Response:
        """Download an artifact bundle (.grad.tar.gz); verify X-Artifact-Sha256 (streams `application/octet-stream`; read or close the response)."""
        return self._t.stream("GET", f"/v1/artifacts/{quote_path_param(id, 'id')}/download", accept="application/octet-stream", timeout=timeout)

    def download_device_checkpoint(self, id: str, *, timeout: float | None = None) -> Response:
        """Download your own local recovery state. Verify X-Artifact-Sha256. (streams `application/octet-stream`; read or close the response)."""
        return self._t.stream("GET", f"/v1/device-checkpoints/{quote_path_param(id, 'id')}/download", accept="application/octet-stream", timeout=timeout)

    def filter_dataset(self, name: str, body: FilterDatasetRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Dataset:
        """Save a filtered view of a dataset version."""
        return cast("Dataset", self._t.request("POST", f"/v1/datasets/{quote_path_param(name, 'name')}/filter", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def get_api_key(self, id: str, *, timeout: float | None = None) -> ApiKey:
        """Get a workspace API key by id (metadata only)."""
        return cast("ApiKey", self._t.request("GET", f"/v1/keys/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_artifact(self, id: str, *, timeout: float | None = None) -> Artifact:
        """Get an artifact by id or name@latest."""
        return cast("Artifact", self._t.request("GET", f"/v1/artifacts/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_artifact_download_url(self, id: str, *, timeout: float | None = None) -> ArtifactDownloadUrl:
        """A short-lived presigned URL of an artifact bundle (browsers download straight from storage)."""
        return cast("ArtifactDownloadUrl", self._t.request("GET", f"/v1/artifacts/{quote_path_param(id, 'id')}/download-url", timeout=timeout))

    def get_artifact_import(self, id: str, *, timeout: float | None = None) -> ArtifactImport:
        """Get an artifact import."""
        return cast("ArtifactImport", self._t.request("GET", f"/v1/artifact-imports/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_checkpoint(self, id: str, *, timeout: float | None = None) -> Checkpoint:
        """Get an active checkpoint by id."""
        return cast("Checkpoint", self._t.request("GET", f"/v1/checkpoints/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_dataset(self, name: str, *, timeout: float | None = None) -> Dataset:
        """Get a dataset by name."""
        return cast("Dataset", self._t.request("GET", f"/v1/datasets/{quote_path_param(name, 'name')}", timeout=timeout))

    def get_dataset_export(self, name: str, id: str, *, timeout: float | None = None) -> DatasetExport:
        """An export's status and, once completed, its files."""
        return cast("DatasetExport", self._t.request("GET", f"/v1/datasets/{quote_path_param(name, 'name')}/exports/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_deployed_model(self, model: str, *, timeout: float | None = None) -> DeployedModel:
        """Get a served model."""
        return cast("DeployedModel", self._t.request("GET", f"/v1/deployments/models/{quote_path_param(model, 'model')}", timeout=timeout))

    def get_deployed_model_version(self, model: str, version: str, *, timeout: float | None = None) -> DeployedModelVersion:
        """Get a version of a served model."""
        return cast("DeployedModelVersion", self._t.request("GET", f"/v1/deployments/models/{quote_path_param(model, 'model')}/versions/{quote_path_param(version, 'version')}", timeout=timeout))

    def get_deployment_identity(self, *, timeout: float | None = None) -> DeploymentIdentity:
        """Identify the signed-in user's Cloud workspace and organization."""
        return cast("DeploymentIdentity", self._t.request("GET", "/v1/deployments/identity", timeout=timeout))

    def get_environment(self, id: str, *, include_bundle_url: bool | None = None, timeout: float | None = None) -> Environment:
        """Get an environment by id (`env_...`) or `name@version` / `name@latest`."""
        return cast("Environment", self._t.request("GET", f"/v1/environments/{quote_path_param(id, 'id')}", query={"include_bundle_url": include_bundle_url}, timeout=timeout))

    def get_eval(self, id: str, *, timeout: float | None = None) -> EvalRun:
        """Get an evaluation run by ID."""
        return cast("EvalRun", self._t.request("GET", f"/v1/evals/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_import(self, id: str, *, timeout: float | None = None) -> ImportJob:
        """Get a dataset import job."""
        return cast("ImportJob", self._t.request("GET", f"/v1/imports/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_integration(self, name: str, *, timeout: float | None = None) -> Integration:
        """Get an integration (never its credentials)."""
        return cast("Integration", self._t.request("GET", f"/v1/integrations/{quote_path_param(name, 'name')}", timeout=timeout))

    def get_media(self, id: str, *, timeout: float | None = None) -> MediaObject:
        """Get metadata for an uploaded media blob."""
        return cast("MediaObject", self._t.request("GET", f"/v1/media/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_run(self, id: str, *, timeout: float | None = None) -> Run:
        """Get a training run."""
        return cast("Run", self._t.request("GET", f"/v1/runs/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_source(self, id: str, *, timeout: float | None = None) -> Source:
        """Get a source and its latest sync."""
        return cast("Source", self._t.request("GET", f"/v1/sources/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_trainer(self, id: str, *, timeout: float | None = None) -> Trainer:
        """Get a trainer."""
        return cast("Trainer", self._t.request("GET", f"/v1/trainers/{quote_path_param(id, 'id')}", timeout=timeout))

    def get_trainer_op(self, id: str, op_id: str, *, wait: float | None = None, timeout: float | None = None) -> TrainerOp:
        """Get an op; with wait, long-poll until it finishes."""
        return cast("TrainerOp", self._t.request("GET", f"/v1/trainers/{quote_path_param(id, 'id')}/ops/{quote_path_param(op_id, 'op_id')}", query={"wait": wait}, timeout=timeout))

    def get_trainer_session_trajectories(self, id: str, session_id: str, *, timeout: float | None = None) -> TrainerSessionsResponse:
        """Get recorded token-aligned trajectories for one trainer session."""
        return cast("TrainerSessionsResponse", self._t.request("GET", f"/v1/trainers/{quote_path_param(id, 'id')}/sessions/{quote_path_param(session_id, 'session_id')}/trajectories", timeout=timeout))

    def get_usage_summary(self, *, from_: str | None = None, to: str | None = None, group_by: Literal['day', 'week', 'month', 'model', 'recipe', 'kind'] | None = None, timeout: float | None = None) -> UsageSummary:
        """Total cost and tokens over a period (default: this UTC month), by kind, the top runs and evals, and optional groups."""
        return cast("UsageSummary", self._t.request("GET", "/v1/usage/summary", query={"from": from_, "to": to, "group_by": group_by}, timeout=timeout))

    def list_api_keys(self, *, limit: int | None = None, cursor: str | None = None, timeout: float | None = None) -> ListApiKeysResponse:
        """List workspace API keys."""
        return cast("ListApiKeysResponse", self._t.request("GET", "/v1/keys", query={"limit": limit, "cursor": cursor}, timeout=timeout))

    def list_artifact_imports(self, *, limit: int | None = None, cursor: str | None = None, status: str | None = None, timeout: float | None = None) -> ListArtifactImportsResponse:
        """List artifact imports (newest first)."""
        return cast("ListArtifactImportsResponse", self._t.request("GET", "/v1/artifact-imports", query={"limit": limit, "cursor": cursor, "status": status}, timeout=timeout))

    def list_artifacts(self, *, limit: int | None = None, cursor: str | None = None, name: str | None = None, q: str | None = None, timeout: float | None = None) -> ListArtifactsResponse:
        """List immutable artifacts (newest first)."""
        return cast("ListArtifactsResponse", self._t.request("GET", "/v1/artifacts", query={"limit": limit, "cursor": cursor, "name": name, "q": q}, timeout=timeout))

    def list_base_models(self, *, timeout: float | None = None) -> ListBaseModelsResponse:
        """List trainable base models (the server catalog and price source)."""
        return cast("ListBaseModelsResponse", self._t.request("GET", "/v1/base-models", timeout=timeout))

    def list_dataset_records(self, name: str, *, version: int | None = None, limit: int | None = None, cursor: str | None = None, id: str | None = None, include_raw: bool | None = None, timeout: float | None = None) -> DatasetRecordsPage:
        """Read records of a dataset version."""
        return cast("DatasetRecordsPage", self._t.request("GET", f"/v1/datasets/{quote_path_param(name, 'name')}/records", query={"version": version, "limit": limit, "cursor": cursor, "id": id, "include_raw": include_raw}, timeout=timeout))

    def list_dataset_versions(self, name: str, *, limit: int | None = None, cursor: str | None = None, timeout: float | None = None) -> ListDatasetVersionsResponse:
        """List dataset versions and their publication status."""
        return cast("ListDatasetVersionsResponse", self._t.request("GET", f"/v1/datasets/{quote_path_param(name, 'name')}/versions", query={"limit": limit, "cursor": cursor}, timeout=timeout))

    def list_datasets(self, *, limit: int | None = None, cursor: str | None = None, q: str | None = None, timeout: float | None = None) -> ListDatasetsResponse:
        """List datasets (newest first)."""
        return cast("ListDatasetsResponse", self._t.request("GET", "/v1/datasets", query={"limit": limit, "cursor": cursor, "q": q}, timeout=timeout))

    def list_environments(self, *, limit: int | None = None, cursor: str | None = None, name: str | None = None, q: str | None = None, timeout: float | None = None) -> ListEnvironmentsResponse:
        """List registered environments (newest first)."""
        return cast("ListEnvironmentsResponse", self._t.request("GET", "/v1/environments", query={"limit": limit, "cursor": cursor, "name": name, "q": q}, timeout=timeout))

    def list_eval_failures(self, id: str, *, limit: int | None = None, cursor: str | None = None, model: str | None = None, threshold: float | None = None, timeout: float | None = None) -> ListEvalFailuresResponse:
        """List failing task records from an evaluation run for mining."""
        return cast("ListEvalFailuresResponse", self._t.request("GET", f"/v1/evals/{quote_path_param(id, 'id')}/failures", query={"limit": limit, "cursor": cursor, "model": model, "threshold": threshold}, timeout=timeout))

    def list_eval_outputs(self, id: str, *, limit: int | None = None, cursor: str | None = None, model: str | None = None, missing_scorer: str | None = None, fields: Literal['key'] | None = None, timeout: float | None = None) -> ListEvalOutputsResponse:
        """Page through generated model outputs (filter by model or by a code scorer that still needs a score)."""
        return cast("ListEvalOutputsResponse", self._t.request("GET", f"/v1/evals/{quote_path_param(id, 'id')}/outputs", query={"limit": limit, "cursor": cursor, "model": model, "missing_scorer": missing_scorer, "fields": fields}, timeout=timeout))

    def list_eval_results(self, id: str, *, limit: int | None = None, cursor: str | None = None, model: str | None = None, timeout: float | None = None) -> ListEvalResultsResponse:
        """Per-task, per-model results of a completed evaluation."""
        return cast("ListEvalResultsResponse", self._t.request("GET", f"/v1/evals/{quote_path_param(id, 'id')}/results", query={"limit": limit, "cursor": cursor, "model": model}, timeout=timeout))

    def list_evals(self, *, limit: int | None = None, cursor: str | None = None, status: str | None = None, q: str | None = None, timeout: float | None = None) -> ListEvalsResponse:
        """List evaluation runs."""
        return cast("ListEvalsResponse", self._t.request("GET", "/v1/evals", query={"limit": limit, "cursor": cursor, "status": status, "q": q}, timeout=timeout))

    def list_imports(self, *, limit: int | None = None, cursor: str | None = None, status: str | None = None, dataset: str | None = None, timeout: float | None = None) -> ListImportsResponse:
        """List dataset import jobs (newest first)."""
        return cast("ListImportsResponse", self._t.request("GET", "/v1/imports", query={"limit": limit, "cursor": cursor, "status": status, "dataset": dataset}, timeout=timeout))

    def list_integrations(self, *, limit: int | None = None, cursor: str | None = None, provider: Literal['langfuse', 'langsmith', 'braintrust', 'posthog', 'huggingface', 'wandb', 'mlflow'] | None = None, timeout: float | None = None) -> ListIntegrationsResponse:
        """List integrations."""
        return cast("ListIntegrationsResponse", self._t.request("GET", "/v1/integrations", query={"limit": limit, "cursor": cursor, "provider": provider}, timeout=timeout))

    def list_projects(self, *, name: str | None = None, timeout: float | None = None) -> ProjectList:
        """List projects in this workspace."""
        return cast("ProjectList", self._t.request("GET", "/v1/projects", query={"name": name}, timeout=timeout))

    def list_run_checkpoints(self, id: str, *, limit: int | None = None, cursor: str | None = None, timeout: float | None = None) -> ListRunCheckpointsResponse:
        """List unexpired checkpoints of a run (best and final never expire)."""
        return cast("ListRunCheckpointsResponse", self._t.request("GET", f"/v1/runs/{quote_path_param(id, 'id')}/checkpoints", query={"limit": limit, "cursor": cursor}, timeout=timeout))

    def list_run_events(self, id: str, *, cursor: str | None = None, limit: int | None = None, timeout: float | None = None) -> RunEventsPage:
        """A run's lifecycle events (phases, metrics, checkpoints, attempts, warnings, logs)."""
        return cast("RunEventsPage", self._t.request("GET", f"/v1/runs/{quote_path_param(id, 'id')}/events", query={"cursor": cursor, "limit": limit}, timeout=timeout))

    def list_run_events_stream(self, id: str, *, cursor: str | None = None, limit: int | None = None, timeout: float | None = None, last_event_id: str | None = None) -> Response:
        """A run's lifecycle events (phases, metrics, checkpoints, attempts, warnings, logs) (Server-Sent Events stream, resumed after `last_event_id`; read or close the response)."""
        headers: dict[str, str] = {**({"Last-Event-ID": last_event_id} if last_event_id is not None else {})}
        return self._t.stream("GET", f"/v1/runs/{quote_path_param(id, 'id')}/events", query={"cursor": cursor, "limit": limit}, accept="text/event-stream", headers=headers, timeout=timeout)

    def list_run_examples(self, id: str, *, limit: int | None = None, cursor: str | None = None, fold: Literal['selection', 'report'] | None = None, example_id: str | None = None, q: str | None = None, filter: Literal['disagree', 'cheap', 'strong', 'quality_lost', 'wrong', 'low_confidence', 'improved', 'regressed', 'unchanged'] | None = None, pick: str | None = None, question: str | None = None, class_: str | None = None, timeout: float | None = None) -> RunExamplesPage:
        """Held-out examples with the trained model's predictions."""
        return cast("RunExamplesPage", self._t.request("GET", f"/v1/runs/{quote_path_param(id, 'id')}/examples", query={"limit": limit, "cursor": cursor, "fold": fold, "example_id": example_id, "q": q, "filter": filter, "pick": pick, "question": question, "class": class_}, timeout=timeout))

    def list_run_metrics(self, id: str, *, cursor: str | None = None, after_step: int | None = None, limit: int | None = None, max_points: int | None = None, timeout: float | None = None) -> MetricsPage:
        """Training step metrics as JSON pages."""
        return cast("MetricsPage", self._t.request("GET", f"/v1/runs/{quote_path_param(id, 'id')}/metrics", query={"cursor": cursor, "after_step": after_step, "limit": limit, "max_points": max_points}, timeout=timeout))

    def list_runs(self, *, project_id: str | None = None, limit: int | None = None, cursor: str | None = None, status: str | None = None, q: str | None = None, timeout: float | None = None) -> ListRunsResponse:
        """List training runs (newest first)."""
        return cast("ListRunsResponse", self._t.request("GET", "/v1/runs", query={"project_id": project_id, "limit": limit, "cursor": cursor, "status": status, "q": q}, timeout=timeout))

    def list_sources(self, *, limit: int | None = None, cursor: str | None = None, dataset: str | None = None, timeout: float | None = None) -> ListSourcesResponse:
        """List sources (newest first), optionally for one dataset."""
        return cast("ListSourcesResponse", self._t.request("GET", "/v1/sources", query={"limit": limit, "cursor": cursor, "dataset": dataset}, timeout=timeout))

    def list_trainer_ops(self, id: str, *, limit: int | None = None, cursor: str | None = None, after_seq: int | None = None, wait: float | None = None, timeout: float | None = None) -> ListTrainerOpsResponse:
        """List a trainer's ops (newest first), or with after_seq the finished ones after it, in order, waiting for the first."""
        return cast("ListTrainerOpsResponse", self._t.request("GET", f"/v1/trainers/{quote_path_param(id, 'id')}/ops", query={"limit": limit, "cursor": cursor, "after_seq": after_seq, "wait": wait}, timeout=timeout))

    def list_trainer_session_trajectories(self, id: str, *, session: str | None = None, timeout: float | None = None) -> TrainerSessionsResponse:
        """List recorded token-aligned trajectories from this trainer's OpenAI/Anthropic endpoint."""
        return cast("TrainerSessionsResponse", self._t.request("GET", f"/v1/trainers/{quote_path_param(id, 'id')}/sessions", query={"session": session}, timeout=timeout))

    def list_trainer_snapshots(self, id: str, *, timeout: float | None = None) -> ListTrainerSnapshotsResponse:
        """List a trainer's pending and live snapshots."""
        return cast("ListTrainerSnapshotsResponse", self._t.request("GET", f"/v1/trainers/{quote_path_param(id, 'id')}/snapshots", timeout=timeout))

    def list_trainers(self, *, project_id: str | None = None, limit: int | None = None, cursor: str | None = None, q: str | None = None, timeout: float | None = None) -> ListTrainersResponse:
        """List trainers (newest first)."""
        return cast("ListTrainersResponse", self._t.request("GET", "/v1/trainers", query={"project_id": project_id, "limit": limit, "cursor": cursor, "q": q}, timeout=timeout))

    def list_usage(self, *, limit: int | None = None, cursor: str | None = None, from_: str | None = None, to: str | None = None, run_id: str | None = None, eval_id: str | None = None, kind: Literal['training', 'trainer', 'eval', 'scoring', 'labeling', 'teacher'] | None = None, timeout: float | None = None) -> ListUsageResponse:
        """List billed usage, newest first (filter by period, run, eval or kind): one record per billed increment of a run or eval attempt."""
        return cast("ListUsageResponse", self._t.request("GET", "/v1/usage", query={"limit": limit, "cursor": cursor, "from": from_, "to": to, "run_id": run_id, "eval_id": eval_id, "kind": kind}, timeout=timeout))

    def list_workers(self, *, timeout: float | None = None) -> WorkerList:
        """List your active registrations. Requires runs:read.."""
        return cast("WorkerList", self._t.request("GET", "/v1/workers", timeout=timeout))

    def log_trainer_metrics(self, id: str, body: LogTrainerMetricsRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerMetricPoint:
        """Log client-side scalar metrics (e.g. mean_reward, mean_turns) for a trainer step."""
        return cast("TrainerMetricPoint", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/metrics", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def move_run_to_project(self, id: str, body: RunProject | Mapping[str, Any], *, timeout: float | None = None) -> RunProject:
        """Move a managed run or interactive trainer to a named workspace project."""
        return cast("RunProject", self._t.request("PUT", f"/v1/run-projects/{quote_path_param(id, 'id')}", json_body=body, timeout=timeout))

    def plan_eval(self, body: PlanEvalRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> PlanEvalResponse:
        """Estimate tasks, model/judge calls, and cost before running an eval."""
        return cast("PlanEvalResponse", self._t.request("POST", "/v1/evals/plan", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def plan_run(self, body: PlanRunRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> PlanRunResponse:
        """Dry-run a training recipe at zero cost."""
        return cast("PlanRunResponse", self._t.request("POST", "/v1/runs/plan", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def post_eval_outputs(self, id: str, body: PostEvalOutputsRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> PostEvalOutputsResponse:
        """Post client-side rollout outputs and trajectories for an env-mode eval (idempotent per cell)."""
        return cast("PostEvalOutputsResponse", self._t.request("POST", f"/v1/evals/{quote_path_param(id, 'id')}/outputs", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def post_eval_scores(self, id: str, body: PostEvalScoresRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> PostEvalScoresResponse:
        """Post scores computed by local (SDK-side) code scorers; the eval completes when none are missing."""
        return cast("PostEvalScoresResponse", self._t.request("POST", f"/v1/evals/{quote_path_param(id, 'id')}/scores", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def promote_checkpoint(self, id: str, body: PromoteCheckpointRequest | Mapping[str, Any] | None = None, *, idempotency_key: str | None = None, timeout: float | None = None) -> Artifact:
        """Release an exportable checkpoint as a named, versioned artifact (promoting it again under the same name returns that release)."""
        return cast("Artifact", self._t.request("POST", f"/v1/checkpoints/{quote_path_param(id, 'id')}/promote", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def promote_deployed_model_version(self, model: str, body: PromoteModelVersion | Mapping[str, Any], *, timeout: float | None = None) -> DeployedModel:
        """Promote a version of a served model to production."""
        return cast("DeployedModel", self._t.request("PUT", f"/v1/deployments/models/{quote_path_param(model, 'model')}/production", json_body=body, timeout=timeout))

    def publish_deployed_model_version(self, model: str, body: PublishModelVersion | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> DeployedModelVersion:
        """Publish an artifact as a version of a served model."""
        return cast("DeployedModelVersion", self._t.request("POST", f"/v1/deployments/models/{quote_path_param(model, 'model')}/versions", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def push_dataset_records(self, name: str, body: PushDatasetRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> Dataset:
        """Append records as a new dataset version (creates the dataset if needed)."""
        return cast("Dataset", self._t.request("POST", f"/v1/datasets/{quote_path_param(name, 'name')}/records", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def register_worker(self, body: WorkerRegistration | Mapping[str, Any], *, timeout: float | None = None) -> RegisteredWorker:
        """Register a private training machine for this account and workspace. Requires runs:write.."""
        return cast("RegisteredWorker", self._t.request("POST", "/v1/workers", json_body=body, timeout=timeout))

    def release_trainer_snapshot(self, id: str, seq: str, *, timeout: float | None = None) -> Snapshot:
        """Release a snapshot (idempotent): its queued samples fail snapshot_released."""
        return cast("Snapshot", self._t.request("DELETE", f"/v1/trainers/{quote_path_param(id, 'id')}/snapshots/{quote_path_param(seq, 'seq')}", timeout=timeout))

    def render_dataset(self, name: str, body: RenderDatasetRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> RenderDatasetResponse:
        """Preview chat-template rendering and loss masks (estimated token counts)."""
        return cast("RenderDatasetResponse", self._t.request("POST", f"/v1/datasets/{quote_path_param(name, 'name')}/render", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def report_device_run(self, body: DeviceRunReport | Mapping[str, Any], *, timeout: float | None = None) -> DeviceRunAck:
        """Report a local SFT execution. Never enqueues or bills training. Requires runs:write.."""
        return cast("DeviceRunAck", self._t.request("POST", "/v1/device-runs", json_body=body, timeout=timeout))

    def resume_run(self, id: str, body: ResumeRunRequest | Mapping[str, Any] | None = None, *, idempotency_key: str | None = None, timeout: float | None = None) -> Run:
        """Resume a stopped, failed or cancelled run from its latest checkpoint."""
        return cast("Run", self._t.request("POST", f"/v1/runs/{quote_path_param(id, 'id')}/resume", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def revoke_api_key(self, id: str, *, timeout: float | None = None) -> ApiKey:
        """Revoke a workspace API key."""
        return cast("ApiKey", self._t.request("DELETE", f"/v1/keys/{quote_path_param(id, 'id')}", timeout=timeout))

    def revoke_worker(self, id: str, *, timeout: float | None = None) -> Any:
        """Revoke a registration and cancel its unfinished runs. Requires runs:write.."""
        return self._t.request("DELETE", f"/v1/workers/{quote_path_param(id, 'id')}", timeout=timeout)

    def sample_trainer_snapshot(self, id: str, seq: str, body: SnapshotSampleRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """Sample from a snapshot on the sample lane (no seq; runs between train ops)."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/snapshots/{quote_path_param(seq, 'seq')}/sample", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def save_device_checkpoint(self, body: DeviceCheckpointRequest | Mapping[str, Any], *, timeout: float | None = None) -> Checkpoint:
        """Back up a complete recovery snapshot from a local run. Requires runs:write and artifacts:write.."""
        return cast("Checkpoint", self._t.request("POST", "/v1/device-runs/checkpoint", json_body=body, timeout=timeout))

    def save_device_model(self, body: DeviceModelRequest | Mapping[str, Any], *, timeout: float | None = None) -> ArtifactImport:
        """Validate and save the completed local LoRA through the workspace artifact importer. Requires runs:write and artifacts:write.."""
        return cast("ArtifactImport", self._t.request("POST", "/v1/device-runs/model", json_body=body, timeout=timeout))

    def score_dataset(self, name: str, body: ScoreDatasetRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> EvalRun:
        """Score a dataset's records with a rubric (async; the scores become the next version)."""
        return cast("EvalRun", self._t.request("POST", f"/v1/datasets/{quote_path_param(name, 'name')}/score", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def stage_training_input(self, body: TrainingInputRequest | Mapping[str, Any], *, timeout: float | None = None) -> TrainingInputResult:
        """Resolve a file-backed training input in the active workspace. Always train on version 1. Requires datasets:write.."""
        return cast("TrainingInputResult", self._t.request("POST", "/v1/training-inputs", json_body=body, timeout=timeout))

    def stream_trainer_op(self, id: str, op_id: str, *, timeout: float | None = None) -> Any:
        """Stream incremental token deltas of a sample op as Server-Sent Events."""
        return self._t.request("GET", f"/v1/trainers/{quote_path_param(id, 'id')}/ops/{quote_path_param(op_id, 'op_id')}/stream", timeout=timeout)

    def stream_trainer_op_stream(self, id: str, op_id: str, *, timeout: float | None = None, last_event_id: str | None = None) -> Response:
        """Stream incremental token deltas of a sample op as Server-Sent Events (Server-Sent Events stream, resumed after `last_event_id`; read or close the response)."""
        headers: dict[str, str] = {**({"Last-Event-ID": last_event_id} if last_event_id is not None else {})}
        return self._t.stream("GET", f"/v1/trainers/{quote_path_param(id, 'id')}/ops/{quote_path_param(op_id, 'op_id')}/stream", accept="text/event-stream", headers=headers, timeout=timeout)

    def sync_source(self, id: str, body: SyncSourceRequest | Mapping[str, Any] | None = None, *, idempotency_key: str | None = None, timeout: float | None = None) -> ImportJob:
        """Sync now: queue an import of new traces and scores (returns the running one if a sync is in progress)."""
        return cast("ImportJob", self._t.request("POST", f"/v1/sources/{quote_path_param(id, 'id')}/sync", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def test_integration(self, name: str, *, idempotency_key: str | None = None, timeout: float | None = None) -> Integration:
        """Test the connection: one cheap authenticated call to the provider; updates status."""
        return cast("Integration", self._t.request("POST", f"/v1/integrations/{quote_path_param(name, 'name')}/test", headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def trainer_export(self, id: str, body: TrainerExportRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """Release the current adapter as a peft_lora artifact."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/export", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def trainer_forward(self, id: str, body: ForwardRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """Per-token log-probs of a batch (current, base or initial weights); no gradient."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/forward", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def trainer_forward_backward(self, id: str, body: ForwardBackwardRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """Add the gradient of a loss over a batch (gradients accumulate until optim_step)."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/forward_backward", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def trainer_optim_step(self, id: str, body: OptimStepRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """One AdamW step from the accumulated gradients."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/optim_step", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def trainer_render(self, id: str, body: TrainerRenderRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """Render chats with the base's chat template: the exact tokens and weights a messages datum trains."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/render", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def trainer_sample(self, id: str, body: SampleRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """Sample from the current weights, in op order."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/sample", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def trainer_save_state(self, id: str, body: SaveStateRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """Save the weights, optimizer, pending gradients and step as a checkpoint."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/save_state", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def trainer_snapshot(self, id: str, body: SnapshotRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> TrainerOp:
        """Freeze the adapter as a snapshot to sample from while training goes on."""
        return cast("TrainerOp", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/snapshot", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def update_checkpoint(self, id: str, body: UpdateCheckpointRequest | Mapping[str, Any], *, timeout: float | None = None) -> Checkpoint:
        """Update an active checkpoint's TTL and/or user metadata."""
        return cast("Checkpoint", self._t.request("PATCH", f"/v1/checkpoints/{quote_path_param(id, 'id')}", json_body=body, timeout=timeout))

    def update_integration(self, name: str, body: UpdateIntegrationRequest | Mapping[str, Any], *, timeout: float | None = None) -> Integration:
        """Rotate credentials or change the host (resumes paused sources that use it)."""
        return cast("Integration", self._t.request("PATCH", f"/v1/integrations/{quote_path_param(name, 'name')}", json_body=body, timeout=timeout))

    def update_source(self, id: str, body: UpdateSourceRequest | Mapping[str, Any], *, timeout: float | None = None) -> Source:
        """Change a source's filters, sampling, record caps or schedule (from its next sync)."""
        return cast("Source", self._t.request("PATCH", f"/v1/sources/{quote_path_param(id, 'id')}", json_body=body, timeout=timeout))

    def upload_media(self, body: UploadMediaRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> MediaObject:
        """Upload a content-addressed image or WAV audio blob for multimodal trainer ops."""
        return cast("MediaObject", self._t.request("POST", "/v1/media", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def wait_trainer_ops(self, id: str, body: WaitTrainerOpsRequest | Mapping[str, Any], *, idempotency_key: str | None = None, timeout: float | None = None) -> WaitTrainerOpsResponse:
        """Long-poll many ops (either lane): the finished ones among ids, as soon as there is one."""
        return cast("WaitTrainerOpsResponse", self._t.request("POST", f"/v1/trainers/{quote_path_param(id, 'id')}/ops/wait", json_body=body, headers={"Idempotency-Key": idempotency_key or new_idempotency_key()}, timeout=timeout))

    def whoami(self, *, timeout: float | None = None) -> WhoamiResponse:
        """Identify the authenticated caller, workspace, and server mode."""
        return cast("WhoamiResponse", self._t.request("GET", "/v1/whoami", timeout=timeout))
