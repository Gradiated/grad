// AUTO-GENERATED from spec/openapi.yaml by scripts/generate-sdks.mjs. DO NOT EDIT.
/* eslint-disable */
import {
  convertKeys,
  encodePathParam,
  type CodecTable,
  type RawResponse,
  type RequestOptions,
  type ServerSentEvent,
  type SSEOptions,
  type StreamOptions,
  type TransportLike,
} from "../transport.js";
import type {
  ApiKey,
  Artifact,
  ArtifactDownloadUrl,
  ArtifactImport,
  Checkpoint,
  ClearTrainerSessionsResponse,
  CloseTrainerRequest,
  CompleteEvalRequest,
  CreateApiKeyRequest,
  CreateArtifactImportRequest,
  CreateDatasetExportRequest,
  CreateDatasetRequest,
  CreateEnvironmentRequest,
  CreateImportRequest,
  CreateIntegrationRequest,
  CreateProjectRequest,
  CreateSourceRequest,
  CreateTrainerEndpointTokenRequest,
  CreateTrainerRequest,
  CreateUploadRequest,
  CreatedApiKey,
  Dataset,
  DatasetExport,
  DatasetRecordsPage,
  DatasetVersionSummary,
  DeleteEnvironmentResponse,
  DeployedModel,
  DeployedModelVersion,
  DeploymentIdentity,
  DeploymentPlaygroundCredential,
  Environment,
  EvalOutput,
  EvalRun,
  EvalTaskOutcome,
  FilterDatasetRequest,
  ForwardBackwardRequest,
  ForwardRequest,
  ImportJob,
  Integration,
  LogTrainerMetricsRequest,
  MediaObject,
  MetricsPage,
  OptimStepRequest,
  PlanEvalRequest,
  PlanEvalResponse,
  PlanRunRequest,
  PlanRunResponse,
  PostEvalOutputsRequest,
  PostEvalOutputsResponse,
  PostEvalScoresRequest,
  PostEvalScoresResponse,
  Project,
  ProjectExecution,
  ProjectList,
  PromoteCheckpointRequest,
  PromoteModelVersion,
  PublishModelVersion,
  PushDatasetRequest,
  RenderDatasetRequest,
  RenderDatasetResponse,
  ResumeRunRequest,
  Run,
  RunCounts,
  RunEventsPage,
  RunExamplesPage,
  RunProject,
  SampleRequest,
  SaveStateRequest,
  ScoreDatasetRequest,
  Snapshot,
  SnapshotRequest,
  SnapshotSampleRequest,
  Source,
  SyncSourceRequest,
  TrainableModel,
  Trainer,
  TrainerEndpointTokenResponse,
  TrainerExportRequest,
  TrainerMetricPoint,
  TrainerOp,
  TrainerRenderRequest,
  TrainerSessionsResponse,
  UpdateCheckpointRequest,
  UpdateIntegrationRequest,
  UpdateSourceRequest,
  UploadMediaRequest,
  UploadTicket,
  UsageRecord,
  UsageSummary,
  WaitTrainerOpsRequest,
  WhoamiResponse,
} from "./models.js";

/** Which wire keys are renamed to camelCase, per schema (user-keyed maps are left verbatim). */
export const CODEC: CodecTable = {
  "AdapterSpec": { u: { o: { o: [["mergeOnExport", "merge_on_export", 0], ["trainMultimodalProjector", "train_multimodal_projector", 0], ["numTokens", "num_tokens", 0]] } } },
  "ApiKey": { o: [["workspaceId", "workspace_id", 0], ["createdAt", "created_at", 0], ["revokedAt", "revoked_at", 0], ["expiresAt", "expires_at", 0]] },
  "Artifact": { o: [["workspaceId", "workspace_id", 0], ["runId", "run_id", 0], ["checkpointId", "checkpoint_id", 0], ["baseModel", "base_model", 0], ["recipeKind", "recipe_kind", 0], ["sizeBytes", "size_bytes", 0], ["provenance", "provenance", "ArtifactProvenance"], ["evalReport", "eval_report", "EvalReport"], ["createdAt", "created_at", 0], ["consoleUrl", "console_url", 0]] },
  "ArtifactDownloadUrl": { o: [["expiresAt", "expires_at", 0], ["sizeBytes", "size_bytes", 0]] },
  "ArtifactImport": { o: [["workspaceId", "workspace_id", 0], ["baseModel", "base_model", 0], ["source", "source", { o: [["uploadId", "upload_id", 0]] }], ["artifactId", "artifact_id", 0], ["errorCode", "error_code", 0], ["createdAt", "created_at", 0], ["updatedAt", "updated_at", 0]] },
  "ArtifactImportSource": { u: { o: { o: [["uploadId", "upload_id", 0]] } } },
  "ArtifactProvenance": { o: [["projectId", "project_id", 0], ["runId", "run_id", 0], ["trainerId", "trainer_id", 0]] },
  "AttemptEvent": { o: [["runId", "run_id", 0], ["resumeStep", "resume_step", 0], ["maxAttempts", "max_attempts", 0]] },
  "BaseArtifact": { o: [["recipeKind", "recipe_kind", 0]] },
  "ChatMessage": { o: [["reasoningContent", "reasoning_content", 0], ["toolCalls", "tool_calls", 0], ["toolCallId", "tool_call_id", 0]] },
  "Checkpoint": { o: [["workspaceId", "workspace_id", 0], ["runId", "run_id", 0], ["trainerId", "trainer_id", 0], ["evalScore", "eval_score", 0], ["sizeBytes", "size_bytes", 0], ["expiresAt", "expires_at", 0], ["createdAt", "created_at", 0], ["consoleUrl", "console_url", 0]] },
  "CheckpointEvalResult": { o: [["checkpointId", "checkpoint_id", 0], ["evalId", "eval_id", 0], ["datasetVersion", "dataset_version", 0], ["costUsd", "cost_usd", 0]] },
  "CheckpointEvent": { o: [["runId", "run_id", 0], ["checkpointId", "checkpoint_id", 0], ["evalScore", "eval_score", 0]] },
  "CispoLoss": { o: [["clipLow", "clip_low", 0], ["clipHigh", "clip_high", 0]] },
  "ClientEvalOutputInput": { o: [["preserveThinking", "preserve_thinking", 0], ["taskIndex", "task_index", 0], ["taskId", "task_id", 0], ["sampleIndex", "sample_index", 0], ["expectedOutput", "expected_output", 0], ["trajectory", "trajectory", "EvalTrajectory"], ["usage", "usage", { o: [["promptTokens", "prompt_tokens", 0], ["completionTokens", "completion_tokens", 0], ["costUsd", "cost_usd", 0]] }]] },
  "CompletedEvent": { o: [["runId", "run_id", 0], ["run", "run", "Run"]] },
  "CreateApiKeyRequest": { o: [["expiresAt", "expires_at", 0]] },
  "CreateArtifactImportRequest": { o: [["source", "source", "ArtifactImportSource"], ["baseModel", "base_model", 0]] },
  "CreateDatasetExportRequest": { o: [["includeRaw", "include_raw", 0]] },
  "CreateEnvironmentRequest": { o: [["uploadId", "upload_id", 0], ["bundleTarGzB64", "bundle_tar_gz_b64", 0], ["defaultSpec", "default_spec", 0]] },
  "CreateImportRequest": { o: [["source", "source", "ImportSource"]] },
  "CreateIntegrationRequest": { o: [["credentials", "credentials", "IntegrationCredentials"]] },
  "CreateProjectRequest": { o: [["gitRef", "git_ref", 0]] },
  "CreateSourceRequest": { o: [["sampleRate", "sample_rate", 0], ["maxRecordsPerSync", "max_records_per_sync", 0], ["maxRecordsPerDay", "max_records_per_day", 0], ["versionInterval", "version_interval", 0]] },
  "CreateTrainerEndpointTokenRequest": { o: [["snapshotSeq", "snapshot_seq", 0], ["ttlS", "ttl_s", 0], ["preserveThinking", "preserve_thinking", 0], ["reasoningEffort", "reasoning_effort", 0]] },
  "CreateTrainerRequest": { o: [["projectId", "project_id", 0], ["fromArtifact", "from_artifact", 0], ["fromCheckpoint", "from_checkpoint", 0], ["adapter", "adapter", "TrainerAdapter"], ["maxCostUsd", "max_cost_usd", 0], ["idleTimeoutS", "idle_timeout_s", 0], ["autosaveEvery", "autosave_every", 0], ["maxSnapshots", "max_snapshots", 0], ["snapshotTtlS", "snapshot_ttl_s", 0], ["checkpointTtlS", "checkpoint_ttl_s", 0], ["totalSteps", "total_steps", 0]] },
  "CreateUploadRequest": { o: [["sizeBytes", "size_bytes", 0]] },
  "CreatedApiKey": { o: [["key", "key", "ApiKey"]] },
  "Dataset": { o: [["workspaceId", "workspace_id", 0], ["readyVersion", "ready_version", 0], ["recordCount", "record_count", 0], ["createdAt", "created_at", 0], ["updatedAt", "updated_at", 0], ["consoleUrl", "console_url", 0]] },
  "DatasetExport": { o: [["includeRaw", "include_raw", 0], ["createdAt", "created_at", 0], ["finishedAt", "finished_at", 0]] },
  "DatasetRecord": { o: [["sessionId", "session_id", 0], ["groupId", "group_id", 0], ["messages", "messages", { a: "ChatMessage" }], ["input", "input", "TrajectoryInput"], ["output", "output", "TrajectoryOutput"], ["prompt", "prompt", { u: { a: { a: "ChatMessage" } } }], ["completion", "completion", { u: { a: { a: "ChatMessage" } } }], ["chosen", "chosen", { u: { a: { a: "ChatMessage" } } }], ["rejected", "rejected", { u: { a: { a: "ChatMessage" } } }], ["expectedOutput", "expected_output", 0]] },
  "DatasetRecordsPage": { o: [["data", "data", { a: "DatasetRecord" }], ["nextCursor", "next_cursor", 0]] },
  "DatasetVersionSummary": { o: [["createdAt", "created_at", 0], ["readyAt", "ready_at", 0], ["recordCount", "record_count", 0], ["recordCountExact", "record_count_exact", 0], ["jobId", "job_id", 0], ["evalId", "eval_id", 0], ["counts", "counts", { o: [["newRows", "new_rows", 0], ["updatedRows", "updated_rows", 0], ["writtenRows", "written_rows", 0]] }]] },
  "Datum": { u: { o: { o: [["samplingLogprobs", "sampling_logprobs", 0], ["refLogprobs", "ref_logprobs", 0], ["media", "media", { a: "MediaItem" }], ["messages", "messages", { a: "ChatMessage" }], ["trainOn", "train_on", 0], ["reasoningEffort", "reasoning_effort", 0]] } } },
  "DecisionAnswer": { o: [["goldSoft", "gold_soft", 0]] },
  "DecisionExample": { o: [["answers", "answers", { m: "DecisionAnswer" }]] },
  "DecisionHeadReport": { o: [["zeroShot", "zero_shot", 0], ["macroF1", "macro_f1", 0], ["perOption", "per_option", 0], ["confusionMatrix", "confusion_matrix", 0]] },
  "DecisionQuestionReport": { o: [["optionText", "option_text", 0], ["training", "training", { o: [["bestEpoch", "best_epoch", 0], ["epochsRun", "epochs_run", 0], ["earlyStopped", "early_stopped", 0], ["zeroShotSelectionLoss", "zero_shot_selection_loss", 0], ["selectionLoss", "selection_loss", 0], ["curves", "curves", { a: { o: [["epochs", "epochs", { a: { o: [["trainLoss", "train_loss", 0], ["selectionLoss", "selection_loss", 0]] } }]] } }]] }], ["calibration", "calibration", { a: { o: [["meanPredicted", "mean_predicted", 0], ["meanObserved", "mean_observed", 0]] } }]] },
  "DecisionReport": { o: [["backbone", "backbone", { o: [["servingRevision", "serving_revision", 0], ["maxSeqLen", "max_seq_len", 0]] }], ["questions", "questions", { m: "DecisionQuestionReport" }]] },
  "DeployedModel": { o: [["productionVersionId", "production_version_id", 0]] },
  "DeploymentIdentity": { o: [["userId", "user_id", 0], ["workspaceId", "workspace_id", 0], ["workspaceName", "workspace_name", 0], ["organizationId", "organization_id", 0], ["organizationName", "organization_name", 0], ["organizationSlug", "organization_slug", 0]] },
  "DeploymentPlaygroundCredential": { o: [["expiresAt", "expires_at", 0]] },
  "EmbeddingExample": { o: [["baselinePositive", "baseline_positive", 0], ["baselineRank", "baseline_rank", 0], ["baselineResults", "baseline_results", 0]] },
  "Environment": { o: [["workspaceId", "workspace_id", 0], ["bundleSha256", "bundle_sha256", 0], ["bundleBytes", "bundle_bytes", 0], ["taskCount", "task_count", 0], ["tasksMeta", "tasks_meta", { a: "EnvironmentTaskMeta" }], ["defaultSpec", "default_spec", 0], ["requiresCompose", "requires_compose", 0], ["createdAt", "created_at", 0], ["bundleUrl", "bundle_url", 0]] },
  "EnvironmentTaskMeta": { o: [["instructionSummary", "instruction_summary", 0], ["timeoutS", "timeout_s", 0], ["memoryMb", "memory_mb", 0], ["requiresCompose", "requires_compose", 0]] },
  "EvalEnvConfig": { o: [["maxTurns", "max_turns", 0], ["preserveThinking", "preserve_thinking", 0], ["reasoningEffort", "reasoning_effort", 0]] },
  "EvalGateInput": { o: [["maxDrop", "max_drop", 0]] },
  "EvalGateResult": { o: [["maxDrop", "max_drop", 0], ["pairedTasks", "paired_tasks", 0], ["minDetectableDrop", "min_detectable_drop", 0]] },
  "EvalModelSummary": { o: [["ciLow", "ci_low", 0], ["ciHigh", "ci_high", 0], ["passAtK", "pass_at_k", 0], ["vsBaseline", "vs_baseline", { o: [["ciLow", "ci_low", 0], ["ciHigh", "ci_high", 0]] }], ["tokensPerTask", "tokens_per_task", 0], ["costPer1kTasksUsd", "cost_per_1k_tasks_usd", 0], ["byScorer", "by_scorer", 0], ["meanTurns", "mean_turns", 0]] },
  "EvalOutput": { o: [["evalId", "eval_id", 0], ["taskIndex", "task_index", 0], ["taskId", "task_id", 0], ["sampleIndex", "sample_index", 0], ["input", "input", { a: "ChatMessage" }], ["expectedOutput", "expected_output", 0], ["record", "record", "DatasetRecord"], ["usage", "usage", { o: [["promptTokens", "prompt_tokens", 0], ["completionTokens", "completion_tokens", 0]] }], ["trajectory", "trajectory", "EvalTrajectory"], ["trajectoryUrl", "trajectory_url", 0]] },
  "EvalReport": { o: [["metricName", "metric_name", 0], ["metricMode", "metric_mode", 0], ["selectedStep", "selected_step", 0], ["bestStep", "best_step", 0], ["finalStep", "final_step", 0], ["trainRecords", "train_records", 0], ["evalRecords", "eval_records", 0], ["evalLoss", "eval_loss", 0], ["evalTokenAccuracy", "eval_token_accuracy", 0], ["trainedTokenFraction", "trained_token_fraction", 0], ["trainExamples", "train_examples", 0], ["evalExamples", "eval_examples", 0], ["selectionExamples", "selection_examples", 0], ["preferenceAccuracy", "preference_accuracy", 0], ["rewardMargin", "reward_margin", 0], ["trainPairs", "train_pairs", 0], ["evalPairs", "eval_pairs", 0], ["droppedRecords", "dropped_records", 0], ["trainPoints", "train_points", 0], ["evalPoints", "eval_points", 0], ["pointwiseBrier", "pointwise_brier", 0], ["evalKl", "eval_kl", 0], ["baseKl", "base_kl", 0], ["noContextKl", "no_context_kl", 0], ["klReduction", "kl_reduction", 0], ["numTokens", "num_tokens", 0], ["fallbackModel", "fallback_model", 0], ["fallbackQuality", "fallback_quality", 0], ["routesAnyTraffic", "routes_any_traffic", 0], ["paretoSummary", "pareto_summary", "RouterParetoSummary"], ["selectionEvalLoss", "selection_eval_loss", 0], ["paretoCurve", "pareto_curve", { a: "RouterParetoPoint" }], ["candidateBreakdown", "candidate_breakdown", { m: "RouterCandidateBreakdown" }], ["router", "router", "RouterReport"], ["decision", "decision", "DecisionReport"], ["heads", "heads", { m: "DecisionHeadReport" }], ["recallAt1", "recall_at_1", 0], ["recallAt5", "recall_at_5", 0], ["recallAt10", "recall_at_10", 0], ["ndcgAt10", "ndcg_at_10", 0], ["corpusSize", "corpus_size", 0], ["baseline", "baseline", "RetrievalMetrics"], ["evalReward", "eval_reward", 0], ["evalPassAt1", "eval_pass_at_1", 0], ["baselineReward", "baseline_reward", 0], ["baselinePassAt1", "baseline_pass_at_1", 0], ["finalTrainReward", "final_train_reward", 0], ["meanTrainReward", "mean_train_reward", 0], ["zeroVarSkipRate", "zero_var_skip_rate", 0], ["meanCompletionTokens", "mean_completion_tokens", 0], ["meanKlRef", "mean_kl_ref", 0], ["groupSize", "group_size", 0], ["klCoef", "kl_coef", 0], ["clipLow", "clip_low", 0], ["clipHigh", "clip_high", 0]] },
  "EvalRun": { o: [["workspaceId", "workspace_id", 0], ["baselineEval", "baseline_eval", 0], ["env", "env", "EvalEnvConfig"], ["gate", "gate", "EvalGateResult"], ["taskSource", "task_source", 0], ["maxTokens", "max_tokens", 0], ["passThreshold", "pass_threshold", 0], ["judgeModels", "judge_models", 0], ["localScorers", "local_scorers", 0], ["progress", "progress", { o: [["totalOutputs", "total_outputs", 0], ["pendingLocalScores", "pending_local_scores", 0]] }], ["summary", "summary", { a: "EvalModelSummary" }], ["totalCostUsd", "total_cost_usd", 0], ["scoredDatasetVersion", "scored_dataset_version", 0], ["waitingReason", "waiting_reason", 0], ["lastOutputAt", "last_output_at", 0], ["createdAt", "created_at", 0], ["updatedAt", "updated_at", 0], ["completedAt", "completed_at", 0], ["consoleUrl", "console_url", 0]] },
  "EvalTaskOutcome": { o: [["taskId", "task_id", 0], ["sampleScores", "sample_scores", 0], ["judgeModel", "judge_model", 0], ["record", "record", "DatasetRecord"]] },
  "EvalTrajectory": { o: [["finishReason", "finish_reason", 0]] },
  "ExportResult": { o: [["artifact", "artifact", "Artifact"]] },
  "FilterDatasetRequest": { o: [["createdAfter", "created_after", 0], ["createdBefore", "created_before", 0]] },
  "ForwardBackwardRequest": { o: [["data", "data", { a: "Datum" }], ["loss", "loss", "TrainerLoss"]] },
  "ForwardBackwardResult": { o: [["lossSum", "loss_sum", 0], ["weightSum", "weight_sum", 0], ["metrics", "metrics", "TrainerLossMetrics"]] },
  "ForwardRequest": { o: [["data", "data", { a: "Datum" }]] },
  "ForwardResult": { o: [["lossSum", "loss_sum", 0], ["weightSum", "weight_sum", 0], ["metrics", "metrics", "TrainerLossMetrics"]] },
  "GpuInfo": { o: [["memoryGb", "memory_gb", 0]] },
  "HfColumnMapping": { o: [["expectedOutput", "expected_output", 0], ["groupId", "group_id", 0], ["sessionId", "session_id", 0]] },
  "ImportJob": { o: [["workspaceId", "workspace_id", 0], ["importedCount", "imported_count", 0], ["sync", "sync", "SourceSyncStats"], ["syncRequest", "sync_request", "SourceSyncInvocation"], ["droppedCount", "dropped_count", 0], ["detectedScores", "detected_scores", 0], ["dropReasons", "drop_reasons", 0], ["datasetVersion", "dataset_version", 0], ["createdAt", "created_at", 0], ["updatedAt", "updated_at", 0]] },
  "ImportSource": { u: { o: { o: [["uploadId", "upload_id", 0], ["columns", "columns", "HfColumnMapping"], ["metadataColumns", "metadata_columns", 0], ["keepExtraMetadata", "keep_extra_metadata", 0]] } } },
  "Integration": { o: [["workspaceId", "workspace_id", 0], ["lastError", "last_error", 0], ["lastCheckedAt", "last_checked_at", 0], ["usedBy", "used_by", 0], ["createdAt", "created_at", 0], ["updatedAt", "updated_at", 0]] },
  "IntegrationCredentials": { o: [["publicKey", "public_key", 0], ["secretKey", "secret_key", 0], ["apiKey", "api_key", 0], ["personalApiKey", "personal_api_key", 0]] },
  "KtoLoss": { o: [["desirableWeight", "desirable_weight", 0], ["undesirableWeight", "undesirable_weight", 0]] },
  "LogEvent": { o: [["runId", "run_id", 0]] },
  "LoggerSpec": { u: { o: { o: [["runName", "run_name", 0]] } } },
  "LossSpec": { u: { o: { o: [["topK", "top_k", 0], ["clipLow", "clip_low", 0], ["clipHigh", "clip_high", 0]] } } },
  "MediaItem": { o: [["mediaId", "media_id", 0]] },
  "MediaObject": { o: [["sizeBytes", "size_bytes", 0], ["createdAt", "created_at", 0]] },
  "MetricEvent": { o: [["runId", "run_id", 0], ["metric", "metric", "MetricPoint"]] },
  "MetricPoint": { o: [["evalLoss", "eval_loss", 0], ["evalMetrics", "eval_metrics", 0], ["gradNorm", "grad_norm", 0], ["tokensPerSec", "tokens_per_sec", 0], ["costUsd", "cost_usd", 0]] },
  "MetricsPage": { o: [["runId", "run_id", 0], ["data", "data", { a: "MetricPoint" }], ["nextCursor", "next_cursor", 0], ["tailCursor", "tail_cursor", 0]] },
  "OptimStepRequest": { o: [["weightDecay", "weight_decay", 0], ["gradClipNorm", "grad_clip_norm", 0]] },
  "OptimStepResult": { o: [["gradNorm", "grad_norm", 0]] },
  "OptimizerSpec": { o: [["weightDecay", "weight_decay", 0], ["gradClip", "grad_clip", 0]] },
  "PhaseEvent": { o: [["runId", "run_id", 0], ["workersOnline", "workers_online", 0], ["queuePosition", "queue_position", 0], ["gpu", "gpu", "GpuInfo"]] },
  "PlanCostBreakdown": { o: [["trainUsd", "train_usd", 0], ["teacherUsd", "teacher_usd", 0], ["evalUsd", "eval_usd", 0]] },
  "PlanEvalRequest": { o: [["baselineEval", "baseline_eval", 0], ["gate", "gate", "EvalGateInput"], ["env", "env", "EvalEnvConfig"], ["datasetVersion", "dataset_version", 0], ["maxTokens", "max_tokens", 0], ["passThreshold", "pass_threshold", 0]] },
  "PlanEvalResponse": { o: [["taskSourceKind", "task_source_kind", 0], ["datasetVersion", "dataset_version", 0], ["estimatedTasks", "estimated_tasks", 0], ["estimatedModelCalls", "estimated_model_calls", 0], ["estimatedJudgeCalls", "estimated_judge_calls", 0], ["estimatedCostUsd", "estimated_cost_usd", 0], ["judgeModels", "judge_models", 0], ["localScorers", "local_scorers", 0], ["passThreshold", "pass_threshold", 0]] },
  "PlanRunRequest": { o: [["projectId", "project_id", 0], ["recipe", "recipe", "RecipeSpec"], ["split", "split", "SplitSpec"], ["maxCostUsd", "max_cost_usd", 0]] },
  "PlanRunResponse": { o: [["resolvedConfig", "resolved_config", "ResolvedRunConfig"], ["datasetVersion", "dataset_version", 0], ["usableRecords", "usable_records", 0], ["totalRecords", "total_records", 0], ["estimatedSteps", "estimated_steps", 0], ["estimatedTokens", "estimated_tokens", 0], ["estimatedCostUsd", "estimated_cost_usd", 0], ["estimatedDurationS", "estimated_duration_s", 0], ["minGpuMemoryGb", "min_gpu_memory_gb", 0], ["pricePerMillionTokens", "price_per_million_tokens", 0], ["trainedTokenFraction", "trained_token_fraction", 0], ["labeling", "labeling", { o: [["estimatedModelCalls", "estimated_model_calls", 0], ["estimatedJudgeCalls", "estimated_judge_calls", 0], ["estimatedCostUsd", "estimated_cost_usd", 0]] }], ["teacher", "teacher", { o: [["pricePerMillionTokens", "price_per_million_tokens", 0], ["estimatedTokens", "estimated_tokens", 0], ["estimatedCostUsd", "estimated_cost_usd", 0]] }], ["costBreakdown", "cost_breakdown", "PlanCostBreakdown"], ["routerSummary", "router_summary", "RouterPlanSummary"]] },
  "PostEvalOutputsRequest": { o: [["outputs", "outputs", { a: "ClientEvalOutputInput" }]] },
  "PostEvalScoresRequest": { o: [["scores", "scores", { a: { o: [["outputId", "output_id", 0]] } }]] },
  "PostEvalScoresResponse": { o: [["pendingLocalScores", "pending_local_scores", 0]] },
  "PpoLoss": { o: [["clipLow", "clip_low", 0], ["clipHigh", "clip_high", 0]] },
  "Project": { o: [["gitRef", "git_ref", 0]] },
  "ProjectExecution": { o: [["projectId", "project_id", 0], ["totalSteps", "total_steps", 0], ["parentArtifact", "parent_artifact", 0], ["parentId", "parent_id", 0], ["finalArtifact", "final_artifact", 0], ["parentPublication", "parent_publication", 0], ["parentProjectId", "parent_project_id", 0], ["parentStep", "parent_step", 0], ["parentCheckpoint", "parent_checkpoint", 0], ["costUsd", "cost_usd", 0], ["createdAt", "created_at", 0], ["finishedAt", "finished_at", 0]] },
  "ProjectList": { o: [["matchedName", "matched_name", 0], ["projects", "projects", { a: "Project" }]] },
  "PromoteModelVersion": { o: [["versionId", "version_id", 0]] },
  "PushDatasetRequest": { o: [["records", "records", { a: "DatasetRecord" }], ["uploadId", "upload_id", 0]] },
  "RecipeSpec": { o: [["adapter", "adapter", "AdapterSpec"], ["lrScale", "lr_scale", 0], ["batchSize", "batch_size", 0], ["trainOn", "train_on", 0], ["preserveThinking", "preserve_thinking", 0], ["reasoningEffort", "reasoning_effort", 0], ["checkpointTtlDays", "checkpoint_ttl_days", 0], ["maxQualityDrop", "max_quality_drop", 0], ["scoreRange", "score_range", 0], ["contextText", "context_text", 0], ["numTokens", "num_tokens", 0], ["rollout", "rollout", "RolloutSpec"], ["optimizer", "optimizer", "OptimizerSpec"], ["evalEvery", "eval_every", 0], ["loss", "loss", "LossSpec"], ["matryoshkaDims", "matryoshka_dims", 0], ["queryPrefix", "query_prefix", 0], ["docPrefix", "doc_prefix", 0], ["maxSeqLen", "max_seq_len", 0], ["maxNewTokens", "max_new_tokens", 0], ["slotToken", "slot_token", 0], ["validatorPattern", "validator_pattern", 0], ["systemPrompt", "system_prompt", 0], ["groupSize", "group_size", 0], ["maxTokens", "max_tokens", 0], ["klCoef", "kl_coef", 0], ["clipLow", "clip_low", 0], ["clipHigh", "clip_high", 0], ["skipZeroVar", "skip_zero_var", 0], ["maxSteps", "max_steps", 0], ["loggers", "loggers", { a: "LoggerSpec" }]] },
  "RenderDatasetRequest": { o: [["trainOn", "train_on", 0], ["preserveThinking", "preserve_thinking", 0], ["reasoningEffort", "reasoning_effort", 0]] },
  "RenderDatasetResponse": { o: [["templateRevision", "template_revision", 0], ["tokenCounts", "token_counts", 0], ["examples", "examples", { a: { o: [["recordId", "record_id", 0], ["templateRevision", "template_revision", 0], ["totalTokens", "total_tokens", 0], ["trainedTokens", "trained_tokens", 0], ["trainedFraction", "trained_fraction", 0]] } }]] },
  "RenderResult": { o: [["data", "data", { a: "RenderedDatum" }]] },
  "RenderedDatum": { o: [["media", "media", { a: "MediaItem" }]] },
  "ResolvedRunConfig": { o: [["ruleVersion", "rule_version", 0], ["datasetVersion", "dataset_version", 0], ["recipeKind", "recipe_kind", 0], ["templateRevision", "template_revision", 0], ["adapter", "adapter", { u: { o: { o: [["mergeOnExport", "merge_on_export", 0], ["trainMultimodalProjector", "train_multimodal_projector", 0], ["numTokens", "num_tokens", 0]] } } }], ["lrSource", "lr_source", 0], ["batchSize", "batch_size", 0], ["trainOn", "train_on", 0], ["preserveThinking", "preserve_thinking", 0], ["reasoningEffort", "reasoning_effort", 0], ["checkpointEverySteps", "checkpoint_every_steps", 0], ["evalEverySteps", "eval_every_steps", 0], ["optimizer", "optimizer", "OptimizerSpec"], ["checkpointTtlDays", "checkpoint_ttl_days", 0], ["split", "split", { o: [["evalFraction", "eval_fraction", 0], ["trainRecords", "train_records", 0], ["evalRecords", "eval_records", 0]] }], ["labelEvalId", "label_eval_id", 0], ["baseArtifact", "base_artifact", "BaseArtifact"], ["recipeParams", "recipe_params", 0], ["checkpointEvals", "checkpoint_evals", { a: { o: [["datasetVersion", "dataset_version", 0]] } }], ["loggers", "loggers", { a: "LoggerSpec" }], ["maxSeqLen", "max_seq_len", 0]] },
  "ResumeRunRequest": { o: [["maxCostUsd", "max_cost_usd", 0]] },
  "RetrievalMetrics": { o: [["recallAt1", "recall_at_1", 0], ["recallAt5", "recall_at_5", 0], ["recallAt10", "recall_at_10", 0], ["ndcgAt10", "ndcg_at_10", 0]] },
  "RolloutSpec": { u: { o: { o: [["maxNewTokens", "max_new_tokens", 0]] } } },
  "RouterCandidateBreakdown": { o: [["routedShare", "routed_share", 0], ["routedCount", "routed_count", 0], ["meanQuality", "mean_quality", 0], ["routedQuality", "routed_quality", 0], ["meanCostUsd", "mean_cost_usd", 0], ["meanPredictedProb", "mean_predicted_prob", 0]] },
  "RouterExample": { o: [["qualityKept", "quality_kept", 0]] },
  "RouterModelSummary": { o: [["meanScore", "mean_score", 0], ["missingCostRecords", "missing_cost_records", 0]] },
  "RouterParetoPoint": { o: [["routedQuality", "routed_quality", 0], ["qualityDrop", "quality_drop", 0], ["offloadRate", "offload_rate", 0], ["costSavingsPct", "cost_savings_pct", 0], ["routedShares", "routed_shares", 0]] },
  "RouterParetoSummary": { o: [["targetMaxDrop", "target_max_drop", 0], ["routedQuality", "routed_quality", 0], ["qualityDrop", "quality_drop", 0], ["qualityDropCi95", "quality_drop_ci95", 0], ["offloadRate", "offload_rate", 0], ["costSavingsPct", "cost_savings_pct", 0]] },
  "RouterPlanSummary": { o: [["totalGroups", "total_groups", 0], ["completeGroups", "complete_groups", 0], ["partialGroups", "partial_groups", 0], ["fallbackModel", "fallback_model", 0], ["missingFallbackGroups", "missing_fallback_groups", 0], ["missingCostRecords", "missing_cost_records", 0], ["allCandidatesPriced", "all_candidates_priced", 0], ["perModel", "per_model", { m: "RouterModelSummary" }], ["splitCounts", "split_counts", "RouterSplitCounts"], ["sessionSkew", "session_skew", "RouterSessionSkew"], ["estimatedPromptTokens", "estimated_prompt_tokens", "RouterPromptTokensSummary"]] },
  "RouterPromptTokensSummary": { o: [["estimatedTruncatedGroups", "estimated_truncated_groups", 0], ["maxSeqLen", "max_seq_len", 0], ["truncationSide", "truncation_side", 0], ["estimationMethod", "estimation_method", 0]] },
  "RouterReport": { o: [["backbone", "backbone", { o: [["servingRevision", "serving_revision", 0], ["maxSeqLen", "max_seq_len", 0]] }], ["data", "data", { o: [["maskedPairs", "masked_pairs", 0], ["completeReportPrompts", "complete_report_prompts", 0]] }], ["training", "training", { o: [["lrGrid", "lr_grid", 0], ["bestEpoch", "best_epoch", 0], ["epochsRun", "epochs_run", 0], ["maxEpochs", "max_epochs", 0], ["earlyStopped", "early_stopped", 0], ["curves", "curves", { a: { o: [["epochs", "epochs", { a: { o: [["trainLoss", "train_loss", 0], ["selectionLoss", "selection_loss", 0]] } }]] } }]] }], ["calibration", "calibration", { o: [["all", "all", { a: { o: [["meanPredicted", "mean_predicted", 0], ["meanObserved", "mean_observed", 0]] } }], ["candidates", "candidates", { m: { a: { o: [["meanPredicted", "mean_predicted", 0], ["meanObserved", "mean_observed", 0]] } } }]] }]] },
  "RouterSessionSkew": { o: [["uniqueSessions", "unique_sessions", 0], ["topSessionShare", "top_session_share", 0], ["maxSessionRecords", "max_session_records", 0]] },
  "RouterSplitCounts": { o: [["trainGroups", "train_groups", 0], ["selectionGroups", "selection_groups", 0], ["heldoutGroups", "heldout_groups", 0]] },
  "Run": { o: [["projectId", "project_id", 0], ["workspaceId", "workspace_id", 0], ["datasetId", "dataset_id", 0], ["datasetName", "dataset_name", 0], ["datasetVersion", "dataset_version", 0], ["recipeKind", "recipe_kind", 0], ["resolvedConfig", "resolved_config", "ResolvedRunConfig"], ["maxCostUsd", "max_cost_usd", 0], ["pricePerMillionTokens", "price_per_million_tokens", 0], ["tokensProcessed", "tokens_processed", 0], ["costUsd", "cost_usd", 0], ["currentStep", "current_step", 0], ["totalSteps", "total_steps", 0], ["maxAttempts", "max_attempts", 0], ["phaseSince", "phase_since", 0], ["lastInterruption", "last_interruption", "RunInterruption"], ["workersOnline", "workers_online", 0], ["queuePosition", "queue_position", 0], ["queueMessage", "queue_message", 0], ["minGpuMemoryGb", "min_gpu_memory_gb", 0], ["latestMetric", "latest_metric", "MetricPoint"], ["evalReport", "eval_report", "EvalReport"], ["checkpointEvals", "checkpoint_evals", { a: "CheckpointEvalResult" }], ["artifactId", "artifact_id", 0], ["createdAt", "created_at", 0], ["updatedAt", "updated_at", 0], ["finishedAt", "finished_at", 0], ["consoleUrl", "console_url", 0]] },
  "RunCounts": { o: [["byStatus", "by_status", { o: [["stoppedBudget", "stopped_budget", 0], ["stoppedBalance", "stopped_balance", 0]] }]] },
  "RunEvent": { d: ["type", { "phase": "PhaseEvent", "metric": "MetricEvent", "checkpoint": "CheckpointEvent", "attempt": "AttemptEvent", "warning": "WarningEvent", "log": "LogEvent", "completed": "CompletedEvent" }] },
  "RunEventsPage": { o: [["runId", "run_id", 0], ["data", "data", { a: "RunEvent" }], ["nextCursor", "next_cursor", 0], ["tailCursor", "tail_cursor", 0]] },
  "RunExample": { o: [["recordId", "record_id", 0], ["sessionId", "session_id", 0], ["embedding", "embedding", "EmbeddingExample"], ["router", "router", "RouterExample"], ["decision", "decision", "DecisionExample"]] },
  "RunExamplesPage": { o: [["runId", "run_id", 0], ["data", "data", { a: "RunExample" }], ["nextCursor", "next_cursor", 0]] },
  "RunInterruption": { o: [["resumeStep", "resume_step", 0]] },
  "SampleContinuation": { o: [["messages", "messages", { a: "ChatMessage" }], ["preserveThinking", "preserve_thinking", 0], ["reasoningEffort", "reasoning_effort", 0]] },
  "SamplePrompt": { u: { o: { o: [["media", "media", { a: "MediaItem" }], ["messages", "messages", { a: "ChatMessage" }], ["reasoningEffort", "reasoning_effort", 0], ["continue", "continue", "SampleContinuation"]] } } },
  "SampleRequest": { o: [["prompts", "prompts", { a: "SamplePrompt" }], ["numSamples", "num_samples", 0], ["maxTokens", "max_tokens", 0], ["topP", "top_p", 0], ["topK", "top_k", 0], ["topLogprobs", "top_logprobs", 0], ["promptLogprobs", "prompt_logprobs", 0]] },
  "SampleResult": { o: [["results", "results", { a: { o: [["promptTokens", "prompt_tokens", 0], ["promptLogprobs", "prompt_logprobs", 0], ["samples", "samples", { a: "TrainerSample" }]] } }]] },
  "SampledAssistantMessage": { o: [["reasoningContent", "reasoning_content", 0], ["toolCalls", "tool_calls", 0]] },
  "SaveStateRequest": { o: [["ttlS", "ttl_s", 0]] },
  "SaveStateResult": { o: [["checkpoint", "checkpoint", { o: [["expiresAt", "expires_at", 0]] }]] },
  "Snapshot": { o: [["trainerId", "trainer_id", 0], ["createdAt", "created_at", 0], ["lastSampleAt", "last_sample_at", 0], ["releasedAt", "released_at", 0]] },
  "SnapshotSampleRequest": { o: [["prompts", "prompts", { a: "SamplePrompt" }], ["numSamples", "num_samples", 0], ["maxTokens", "max_tokens", 0], ["topP", "top_p", 0], ["topK", "top_k", 0], ["topLogprobs", "top_logprobs", 0], ["promptLogprobs", "prompt_logprobs", 0], ["requestKey", "request_key", 0], ["deadlineS", "deadline_s", 0]] },
  "Source": { o: [["workspaceId", "workspace_id", 0], ["sampleRate", "sample_rate", 0], ["maxRecordsPerSync", "max_records_per_sync", 0], ["maxRecordsPerDay", "max_records_per_day", 0], ["recordsToday", "records_today", 0], ["versionInterval", "version_interval", 0], ["pendingRecords", "pending_records", 0], ["nextSyncAt", "next_sync_at", 0], ["pausedReason", "paused_reason", 0], ["lastError", "last_error", 0], ["lastErrorAt", "last_error_at", 0], ["consecutiveFailures", "consecutive_failures", 0], ["pendingFull", "pending_full", 0], ["lastSyncedAt", "last_synced_at", 0], ["reconciliationSeconds", "reconciliation_seconds", 0], ["lastSync", "last_sync", "SourceSync"], ["createdAt", "created_at", 0], ["updatedAt", "updated_at", 0]] },
  "SourceManifest": { o: [["uploadId", "upload_id", 0], ["files", "files", { a: "SourceManifestFile" }]] },
  "SourceManifestFile": { o: [["uploadId", "upload_id", 0]] },
  "SourceSync": { o: [["importId", "import_id", 0], ["datasetVersion", "dataset_version", 0], ["createdAt", "created_at", 0], ["finishedAt", "finished_at", 0], ["sync", "sync", "SourceSyncStats"]] },
  "SourceSyncInvocation": { o: [["retryAfterSeconds", "retry_after_seconds", 0]] },
  "SourceSyncStats": { o: [["fetchedTraces", "fetched_traces", 0], ["fetchedScores", "fetched_scores", 0], ["newRows", "new_rows", 0], ["updatedRows", "updated_rows", 0], ["filteredRows", "filtered_rows", 0], ["deferredRows", "deferred_rows", 0], ["sampledOutRows", "sampled_out_rows", 0], ["cappedRows", "capped_rows", 0], ["errorCount", "error_count", 0], ["reconciledFrom", "reconciled_from", 0], ["hasMore", "has_more", 0]] },
  "SplitSpec": { o: [["evalFraction", "eval_fraction", 0]] },
  "StableReinforceLoss": { o: [["clipLow", "clip_low", 0], ["clipHigh", "clip_high", 0], ["klCoef", "kl_coef", 0]] },
  "SyncSourceRequest": { o: [["manifest", "manifest", "SourceManifest"]] },
  "TopLogprob": { o: [["tokenId", "token_id", 0]] },
  "TrainableModel": { o: [["hfRepo", "hf_repo", 0], ["defaultFor", "default_for", 0], ["pricePerMillionTokensUsd", "price_per_million_tokens_usd", 0], ["maxContextTokens", "max_context_tokens", 0], ["templateRevision", "template_revision", 0], ["calibratedLrs", "calibrated_lrs", 0], ["minGpuMemoryGb", "min_gpu_memory_gb", 0], ["defaultPooling", "default_pooling", 0]] },
  "Trainer": { o: [["projectId", "project_id", 0], ["adapter", "adapter", { o: [["trainMultimodalProjector", "train_multimodal_projector", 0]] }], ["totalSteps", "total_steps", 0], ["nextSeq", "next_seq", 0], ["pendingOps", "pending_ops", 0], ["maxSnapshots", "max_snapshots", 0], ["snapshotTtlS", "snapshot_ttl_s", 0], ["checkpointTtlS", "checkpoint_ttl_s", 0], ["sampleQueue", "sample_queue", 0], ["utilization", "utilization", { o: [["trainS", "train_s", 0], ["sampleS", "sample_s", 0], ["readyS", "ready_s", 0]] }], ["usage", "usage", "TrainerUsage"], ["maxCostUsd", "max_cost_usd", 0], ["reservedCostUsd", "reserved_cost_usd", 0], ["pricePerMillionTokens", "price_per_million_tokens", 0], ["calibratedLrs", "calibrated_lrs", 0], ["idleTimeoutS", "idle_timeout_s", 0], ["maxSeqLen", "max_seq_len", 0], ["templateRevision", "template_revision", 0], ["stopTokenIds", "stop_token_ids", 0], ["queueMessage", "queue_message", 0], ["fromArtifact", "from_artifact", 0], ["fromCheckpoint", "from_checkpoint", 0], ["lastCheckpoint", "last_checkpoint", 0], ["createdAt", "created_at", 0], ["closedAt", "closed_at", 0], ["loggedMetrics", "logged_metrics", 0], ["consoleUrl", "console_url", 0]] },
  "TrainerAdapter": { o: [["trainMultimodalProjector", "train_multimodal_projector", 0]] },
  "TrainerEndpointTokenResponse": { o: [["expiresAt", "expires_at", 0], ["trainerId", "trainer_id", 0], ["snapshotSeq", "snapshot_seq", 0], ["openaiBaseUrl", "openai_base_url", 0], ["anthropicBaseUrl", "anthropic_base_url", 0]] },
  "TrainerLoss": { d: ["type", { "infonce": 0, "cross_entropy": 0, "linear": 0, "importance_sampling": 0, "ppo": "PpoLoss", "cispo": "CispoLoss", "dro": 0, "stable_reinforce": "StableReinforceLoss", "simpo": 0, "orpo": 0, "kto": "KtoLoss", "npo": 0, "kl_anchor": 0 }] },
  "TrainerLossMetrics": { o: [["trainedTokens", "trained_tokens", 0], ["tokenAccuracy", "token_accuracy", 0], ["klSampleTrain", "kl_sample_train", 0], ["klSampleTrainV2", "kl_sample_train_v2", 0], ["sampleTrainMaxDiff", "sample_train_max_diff", 0], ["ratioMean", "ratio_mean", 0], ["ratioMax", "ratio_max", 0], ["clipFraction", "clip_fraction", 0], ["preferenceAccuracy", "preference_accuracy", 0], ["marginMean", "margin_mean", 0], ["chosenRewardMean", "chosen_reward_mean", 0], ["rejectedRewardMean", "rejected_reward_mean", 0], ["sftLossMean", "sft_loss_mean", 0], ["orLossMean", "or_loss_mean", 0], ["klRef", "kl_ref", 0], ["refDiffMax", "ref_diff_max", 0]] },
  "TrainerOp": { o: [["trainerId", "trainer_id", 0], ["snapshotSeq", "snapshot_seq", 0], ["requestKey", "request_key", 0], ["result", "result", "TrainerOpResult"], ["resultUrl", "result_url", 0], ["usage", "usage", "TrainerUsage"], ["computeMs", "compute_ms", 0], ["createdAt", "created_at", 0], ["startedAt", "started_at", 0], ["finishedAt", "finished_at", 0]] },
  "TrainerOpResult": { d: ["type", { "forward_backward": "ForwardBackwardResult", "forward": "ForwardResult", "optim_step": "OptimStepResult", "sample": "SampleResult", "save_state": "SaveStateResult", "export": "ExportResult", "render": "RenderResult", "snapshot": 0 }] },
  "TrainerRenderRequest": { o: [["data", "data", { a: { o: [["messages", "messages", { a: "ChatMessage" }], ["trainOn", "train_on", 0], ["reasoningEffort", "reasoning_effort", 0]] } }]] },
  "TrainerSample": { o: [["topLogprobs", "top_logprobs", { a: { a: "TopLogprob" } }], ["finishReason", "finish_reason", 0], ["message", "message", "SampledAssistantMessage"]] },
  "TrainerSessionSegment": { o: [["samplingLogprobs", "sampling_logprobs", 0], ["turnIds", "turn_ids", 0], ["media", "media", { a: "MediaItem" }]] },
  "TrainerSessionTrajectory": { o: [["rolloutId", "rollout_id", 0], ["sessionId", "session_id", 0], ["segments", "segments", { a: "TrainerSessionSegment" }], ["finishReason", "finish_reason", 0], ["usage", "usage", { o: [["promptTokens", "prompt_tokens", 0], ["completionTokens", "completion_tokens", 0], ["costUsd", "cost_usd", 0]] }]] },
  "TrainerSessionsResponse": { o: [["data", "data", { a: "TrainerSessionTrajectory" }]] },
  "TrainerUsage": { o: [["costUsd", "cost_usd", 0], ["promptTokens", "prompt_tokens", 0], ["sampledTokens", "sampled_tokens", 0]] },
  "TrajectoryInput": { o: [["messages", "messages", { a: "ChatMessage" }]] },
  "TrajectoryOutput": { o: [["turns", "turns", { a: "ChatMessage" }]] },
  "UpdateCheckpointRequest": { o: [["ttlS", "ttl_s", 0]] },
  "UpdateIntegrationRequest": { o: [["credentials", "credentials", "IntegrationCredentials"]] },
  "UpdateSourceRequest": { o: [["sampleRate", "sample_rate", 0], ["maxRecordsPerSync", "max_records_per_sync", 0], ["maxRecordsPerDay", "max_records_per_day", 0], ["versionInterval", "version_interval", 0]] },
  "UploadTicket": { o: [["uploadId", "upload_id", 0], ["expiresAt", "expires_at", 0]] },
  "UsageGroup": { o: [["costUsd", "cost_usd", 0]] },
  "UsageKindTotal": { o: [["costUsd", "cost_usd", 0]] },
  "UsageRecord": { o: [["refId", "ref_id", 0], ["refName", "ref_name", 0], ["runId", "run_id", 0], ["tokensFrom", "tokens_from", 0], ["tokensThrough", "tokens_through", 0], ["promptTokens", "prompt_tokens", 0], ["sampledTokens", "sampled_tokens", 0], ["costUsd", "cost_usd", 0], ["priceVersion", "price_version", 0], ["billedBy", "billed_by", 0], ["idempotencyKey", "idempotency_key", 0], ["createdAt", "created_at", 0]] },
  "UsageRefTotal": { o: [["costUsd", "cost_usd", 0]] },
  "UsageSummary": { o: [["costUsd", "cost_usd", 0], ["sampledTokens", "sampled_tokens", 0], ["byKind", "by_kind", { a: "UsageKindTotal" }], ["topRuns", "top_runs", { a: "UsageRefTotal" }], ["topEvals", "top_evals", { a: "UsageRefTotal" }], ["groupBy", "group_by", 0], ["groups", "groups", { a: "UsageGroup" }]] },
  "WaitTrainerOpsRequest": { o: [["waitS", "wait_s", 0]] },
  "WarningEvent": { o: [["runId", "run_id", 0]] },
  "WhoamiResponse": { o: [["workspaceId", "workspace_id", 0], ["workspaceName", "workspace_name", 0], ["authKind", "auth_kind", 0], ["deploymentMode", "deployment_mode", 0], ["consoleUrl", "console_url", 0]] },
};

export interface ClearTrainerSessionsParams {
  session?: string | undefined;
}

export interface CountRunsParams {
  /** Only items whose name contains this text (any case), or whose id is exactly this. */
  q?: string | undefined;
}

export type CreatePublicationRequest = {
  runIds: Array<string>;
  compareParent?: boolean | undefined;
  reviewed?: boolean | undefined;
  listed?: boolean | undefined;
  checkpointId?: string | undefined;
  finalArtifact?: string | undefined;
};

export type CreatePublicationResponse = Record<string, unknown>;

export type ExportCheckpointStateResponse = Record<string, unknown>;

export interface GetEnvironmentParams {
  /** When true, include a short-lived presigned S3 download URL (`bundle_url`) for the `.tar.gz` bundle. */
  includeBundleUrl?: boolean | undefined;
}

export interface GetPublicationParams {
  source?: boolean | undefined;
}

export type GetPublicationResponse = Record<string, unknown>;

export interface GetTrainerOpParams {
  /** Seconds to wait for the op to finish (long-poll, at most 30); it answers as soon as it is done or failed. */
  wait?: number | undefined;
}

export interface GetUsageSummaryParams {
  /** Start of the period (inclusive): YYYY-MM-DD (UTC) or an ISO 8601 timestamp. */
  from?: string | undefined;
  /** End of the period: a date YYYY-MM-DD covers that whole UTC day; a timestamp is exclusive. */
  to?: string | undefined;
  groupBy?: "day" | "week" | "month" | "model" | "recipe" | "kind" | undefined;
}

export type ImportCheckpointStateRequest = Record<string, unknown>;

export type ImportCheckpointStateResponse = Record<string, unknown>;

export type ImportPublicationRequest = {
  publicationId: string;
};

export type ImportPublicationResponse = Record<string, unknown>;

export interface ListApiKeysParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
}

export type ListApiKeysResponse = {
  data: Array<ApiKey>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListArtifactImportsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Only these statuses, comma-separated: queued, running, completed, failed. */
  status?: string | undefined;
}

export type ListArtifactImportsResponse = {
  data: Array<ArtifactImport>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListArtifactsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  name?: string | undefined;
  /** Only items whose name contains this text (any case), or whose id is exactly this. */
  q?: string | undefined;
}

export type ListArtifactsResponse = {
  data: Array<Artifact>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export type ListBaseModelsResponse = {
  data: Array<TrainableModel>;
};

export interface ListDatasetRecordsParams {
  version?: number | undefined;
  /** Page size (default 100). Values above 1000 are clamped to 1000. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Return just this exact record ID from the selected version. */
  id?: string | undefined;
  /** Include original provider objects when present. */
  includeRaw?: boolean | undefined;
}

export interface ListDatasetVersionsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
}

export type ListDatasetVersionsResponse = {
  data: Array<DatasetVersionSummary>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListDatasetsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Only items whose name contains this text (any case), or whose id is exactly this. */
  q?: string | undefined;
}

export type ListDatasetsResponse = {
  data: Array<Dataset>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListEnvironmentsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  name?: string | undefined;
  /** Only items whose name contains this text (any case), or whose id is exactly this. */
  q?: string | undefined;
}

export type ListEnvironmentsResponse = {
  data: Array<Environment>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListEvalFailuresParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  model?: string | undefined;
  threshold?: number | undefined;
}

export type ListEvalFailuresResponse = {
  evalId: string;
  data: Array<EvalTaskOutcome>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListEvalOutputsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  model?: string | undefined;
  missingScorer?: string | undefined;
  fields?: "key" | undefined;
}

export type ListEvalOutputsResponse = {
  data: Array<EvalOutput>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListEvalResultsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  model?: string | undefined;
}

export type ListEvalResultsResponse = {
  data: Array<EvalTaskOutcome>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListEvalsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Only these statuses, comma-separated: queued, running, awaiting_outputs, awaiting_scores, completed, failed, cancelled. */
  status?: string | undefined;
  /** Only items whose name contains this text (any case), or whose id is exactly this. */
  q?: string | undefined;
}

export type ListEvalsResponse = {
  data: Array<EvalRun>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListImportsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Only these statuses, comma-separated: queued, running, completed, failed. */
  status?: string | undefined;
  /** Only imports into this dataset. */
  dataset?: string | undefined;
}

export type ListImportsResponse = {
  data: Array<ImportJob>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListIntegrationsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  provider?: "langfuse" | "langsmith" | "braintrust" | "posthog" | "huggingface" | "wandb" | "mlflow" | undefined;
}

export type ListIntegrationsResponse = {
  data: Array<Integration>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListProjectRunsParams {
  /** Select one run by ID to include its private source snapshot. */
  runId?: string | undefined;
}

export type ListProjectRunsResponse = {
  projectId: string;
  data: Array<ProjectExecution>;
};

export interface ListProjectsParams {
  /** Match this exact project slug in the workspace. Legacy names that are not slugs match no projects. */
  name?: string | undefined;
}

export type ListPublicProjectsResponse = Record<string, unknown>;

export type ListPublicRunsResponse = Record<string, unknown>;

export type ListPublicationsResponse = Record<string, unknown>;

export interface ListRunCheckpointsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
}

export type ListRunCheckpointsResponse = {
  data: Array<Checkpoint>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListRunEventsParams {
  cursor?: string | undefined;
  /** Page size (default 1000). Values above 5000 are clamped to 5000. */
  limit?: number | undefined;
}

export interface ListRunExamplesParams {
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Only the tuning (selection) or final evaluation (report) fold. */
  fold?: "selection" | "report" | undefined;
  /** Only the example with this exact ID from a previous page. */
  exampleId?: string | undefined;
  /** Case-insensitive text in a message or the record id. */
  q?: string | undefined;
  /** Router: disagree (the pick isn't the oracle's), cheap (not sent to the fallback), strong (sent to the fallback), quality_lost. Decision: wrong, low_confidence (confidence below 0.6); with `question`, only that question's answer counts. */
  filter?: "disagree" | "cheap" | "strong" | "quality_lost" | "wrong" | "low_confidence" | "improved" | "regressed" | "unchanged" | undefined;
  /** Router runs: only examples the router sent to this model. Combines with `filter`. */
  pick?: string | undefined;
  /** Decision runs: only examples answering this question. */
  question?: string | undefined;
  /** With `question`: only examples whose label is this option. */
  class?: string | undefined;
}

export interface ListRunMetricsParams {
  cursor?: string | undefined;
  afterStep?: number | undefined;
  /** Page size (default 1000). Values above 5000 are clamped to 5000. */
  limit?: number | undefined;
  /** Return the whole curve after `cursor` as one page, thinned to at most this many points spaced evenly from the newest (plus as many eval points, thinned the same way). Points a resumed attempt replayed are left out, so steps only increase. `limit` is ignored and `next_cursor` is null. Compare runs or draw a long run without paging every point. */
  maxPoints?: number | undefined;
}

export interface ListRunsParams {
  /** Restrict results to this project ID before pagination. */
  projectId?: string | undefined;
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Only these statuses, comma-separated: queued, running, completed, failed, cancelled, stopped_budget, stopped_balance. */
  status?: string | undefined;
  /** Only items whose name contains this text (any case), or whose id is exactly this. */
  q?: string | undefined;
}

export type ListRunsResponse = {
  data: Array<Run>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListSourcesParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  dataset?: string | undefined;
}

export type ListSourcesResponse = {
  data: Array<Source>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListTrainerOpsParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Only finished ops after this seq, ascending; with `wait`, answers once the first is done (one long-poll resolves every future). */
  afterSeq?: number | undefined;
  /** Seconds to wait for the op to finish (long-poll, at most 30); it answers as soon as it is done or failed. */
  wait?: number | undefined;
}

export type ListTrainerOpsResponse = {
  data: Array<TrainerOp>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListTrainerSessionTrajectoriesParams {
  session?: string | undefined;
}

export type ListTrainerSnapshotsResponse = {
  data: Array<Snapshot>;
};

export interface ListTrainersParams {
  /** Restrict results to this project ID before pagination. */
  projectId?: string | undefined;
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Only items whose name contains this text (any case), or whose id is exactly this. */
  q?: string | undefined;
}

export type ListTrainersResponse = {
  data: Array<Trainer>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export interface ListUsageParams {
  /** Page size (default 50). Values above 200 are clamped to 200. */
  limit?: number | undefined;
  cursor?: string | undefined;
  /** Start of the period (inclusive): YYYY-MM-DD (UTC) or an ISO 8601 timestamp. */
  from?: string | undefined;
  /** End of the period: a date YYYY-MM-DD covers that whole UTC day; a timestamp is exclusive. */
  to?: string | undefined;
  /** Only usage billed for this run (its training and the evals it started: labeling, teacher answers, checkpoint evals) or trainer (`trn_...`). */
  runId?: string | undefined;
  evalId?: string | undefined;
  kind?: "training" | "trainer" | "eval" | "scoring" | "labeling" | "teacher" | undefined;
}

export type ListUsageResponse = {
  data: Array<UsageRecord>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
};

export type RevokePublicationResponse = Record<string, unknown>;

export type WaitTrainerOpsResponse = {
  data: Array<TrainerOp>;
};

/** Largest `limit` accepted by `listApiKeys` (the server clamps larger values). */
export const LIST_API_KEYS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listArtifactImports` (the server clamps larger values). */
export const LIST_ARTIFACT_IMPORTS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listArtifacts` (the server clamps larger values). */
export const LIST_ARTIFACTS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listDatasetRecords` (the server clamps larger values). */
export const LIST_DATASET_RECORDS_LIMIT_MAX = 1000;
/** Largest `limit` accepted by `listDatasetVersions` (the server clamps larger values). */
export const LIST_DATASET_VERSIONS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listDatasets` (the server clamps larger values). */
export const LIST_DATASETS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listEnvironments` (the server clamps larger values). */
export const LIST_ENVIRONMENTS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listEvalFailures` (the server clamps larger values). */
export const LIST_EVAL_FAILURES_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listEvalOutputs` (the server clamps larger values). */
export const LIST_EVAL_OUTPUTS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listEvalResults` (the server clamps larger values). */
export const LIST_EVAL_RESULTS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listEvals` (the server clamps larger values). */
export const LIST_EVALS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listImports` (the server clamps larger values). */
export const LIST_IMPORTS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listIntegrations` (the server clamps larger values). */
export const LIST_INTEGRATIONS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listRunCheckpoints` (the server clamps larger values). */
export const LIST_RUN_CHECKPOINTS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listRunEvents` (the server clamps larger values). */
export const LIST_RUN_EVENTS_LIMIT_MAX = 5000;
/** Largest `limit` accepted by `listRunExamples` (the server clamps larger values). */
export const LIST_RUN_EXAMPLES_LIMIT_MAX = 500;
/** Largest `limit` accepted by `listRunMetrics` (the server clamps larger values). */
export const LIST_RUN_METRICS_LIMIT_MAX = 5000;
/** Largest `max_points` accepted by `listRunMetrics` (the server clamps larger values). */
export const LIST_RUN_METRICS_MAX_POINTS_MAX = 5000;
/** Largest `limit` accepted by `listRuns` (the server clamps larger values). */
export const LIST_RUNS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listSources` (the server clamps larger values). */
export const LIST_SOURCES_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listTrainerOps` (the server clamps larger values). */
export const LIST_TRAINER_OPS_LIMIT_MAX = 200;
/** Largest `after_seq` accepted by `listTrainerOps` (the server clamps larger values). */
export const LIST_TRAINER_OPS_AFTER_SEQ_MAX = 2147483647;
/** Largest `limit` accepted by `listTrainers` (the server clamps larger values). */
export const LIST_TRAINERS_LIMIT_MAX = 200;
/** Largest `limit` accepted by `listUsage` (the server clamps larger values). */
export const LIST_USAGE_LIMIT_MAX = 200;

/** Low-level client: one typed method per OpenAPI operation. */
export class ApiClient {
  readonly transport: TransportLike;

  constructor(transport: TransportLike) {
    this.transport = transport;
  }

  /**
   * Cancel a queued, running, awaiting_outputs or awaiting_scores evaluation
   *
   * `POST /v1/evals/{id}/cancel`
   */
  async cancelEval(id: string, options?: RequestOptions): Promise<EvalRun> {
    const data = await this.transport.json({ method: "POST", path: `/v1/evals/${encodePathParam(id, "id")}/cancel`, idempotent: true }, options);
    return convertKeys(CODEC, "EvalRun", data, "decode") as EvalRun;
  }

  /**
   * Cancel a training run (a running attempt is stopped and billed)
   *
   * `POST /v1/runs/{id}/cancel`
   */
  async cancelRun(id: string, options?: RequestOptions): Promise<Run> {
    const data = await this.transport.json({ method: "POST", path: `/v1/runs/${encodePathParam(id, "id")}/cancel`, idempotent: true }, options);
    return convertKeys(CODEC, "Run", data, "decode") as Run;
  }

  /**
   * Clear recorded trajectories for all sessions (or one ?session=...) on a trainer
   *
   * `DELETE /v1/trainers/{id}/sessions`
   */
  async clearTrainerSessions(id: string, params?: ClearTrainerSessionsParams, options?: RequestOptions): Promise<ClearTrainerSessionsResponse> {
    const data = await this.transport.json({ method: "DELETE", path: `/v1/trainers/${encodePathParam(id, "id")}/sessions`, query: [["session", params?.session]] }, options);
    return data as ClearTrainerSessionsResponse;
  }

  /**
   * Close a trainer: run the ops already submitted (or fail them with abort), save the final state, release the GPU
   *
   * `POST /v1/trainers/{id}/close`
   */
  async closeTrainer(id: string, body?: CloseTrainerRequest, options?: RequestOptions): Promise<Trainer> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/close`, json: body, idempotent: true }, options);
    return convertKeys(CODEC, "Trainer", data, "decode") as Trainer;
  }

  /**
   * Finalize an env-mode eval once all expected outputs are posted (or queue it for judge scoring)
   *
   * `POST /v1/evals/{id}/complete`
   */
  async completeEval(id: string, body: CompleteEvalRequest, options?: RequestOptions): Promise<EvalRun> {
    const data = await this.transport.json({ method: "POST", path: `/v1/evals/${encodePathParam(id, "id")}/complete`, json: body, idempotent: true }, options);
    return convertKeys(CODEC, "EvalRun", data, "decode") as EvalRun;
  }

  /**
   * Count the workspace's runs per status
   *
   * `GET /v1/runs/counts`
   */
  async countRuns(params?: CountRunsParams, options?: RequestOptions): Promise<RunCounts> {
    const data = await this.transport.json({ method: "GET", path: `/v1/runs/counts`, query: [["q", params?.q]] }, options);
    return convertKeys(CODEC, "RunCounts", data, "decode") as RunCounts;
  }

  /**
   * Create a workspace API key (trainer worker keys are platform config, not keys)
   *
   * `POST /v1/keys`
   */
  async createApiKey(body: CreateApiKeyRequest, options?: RequestOptions): Promise<CreatedApiKey> {
    const data = await this.transport.json({ method: "POST", path: `/v1/keys`, json: convertKeys(CODEC, "CreateApiKeyRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "CreatedApiKey", data, "decode") as CreatedApiKey;
  }

  /**
   * Register uploaded files or a Hugging Face repo as an artifact (async import job)
   *
   * `POST /v1/artifact-imports`
   */
  async createArtifactImport(body: CreateArtifactImportRequest, options?: RequestOptions): Promise<ArtifactImport> {
    const data = await this.transport.json({ method: "POST", path: `/v1/artifact-imports`, json: convertKeys(CODEC, "CreateArtifactImportRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "ArtifactImport", data, "decode") as ArtifactImport;
  }

  /**
   * Create an empty dataset
   *
   * `POST /v1/datasets`
   */
  async createDataset(body: CreateDatasetRequest, options?: RequestOptions): Promise<Dataset> {
    const data = await this.transport.json({ method: "POST", path: `/v1/datasets`, json: body, idempotent: true }, options);
    return convertKeys(CODEC, "Dataset", data, "decode") as Dataset;
  }

  /**
   * Export a dataset version as downloadable files
   *
   * `POST /v1/datasets/{name}/exports`
   */
  async createDatasetExport(name: string, body: CreateDatasetExportRequest, options?: RequestOptions): Promise<DatasetExport> {
    const data = await this.transport.json({ method: "POST", path: `/v1/datasets/${encodePathParam(name, "name")}/exports`, json: convertKeys(CODEC, "CreateDatasetExportRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "DatasetExport", data, "decode") as DatasetExport;
  }

  /**
   * Import an uploaded file or a Hugging Face dataset into a dataset (async job)
   *
   * `POST /v1/datasets/{name}/imports`
   */
  async createDatasetImport(name: string, body: CreateImportRequest, options?: RequestOptions): Promise<ImportJob> {
    const data = await this.transport.json({ method: "POST", path: `/v1/datasets/${encodePathParam(name, "name")}/imports`, json: convertKeys(CODEC, "CreateImportRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "ImportJob", data, "decode") as ImportJob;
  }

  /**
   * Connect an observability provider to a dataset
   *
   * `POST /v1/datasets/{name}/sources`
   */
  async createDatasetSource(name: string, body: CreateSourceRequest, options?: RequestOptions): Promise<Source> {
    const data = await this.transport.json({ method: "POST", path: `/v1/datasets/${encodePathParam(name, "name")}/sources`, json: convertKeys(CODEC, "CreateSourceRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "Source", data, "decode") as Source;
  }

  /**
   * Create a one-hour inference key for the CLI deploy playground
   *
   * `POST /v1/deployments/playground-credential`
   */
  async createDeploymentPlaygroundCredential(options?: RequestOptions): Promise<DeploymentPlaygroundCredential> {
    const data = await this.transport.json({ method: "POST", path: `/v1/deployments/playground-credential`, idempotent: true }, options);
    return convertKeys(CODEC, "DeploymentPlaygroundCredential", data, "decode") as DeploymentPlaygroundCredential;
  }

  /**
   * Register a versioned Harbor or sandbox environment bundle
   *
   * `POST /v1/environments`
   */
  async createEnvironment(body: CreateEnvironmentRequest, options?: RequestOptions): Promise<Environment> {
    const data = await this.transport.json({ method: "POST", path: `/v1/environments`, json: convertKeys(CODEC, "CreateEnvironmentRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "Environment", data, "decode") as Environment;
  }

  /**
   * Queue an evaluation across models on a pinned dataset version (executed by the server)
   *
   * `POST /v1/evals`
   */
  async createEval(body: PlanEvalRequest, options?: RequestOptions): Promise<EvalRun> {
    const data = await this.transport.json({ method: "POST", path: `/v1/evals`, json: convertKeys(CODEC, "PlanEvalRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "EvalRun", data, "decode") as EvalRun;
  }

  /**
   * Connect a provider (credentials are write-only)
   *
   * `POST /v1/integrations`
   */
  async createIntegration(body: CreateIntegrationRequest, options?: RequestOptions): Promise<Integration> {
    const data = await this.transport.json({ method: "POST", path: `/v1/integrations`, json: convertKeys(CODEC, "CreateIntegrationRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "Integration", data, "decode") as Integration;
  }

  /**
   * Create a project with a slug unique within this workspace
   *
   * `POST /v1/projects`
   */
  async createProject(body: CreateProjectRequest, options?: RequestOptions): Promise<Project> {
    const data = await this.transport.json({ method: "POST", path: `/v1/projects`, json: convertKeys(CODEC, "CreateProjectRequest", body, "encode") }, options);
    return convertKeys(CODEC, "Project", data, "decode") as Project;
  }

  /**
   * Share live metrics. Forks also grant perpetual copies of reviewed code and selected state.
   *
   * `POST /v1/publications`
   */
  async createPublication(body: CreatePublicationRequest, options?: RequestOptions): Promise<CreatePublicationResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/publications`, json: convertKeys(CODEC, { o: [["runIds", "run_ids", 0], ["compareParent", "compare_parent", 0], ["checkpointId", "checkpoint_id", 0], ["finalArtifact", "final_artifact", 0]] }, body, "encode"), idempotent: true }, options);
    return data as CreatePublicationResponse;
  }

  /**
   * Create and enqueue a training run (pins the dataset version)
   *
   * `POST /v1/runs`
   */
  async createRun(body: PlanRunRequest, options?: RequestOptions): Promise<Run> {
    const data = await this.transport.json({ method: "POST", path: `/v1/runs`, json: convertKeys(CODEC, "PlanRunRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "Run", data, "decode") as Run;
  }

  /**
   * Start an interactive language model or embedding trainer
   *
   * `POST /v1/trainers`
   */
  async createTrainer(body: CreateTrainerRequest, options?: RequestOptions): Promise<Trainer> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers`, json: convertKeys(CODEC, "CreateTrainerRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "Trainer", data, "decode") as Trainer;
  }

  /**
   * Mint a short-lived token scoped strictly to OpenAI/Anthropic sampling on this trainer
   *
   * `POST /v1/trainers/{id}/endpoint-tokens`
   */
  async createTrainerEndpointToken(id: string, body?: CreateTrainerEndpointTokenRequest, options?: RequestOptions): Promise<TrainerEndpointTokenResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/endpoint-tokens`, json: convertKeys(CODEC, "CreateTrainerEndpointTokenRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "TrainerEndpointTokenResponse", data, "decode") as TrainerEndpointTokenResponse;
  }

  /**
   * Get an upload URL for a file to import (PUT the bytes, then create a dataset import, artifact import, or environment)
   *
   * `POST /v1/uploads`
   */
  async createUpload(body: CreateUploadRequest, options?: RequestOptions): Promise<UploadTicket> {
    const data = await this.transport.json({ method: "POST", path: `/v1/uploads`, json: convertKeys(CODEC, "CreateUploadRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "UploadTicket", data, "decode") as UploadTicket;
  }

  /**
   * Delete a dataset and its versions (409 while referenced by runs, evals, sources, or active imports)
   *
   * `DELETE /v1/datasets/{name}`
   */
  async deleteDataset(name: string, options?: RequestOptions): Promise<void> {
    await this.transport.json({ method: "DELETE", path: `/v1/datasets/${encodePathParam(name, "name")}` }, options);
  }

  /**
   * Soft-delete a registered environment
   *
   * `DELETE /v1/environments/{id}`
   */
  async deleteEnvironment(id: string, options?: RequestOptions): Promise<DeleteEnvironmentResponse> {
    const data = await this.transport.json({ method: "DELETE", path: `/v1/environments/${encodePathParam(id, "id")}` }, options);
    return data as DeleteEnvironmentResponse;
  }

  /**
   * Delete an integration (409 integration_in_use, with `used_by`, while anything uses it)
   *
   * `DELETE /v1/integrations/{name}`
   */
  async deleteIntegration(name: string, options?: RequestOptions): Promise<void> {
    await this.transport.json({ method: "DELETE", path: `/v1/integrations/${encodePathParam(name, "name")}` }, options);
  }

  /**
   * Remove a source (its dataset and versions stay)
   *
   * `DELETE /v1/sources/{id}`
   */
  async deleteSource(id: string, options?: RequestOptions): Promise<void> {
    await this.transport.json({ method: "DELETE", path: `/v1/sources/${encodePathParam(id, "id")}` }, options);
  }

  /**
   * Clear recorded trajectories for one trainer session
   *
   * `DELETE /v1/trainers/{id}/sessions/{session_id}`
   */
  async deleteTrainerSession(id: string, sessionId: string, options?: RequestOptions): Promise<ClearTrainerSessionsResponse> {
    const data = await this.transport.json({ method: "DELETE", path: `/v1/trainers/${encodePathParam(id, "id")}/sessions/${encodePathParam(sessionId, "session_id")}` }, options);
    return data as ClearTrainerSessionsResponse;
  }

  /**
   * Download an artifact bundle (.grad.tar.gz); verify X-Artifact-Sha256
   *
   * `GET /v1/artifacts/{id}/download`
   */
  downloadArtifact(id: string, options?: StreamOptions): Promise<RawResponse> {
    return this.transport.raw({ method: "GET", path: `/v1/artifacts/${encodePathParam(id, "id")}/download`, accept: "application/octet-stream" }, options);
  }

  /**
   * Read a verified trainer state archive up to 20 MiB as a self-hosted administrator
   *
   * `GET /v1/checkpoints/{id}/state`
   */
  async exportCheckpointState(id: string, options?: RequestOptions): Promise<ExportCheckpointStateResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/checkpoints/${encodePathParam(id, "id")}/state` }, options);
    return data as ExportCheckpointStateResponse;
  }

  /**
   * Save a filtered view of a dataset version
   *
   * `POST /v1/datasets/{name}/filter`
   */
  async filterDataset(name: string, body: FilterDatasetRequest, options?: RequestOptions): Promise<Dataset> {
    const data = await this.transport.json({ method: "POST", path: `/v1/datasets/${encodePathParam(name, "name")}/filter`, json: convertKeys(CODEC, "FilterDatasetRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "Dataset", data, "decode") as Dataset;
  }

  /**
   * Get a workspace API key by id (metadata only)
   *
   * `GET /v1/keys/{id}`
   */
  async getApiKey(id: string, options?: RequestOptions): Promise<ApiKey> {
    const data = await this.transport.json({ method: "GET", path: `/v1/keys/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "ApiKey", data, "decode") as ApiKey;
  }

  /**
   * Get an artifact by id or name@latest
   *
   * `GET /v1/artifacts/{id}`
   */
  async getArtifact(id: string, options?: RequestOptions): Promise<Artifact> {
    const data = await this.transport.json({ method: "GET", path: `/v1/artifacts/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "Artifact", data, "decode") as Artifact;
  }

  /**
   * A short-lived presigned URL of an artifact bundle (browsers download straight from storage)
   *
   * `GET /v1/artifacts/{id}/download-url`
   */
  async getArtifactDownloadUrl(id: string, options?: RequestOptions): Promise<ArtifactDownloadUrl> {
    const data = await this.transport.json({ method: "GET", path: `/v1/artifacts/${encodePathParam(id, "id")}/download-url` }, options);
    return convertKeys(CODEC, "ArtifactDownloadUrl", data, "decode") as ArtifactDownloadUrl;
  }

  /**
   * Get an artifact import
   *
   * `GET /v1/artifact-imports/{id}`
   */
  async getArtifactImport(id: string, options?: RequestOptions): Promise<ArtifactImport> {
    const data = await this.transport.json({ method: "GET", path: `/v1/artifact-imports/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "ArtifactImport", data, "decode") as ArtifactImport;
  }

  /**
   * Get an active checkpoint by id
   *
   * `GET /v1/checkpoints/{id}`
   */
  async getCheckpoint(id: string, options?: RequestOptions): Promise<Checkpoint> {
    const data = await this.transport.json({ method: "GET", path: `/v1/checkpoints/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "Checkpoint", data, "decode") as Checkpoint;
  }

  /**
   * Get a dataset by name
   *
   * `GET /v1/datasets/{name}`
   */
  async getDataset(name: string, options?: RequestOptions): Promise<Dataset> {
    const data = await this.transport.json({ method: "GET", path: `/v1/datasets/${encodePathParam(name, "name")}` }, options);
    return convertKeys(CODEC, "Dataset", data, "decode") as Dataset;
  }

  /**
   * An export's status and, once completed, its files
   *
   * `GET /v1/datasets/{name}/exports/{id}`
   */
  async getDatasetExport(name: string, id: string, options?: RequestOptions): Promise<DatasetExport> {
    const data = await this.transport.json({ method: "GET", path: `/v1/datasets/${encodePathParam(name, "name")}/exports/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "DatasetExport", data, "decode") as DatasetExport;
  }

  /**
   * Get a served model
   *
   * `GET /v1/deployments/models/{model}`
   */
  async getDeployedModel(model: string, options?: RequestOptions): Promise<DeployedModel> {
    const data = await this.transport.json({ method: "GET", path: `/v1/deployments/models/${encodePathParam(model, "model")}` }, options);
    return convertKeys(CODEC, "DeployedModel", data, "decode") as DeployedModel;
  }

  /**
   * Get a version of a served model
   *
   * `GET /v1/deployments/models/{model}/versions/{version}`
   */
  async getDeployedModelVersion(model: string, version: string, options?: RequestOptions): Promise<DeployedModelVersion> {
    const data = await this.transport.json({ method: "GET", path: `/v1/deployments/models/${encodePathParam(model, "model")}/versions/${encodePathParam(version, "version")}` }, options);
    return data as DeployedModelVersion;
  }

  /**
   * Identify the signed-in user's Cloud workspace and organization
   *
   * `GET /v1/deployments/identity`
   */
  async getDeploymentIdentity(options?: RequestOptions): Promise<DeploymentIdentity> {
    const data = await this.transport.json({ method: "GET", path: `/v1/deployments/identity` }, options);
    return convertKeys(CODEC, "DeploymentIdentity", data, "decode") as DeploymentIdentity;
  }

  /**
   * Get an environment by id (`env_...`) or `name@version` / `name@latest`
   *
   * `GET /v1/environments/{id}`
   */
  async getEnvironment(id: string, params?: GetEnvironmentParams, options?: RequestOptions): Promise<Environment> {
    const data = await this.transport.json({ method: "GET", path: `/v1/environments/${encodePathParam(id, "id")}`, query: [["include_bundle_url", params?.includeBundleUrl]] }, options);
    return convertKeys(CODEC, "Environment", data, "decode") as Environment;
  }

  /**
   * Get an evaluation run by ID
   *
   * `GET /v1/evals/{id}`
   */
  async getEval(id: string, options?: RequestOptions): Promise<EvalRun> {
    const data = await this.transport.json({ method: "GET", path: `/v1/evals/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "EvalRun", data, "decode") as EvalRun;
  }

  /**
   * Get a dataset import job
   *
   * `GET /v1/imports/{id}`
   */
  async getImport(id: string, options?: RequestOptions): Promise<ImportJob> {
    const data = await this.transport.json({ method: "GET", path: `/v1/imports/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "ImportJob", data, "decode") as ImportJob;
  }

  /**
   * Get an integration (never its credentials)
   *
   * `GET /v1/integrations/{name}`
   */
  async getIntegration(name: string, options?: RequestOptions): Promise<Integration> {
    const data = await this.transport.json({ method: "GET", path: `/v1/integrations/${encodePathParam(name, "name")}` }, options);
    return convertKeys(CODEC, "Integration", data, "decode") as Integration;
  }

  /**
   * Get metadata for an uploaded media blob
   *
   * `GET /v1/media/{id}`
   */
  async getMedia(id: string, options?: RequestOptions): Promise<MediaObject> {
    const data = await this.transport.json({ method: "GET", path: `/v1/media/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "MediaObject", data, "decode") as MediaObject;
  }

  /**
   * Read an active chart or explicitly approved source
   *
   * `GET /v1/publications/{id}`
   */
  async getPublication(id: string, params?: GetPublicationParams, options?: RequestOptions): Promise<GetPublicationResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/publications/${encodePathParam(id, "id")}`, query: [["source", params?.source]] }, options);
    return data as GetPublicationResponse;
  }

  /**
   * Get a training run
   *
   * `GET /v1/runs/{id}`
   */
  async getRun(id: string, options?: RequestOptions): Promise<Run> {
    const data = await this.transport.json({ method: "GET", path: `/v1/runs/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "Run", data, "decode") as Run;
  }

  /**
   * Get a source and its latest sync
   *
   * `GET /v1/sources/{id}`
   */
  async getSource(id: string, options?: RequestOptions): Promise<Source> {
    const data = await this.transport.json({ method: "GET", path: `/v1/sources/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "Source", data, "decode") as Source;
  }

  /**
   * Get a trainer
   *
   * `GET /v1/trainers/{id}`
   */
  async getTrainer(id: string, options?: RequestOptions): Promise<Trainer> {
    const data = await this.transport.json({ method: "GET", path: `/v1/trainers/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "Trainer", data, "decode") as Trainer;
  }

  /**
   * Get an op; with wait, long-poll until it finishes
   *
   * `GET /v1/trainers/{id}/ops/{op_id}`
   */
  async getTrainerOp(id: string, opId: string, params?: GetTrainerOpParams, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "GET", path: `/v1/trainers/${encodePathParam(id, "id")}/ops/${encodePathParam(opId, "op_id")}`, query: [["wait", params?.wait]] }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Get recorded token-aligned trajectories for one trainer session
   *
   * `GET /v1/trainers/{id}/sessions/{session_id}/trajectories`
   */
  async getTrainerSessionTrajectories(id: string, sessionId: string, options?: RequestOptions): Promise<TrainerSessionsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/trainers/${encodePathParam(id, "id")}/sessions/${encodePathParam(sessionId, "session_id")}/trajectories` }, options);
    return convertKeys(CODEC, "TrainerSessionsResponse", data, "decode") as TrainerSessionsResponse;
  }

  /**
   * Total cost and tokens over a period (default: this UTC month), by kind, the top runs and evals, and optional groups
   *
   * `GET /v1/usage/summary`
   */
  async getUsageSummary(params?: GetUsageSummaryParams, options?: RequestOptions): Promise<UsageSummary> {
    const data = await this.transport.json({ method: "GET", path: `/v1/usage/summary`, query: [["from", params?.from], ["to", params?.to], ["group_by", params?.groupBy]] }, options);
    return convertKeys(CODEC, "UsageSummary", data, "decode") as UsageSummary;
  }

  /**
   * Import trusted trainer state into a self-hosted administrator's workspace
   *
   * `POST /v1/checkpoint-imports`
   */
  async importCheckpointState(body: ImportCheckpointStateRequest, options?: RequestOptions): Promise<ImportCheckpointStateResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/checkpoint-imports`, json: body, idempotent: true }, options);
    return data as ImportCheckpointStateResponse;
  }

  /**
   * Copy authorized state into a project without starting training
   *
   * `POST /v1/projects/{project}/forks`
   */
  async importPublication(project: string, body: ImportPublicationRequest, options?: RequestOptions): Promise<ImportPublicationResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/projects/${encodePathParam(project, "project")}/forks`, json: convertKeys(CODEC, { o: [["publicationId", "publication_id", 0]] }, body, "encode"), idempotent: true }, options);
    return data as ImportPublicationResponse;
  }

  /**
   * List workspace API keys
   *
   * `GET /v1/keys`
   */
  async listApiKeys(params?: ListApiKeysParams, options?: RequestOptions): Promise<ListApiKeysResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/keys`, query: [["limit", params?.limit], ["cursor", params?.cursor]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "ApiKey" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListApiKeysResponse;
  }

  /**
   * List artifact imports (newest first)
   *
   * `GET /v1/artifact-imports`
   */
  async listArtifactImports(params?: ListArtifactImportsParams, options?: RequestOptions): Promise<ListArtifactImportsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/artifact-imports`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["status", params?.status]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "ArtifactImport" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListArtifactImportsResponse;
  }

  /**
   * List immutable artifacts (newest first)
   *
   * `GET /v1/artifacts`
   */
  async listArtifacts(params?: ListArtifactsParams, options?: RequestOptions): Promise<ListArtifactsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/artifacts`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["name", params?.name], ["q", params?.q]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Artifact" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListArtifactsResponse;
  }

  /**
   * List trainable base models (the server catalog and price source)
   *
   * `GET /v1/base-models`
   */
  async listBaseModels(options?: RequestOptions): Promise<ListBaseModelsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/base-models` }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "TrainableModel" }]] }, data, "decode") as ListBaseModelsResponse;
  }

  /**
   * Read records of a dataset version
   *
   * `GET /v1/datasets/{name}/records`
   */
  async listDatasetRecords(name: string, params?: ListDatasetRecordsParams, options?: RequestOptions): Promise<DatasetRecordsPage> {
    const data = await this.transport.json({ method: "GET", path: `/v1/datasets/${encodePathParam(name, "name")}/records`, query: [["version", params?.version], ["limit", params?.limit], ["cursor", params?.cursor], ["id", params?.id], ["include_raw", params?.includeRaw]] }, options);
    return convertKeys(CODEC, "DatasetRecordsPage", data, "decode") as DatasetRecordsPage;
  }

  /**
   * List dataset versions and their publication status
   *
   * `GET /v1/datasets/{name}/versions`
   */
  async listDatasetVersions(name: string, params?: ListDatasetVersionsParams, options?: RequestOptions): Promise<ListDatasetVersionsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/datasets/${encodePathParam(name, "name")}/versions`, query: [["limit", params?.limit], ["cursor", params?.cursor]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "DatasetVersionSummary" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListDatasetVersionsResponse;
  }

  /**
   * List datasets (newest first)
   *
   * `GET /v1/datasets`
   */
  async listDatasets(params?: ListDatasetsParams, options?: RequestOptions): Promise<ListDatasetsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/datasets`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["q", params?.q]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Dataset" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListDatasetsResponse;
  }

  /**
   * List registered environments (newest first)
   *
   * `GET /v1/environments`
   */
  async listEnvironments(params?: ListEnvironmentsParams, options?: RequestOptions): Promise<ListEnvironmentsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/environments`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["name", params?.name], ["q", params?.q]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Environment" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListEnvironmentsResponse;
  }

  /**
   * List failing task records from an evaluation run for mining
   *
   * `GET /v1/evals/{id}/failures`
   */
  async listEvalFailures(id: string, params?: ListEvalFailuresParams, options?: RequestOptions): Promise<ListEvalFailuresResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/evals/${encodePathParam(id, "id")}/failures`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["model", params?.model], ["threshold", params?.threshold]] }, options);
    return convertKeys(CODEC, { o: [["evalId", "eval_id", 0], ["data", "data", { a: "EvalTaskOutcome" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListEvalFailuresResponse;
  }

  /**
   * Page through generated model outputs (filter by model or by a code scorer that still needs a score)
   *
   * `GET /v1/evals/{id}/outputs`
   */
  async listEvalOutputs(id: string, params?: ListEvalOutputsParams, options?: RequestOptions): Promise<ListEvalOutputsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/evals/${encodePathParam(id, "id")}/outputs`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["model", params?.model], ["missing_scorer", params?.missingScorer], ["fields", params?.fields]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "EvalOutput" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListEvalOutputsResponse;
  }

  /**
   * Per-task, per-model results of a completed evaluation
   *
   * `GET /v1/evals/{id}/results`
   */
  async listEvalResults(id: string, params?: ListEvalResultsParams, options?: RequestOptions): Promise<ListEvalResultsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/evals/${encodePathParam(id, "id")}/results`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["model", params?.model]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "EvalTaskOutcome" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListEvalResultsResponse;
  }

  /**
   * List evaluation runs
   *
   * `GET /v1/evals`
   */
  async listEvals(params?: ListEvalsParams, options?: RequestOptions): Promise<ListEvalsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/evals`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["status", params?.status], ["q", params?.q]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "EvalRun" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListEvalsResponse;
  }

  /**
   * List dataset import jobs (newest first)
   *
   * `GET /v1/imports`
   */
  async listImports(params?: ListImportsParams, options?: RequestOptions): Promise<ListImportsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/imports`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["status", params?.status], ["dataset", params?.dataset]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "ImportJob" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListImportsResponse;
  }

  /**
   * List integrations
   *
   * `GET /v1/integrations`
   */
  async listIntegrations(params?: ListIntegrationsParams, options?: RequestOptions): Promise<ListIntegrationsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/integrations`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["provider", params?.provider]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Integration" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListIntegrationsResponse;
  }

  /**
   * Inspect up to 100 recent executions and 500 metric points per execution
   *
   * `GET /v1/projects/{project}/runs`
   */
  async listProjectRuns(project: string, params?: ListProjectRunsParams, options?: RequestOptions): Promise<ListProjectRunsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/projects/${encodePathParam(project, "project")}/runs`, query: [["run_id", params?.runId]] }, options);
    return convertKeys(CODEC, { o: [["projectId", "project_id", 0], ["data", "data", { a: "ProjectExecution" }]] }, data, "decode") as ListProjectRunsResponse;
  }

  /**
   * List projects in this workspace
   *
   * `GET /v1/projects`
   */
  async listProjects(params?: ListProjectsParams, options?: RequestOptions): Promise<ProjectList> {
    const data = await this.transport.json({ method: "GET", path: `/v1/projects`, query: [["name", params?.name]] }, options);
    return convertKeys(CODEC, "ProjectList", data, "decode") as ProjectList;
  }

  /**
   * Discover projects with listed publications
   *
   * `GET /v1/public-projects/{owner}`
   */
  async listPublicProjects(owner: string, options?: RequestOptions): Promise<ListPublicProjectsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/public-projects/${encodePathParam(owner, "owner")}` }, options);
    return data as ListPublicProjectsResponse;
  }

  /**
   * Discover listed publications in a public project
   *
   * `GET /v1/public-projects/{owner}/{project}`
   */
  async listPublicRuns(owner: string, project: string, options?: RequestOptions): Promise<ListPublicRunsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/public-projects/${encodePathParam(owner, "owner")}/${encodePathParam(project, "project")}` }, options);
    return data as ListPublicRunsResponse;
  }

  /**
   * List live links for workspace administrators
   *
   * `GET /v1/publications`
   */
  async listPublications(options?: RequestOptions): Promise<ListPublicationsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/publications` }, options);
    return data as ListPublicationsResponse;
  }

  /**
   * List unexpired checkpoints of a run (best and final never expire)
   *
   * `GET /v1/runs/{id}/checkpoints`
   */
  async listRunCheckpoints(id: string, params?: ListRunCheckpointsParams, options?: RequestOptions): Promise<ListRunCheckpointsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/runs/${encodePathParam(id, "id")}/checkpoints`, query: [["limit", params?.limit], ["cursor", params?.cursor]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Checkpoint" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListRunCheckpointsResponse;
  }

  /**
   * A run's lifecycle events (phases, metrics, checkpoints, attempts, warnings, logs)
   *
   * `GET /v1/runs/{id}/events`
   */
  async listRunEvents(id: string, params?: ListRunEventsParams, options?: RequestOptions): Promise<RunEventsPage> {
    const data = await this.transport.json({ method: "GET", path: `/v1/runs/${encodePathParam(id, "id")}/events`, query: [["cursor", params?.cursor], ["limit", params?.limit]] }, options);
    return convertKeys(CODEC, "RunEventsPage", data, "decode") as RunEventsPage;
  }

  /**
   * A run's lifecycle events (phases, metrics, checkpoints, attempts, warnings, logs) (Server-Sent Events; one connection, resume with `lastEventId`)
   */
  listRunEventsStream(id: string, params?: ListRunEventsParams, options?: SSEOptions): AsyncGenerator<ServerSentEvent, void, undefined> {
    return this.transport.sse({ method: "GET", path: `/v1/runs/${encodePathParam(id, "id")}/events`, query: [["cursor", params?.cursor], ["limit", params?.limit]] }, options);
  }

  /**
   * Held-out examples with the trained model's predictions
   *
   * `GET /v1/runs/{id}/examples`
   */
  async listRunExamples(id: string, params?: ListRunExamplesParams, options?: RequestOptions): Promise<RunExamplesPage> {
    const data = await this.transport.json({ method: "GET", path: `/v1/runs/${encodePathParam(id, "id")}/examples`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["fold", params?.fold], ["example_id", params?.exampleId], ["q", params?.q], ["filter", params?.filter], ["pick", params?.pick], ["question", params?.question], ["class", params?.class]] }, options);
    return convertKeys(CODEC, "RunExamplesPage", data, "decode") as RunExamplesPage;
  }

  /**
   * Training step metrics as JSON pages
   *
   * `GET /v1/runs/{id}/metrics`
   */
  async listRunMetrics(id: string, params?: ListRunMetricsParams, options?: RequestOptions): Promise<MetricsPage> {
    const data = await this.transport.json({ method: "GET", path: `/v1/runs/${encodePathParam(id, "id")}/metrics`, query: [["cursor", params?.cursor], ["after_step", params?.afterStep], ["limit", params?.limit], ["max_points", params?.maxPoints]] }, options);
    return convertKeys(CODEC, "MetricsPage", data, "decode") as MetricsPage;
  }

  /**
   * List training runs (newest first)
   *
   * `GET /v1/runs`
   */
  async listRuns(params?: ListRunsParams, options?: RequestOptions): Promise<ListRunsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/runs`, query: [["project_id", params?.projectId], ["limit", params?.limit], ["cursor", params?.cursor], ["status", params?.status], ["q", params?.q]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Run" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListRunsResponse;
  }

  /**
   * List sources (newest first), optionally for one dataset
   *
   * `GET /v1/sources`
   */
  async listSources(params?: ListSourcesParams, options?: RequestOptions): Promise<ListSourcesResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/sources`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["dataset", params?.dataset]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Source" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListSourcesResponse;
  }

  /**
   * List a trainer's ops (newest first), or with after_seq the finished ones after it, in order, waiting for the first
   *
   * `GET /v1/trainers/{id}/ops`
   */
  async listTrainerOps(id: string, params?: ListTrainerOpsParams, options?: RequestOptions): Promise<ListTrainerOpsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/trainers/${encodePathParam(id, "id")}/ops`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["after_seq", params?.afterSeq], ["wait", params?.wait]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "TrainerOp" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListTrainerOpsResponse;
  }

  /**
   * List recorded token-aligned trajectories from this trainer's OpenAI/Anthropic endpoint
   *
   * `GET /v1/trainers/{id}/sessions`
   */
  async listTrainerSessionTrajectories(id: string, params?: ListTrainerSessionTrajectoriesParams, options?: RequestOptions): Promise<TrainerSessionsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/trainers/${encodePathParam(id, "id")}/sessions`, query: [["session", params?.session]] }, options);
    return convertKeys(CODEC, "TrainerSessionsResponse", data, "decode") as TrainerSessionsResponse;
  }

  /**
   * List a trainer's pending and live snapshots
   *
   * `GET /v1/trainers/{id}/snapshots`
   */
  async listTrainerSnapshots(id: string, options?: RequestOptions): Promise<ListTrainerSnapshotsResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/trainers/${encodePathParam(id, "id")}/snapshots` }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Snapshot" }]] }, data, "decode") as ListTrainerSnapshotsResponse;
  }

  /**
   * List trainers (newest first)
   *
   * `GET /v1/trainers`
   */
  async listTrainers(params?: ListTrainersParams, options?: RequestOptions): Promise<ListTrainersResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/trainers`, query: [["project_id", params?.projectId], ["limit", params?.limit], ["cursor", params?.cursor], ["q", params?.q]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "Trainer" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListTrainersResponse;
  }

  /**
   * List billed usage, newest first (filter by period, run, eval or kind): one record per billed increment of a run or eval attempt
   *
   * `GET /v1/usage`
   */
  async listUsage(params?: ListUsageParams, options?: RequestOptions): Promise<ListUsageResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/usage`, query: [["limit", params?.limit], ["cursor", params?.cursor], ["from", params?.from], ["to", params?.to], ["run_id", params?.runId], ["eval_id", params?.evalId], ["kind", params?.kind]] }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "UsageRecord" }], ["nextCursor", "next_cursor", 0]] }, data, "decode") as ListUsageResponse;
  }

  /**
   * Log client-side scalar metrics (e.g. mean_reward, mean_turns) for a trainer step
   *
   * `POST /v1/trainers/{id}/metrics`
   */
  async logTrainerMetrics(id: string, body: LogTrainerMetricsRequest, options?: RequestOptions): Promise<TrainerMetricPoint> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/metrics`, json: body, idempotent: true }, options);
    return data as TrainerMetricPoint;
  }

  /**
   * Move a managed run or interactive trainer to a named workspace project
   *
   * `PUT /v1/run-projects/{id}`
   */
  async moveRunToProject(id: string, body: RunProject, options?: RequestOptions): Promise<RunProject> {
    const data = await this.transport.json({ method: "PUT", path: `/v1/run-projects/${encodePathParam(id, "id")}`, json: body }, options);
    return data as RunProject;
  }

  /**
   * Estimate tasks, model/judge calls, and cost before running an eval
   *
   * `POST /v1/evals/plan`
   */
  async planEval(body: PlanEvalRequest, options?: RequestOptions): Promise<PlanEvalResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/evals/plan`, json: convertKeys(CODEC, "PlanEvalRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "PlanEvalResponse", data, "decode") as PlanEvalResponse;
  }

  /**
   * Dry-run a training recipe at zero cost
   *
   * `POST /v1/runs/plan`
   */
  async planRun(body: PlanRunRequest, options?: RequestOptions): Promise<PlanRunResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/runs/plan`, json: convertKeys(CODEC, "PlanRunRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "PlanRunResponse", data, "decode") as PlanRunResponse;
  }

  /**
   * Post client-side rollout outputs and trajectories for an env-mode eval (idempotent per cell)
   *
   * `POST /v1/evals/{id}/outputs`
   */
  async postEvalOutputs(id: string, body: PostEvalOutputsRequest, options?: RequestOptions): Promise<PostEvalOutputsResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/evals/${encodePathParam(id, "id")}/outputs`, json: convertKeys(CODEC, "PostEvalOutputsRequest", body, "encode"), idempotent: true }, options);
    return data as PostEvalOutputsResponse;
  }

  /**
   * Post scores computed by local (SDK-side) code scorers; the eval completes when none are missing
   *
   * `POST /v1/evals/{id}/scores`
   */
  async postEvalScores(id: string, body: PostEvalScoresRequest, options?: RequestOptions): Promise<PostEvalScoresResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/evals/${encodePathParam(id, "id")}/scores`, json: convertKeys(CODEC, "PostEvalScoresRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "PostEvalScoresResponse", data, "decode") as PostEvalScoresResponse;
  }

  /**
   * Release an exportable checkpoint as a named, versioned artifact (promoting it again under the same name returns that release)
   *
   * `POST /v1/checkpoints/{id}/promote`
   */
  async promoteCheckpoint(id: string, body?: PromoteCheckpointRequest, options?: RequestOptions): Promise<Artifact> {
    const data = await this.transport.json({ method: "POST", path: `/v1/checkpoints/${encodePathParam(id, "id")}/promote`, json: body, idempotent: true }, options);
    return convertKeys(CODEC, "Artifact", data, "decode") as Artifact;
  }

  /**
   * Promote a version of a served model to production
   *
   * `PUT /v1/deployments/models/{model}/production`
   */
  async promoteDeployedModelVersion(model: string, body: PromoteModelVersion, options?: RequestOptions): Promise<DeployedModel> {
    const data = await this.transport.json({ method: "PUT", path: `/v1/deployments/models/${encodePathParam(model, "model")}/production`, json: convertKeys(CODEC, "PromoteModelVersion", body, "encode") }, options);
    return convertKeys(CODEC, "DeployedModel", data, "decode") as DeployedModel;
  }

  /**
   * Publish an artifact as a version of a served model
   *
   * `POST /v1/deployments/models/{model}/versions`
   */
  async publishDeployedModelVersion(model: string, body: PublishModelVersion, options?: RequestOptions): Promise<DeployedModelVersion> {
    const data = await this.transport.json({ method: "POST", path: `/v1/deployments/models/${encodePathParam(model, "model")}/versions`, json: body, idempotent: true }, options);
    return data as DeployedModelVersion;
  }

  /**
   * Append records as a new dataset version (creates the dataset if needed)
   *
   * `POST /v1/datasets/{name}/records`
   */
  async pushDatasetRecords(name: string, body: PushDatasetRequest, options?: RequestOptions): Promise<Dataset> {
    const data = await this.transport.json({ method: "POST", path: `/v1/datasets/${encodePathParam(name, "name")}/records`, json: convertKeys(CODEC, "PushDatasetRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "Dataset", data, "decode") as Dataset;
  }

  /**
   * Release a snapshot (idempotent): its queued samples fail snapshot_released
   *
   * `DELETE /v1/trainers/{id}/snapshots/{seq}`
   */
  async releaseTrainerSnapshot(id: string, seq: number | string, options?: RequestOptions): Promise<Snapshot> {
    const data = await this.transport.json({ method: "DELETE", path: `/v1/trainers/${encodePathParam(id, "id")}/snapshots/${encodePathParam(seq, "seq")}` }, options);
    return convertKeys(CODEC, "Snapshot", data, "decode") as Snapshot;
  }

  /**
   * Preview chat-template rendering and loss masks (estimated token counts)
   *
   * `POST /v1/datasets/{name}/render`
   */
  async renderDataset(name: string, body: RenderDatasetRequest, options?: RequestOptions): Promise<RenderDatasetResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/datasets/${encodePathParam(name, "name")}/render`, json: convertKeys(CODEC, "RenderDatasetRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "RenderDatasetResponse", data, "decode") as RenderDatasetResponse;
  }

  /**
   * Resume a stopped, failed or cancelled run from its latest checkpoint
   *
   * `POST /v1/runs/{id}/resume`
   */
  async resumeRun(id: string, body?: ResumeRunRequest, options?: RequestOptions): Promise<Run> {
    const data = await this.transport.json({ method: "POST", path: `/v1/runs/${encodePathParam(id, "id")}/resume`, json: convertKeys(CODEC, "ResumeRunRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "Run", data, "decode") as Run;
  }

  /**
   * Revoke a workspace API key
   *
   * `DELETE /v1/keys/{id}`
   */
  async revokeApiKey(id: string, options?: RequestOptions): Promise<ApiKey> {
    const data = await this.transport.json({ method: "DELETE", path: `/v1/keys/${encodePathParam(id, "id")}` }, options);
    return convertKeys(CODEC, "ApiKey", data, "decode") as ApiKey;
  }

  /**
   * Block new views and copies without invalidating previously authorized copies
   *
   * `POST /v1/publications/{id}/revoke`
   */
  async revokePublication(id: string, options?: RequestOptions): Promise<RevokePublicationResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/publications/${encodePathParam(id, "id")}/revoke`, idempotent: true }, options);
    return data as RevokePublicationResponse;
  }

  /**
   * Sample from a snapshot on the sample lane (no seq; runs between train ops)
   *
   * `POST /v1/trainers/{id}/snapshots/{seq}/sample`
   */
  async sampleTrainerSnapshot(id: string, seq: number | string, body: SnapshotSampleRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/snapshots/${encodePathParam(seq, "seq")}/sample`, json: convertKeys(CODEC, "SnapshotSampleRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Score a dataset's records with a rubric (async; the scores become the next version)
   *
   * `POST /v1/datasets/{name}/score`
   */
  async scoreDataset(name: string, body: ScoreDatasetRequest, options?: RequestOptions): Promise<EvalRun> {
    const data = await this.transport.json({ method: "POST", path: `/v1/datasets/${encodePathParam(name, "name")}/score`, json: body, idempotent: true }, options);
    return convertKeys(CODEC, "EvalRun", data, "decode") as EvalRun;
  }

  /**
   * Stream incremental token deltas of a sample op as Server-Sent Events (Server-Sent Events; one connection, resume with `lastEventId`)
   */
  streamTrainerOp(id: string, opId: string, options?: SSEOptions): AsyncGenerator<ServerSentEvent, void, undefined> {
    return this.transport.sse({ method: "GET", path: `/v1/trainers/${encodePathParam(id, "id")}/ops/${encodePathParam(opId, "op_id")}/stream` }, options);
  }

  /**
   * Sync now: queue an import of new traces and scores (returns the running one if a sync is in progress)
   *
   * `POST /v1/sources/{id}/sync`
   */
  async syncSource(id: string, body?: SyncSourceRequest, options?: RequestOptions): Promise<ImportJob> {
    const data = await this.transport.json({ method: "POST", path: `/v1/sources/${encodePathParam(id, "id")}/sync`, json: convertKeys(CODEC, "SyncSourceRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "ImportJob", data, "decode") as ImportJob;
  }

  /**
   * Test the connection: one cheap authenticated call to the provider; updates status
   *
   * `POST /v1/integrations/{name}/test`
   */
  async testIntegration(name: string, options?: RequestOptions): Promise<Integration> {
    const data = await this.transport.json({ method: "POST", path: `/v1/integrations/${encodePathParam(name, "name")}/test`, idempotent: true }, options);
    return convertKeys(CODEC, "Integration", data, "decode") as Integration;
  }

  /**
   * Release the current adapter as a peft_lora artifact
   *
   * `POST /v1/trainers/{id}/export`
   */
  async trainerExport(id: string, body: TrainerExportRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/export`, json: body, idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Per-token log-probs of a batch (current, base or initial weights); no gradient
   *
   * `POST /v1/trainers/{id}/forward`
   */
  async trainerForward(id: string, body: ForwardRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/forward`, json: convertKeys(CODEC, "ForwardRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Add the gradient of a loss over a batch (gradients accumulate until optim_step)
   *
   * `POST /v1/trainers/{id}/forward_backward`
   */
  async trainerForwardBackward(id: string, body: ForwardBackwardRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/forward_backward`, json: convertKeys(CODEC, "ForwardBackwardRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * One AdamW step from the accumulated gradients
   *
   * `POST /v1/trainers/{id}/optim_step`
   */
  async trainerOptimStep(id: string, body: OptimStepRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/optim_step`, json: convertKeys(CODEC, "OptimStepRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Render chats with the base's chat template: the exact tokens and weights a messages datum trains
   *
   * `POST /v1/trainers/{id}/render`
   */
  async trainerRender(id: string, body: TrainerRenderRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/render`, json: convertKeys(CODEC, "TrainerRenderRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Sample from the current weights, in op order
   *
   * `POST /v1/trainers/{id}/sample`
   */
  async trainerSample(id: string, body: SampleRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/sample`, json: convertKeys(CODEC, "SampleRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Save the weights, optimizer, pending gradients and step as a checkpoint
   *
   * `POST /v1/trainers/{id}/save_state`
   */
  async trainerSaveState(id: string, body: SaveStateRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/save_state`, json: convertKeys(CODEC, "SaveStateRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Freeze the adapter as a snapshot to sample from while training goes on
   *
   * `POST /v1/trainers/{id}/snapshot`
   */
  async trainerSnapshot(id: string, body: SnapshotRequest, options?: RequestOptions): Promise<TrainerOp> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/snapshot`, json: body, idempotent: true }, options);
    return convertKeys(CODEC, "TrainerOp", data, "decode") as TrainerOp;
  }

  /**
   * Update an active checkpoint's TTL and/or user metadata
   *
   * `PATCH /v1/checkpoints/{id}`
   */
  async updateCheckpoint(id: string, body: UpdateCheckpointRequest, options?: RequestOptions): Promise<Checkpoint> {
    const data = await this.transport.json({ method: "PATCH", path: `/v1/checkpoints/${encodePathParam(id, "id")}`, json: convertKeys(CODEC, "UpdateCheckpointRequest", body, "encode") }, options);
    return convertKeys(CODEC, "Checkpoint", data, "decode") as Checkpoint;
  }

  /**
   * Rotate credentials or change the host (resumes paused sources that use it)
   *
   * `PATCH /v1/integrations/{name}`
   */
  async updateIntegration(name: string, body: UpdateIntegrationRequest, options?: RequestOptions): Promise<Integration> {
    const data = await this.transport.json({ method: "PATCH", path: `/v1/integrations/${encodePathParam(name, "name")}`, json: convertKeys(CODEC, "UpdateIntegrationRequest", body, "encode") }, options);
    return convertKeys(CODEC, "Integration", data, "decode") as Integration;
  }

  /**
   * Change a source's filters, sampling, record caps or schedule (from its next sync)
   *
   * `PATCH /v1/sources/{id}`
   */
  async updateSource(id: string, body: UpdateSourceRequest, options?: RequestOptions): Promise<Source> {
    const data = await this.transport.json({ method: "PATCH", path: `/v1/sources/${encodePathParam(id, "id")}`, json: convertKeys(CODEC, "UpdateSourceRequest", body, "encode") }, options);
    return convertKeys(CODEC, "Source", data, "decode") as Source;
  }

  /**
   * Upload a content-addressed image or WAV audio blob for multimodal trainer ops
   *
   * `POST /v1/media`
   */
  async uploadMedia(body: UploadMediaRequest, options?: RequestOptions): Promise<MediaObject> {
    const data = await this.transport.json({ method: "POST", path: `/v1/media`, json: body, idempotent: true }, options);
    return convertKeys(CODEC, "MediaObject", data, "decode") as MediaObject;
  }

  /**
   * Long-poll many ops (either lane): the finished ones among ids, as soon as there is one
   *
   * `POST /v1/trainers/{id}/ops/wait`
   */
  async waitTrainerOps(id: string, body: WaitTrainerOpsRequest, options?: RequestOptions): Promise<WaitTrainerOpsResponse> {
    const data = await this.transport.json({ method: "POST", path: `/v1/trainers/${encodePathParam(id, "id")}/ops/wait`, json: convertKeys(CODEC, "WaitTrainerOpsRequest", body, "encode"), idempotent: true }, options);
    return convertKeys(CODEC, { o: [["data", "data", { a: "TrainerOp" }]] }, data, "decode") as WaitTrainerOpsResponse;
  }

  /**
   * Identify the authenticated caller, workspace, and server mode
   *
   * `GET /v1/whoami`
   */
  async whoami(options?: RequestOptions): Promise<WhoamiResponse> {
    const data = await this.transport.json({ method: "GET", path: `/v1/whoami` }, options);
    return convertKeys(CODEC, "WhoamiResponse", data, "decode") as WhoamiResponse;
  }
}
