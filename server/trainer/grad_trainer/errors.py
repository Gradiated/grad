"""Typed trainer errors. ``code`` is a stable machine-readable string for the worker."""

from __future__ import annotations


class TrainerError(Exception):
    code = "trainer_error"


class BundleTooLarge(ValueError):
    """A bundle over grad-server's per-upload cap; retrying can't help."""


class RecipeConfigError(TrainerError, ValueError):
    """The resolved run config is invalid for this recipe."""

    code = "invalid_recipe_config"


class RecipeDataError(TrainerError, ValueError):
    """The dataset records can't be used by this recipe."""

    code = "invalid_dataset"


class ModelUnavailableError(TrainerError, RuntimeError):
    """Model weights could not be located (offline, unknown id, missing mirror).

    ``transient``: the download failed on the network or a Hub 5xx/429, so another
    attempt may succeed (the worker hands the attempt back instead of failing the run).
    """

    code = "model_unavailable"

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


class SourceUnavailableError(TrainerError, RuntimeError):
    """An import source (file, Hugging Face dataset) could not be read."""

    code = "source_unavailable"


class BackendUnavailableError(TrainerError, RuntimeError):
    """The selected training backend can't run here (for example torch is missing)."""

    code = "backend_unavailable"


class ResumeMismatchError(TrainerError, ValueError):
    """A checkpoint does not belong to this run configuration."""

    code = "resume_mismatch"


class SourceAuthError(SourceUnavailableError):
    """The provider rejected the source's secret (HTTP 401/403, or a malformed key)."""

    code = "source_auth_failed"


class SourceUnreachableError(SourceUnavailableError):
    """The provider host could not be reached, kept failing, or redirected somewhere unsafe."""

    code = "source_unreachable"


class SourceHostBlockedError(SourceUnavailableError):
    """The source host is not allowed: wrong scheme, or it resolves to a blocked address."""

    code = "source_host_blocked"


class SourceAPIChangedError(SourceUnavailableError):
    """The provider answered with a status or shape this connector does not understand."""

    code = "source_api_changed"


class InvalidManifestError(SourceAPIChangedError):
    """A staged Langfuse export manifest, or a file it names, can't be read as one."""

    code = "invalid_source_manifest"


class PaginationLoopError(SourceAPIChangedError):
    """The provider returned a cursor it already returned, or too many pages."""

    code = "source_pagination_loop"


class GPUOutOfMemoryError(TrainerError, RuntimeError):
    """Training ran out of GPU memory. Carries what the worker needs to retry smaller."""

    code = "gpu_out_of_memory"

    def __init__(self, model: str, micro_batch_tokens: int | None, gpu: str) -> None:
        self.model = model
        self.micro_batch_tokens = micro_batch_tokens
        self.gpu = gpu
        at = f" with micro_batch_tokens={micro_batch_tokens}" if micro_batch_tokens else ""
        super().__init__(
            f"Out of GPU memory training {model}{at} on {gpu}. Train a smaller base model "
            "(see min_gpu_memory_gb in GET /v1/models) or run the trainer on a GPU with more memory."
        )
