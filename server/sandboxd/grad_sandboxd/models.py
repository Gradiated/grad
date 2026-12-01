"""Strict request, response, error, and internal domain models for grad-sandboxd v1."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def format_rfc3339(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class SandboxError(Exception):
    """Typed domain error mapped to canonical {"error": {"code", "message"}} responses."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class UnauthorizedError(SandboxError):
    def __init__(self, message: str = "Missing or invalid bearer token") -> None:
        super().__init__("unauthorized", message, 401)


class SandboxNotFoundError(SandboxError):
    def __init__(self, sandbox_id: str) -> None:
        super().__init__("sandbox_not_found", f"Sandbox {sandbox_id!r} not found", 404)


class FileNotFoundSandboxError(SandboxError):
    def __init__(self, path: str) -> None:
        super().__init__("file_not_found", f"Path {path!r} not found in sandbox", 404)


class SnapshotNotFoundError(SandboxError):
    def __init__(self, snapshot_id: str) -> None:
        super().__init__("snapshot_not_found", f"Snapshot {snapshot_id!r} not found", 404)


class SandboxConflictError(SandboxError):
    def __init__(self, message: str) -> None:
        super().__init__("conflict", message, 409)


class DriverUnavailableError(SandboxError):
    def __init__(self, message: str) -> None:
        super().__init__("driver_unavailable", message, 422)


class CapacityExceededError(SandboxError):
    def __init__(self, max_sandboxes: int) -> None:
        super().__init__(
            "capacity_exceeded",
            f"Maximum active sandbox capacity ({max_sandboxes}) reached",
            429,
        )


class SandboxTimeoutError(SandboxError):
    def __init__(self, message: str) -> None:
        super().__init__("timeout", message, 504)


class InvalidArchiveError(SandboxError):
    def __init__(self, message: str) -> None:
        super().__init__("invalid_archive", message, 400)


class InvalidPathError(SandboxError):
    def __init__(self, message: str) -> None:
        super().__init__("invalid_path", message, 400)


class SSRFBlockedError(SandboxError):
    def __init__(self, message: str) -> None:
        super().__init__("ssrf_blocked", message, 400)


def validate_abs_path(path: str, param_name: str = "path") -> str:
    """Validate that a sandbox filesystem path is non-empty, absolute, and NUL-free."""
    if not path or "\x00" in path:
        raise InvalidPathError(f"{param_name} must be a non-empty string without NUL bytes")
    if not path.startswith("/"):
        raise InvalidPathError(f"{param_name} must be an absolute path starting with '/'")
    return path


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


NetworkMode = Literal["none", "egress_allowlist", "full"]
_NETWORK_ALIASES: dict[str, str] = {
    "allowlist": "egress_allowlist",
    "bridge": "full",
}
SandboxStatus = Literal["creating", "running", "paused", "stopped", "failed"]


class SandboxSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str | None = None
    dockerfile_tar_b64: str | None = None
    dockerfile_path: str | None = None
    compose_yaml: str | None = None
    compose_files_tar_b64: str | None = None
    primary_service: str | None = None
    snapshot_id: str | None = None
    cpu: float = Field(default=2.0, gt=0.0, le=128.0)
    memory_mb: int = Field(default=2048, ge=64, le=524288)
    disk_mb: int = Field(default=10240, ge=64, le=2097152)
    shm_size_mb: int | None = Field(default=None, ge=16, le=65536)
    gpu: int = Field(default=0, ge=0, le=16)
    network: NetworkMode = "none"
    egress_allowlist: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    workdir: str = "/workspace"
    timeout_s: float = Field(default=1800.0, gt=0.0, le=86400.0)
    labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("network", mode="before")
    @classmethod
    def _normalize_network(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _NETWORK_ALIASES.get(value, value)
        return value

    @field_validator("dockerfile_path")
    @classmethod
    def _check_dockerfile_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned or "\x00" in cleaned:
            raise ValueError("dockerfile_path must be a non-empty relative path")
        if cleaned.startswith("/") or cleaned.startswith("\\"):
            raise ValueError("dockerfile_path must be a relative path")
        normalized = cleaned.replace("\\", "/")
        parts = PurePosixPath(normalized).parts
        if not parts or any(part in ("..", "") for part in parts):
            raise ValueError("dockerfile_path must not contain path traversal segments")
        return PurePosixPath(*parts).as_posix()

    @field_validator("workdir")
    @classmethod
    def _check_workdir(cls, value: str) -> str:
        if not value or not value.startswith("/") or "\x00" in value:
            raise ValueError("workdir must be an absolute path")
        return value

    @model_validator(mode="after")
    def _check_source(self) -> SandboxSpec:
        if not any(
            [
                self.image,
                self.dockerfile_tar_b64,
                self.compose_yaml,
                self.snapshot_id,
            ]
        ):
            raise ValueError(
                "spec must provide at least one of: image, dockerfile_tar_b64, compose_yaml, snapshot_id"
            )
        return self


class CreateSandboxRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec: SandboxSpec
    driver: str = "auto"
    ttl_s: float = Field(default=1800.0, gt=0.0, le=86400.0)
    rollout_id: str | None = None


class SandboxResponse(BaseModel):
    id: str
    driver: str
    status: SandboxStatus
    created_at: str
    expires_at: str


class ListSandboxesResponse(BaseModel):
    sandboxes: list[SandboxResponse]


class HeartbeatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ttl_s: float = Field(default=1800.0, gt=0.0, le=86400.0)


class HeartbeatResponse(BaseModel):
    id: str
    expires_at: str


class ExecRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: list[str] | str
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(default=60.0, gt=0.0, le=3600.0)
    stdin: str | None = None

    @field_validator("command")
    @classmethod
    def _check_command(cls, value: list[str] | str) -> list[str] | str:
        if isinstance(value, list) and len(value) == 0:
            raise ValueError("command list must not be empty")
        if isinstance(value, str) and not value.strip():
            raise ValueError("command string must not be empty")
        return value

    @field_validator("cwd")
    @classmethod
    def _check_cwd(cls, value: str | None) -> str | None:
        if value is not None and (not value.startswith("/") or "\x00" in value):
            raise ValueError("cwd must be an absolute path")
        return value

    def argv(self) -> list[str]:
        if isinstance(self.command, list):
            return list(self.command)
        return ["sh", "-c", self.command]


class ExecResponse(BaseModel):
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool


class SnapshotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None


class SnapshotResponse(BaseModel):
    snapshot_id: str
    driver: str


class ProxyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_url: str
    token: str | None = None


class ProxyResponse(BaseModel):
    sandbox_url: str


class HealthResponse(BaseModel):
    ok: bool
    drivers: list[str]
    active_sandboxes: int


class CapabilitiesResponse(BaseModel):
    drivers: list[str]
    default_driver: str
    snapshots: bool
    max_sandboxes: int


@dataclass
class SandboxHandle:
    """Driver-owned runtime handle stored inside a SandboxLease."""

    sandbox_id: str
    driver: str
    spec: SandboxSpec
    status: SandboxStatus = "running"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SnapshotInfo:
    snapshot_id: str
    driver: str
    name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
