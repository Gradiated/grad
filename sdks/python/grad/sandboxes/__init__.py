"""Isolated sandboxes for RL rollouts and agent evaluations.

Providers:
* :class:`DockerProvider`: local single-container and multi-container Docker Compose stacks.
"""

from .base import (
    MAX_CONTEXT_BYTES,
    ExecResult,
    Sandbox,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    SandboxTimeoutError,
    detect_compose_primary_service,
)
from .docker import DockerProvider, DockerSandbox

__all__ = [
    "DockerProvider",
    "DockerSandbox",
    "ExecResult",
    "MAX_CONTEXT_BYTES",
    "Sandbox",
    "SandboxError",
    "SandboxProvider",
    "SandboxSpec",
    "SandboxTimeoutError",
    "detect_compose_primary_service",
]
