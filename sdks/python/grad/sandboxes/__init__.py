"""Isolated sandboxes for RL rollouts and agent evaluations.

Providers:
* :class:`DockerProvider`: local single-container and multi-container Docker Compose stacks.
* :class:`RemoteSandboxProvider`: remote ``grad-sandboxd`` daemons over HTTP.
* :class:`ModalProvider`: optional cloud sandboxes on Modal (``pip install "grad-sdk[modal]"``).
* :class:`RouterProvider`: route specs by capability (e.g. Compose -> Docker, single -> Remote/Modal).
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
from .modal import ModalProvider, ModalSandbox
from .remote import RemoteSandbox, RemoteSandboxProvider
from .router import RouterProvider

__all__ = [
    "DockerProvider",
    "DockerSandbox",
    "ExecResult",
    "MAX_CONTEXT_BYTES",
    "ModalProvider",
    "ModalSandbox",
    "RemoteSandbox",
    "RemoteSandboxProvider",
    "RouterProvider",
    "Sandbox",
    "SandboxError",
    "SandboxProvider",
    "SandboxSpec",
    "SandboxTimeoutError",
    "detect_compose_primary_service",
]
