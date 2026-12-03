"""The ``Grad`` client."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from . import _resources as r
from ._config import ResolvedConfig, resolve_config
from ._generated.client import GeneratedApiClient
from ._models import Whoami
from ._transport import Clock, RetryPolicy, Transport
from .routing import DEFAULT_ROUTER_TIMEOUT, Router
from .trainers import SamplingClient, Trainers

__all__ = ["Grad"]


class Grad:
    """Client for the Gradiated training platform.

    Configuration precedence (the same in every SDK and the CLI): explicit arguments >
    the selected profile (``profile=`` or ``GRADIATED_PROFILE``) > ``GRADIATED_API_KEY`` /
    ``GRADIATED_BASE_URL`` > the ``default`` profile of the ``grad login`` config file >
    ``https://api.gradiated.com``. Without a key for a remote server it raises
    :class:`GradConfigError` before sending anything.

    Args:
        api_key: API key (``""`` for servers without authentication).
        base_url: e.g. ``http://localhost:18787`` for a local stack.
        profile: Profile in ``~/.config/gradiated/config.json`` (default ``GRADIATED_PROFILE``,
            then ``"default"``), e.g. ``"local"`` after ``grad local up``.
        timeout: Per-request timeout in seconds (connect and each read). Downloads and
            event streams use their own longer read timeouts.
        max_retries: Retries for transient failures (see ``grad._transport``).
        default_headers: Extra headers sent with every request.
        config_path: Override the config file location.

    Use it as a context manager (or call :meth:`close`) to release pooled connections.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        profile: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        default_headers: Mapping[str, str] | None = None,
        config_path: str | os.PathLike[str] | None = None,
        _http_transport: httpx.BaseTransport | None = None,
        _clock: Clock | None = None,
        _env: Mapping[str, str] | None = None,
    ) -> None:
        self._config = resolve_config(api_key=api_key, base_url=base_url, profile=profile, config_path=config_path, env=_env)
        self._transport = Transport(
            self._config,
            timeout=timeout,
            retry=RetryPolicy(max_retries=max_retries),
            clock=_clock,
            http_transport=_http_transport,
            default_headers=default_headers,
        )
        self.wire = GeneratedApiClient(self._transport)
        """Low-level generated client: one method per API operation (an escape hatch)."""
        self.models = r.Models(self)
        self.datasets = r.Datasets(self)
        self.environments = r.Environments(self)
        self.imports = r.Imports(self)
        self.runs = r.Runs(self)
        self.checkpoints = r.Checkpoints(self)
        self.artifacts = r.Artifacts(self)
        self.evals = r.Evals(self)
        self.keys = r.Keys(self)
        self.media = r.Media(self)
        self.integrations = r.Integrations(self)
        """Connections to Langfuse, Hugging Face, W&B, ...: what sources, HF imports and loggers use."""
        self.sources = r.Sources(self)
        self.trainers = Trainers(self)
        self.usage = r.Usage(self)

    @property
    def base_url(self) -> str:
        """The API base URL in use."""
        return self._config.base_url

    @property
    def config(self) -> ResolvedConfig:
        """The resolved configuration and where each value came from."""
        return self._config

    def __repr__(self) -> str:
        return f"{type(self).__name__}(base_url={self.base_url!r}, api_key={'set' if self._config.api_key else 'none'})"

    def router(
        self,
        name: str,
        *,
        fallback: str,
        candidates: Sequence[str] | None = None,
        timeout: float = DEFAULT_ROUTER_TIMEOUT,
    ) -> Router:
        """A router published on Gradiated Cloud (``org/name`` or ``org/name/version``).

        ``fallback`` is the model :meth:`Router.select` returns when the router cannot answer in
        ``timeout`` seconds (default 0.3) or fails; it is required so that failing open needs no
        network call. ``candidates`` defaults to the router's trained candidates (read once from
        the API on first use). Creating the handle makes no network call::

            router = client.router("acme/support-router", fallback="openai/gpt-5.5")
            pick = router.select(messages)
            openai.chat.completions.create(model=pick.model, messages=messages)
        """
        return Router(self, name, fallback=fallback, candidates=candidates, timeout=timeout)

    def whoami(self) -> Whoami:
        """Identify the authenticated workspace, auth kind, deployment mode, and capabilities (``GET /v1/whoami``)."""
        return Whoami.from_api(self.wire.whoami(), self)

    def open_sampler(
        self,
        model: Any = None,
        *,
        checkpoint: Any = None,
        max_cost_usd: float,
        idle_timeout_s: int | None = None,
        max_snapshots: int | None = None,
        snapshot_ttl_s: int | None = None,
        name: str | None = None,
        idempotency_key: str | None = None,
    ) -> SamplingClient:
        """Open a decoupled sample-only client (``mode="sample"``) on a base model, artifact or checkpoint."""
        return self.trainers.open_sampler(
            model,
            checkpoint=checkpoint,
            max_cost_usd=max_cost_usd,
            idle_timeout_s=idle_timeout_s,
            max_snapshots=max_snapshots,
            snapshot_ttl_s=snapshot_ttl_s,
            name=name,
            idempotency_key=idempotency_key,
        )

    def close(self) -> None:
        """Close pooled connections."""
        self._transport.close()

    def __enter__(self) -> Grad:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
