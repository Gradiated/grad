"""The ``Grad`` client."""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

import httpx

from . import _resources as r
from ._config import ResolvedConfig, resolve_config
from ._errors import GradAPIError, GradConfigError
from ._generated.client import GeneratedApiClient
from ._models import Whoami
from ._transport import Clock, RetryPolicy, Transport
from .checks import check
from .contracts import ContractCheck
from .decisions import DEFAULT_DECISION_TIMEOUT, DecisionModel
from .deploy import DEFAULT_DEPLOY_TIMEOUT, DEFAULT_POLL_INTERVAL, Deployment, deploy
from .deployed import DeployedModel
from .routing import DEFAULT_ROUTER_TIMEOUT, Router
from .trainers import SamplingClient, Trainers

__all__ = ["Grad"]

T = TypeVar("T")


class Grad:
    """Client for the Gradiated training platform.

    Configuration precedence (the same in every SDK and the CLI): explicit arguments >
    the selected profile (``profile=`` or ``GRADIATED_PROFILE``) > ``GRADIATED_API_KEY`` /
    ``GRADIATED_BASE_URL`` > the ``default`` profile of the grad config file >
    ``https://api.gradiated.com``. API keys take precedence. Otherwise a matching
    ``grad login`` profile supplies short-lived training credentials via the CLI.

    Args:
        api_key: API key (``""`` for servers without authentication).
        base_url: e.g. ``http://localhost:18787`` for a local stack.
        profile: Profile in ``~/.config/gradiated/config.json`` (default ``GRADIATED_PROFILE``,
            then ``"default"``), e.g. ``"local"`` after ``grad local up``.
        timeout: Per-request timeout in seconds (connect and each read). CLI login
            renewal allows up to 70 seconds for startup and another 70 seconds
            for exchange and cleanup. OS process creation itself can stall longer.
            Downloads and event streams use their own longer read timeouts.
        max_retries: Retries for transient failures (see ``grad._transport``).
        default_headers: Extra headers sent with every request.
        project: Project for plans, runs and trainers (defaults to GRAD_PROJECT).
        config_path: Override the config file location.

    Use it as a context manager (or call :meth:`close`) to release pooled connections.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        profile: str | None = None,
        project: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        default_headers: Mapping[str, str] | None = None,
        config_path: str | os.PathLike[str] | None = None,
        _http_transport: httpx.BaseTransport | None = None,
        _clock: Clock | None = None,
        _env: Mapping[str, str] | None = None,
    ) -> None:
        env = os.environ if _env is None else _env
        self.project = project if project is not None else (env.get("GRAD_PROJECT", "").strip() or None)
        if project is not None:
            self._validate_project(project)
        self._explicit_project = project is not None or env.get("GRAD_PROJECT_EXPLICIT") == "1"
        self._allow_legacy_projects = env.get("GRAD_ALLOW_LEGACY_PROJECTS") == "1"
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
        self.projects = r.Projects(self)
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

    @staticmethod
    def _validate_project(project: str) -> None:
        if len(project) > 200 or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", project):
            raise GradConfigError("Use a project slug of up to 200 lowercase letters and digits with single hyphens between words.")

    def _submission_project(self) -> str | None:
        if self.project is None:
            return None
        self._validate_project(self.project)

        # Normal environment selections travel directly with the request.
        # Only probe when the response can change how we handle a legacy server.
        if not self._explicit_project and not self._allow_legacy_projects:
            return self.project
        try:
            self.wire.list_projects(name=self.project)
        except GradAPIError as error:
            if error.status == 403:
                return self.project  # Write-only credentials can still submit by name.
            if error.status not in (404, 501):
                raise
            if self._explicit_project:
                raise GradConfigError("This server does not support projects.") from error
            warnings.warn("This server does not support projects. Ignoring GRAD_PROJECT.", stacklevel=3)
            return None

        return self.project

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
        candidates: Any = None,
        fallback: Any = None,
        timeout: float = DEFAULT_ROUTER_TIMEOUT,
    ) -> Router:
        """A router deployed on Gradiated Cloud (``name``, ``name@version``, or ``org/name[/version]``).

        ``candidates`` (optional) is a ``Literal`` or ``Enum`` of the model IDs you'll call, or a
        list of them: it types ``pick.model``, restricts what the router chooses between, and is
        checked against the deployed router's candidates. ``fallback`` is the model
        :meth:`Router.select` returns when the router can't answer in ``timeout`` seconds (default
        3), fails, or doesn't match your candidates; by default the router's trained fallback.
        Creating the handle makes no network call::

            Models = Literal["openai/gpt-5-mini", "openai/gpt-5.5"]
            router = client.router("support-router", candidates=Models, fallback="openai/gpt-5.5")
            pick = router.select(messages)
            openai.chat.completions.create(model=pick.model, messages=messages)
        """
        return Router(self, name, candidates=candidates, fallback=fallback, timeout=timeout)

    def decision(
        self,
        name: str,
        *,
        schema: type[T] | Any,
        thresholds: Mapping[str, float] | None = None,
        timeout: float = DEFAULT_DECISION_TIMEOUT,
    ) -> DecisionModel[T]:
        """A decision model deployed on Gradiated Cloud (``name``, ``name@version``), typed by
        ``schema``: a Pydantic model whose fields are its questions (see :mod:`grad.schemas`).

        Set ``thresholds={"question_name": 0.8}`` to use a custom yes/no cutoff (default 0.5).
        Creating the handle makes no network call; the first ``decide`` reads the deployed version's
        contract and checks your schema against it::

            class Triage(BaseModel):
                escalate: bool = Field(description="Does this ticket need a human right now?")
                category: Literal["billing", "technical", "account"] = Field(description="Which team should handle it?")

            triage = client.decision("support-triage", schema=Triage)
            r = triage.decide(ticket)
            r.category, r.answers.category.confidence, r.id
        """
        return DecisionModel(self, name, schema=schema, thresholds=thresholds, timeout=timeout)

    def model(self, name: str, *, timeout: float = 30.0) -> DeployedModel:
        """Any deployed model, untyped: its ``kind``, ``contract()``, ``versions()`` and ``typed(...)``."""
        return DeployedModel(self, name, timeout=timeout)

    def check(self, typing: Any, name: str, *, timeout: float = 30.0) -> ContractCheck:
        """Compare your typing (a decision schema, or router candidates) with a deployed version's
        contract, as ``grad check`` does: ``.ok``, ``.errors``, ``.warnings``, ``.report()``."""
        return check(typing, name, client=self, timeout=timeout)

    def deploy(
        self,
        artifact_or_run: Any,
        *,
        model: str | None = None,
        version: str | None = None,
        promote: bool = True,
        wait: bool = True,
        timeout: float = DEFAULT_DEPLOY_TIMEOUT,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
    ) -> Deployment:
        """Deploy an artifact on Gradiated Cloud, as ``grad deploy`` does (Cloud only).

        ``artifact_or_run`` is an artifact (``name@version``, ``name@latest``, or an
        :class:`Artifact`), a run (id, name or :class:`Run`: its released artifact) or an artifact
        name (its latest version). It is published as a version of ``model`` (default the
        artifact's name) named ``version`` (default the artifact's version), then promoted to
        production unless ``promote=False``. Publishing is idempotent. Serving loads and tests each
        version; ``wait`` (default) polls until it has, up to ``timeout`` seconds. Raises
        :class:`DeployError` when serving rejects the version, on a self-hosted server, or when the
        wait times out::

            dep = client.deploy(run, model="support-triage")
            dep.model, dep.version, dep.status   # "support-triage", "2026-12-03-1", "serving"
        """
        return deploy(
            self,
            artifact_or_run,
            model=model,
            version=version,
            promote=promote,
            wait=wait,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def whoami(self) -> Whoami:
        """Identify the authenticated workspace, auth kind, and deployment mode (``GET /v1/whoami``)."""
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
