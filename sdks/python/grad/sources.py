"""Observability providers a dataset can sync from.

Usually you name an integration (``client.integrations.create(...)``) and let it say which
provider it is::

    from grad import Grad

    client = Grad()
    source = client.datasets.get("support-prod").add_source(
        integration="langfuse",
        filters={"tags": ["prod"], "has_feedback": True},
        schedule="*/15 * * * *",
    )
    source.sync().wait()

The provider classes here pick by provider instead (``provider=sources.Langfuse(filters=...)``
uses the workspace's only Langfuse integration). The host and credentials live on the
integration; a source keeps ``project`` and ``filters``.

Each sync pulls new traces plus scores and corrections on traces already synced, and saves a
new dataset version. ``filters`` narrow what is synced (every provider takes ``tags``,
``environment``, ``model``, ``version``, ``release``, ``name``, ``user_id``, ``session_id``,
``metadata``, ``from``/``to``, ``has_feedback`` and ``min_score``; the server answers 422 for
any other key).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Final

__all__ = [
    "Braintrust",
    "Gradiated",
    "Langfuse",
    "LangSmith",
    "Phoenix",
    "PostHog",
    "SourceProvider",
]


class _Unset:
    def __repr__(self) -> str:
        return "UNSET"


UNSET: Final[Any] = _Unset()
"""A keyword argument left out of ``sources.update``: the field keeps its value."""


def integration_name(integration: Any) -> str | None:
    """A :class:`grad.Integration`, an object with ``.name``, or a plain name → the name."""
    if integration is None:
        return None
    if isinstance(integration, str) and integration:
        return integration
    name = getattr(integration, "name", None)
    if isinstance(name, str) and name:
        return name
    raise TypeError(f"integration must be an Integration or an integration name, not {type(integration).__name__}.")


@dataclass(frozen=True, kw_only=True)
class SourceProvider:
    """A provider to sync from. Use one of the subclasses. ``integration`` picks one of its
    integrations (default: the workspace's only one of this provider)."""

    kind: ClassVar[str] = ""
    integration: Any = None
    project: str | None = None
    filters: Mapping[str, Any] = field(default_factory=dict)

    def to_api(self) -> dict[str, Any]:
        """The ``SourceProvider`` JSON body."""
        body: dict[str, Any] = {"kind": self.kind}
        name = integration_name(self.integration)
        if name is not None:
            body["integration"] = name
        if self.project is not None:
            body["project"] = self.project
        if self.filters:
            body["filters"] = dict(self.filters)
        return body


@dataclass(frozen=True, kw_only=True)
class Langfuse(SourceProvider):
    """Langfuse traces and scores."""

    kind: ClassVar[str] = "langfuse"


@dataclass(frozen=True, kw_only=True)
class LangSmith(SourceProvider):
    """LangSmith runs and feedback, including corrections. ``filters={"filter": "..."}`` adds a
    LangSmith filter expression."""

    kind: ClassVar[str] = "langsmith"


@dataclass(frozen=True, kw_only=True)
class Braintrust(SourceProvider):
    """Braintrust project logs, scores and ``expected`` answers."""

    kind: ClassVar[str] = "braintrust"


@dataclass(frozen=True, kw_only=True)
class PostHog(SourceProvider):
    """PostHog LLM analytics events and survey feedback tied by ``$ai_trace_id``."""

    kind: ClassVar[str] = "posthog"


@dataclass(frozen=True, kw_only=True)
class Phoenix(SourceProvider):
    """Arize Phoenix (OpenInference) spans and annotations."""

    kind: ClassVar[str] = "phoenix"


@dataclass(frozen=True, kw_only=True)
class Gradiated(SourceProvider):
    """Gradiated Cloud gateway traces and feedback (Cloud only; no integration).

    ``models``/``tasks``/``versions`` narrow what is synced."""

    kind: ClassVar[str] = "gradiated"
    models: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()
    versions: tuple[str, ...] = ()

    def to_api(self) -> dict[str, Any]:
        body = super().to_api()
        filters = dict(body.get("filters") or {})
        for key in ("models", "tasks", "versions"):
            values = list(getattr(self, key))
            if values:
                filters[key] = values
        if filters:
            body["filters"] = filters
        return body


def provider_body(
    provider: Any = None,
    *,
    integration: Any = None,
    project: str | None = None,
    filters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The wire ``provider`` of a new source: a :class:`SourceProvider` or a mapping with
    ``kind``, and/or an integration; ``project`` and ``filters`` merge over the provider's."""
    if provider is None and integration is None:
        raise TypeError("A source needs integration= (an Integration or its name) or provider= (grad.sources.Langfuse(...), ...).")
    body: dict[str, Any] = {}
    if isinstance(provider, SourceProvider):
        body = provider.to_api()
    elif isinstance(provider, Mapping) and isinstance(provider.get("kind"), str):
        body = dict(provider)
        if body.get("integration") is not None:
            body["integration"] = integration_name(body["integration"])
    elif provider is not None:
        raise TypeError("provider must be one of grad.sources.Langfuse/LangSmith/Braintrust/PostHog/Phoenix/Gradiated, or a mapping with 'kind'.")
    name = integration_name(integration)
    if name is not None:
        body["integration"] = name
    if project is not None:
        body["project"] = project
    merged = {**dict(body.get("filters") or {}), **dict(filters or {})}
    if merged:
        body["filters"] = merged
    return body
