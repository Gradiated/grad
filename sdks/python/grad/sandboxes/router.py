"""Rule- and capability-based routing across multiple :class:`SandboxProvider` backends."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .base import Sandbox, SandboxProvider, SandboxSpec

__all__ = ["RouterProvider"]


class RouterProvider(SandboxProvider):
    """Routes each :class:`SandboxSpec` to the first matching provider, falling back to ``default``.

    Example::

        provider = RouterProvider.by_capability(
            single=RemoteSandboxProvider("https://sbx.internal"),
            compose=DockerProvider(),
            gpu=ModalProvider(),
        )
    """

    name = "router"

    def __init__(
        self,
        rules: Sequence[tuple[Callable[[SandboxSpec], bool], SandboxProvider]] = (),
        *,
        default: SandboxProvider,
    ) -> None:
        self.rules: list[tuple[Callable[[SandboxSpec], bool], SandboxProvider]] = list(rules)
        self.default = default

    @property
    def supports_compose(self) -> bool:  # type: ignore[override]
        return self.default.supports_compose or any(provider.supports_compose for _, provider in self.rules)

    @property
    def supports_snapshots(self) -> bool:  # type: ignore[override]
        return self.default.supports_snapshots or any(provider.supports_snapshots for _, provider in self.rules)

    @classmethod
    def by_capability(
        cls,
        *,
        single: SandboxProvider,
        compose: SandboxProvider | None = None,
        gpu: SandboxProvider | None = None,
        snapshot: SandboxProvider | None = None,
    ) -> RouterProvider:
        """Build a router dispatching Compose, GPU, and snapshot specs to specialized providers."""
        rules: list[tuple[Callable[[SandboxSpec], bool], SandboxProvider]] = []
        if compose is not None:
            rules.append((lambda spec: spec.is_compose, compose))
        if gpu is not None:
            rules.append((lambda spec: spec.gpu > 0, gpu))
        if snapshot is not None:
            rules.append((lambda spec: spec.snapshot_id is not None, snapshot))
        return cls(rules, default=single)

    def resolve(self, spec: SandboxSpec) -> SandboxProvider:
        """Return the provider selected for ``spec``."""
        for predicate, provider in self.rules:
            if predicate(spec):
                return provider
        return self.default

    def create(
        self,
        spec: SandboxSpec,
        *,
        rollout_id: str | None = None,
        ttl_s: float | None = None,
    ) -> Sandbox:
        return self.resolve(spec).create(spec, rollout_id=rollout_id, ttl_s=ttl_s)

    def close(self) -> None:
        seen: set[int] = set()
        for provider in [*(p for _, p in self.rules), self.default]:
            if id(provider) in seen:
                continue
            seen.add(id(provider))
            provider.close()
