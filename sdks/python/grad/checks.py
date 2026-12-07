"""``grad.check``: compare your typing with a deployed version's contract (what ``grad check`` runs in CI)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .contracts import ContractCheck
from .deployed import DeployedModel

if TYPE_CHECKING:
    from .client import Grad

__all__ = ["check"]


def check(typing: Any, name: str, *, client: Grad | None = None, timeout: float = 30.0) -> ContractCheck:
    """Compare ``typing`` with the deployed version ``name`` (``name@v3`` pins one): a decision schema
    for a decision model, candidates (a Literal, Enum or list) for a router. Returns a
    :class:`ContractCheck` (``.ok``, ``.errors``, ``.warnings``, ``.report()``,
    ``.raise_for_mismatch()``)."""
    from .decisions import check_decision
    from .routing import _native_candidates, check_router
    from .schemas import decision_questions

    if client is None:
        from .client import Grad

        client = Grad()
    contract = DeployedModel(client, name, timeout=timeout).contract()
    if contract.kind == "decision":
        return check_decision(decision_questions(typing, require_descriptions=False), contract)
    if contract.kind == "router":
        return check_router(_native_candidates(typing) if typing is not None else None, contract)
    raise TypeError(f"{name} is a {contract.kind} model, which has no typing to check.")
