"""Optional third-party integrations for ``grad`` (``inspect-ai``, ``verifiers`` v1).

All third-party imports are lazy; installing ``grad-sdk`` adds no required dependencies.
"""

from __future__ import annotations

from .inspect_ai import GradInspectModel, grad_model, register_inspect_modelapi
from .verifiers import VerifiersEnvironment, VerifiersProxyRunner, from_verifiers, run_verifiers_via_proxy

__all__ = [
    "GradInspectModel",
    "VerifiersEnvironment",
    "VerifiersProxyRunner",
    "from_verifiers",
    "grad_model",
    "register_inspect_modelapi",
    "run_verifiers_via_proxy",
]
