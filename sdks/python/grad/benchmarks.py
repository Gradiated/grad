"""Reusable evaluation protocols. Execution stays in client.evals.create."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .recipes import Thinking, _thinking

if TYPE_CHECKING:
    from ._models import Eval
    from .client import Grad
    from .environments import Environment
    from .records import Task


@dataclass(frozen=True)
class Benchmark:
    """Bind held-out data and scoring to generation settings.

    Use a versioned Grad dataset or local tasks. With an environment, scoring
    belongs to the environment and solver maps each model to a rollout policy.
    Instantiate stateful solvers per run. A normal dataset eval can supply its
    own rubric. Use dataclasses.replace for a different protocol.
    """

    name: str
    dataset: str | None = None
    dataset_version: int | None = None
    tasks: Sequence[Task] | None = None
    env: Environment[Any] | None = None
    solver: Callable[[Any], Any] | None = None
    rubric: Any = None
    samples: int = 1
    temperature: float = 0.0
    max_tokens: int = 1024
    max_turns: int | None = None
    thinking: Thinking | None = None

    def __post_init__(self) -> None:
        if not self.name.strip() or (
            self.dataset is not None and not self.dataset.strip()
        ):
            raise ValueError("Provide non-empty names for the benchmark and dataset")
        if self.dataset is not None and self.tasks is not None:
            raise ValueError("Choose either dataset or tasks")
        if self.dataset_version is not None and (
            not self.dataset or self.dataset_version < 1
        ):
            raise ValueError("dataset_version needs a dataset and a positive version")
        if self.thinking is not None:
            if self.env is None:
                raise ValueError("thinking requires an agent evaluation with env")
            object.__setattr__(self, "thinking", _thinking(self.thinking))
        if self.env is None:
            if (
                not self.dataset
                or self.solver is not None
                or self.max_turns is not None
            ):
                raise ValueError(
                    "Direct evaluations need a dataset. For local tasks, solvers or turns, supply env"
                )
        elif self.rubric is not None:
            raise ValueError("Configure the rubric on the environment")
        elif self.dataset is None and self.tasks is None and self.env.tasks is None:
            raise ValueError("Provide held-out tasks or a dataset")
        if self.tasks is not None:
            if not self.tasks:
                raise ValueError("The task selection is empty")
            object.__setattr__(self, "tasks", tuple(self.tasks))
        if (
            type(self.samples) is not int or not 1 <= self.samples <= 32
            or type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 32768
            or (self.max_turns is not None and (type(self.max_turns) is not int or self.max_turns < 1))
        ):
            raise ValueError("Use 1–32 samples, 1–32768 tokens and a positive turn count")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("Use a temperature between 0 and 2")

    def run(
        self,
        client: Grad,
        models: Sequence[Any],
        *,
        limit: int | None = None,
        max_concurrency: int = 16,
        idempotency_key: str | None = None,
    ) -> Eval:
        """Create a live Grad eval. Call wait() to execute local rollouts."""
        if (
            not models
            or isinstance(models, (str, bytes))
            or (limit is not None and (type(limit) is not int or not 1 <= limit <= 100000))
        ):
            raise ValueError("Pass a list of models and a limit of 1–100000")
        policies = [self.solver(m) for m in models] if self.solver else models
        return client.evals.create(
            name=self.name,
            models=policies,
            dataset=self.dataset,
            dataset_version=self.dataset_version,
            env=self.env,
            tasks=self.tasks,
            rubric=self.rubric,
            max_turns=self.max_turns,
            thinking=self.thinking,
            samples=self.samples,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            limit=limit,
            max_concurrency=max_concurrency,
            idempotency_key=idempotency_key,
        )
