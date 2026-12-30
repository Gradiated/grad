"""Dataset records: trajectories, chat records, preference pairs, triplets, tasks, contexts.

Every helper here serialises to the ``DatasetRecord`` wire shape (``to_dict()``), and
plain dicts are accepted everywhere a record is. :class:`Trajectory` is also what local
Python scorers receive: ``traj.text`` is the final assistant answer, ``traj.input.messages``
the prompt turns, ``traj.metadata`` / ``traj.scores`` / ``traj.expected_output`` the
record's own fields.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .media import Audio, Image, MediaItem, audio_part, extract_media, image_part

__all__ = [
    "Audio",
    "Context",
    "Image",
    "MediaItem",
    "PreferencePair",
    "Record",
    "Task",
    "load_tasks",
    "TokenSegment",
    "Trajectory",
    "TrajectoryInput",
    "TrajectoryOutput",
    "Triplet",
    "audio_part",
    "coerce_record",
    "extract_media",
    "image_part",
]

MAX_CONTEXT_CHARS = 4_000_000
"""Longest ``Context.from_text``/``from_file`` document the server accepts (``context_text``)."""


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content)


@dataclass(frozen=True)
class TrajectoryInput:
    """The prompt side of a trajectory: every turn before the final assistant answer."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class TrajectoryOutput:
    """The model's answer: the trailing assistant turns and their concatenated ``text``."""

    turns: list[dict[str, Any]]

    @property
    def text(self) -> str:
        """Text of the final assistant turn (``""`` when there is none)."""
        return _content_text(self.turns[-1].get("content")) if self.turns else ""


@dataclass
class TokenSegment:
    """One stretch of a rollout's tokens exactly as the policy saw and sampled them.

    The four lists have one entry per token. Sampled tokens have ``weights`` 1, the sampler's
    ``sampling_logprobs`` and their turn index in ``turn_ids``; prompt and environment tokens
    have weight 0, log-prob 0 and turn ``-1``. A rollout is one segment unless the chat
    template rewrote earlier turns (the server says ``reset``), which starts a new one.
    """

    tokens: list[int] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    sampling_logprobs: list[float] = field(default_factory=list)
    turn_ids: list[int] = field(default_factory=list)
    media: list[MediaItem] = field(default_factory=list)

    def add(self, tokens: Sequence[int], turn: int | None = None, logprobs: Sequence[float] | None = None) -> None:
        """Append prompt/environment tokens (``turn=None``) or one sampled turn's tokens."""
        token_ids = [int(token) for token in tokens]
        n = len(token_ids)
        if turn is None:
            probabilities = [0.0] * n
        else:
            if logprobs is None or len(logprobs) != n:
                raise ValueError(f"A sampled turn needs one log-prob per token ({n}), got {None if logprobs is None else len(logprobs)}.")
            probabilities = [float(value) for value in logprobs]
        self.tokens.extend(token_ids)
        self.weights.extend([0.0 if turn is None else 1.0] * n)
        self.sampling_logprobs.extend(probabilities)
        self.turn_ids.extend([-1 if turn is None else turn] * n)


#: Trajectory fields set by the rollout runner: they describe one run, not the record, so
#: ``to_record()`` leaves them out.
RUNTIME_FIELDS = ("segments", "reward", "finish_reason", "error", "policy", "sampling", "usage", "turns", "task_id", "task_index", "sample_index", "rollout_id")


@dataclass
class Trajectory:
    """A logged multi-turn interaction, the unit of training data and of scoring.

    ``messages`` use the OpenAI chat format; set ``"train": False`` on a message to
    exclude it from the loss. ``scores``, ``metrics`` and ``metadata`` travel with the
    record and are what filters, routers and scorers read.

    A rollout (``env.rollout_groups``) also fills the runtime fields: ``segments`` (the exact
    tokens, :class:`TokenSegment`), ``reward`` (``rubric.combine(scores)``), ``finish_reason``
    (``done | max_turns | length | context_full | timeout | error``), ``error``, ``policy``
    (``label``, ``trainer_id``, ``snapshot_seq``, ``step``), ``sampling`` (``temperature``,
    ``top_p``, ``max_tokens``), ``usage`` (``prompt_tokens``, ``completion_tokens``,
    ``cost_usd``), ``turns``, ``task_id``, ``task_index``, ``sample_index`` and ``rollout_id``. ``to_record()``
    drops them.
    """

    messages: list[dict[str, Any]] = field(default_factory=list)
    session_id: str | None = None
    group_id: str | None = None
    tools: list[dict[str, Any]] | None = None
    scores: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    expected_output: Any = None
    role: str | None = None
    id: str | None = None
    source: str | None = None
    timestamp: str | None = None
    segments: list[TokenSegment] = field(default_factory=list)
    reward: float | None = None
    finish_reason: str | None = None
    error: str | None = None
    policy: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    turns: int = 0
    task_id: str | None = None
    task_index: int | None = None
    sample_index: int | None = None
    rollout_id: str | None = None

    def __repr__(self) -> str:
        parts = [f"messages={len(self.messages)}"]
        if self.turns:
            parts.append(f"turns={self.turns}")
        if self.segments:
            parts.append(f"segments={len(self.segments)}")
        if self.reward is not None:
            parts.append(f"reward={self.reward:g}")
        if self.finish_reason is not None:
            parts.append(f"finish_reason={self.finish_reason!r}")
        if self.rollout_id is not None:
            parts.append(f"rollout_id={self.rollout_id!r}")
        return f"Trajectory({', '.join(parts)})"

    @property
    def failed(self) -> bool:
        """True for an infrastructure failure (``error`` or ``timeout``): dropped from training."""
        return self.finish_reason in ("error", "timeout")

    @classmethod
    def from_messages(
        cls,
        messages: Sequence[Mapping[str, Any]],
        *,
        session_id: str | None = None,
        group_id: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        scores: Mapping[str, float] | None = None,
        metrics: Mapping[str, float] | None = None,
        metadata: Mapping[str, Any] | None = None,
        expected_output: Any = None,
    ) -> Trajectory:
        """Build a trajectory from chat messages (the OpenAI fine-tuning format)."""
        return cls(
            messages=[dict(m) for m in messages],
            session_id=session_id,
            group_id=group_id,
            tools=[dict(t) for t in tools] if tools is not None else None,
            scores={str(k): float(v) for k, v in (scores or {}).items()},
            metrics={str(k): float(v) for k, v in (metrics or {}).items()},
            metadata=dict(metadata or {}),
            expected_output=expected_output,
        )

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Trajectory:
        """Build a trajectory view of a ``DatasetRecord`` dict (as returned by the API)."""
        messages = record.get("messages")
        if not isinstance(messages, list):
            messages = []
            inp = record.get("input")
            if isinstance(inp, Mapping) and isinstance(inp.get("messages"), list):
                messages.extend(inp["messages"])
            prompt = record.get("prompt")
            if isinstance(prompt, str):
                messages.append({"role": "user", "content": prompt})
            elif isinstance(prompt, list):
                messages.extend(prompt)
            out = record.get("output")
            if isinstance(out, Mapping) and isinstance(out.get("turns"), list):
                messages.extend(out["turns"])
            completion = record.get("completion")
            if isinstance(completion, str):
                messages.append({"role": "assistant", "content": completion})
            elif isinstance(completion, list):
                messages.extend(completion)
        return cls(
            messages=[dict(m) for m in messages if isinstance(m, Mapping)],
            session_id=record.get("session_id"),
            group_id=record.get("group_id"),
            tools=record.get("tools"),
            scores=dict(record.get("scores") or {}),
            metrics=dict(record.get("metrics") or {}),
            metadata=dict(record.get("metadata") or {}),
            expected_output=record.get("expected_output"),
            role=record.get("role"),
            id=record.get("id"),
            source=record.get("source"),
            timestamp=record.get("timestamp"),
        )

    def _split(self) -> int:
        idx = len(self.messages)
        while idx > 0 and self.messages[idx - 1].get("role") == "assistant":
            idx -= 1
        return idx

    @property
    def input(self) -> TrajectoryInput:
        """Prompt turns (everything before the trailing assistant turns)."""
        return TrajectoryInput(self.messages[: self._split()], self.tools)

    @property
    def output(self) -> TrajectoryOutput:
        """Trailing assistant turns (the answer being trained or scored)."""
        return TrajectoryOutput(self.messages[self._split() :])

    @property
    def prompt(self) -> str:
        """Text of the first user turn in the prompt; ``""`` when there is none."""
        for msg in self.input.messages:
            if msg.get("role") == "user":
                return _content_text(msg.get("content"))
        for msg in self.messages:
            if msg.get("role") == "user":
                return _content_text(msg.get("content"))
        return ""

    @property
    def text(self) -> str:
        """Text of the final assistant turn; ``""`` if the trajectory has no answer yet."""
        return self.output.text

    def with_targets(self, *, scores: Mapping[str, float] | None = None, expected_output: Any = None) -> Trajectory:
        """Attach outcome scores and/or a gold ``expected_output``; returns ``self``."""
        if scores:
            self.scores.update({str(k): float(v) for k, v in scores.items()})
        if expected_output is not None:
            self.expected_output = expected_output
        return self

    def to_dict(self) -> dict[str, Any]:
        """The ``DatasetRecord`` wire form (same as :meth:`to_record`)."""
        return self.to_record()

    def to_record(self) -> dict[str, Any]:
        """The ``DatasetRecord`` wire form, without the rollout's runtime fields."""
        out: dict[str, Any] = {"messages": [dict(m) for m in self.messages]}
        for key in ("session_id", "group_id", "role", "id", "source", "timestamp"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.tools is not None:
            out["tools"] = [dict(t) for t in self.tools]
        if self.scores:
            out["scores"] = dict(self.scores)
        if self.metrics:
            out["metrics"] = dict(self.metrics)
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        if self.expected_output is not None:
            out["expected_output"] = self.expected_output
        return out


_RECORD_FIELDS = (
    "messages",
    "prompt",
    "completion",
    "chosen",
    "rejected",
    "query",
    "positive",
    "negatives",
    "state",
    "questions",
    "expected_output",
    "tools",
    "session_id",
    "group_id",
    "role",
    "id",
    "scores",
    "metrics",
    "metadata",
)


@dataclass
class Record:
    """An explicit dataset record for structured recipes (decision models, cartridges, ...).

    Only the fields you set are sent. Decision-model records use ``state``,
    ``questions`` and ``expected_output``; cartridge datasets use ``prompt`` or
    ``messages`` without an answer.
    """

    messages: list[dict[str, Any]] | None = None
    prompt: str | list[dict[str, Any]] | None = None
    completion: str | list[dict[str, Any]] | None = None
    chosen: str | list[dict[str, Any]] | None = None
    rejected: str | list[dict[str, Any]] | None = None
    query: str | None = None
    positive: str | None = None
    negatives: list[str] | None = None
    state: Any = None
    questions: dict[str, Any] | None = None
    expected_output: Any = None
    tools: list[dict[str, Any]] | None = None
    session_id: str | None = None
    group_id: str | None = None
    role: str | None = None
    id: str | None = None
    scores: dict[str, float] | None = None
    metrics: dict[str, float] | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """The ``DatasetRecord`` wire form (unset fields omitted)."""
        return {name: getattr(self, name) for name in _RECORD_FIELDS if getattr(self, name) is not None}


@dataclass
class PreferencePair:
    """A DPO preference pair: one prompt, a preferred and a rejected answer.

    ``group_id`` keeps a pair on one side of the train/eval split.
    """

    prompt: str | list[dict[str, Any]]
    chosen: str | list[dict[str, Any]]
    rejected: str | list[dict[str, Any]]
    session_id: str | None = None
    group_id: str | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """The ``DatasetRecord`` wire form."""
        out: dict[str, Any] = {"prompt": self.prompt, "chosen": self.chosen, "rejected": self.rejected}
        for key in ("session_id", "group_id", "metadata"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        return out


@dataclass
class Triplet:
    """An embedding training example: a query, a relevant passage and optional hard negatives."""

    query: str
    positive: str
    negatives: list[str] = field(default_factory=list)
    session_id: str | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """The ``DatasetRecord`` wire form."""
        out: dict[str, Any] = {"query": self.query, "positive": self.positive}
        if self.negatives:
            out["negatives"] = list(self.negatives)
        if self.session_id is not None:
            out["session_id"] = self.session_id
        if self.metadata is not None:
            out["metadata"] = self.metadata
        return out


def load_tasks(path: str | Path) -> list[Task]:
    """Read JSONL tasks. Only prompt/messages go to the policy.

    Use seed for initial state or pinned fixture references. Trusted setup
    materializes those references into an attempt-local handle. The runner
    never mounts a dataset, downloads a revision or executes row contents.
    """
    tasks = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                if "max_turns" in row:
                    turns = row["max_turns"]
                    if type(turns) is not int or turns < 1:
                        raise ValueError("max_turns must be a positive integer")
                if "seed" in row and not isinstance(row["seed"], dict):
                    raise ValueError("seed must be an object")
                task = Task.from_dict(row)
                if "seed" in row and isinstance(task.metadata.get("seed"), dict):
                    raise ValueError("provide seed or metadata.seed, not both")
                # Additional columns (e.g. rejected answers) are private by default.
                for key in sorted(row.keys() - {"prompt", "messages", "answer", "expected_output", "id", "max_turns", "seed", "metadata"}):
                    if key in task.metadata:
                        raise ValueError(f"duplicate metadata key {key}")
                    task.metadata[key] = row[key]
                if bool(task.prompt and task.prompt.strip()) == bool(task.messages):
                    raise ValueError("provide one prompt or messages")
                if task.id is None:
                    task.id = str(index)
                if task.id in seen:
                    raise ValueError(f"duplicate task id {task.id!r}")
                seen.add(task.id)
                tasks.append(task)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{index}: {exc}") from exc
    if not tasks:
        raise ValueError(f"{path}: empty task dataset")
    return tasks


# Reserved dataset wire key. Plain metadata.max_turns belongs to the grader.
_TASK_MAX_TURNS = "_grad_task_max_turns"


def _decode_task_metadata(value: object) -> tuple[dict[str, Any], int | None]:
    """Separate the SDK turn limit from grader metadata without altering the stored row."""
    metadata = dict(value) if isinstance(value, Mapping) else {}
    limit = metadata.pop(_TASK_MAX_TURNS, None)
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        return metadata, limit
    return metadata, None


@dataclass
class Task:
    """A prompt to attempt, for evaluations and environment rollouts.

    Environments receive one as ``setup(task, rollout_id)``; ``seed`` carries per-task
    fixtures and ``messages`` the full prompt when it is a conversation.
    """

    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None
    expected_output: Any = None
    seed: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    max_turns: int | None = None
    id: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, id: str | None = None) -> Task:
        """Build a task from a dispatched task payload or a dataset record."""
        prompt = data.get("prompt")
        messages = data.get("messages")
        metadata, limit = _decode_task_metadata(data.get("metadata"))
        max_turns = data.get("max_turns", limit)
        seed = data.get("seed")
        # Keep seed available to graders that read the original metadata.
        if "seed" not in data and isinstance(metadata.get("seed"), Mapping):
            seed = metadata["seed"]
        return cls(
            prompt=prompt if isinstance(prompt, str) else None,
            messages=[dict(m) for m in messages] if isinstance(messages, list) else (prompt if isinstance(prompt, list) else None),
            expected_output=data.get("expected_output", data.get("answer")),
            seed=dict(seed or {}),
            metadata=metadata,
            max_turns=int(max_turns) if isinstance(max_turns, (int, float)) and not isinstance(max_turns, bool) else None,
            id=id or (str(data["id"]) if data.get("id") is not None else None),
        )

    @property
    def expected(self) -> Any:
        """Alias of ``expected_output``."""
        return self.expected_output

    def prompt_messages(self) -> list[dict[str, Any]]:
        """The task as chat messages (``prompt`` becomes one user turn)."""
        if self.messages:
            return [dict(m) for m in self.messages]
        return [{"role": "user", "content": self.prompt or ""}]

    def to_dict(self) -> dict[str, Any]:
        """The wire form (also a valid ``DatasetRecord`` when only prompt fields are set)."""
        out: dict[str, Any] = {}
        if self.prompt is not None:
            out["prompt"] = self.prompt
        if self.messages is not None:
            out["messages"] = self.messages
        if self.expected_output is not None:
            out["expected_output"] = self.expected_output
        metadata = self.metadata.copy()
        if self.seed:
            metadata["seed"] = self.seed
        if self.max_turns is not None:
            metadata[_TASK_MAX_TURNS] = self.max_turns
        if metadata:
            out["metadata"] = metadata
        return out


@dataclass(frozen=True)
class Context:
    """The long document a :class:`grad.recipes.CartridgeRecipe` compresses into a prefix.

    It is sent inline as ``context_text``; build one with :meth:`from_text` or :meth:`from_file`.
    """

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError(f"Context text must be a str, got {type(self.text).__name__}.")
        if not self.text.strip():
            raise ValueError("Context text is empty.")
        if len(self.text) > MAX_CONTEXT_CHARS:
            raise ValueError(f"Context is {len(self.text):,} characters; the limit is {MAX_CONTEXT_CHARS:,}. Split the document or shorten it.")

    @classmethod
    def from_text(cls, text: str) -> Context:
        """Use ``text`` as the context."""
        return cls(text=text)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], *, encoding: str = "utf-8") -> Context:
        """Read a local text file (Markdown, plain text, ...) as the context; it is sent inline."""
        return cls(text=Path(path).read_text(encoding=encoding))

    def to_recipe_fields(self) -> dict[str, str]:
        """The recipe wire field (``context_text``)."""
        return {"context_text": self.text}


def coerce_record(item: Any) -> dict[str, Any]:
    """Accept a plain dict or any object with ``to_dict()`` and return the wire dict."""
    if isinstance(item, Mapping):
        return dict(item)
    to_dict = getattr(item, "to_dict", None)
    if callable(to_dict):
        out = to_dict()
        if isinstance(out, Mapping):
            return dict(out)
    raise TypeError(
        f"Expected a record dict or a Trajectory/Record/PreferencePair/Triplet, got {type(item).__name__}. "
        "To push a file, pass its path: client.datasets.push(name, './train.jsonl')."
    )
