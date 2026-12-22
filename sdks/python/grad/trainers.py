"""``client.trainers``: interactive model training (``docs/TRAINER_API.md``).

    with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
        fb = trainer.forward_backward(batch, loss=losses.CrossEntropy())  # a Future, queued
        trainer.optim_step(optim.AdamW(lr=5e-4))                          # queued right behind it
        print(fb.result().loss)                                           # waits once

Every op method POSTs the op and returns a :class:`Future` at once. A trainer sends its op
POSTs one at a time in ``seq`` order (the server answers at once, so ops still pipeline), and
a retried POST carries the same seq and body, which the server answers with the op it already
made. ``.result()`` long-polls (the op itself, or ``GET /v1/trainers/{id}/ops?after_seq=`` for
the oldest outstanding one) and one request resolves every future that finished, so reading the
last of many queued ops costs two requests. Errors (the op's, or a refused POST's) raise at
``.result()``. An interrupted POST (KeyboardInterrupt) or a ``seq_conflict`` makes the next op
re-read the trainer's ``next_seq``.

Per-token arrays (tokens, weights, coefficients, log-probs) go in as lists, ``array.array``,
numpy or torch arrays and come back as numpy arrays when numpy is installed, else as lists.
"""

from __future__ import annotations

import array
import asyncio
import base64
import builtins
import concurrent.futures
import contextlib
import importlib
import json
import math
import numbers
import sys
import threading
import urllib.parse
import uuid
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, Self, TypeVar

import httpx

from ._errors import (
    APIConnectionError,
    GradAPIError,
    GradConfigError,
    GradError,
    InvalidResponseError,
    LoginUnavailable,
    NotAvailableInV0Error,
    NotFoundError,
    PermissionDeniedError,
    TrainerOpError,
    WaitTimeoutError,
)
from ._models import APIObject, Artifact, AttrDict, Checkpoint, Page, _attrdict
from ._resources import DEFAULT_WAIT_TIMEOUT, SSE_READ_TIMEOUT, _Resource
from ._transport import PollExpired, SSEDecoder, iter_sse
from .media import Audio, Image, MediaItem, coerce_media_item, extract_prompt_media
from .records import PreferencePair, Record, TokenSegment, Trajectory, Triplet
from .specs import AdamWSpec, AdapterSpec, LossSpec, losses

if TYPE_CHECKING:
    from .client import Grad

__all__ = [
    "CustomLossOutput",
    "Datum",
    "ExportResult",
    "ForwardBackwardResult",
    "ForwardResult",
    "Future",
    "OptimStepResult",
    "RenderResult",
    "RenderedDatum",
    "Sample",
    "SampleDelta",
    "SampleResult",
    "SampleStream",
    "SampledPrompt",
    "SamplingClient",
    "SamplingPolicy",
    "SaveStateResult",
    "Snapshot",
    "SnapshotInfo",
    "StepResult",
    "Trainer",
    "TrainerSession",
    "EncoderTrainer",
    "EmbeddingResult",
    "TrainerEndpoint",
    "Trainers",
    "masked_mean",
]

T = TypeVar("T")


def _optional(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


_np: Any = _optional("numpy")

#: Long-poll length (the server's maximum) and the close wait's poll interval, in seconds.
LONG_POLL_S = 30.0
CLOSE_POLL_S = 1.0
#: Ops one long-poll returns at most.
OPS_PAGE_LIMIT = 200
#: Long-poll length while snapshot samples are outstanding: short, because a wait only covers the
#: ops known when it started, and rollouts submit new samples all the time.
LANE_POLL_S = 2.0
#: Ids one ``ops/wait`` takes at most.
WAIT_IDS_MAX = 1024
#: A snapshot sample's server deadline: queued longer, it fails ``deadline_exceeded`` unrun and unbilled.
SAMPLE_DEADLINE_S = 900
#: Failed background polls in a row (each already retried by the transport) before awaited ops fail.
MAX_POLL_FAILURES = 20
_FINISHED = ("done", "failed")
_CLOSED = ("closed", "failed")

# ------------------------------------------------------------------------------ tensors

_CODES = {"int32": "i", "float32": "f"}
_NP_DTYPES = {"int32": "<i4", "float32": "<f4"}
assert array.array("i").itemsize == 4 and array.array("f").itemsize == 4


def encode_tensor(values: Any, dtype: Literal["int32", "float32"]) -> dict[str, str]:
    """A wire tensor (``{dtype, b64}``, little-endian) from a list, ``array.array``, numpy or torch 1-D array."""
    if isinstance(values, Mapping):  # already a wire tensor
        if values.get("dtype") != dtype or not isinstance(values.get("b64"), str):
            raise TypeError(f"Expected a {dtype} tensor, got {dict(values)!r}.")
        return {"dtype": dtype, "b64": values["b64"]}
    if hasattr(values, "detach"):  # a torch tensor
        values = values.detach().cpu()
        if values.is_floating_point() and dtype == "float32":
            values = values.float()  # bf16 / fp16: numpy has no bfloat16
        values = values.numpy() if _np is not None else values.tolist()
    if _np is not None and isinstance(values, _np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"Per-token arrays are 1-D, got shape {values.shape}.")
        if dtype == "int32":
            if values.dtype.kind not in "iub":
                raise TypeError(f"Token ids must be integers, got a {values.dtype} array.")
            if values.size and (int(values.min()) < -(2**31) or int(values.max()) >= 2**31):
                raise OverflowError("Token ids must fit in int32.")
        raw = _np.ascontiguousarray(values, dtype=_NP_DTYPES[dtype]).tobytes()
    else:
        try:
            arr = array.array(_CODES[dtype], values)
        except TypeError as exc:
            raise TypeError(f"Expected a sequence of {'integers' if dtype == 'int32' else 'numbers'} for a {dtype} tensor: {exc}.") from None
        if sys.byteorder == "big":  # pragma: no cover - the wire is little-endian
            arr.byteswap()
        raw = arr.tobytes()
    return {"dtype": dtype, "b64": base64.b64encode(raw).decode("ascii")}


def decode_tensor(tensor: Mapping[str, Any]) -> Any:
    """A wire tensor as a numpy array (when numpy is installed) or a list."""
    dtype = tensor.get("dtype")
    if dtype not in _CODES:
        raise ValueError(f"Unknown tensor dtype {dtype!r}.")
    raw = base64.b64decode(tensor.get("b64") or "")
    if _np is not None:
        return _np.frombuffer(bytearray(raw), dtype=_NP_DTYPES[dtype])
    arr = array.array(_CODES[dtype])
    arr.frombytes(raw)
    if sys.byteorder == "big":  # pragma: no cover
        arr.byteswap()
    return arr.tolist()


def _values(x: Any) -> builtins.list[Any]:
    """A per-token array (or wire tensor) as a Python list."""
    if isinstance(x, Mapping):
        x = decode_tensor(x)
    return list(x.tolist() if hasattr(x, "tolist") else x)


# -------------------------------------------------------------------------------- data


@dataclass
class Datum:
    """A token datum: ``tokens`` (length T) with optional per-token arrays.

    Index ``i`` means token ``i`` in every array: ``weights[i]`` weights predicting ``tokens[i]``
    from ``tokens[:i]`` (cross-entropy; the mask of the RL losses), ``coefficients[i]`` is the
    linear loss's d(loss)/d(logprob), and the RL losses read ``sampling_logprobs[i]`` (the
    log-prob the token had when it was sampled) and ``advantages[i]``. Nothing predicts token
    0, so every array's ``[0]`` must be 0. Arrays may be lists, ``array.array``, numpy or torch
    arrays. For chats pass ``Record(messages=...)`` or ``{"messages": ..., "train_on": ...}``.
    """

    tokens: Any
    weights: Any = None
    coefficients: Any = None
    sampling_logprobs: Any = None
    advantages: Any = None
    ref_logprobs: Any = None
    media: Sequence[MediaItem | Image | Audio | Mapping[str, Any]] | None = None

    def __repr__(self) -> str:
        n = len(self.tokens) if hasattr(self.tokens, "__len__") else "?"
        present = [k for k in ("weights", "coefficients", "sampling_logprobs", "advantages", "ref_logprobs") if getattr(self, k) is not None]
        parts = [f"tokens={n}"]
        if present:
            parts.append(f"fields={present}")
        if self.media:
            parts.append(f"media={len(self.media)}")
        return f"Datum({', '.join(parts)})"

    def to_dict(self) -> dict[str, Any]:
        """The wire form (tensors base64-encoded)."""
        out: dict[str, Any] = {"tokens": encode_tensor(self.tokens, "int32")}
        for name in ("weights", "coefficients", "sampling_logprobs", "advantages", "ref_logprobs"):
            value = getattr(self, name)
            if value is not None:
                out[name] = encode_tensor(value, "float32")
        if self.media:
            out["media"] = [coerce_media_item(m).to_dict() for m in self.media]
        return out

    @classmethod
    def from_trajectory(cls, trajectory: Trajectory, advantage: float = 0.0) -> builtins.list[Datum]:
        """The datums a rollout trains: one per token segment, with its sampled ``weights`` and
        ``sampling_logprobs``, and ``advantage`` on every sampled token (0 elsewhere)."""
        if not trajectory.segments:
            raise ValueError(
                f"Trajectory {trajectory.rollout_id or ''} has no tokens: it came from a message-level policy "
                "(policies.OpenAI) or never sampled. Train on rollouts of a trainer or a snapshot."
            )
        return [
            cls(
                tokens=list(seg.tokens),
                weights=list(seg.weights),
                sampling_logprobs=list(seg.sampling_logprobs),
                advantages=[advantage if w else 0.0 for w in seg.weights],
                media=list(seg.media) if seg.media else None,
            )
            for seg in trajectory.segments
        ]

    @classmethod
    def from_sample(
        cls,
        prompt_tokens: Any,
        sample: Any,
        *,
        media: Sequence[MediaItem | Image | Audio | Mapping[str, Any]] | None = None,
        advantage: float | None = None,
    ) -> Datum:
        """Train on a sample exactly as it was generated: ``prompt_tokens + sample.tokens``,
        weight 0 on the prompt and 1 on the sample.

        ``prompt_tokens`` is the prompt's token array or the :class:`SampledPrompt` it came
        from (``result.results[i]``); never re-render the chat. When passed a
        :class:`SampledPrompt` with client-attached ``media``, it is carried automatically.
        Pass ``advantage`` to populate ``advantages`` (and ``sampling_logprobs`` when present
        on ``sample``) for RL losses.
        """
        prompt = _values(getattr(prompt_tokens, "prompt_tokens", prompt_tokens))
        sampled = _values(sample["tokens"] if isinstance(sample, Mapping) else sample.tokens)
        resolved_media = media if media is not None else (getattr(prompt_tokens, "media", None) or None)
        advantages: builtins.list[float] | None = None
        sampling_logprobs: builtins.list[float] | None = None
        if advantage is not None:
            if isinstance(advantage, bool) or not isinstance(advantage, (int, float)) or not math.isfinite(advantage):
                raise ValueError(f"advantage must be a finite number, got {advantage!r}.")
            adv = float(advantage)
            advantages = [0.0] * len(prompt) + [adv] * len(sampled)
            raw_lp = sample.get("logprobs") if isinstance(sample, Mapping) else getattr(sample, "logprobs", None)
            if raw_lp is not None:
                lp = _values(raw_lp)
                if len(lp) == len(sampled):
                    sampling_logprobs = [0.0] * len(prompt) + [float(x) for x in lp]
        return cls(
            tokens=prompt + sampled,
            weights=[0.0] * len(prompt) + [1.0] * len(sampled),
            sampling_logprobs=sampling_logprobs,
            advantages=advantages,
            media=list(resolved_media) if resolved_media else None,
        )


@dataclass
class RenderedDatum(Datum):
    """A chat as the trainer renders it (``trainer.render``): what a messages datum trains.
    ``truncated`` when it was cut at the trainer's ``max_seq_len``."""

    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return Datum(
            self.tokens,
            self.weights,
            self.coefficients,
            self.sampling_logprobs,
            self.advantages,
            self.ref_logprobs,
            self.media,
        ).to_dict()


#: A dataset record's fields that say nothing about how its chat trains (``dataset.records()``
#: yields them): dropped, so a record trains as its chat. Anything else unknown is refused.
_RECORD_ENVELOPE = frozenset({"id", "session_id", "metadata", "scores", "metrics", "source", "timestamp", "group_id", "schema", "state", "expected_output"})


def _datum(item: Any) -> dict[str, Any]:
    if isinstance(item, Datum):
        return item.to_dict()
    if isinstance(item, Record):
        if not item.messages:
            raise TypeError("A Record datum needs messages=.")
        out: dict[str, Any] = {"messages": item.messages}
        if item.tools:
            out["tools"] = item.tools
        return out
    if isinstance(item, Mapping):
        if "tokens" in item:
            return Datum(**item).to_dict()
        if "messages" in item:
            return {k: v for k, v in item.items() if k not in _RECORD_ENVELOPE}
        if "role" in item:
            raise TypeError("A chat is one datum: pass Record(messages=[...]) or {'messages': [...]}, not its messages one by one.")
    if isinstance(item, PreferencePair):
        raise TypeError(
            "A PreferencePair is two chats: pass Record(messages=prompt + [chosen]) and Record(messages=prompt + [rejected]) "
            "as adjacent [chosen, rejected] datums for losses.SimPO() / losses.ORPO() or a CustomLoss (out.logprobs[2k], out.logprobs[2k + 1])."
        )
    raise TypeError(
        "A datum is grad.Datum(tokens=..., weights=...), Record(messages=...) or a dict with tokens or messages, "
        f"got {type(item).__name__}."
    )


def _items(data: Any) -> builtins.list[Any]:
    if isinstance(data, (Datum, Record, Mapping)):
        return [data]
    items = list(data)
    if not items:
        raise ValueError("Pass at least one datum.")
    return items


def _one_prompt(prompts: Any) -> bool:
    """True when ``sample``'s ``prompts`` is one prompt (a datum, a 1-D token array or one chat), not a list of them."""
    if isinstance(prompts, (Datum, Record, Mapping, array.array)):
        return True
    if getattr(prompts, "ndim", None) == 1:  # a numpy or torch 1-D array
        return True
    if isinstance(prompts, (list, tuple)) and prompts:
        first = prompts[0]
        return isinstance(first, numbers.Integral) or (isinstance(first, Mapping) and "role" in first)
    return False


def _prompt(item: Any) -> dict[str, Any]:
    if isinstance(item, Mapping) and "continue" in item:  # a multi-turn continuation
        cont = dict(item["continue"])
        cont["tokens"] = encode_tensor(cont["tokens"], "int32")
        return {"continue": cont}
    if isinstance(item, (Datum, Record, Mapping)):
        wire = _datum(item)
        if "tokens" in wire:
            out: dict[str, Any] = {"tokens": wire["tokens"]}
            if wire.get("media"):
                out["media"] = wire["media"]
            return out
        return {k: wire[k] for k in ("messages", "tools", "thinking", "reasoning_effort") if k in wire}
    if isinstance(item, (list, tuple)) and item and isinstance(item[0], Mapping):  # a chat
        return {"messages": list(item)}
    return {"tokens": encode_tensor(item, "int32")}


#: The losses a trainer runs, and the settings each takes besides ``scale``.
_TRAINER_LOSSES: dict[str, tuple[str, ...]] = {
    "cross_entropy": (),
    "linear": (),
    "importance_sampling": (),
    "ppo": ("clip_low", "clip_high"),
    "cispo": ("clip_low", "clip_high"),
    "dro": ("beta",),
    "stable_reinforce": ("clip_low", "clip_high", "kl_coef"),
    "simpo": ("beta", "gamma"),
    "orpo": ("beta",),
    "kto": ("beta", "desirable_weight", "undesirable_weight"),
    "npo": ("beta",),
    "kl_anchor": ("beta", "mode"),
}
RL_LOSSES = frozenset({"importance_sampling", "ppo", "cispo", "dro", "stable_reinforce"})


def _loss(loss: Any) -> dict[str, Any]:
    spec = dict(loss.to_dict() if hasattr(loss, "to_dict") else loss)
    kind = spec.pop("kind", None) or spec.pop("type", None)
    if kind not in _TRAINER_LOSSES:
        raise NotAvailableInV0Error(
            f"loss {kind!r} on a trainer",
            "trainers take losses.CrossEntropy(scale=), losses.Linear(scale=), losses.ImportanceSampling(scale=), "
            "losses.PPO(clip_low=, clip_high=, scale=), losses.CISPO(clip_low=, clip_high=, scale=), "
            "losses.DRO(beta=, scale=), losses.StableReinforce(clip_low=, clip_high=, kl_coef=, scale=), "
            "losses.SimPO(beta=, gamma=, scale=), losses.ORPO(beta=, scale=), "
            "losses.KTO(beta=, desirable_weight=, undesirable_weight=, scale=), "
            "losses.NPO(beta=, scale=), losses.KLAnchor(beta=, mode=, scale=) "
            "or a losses.CustomLoss subclass.",
        )
    out: dict[str, Any] = {"type": kind}
    for name in ("scale", *_TRAINER_LOSSES[kind]):
        if spec.get(name) is not None:
            out[name] = spec.pop(name)
        spec.pop(name, None)
    if spec:
        raise ValueError(
            f"{', '.join(sorted(spec))}= is a recipe setting; a trainer's {kind} loss takes "
            f"{', '.join(('scale', *_TRAINER_LOSSES[kind]))}= only (cross-entropy's scale defaults to 1/sum(weights) of the call)."
        )
    return out


def _optim(opt: Any) -> dict[str, Any]:
    if isinstance(opt, Mapping):
        return dict(opt)
    if not isinstance(opt, AdamWSpec):
        raise TypeError(f"optim_step takes optim.AdamW(lr=...), got {type(opt).__name__}.")
    out: dict[str, Any] = {
        "lr": opt.lr,
        "beta1": opt.betas[0],
        "beta2": opt.betas[1],
        "eps": opt.eps,
        "weight_decay": opt.weight_decay,
        "grad_clip_norm": opt.grad_clip,
    }
    if opt.objective is not None:
        out["objective"] = opt.objective
    return out


# ----------------------------------------------------------------------------- results


def _tensor(value: Any, _client: Any) -> Any:
    return decode_tensor(value)


def _opt_tensor(value: Any, _client: Any) -> Any:
    return None if value is None else decode_tensor(value)


def _tensors(value: Any, _client: Any) -> Any:
    return [decode_tensor(v) for v in value]


@dataclass(kw_only=True, repr=False, eq=False)
class ForwardBackwardResult(APIObject):
    """``forward_backward``: ``loss`` (``scale * loss_sum``), ``loss_sum`` (``sum(w * term)``),
    ``weight_sum`` and ``metrics`` (``tokens``, ``trained_tokens``, ``token_accuracy``).
    For a :class:`losses.CustomLoss`, ``loss`` is your loss's value."""

    loss: float = 0.0
    loss_sum: float = 0.0
    weight_sum: float = 0.0
    metrics: AttrDict = field(default_factory=AttrDict)

    _repr_fields = ("loss", "weight_sum")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"metrics": _attrdict}


@dataclass(kw_only=True, repr=False, eq=False)
class ForwardResult(APIObject):
    """``forward``: ``logprobs`` per datum (length T, ``[0]`` is 0); the loss fields are
    cross-entropy over the weights when every datum has them, else ``None``."""

    logprobs: list[Any] = field(default_factory=list)
    loss: float | None = None
    loss_sum: float | None = None
    weight_sum: float | None = None
    metrics: AttrDict | None = None

    _repr_fields = ("loss",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"logprobs": _tensors, "metrics": _attrdict}


@dataclass(kw_only=True, repr=False, eq=False)
class OptimStepResult(APIObject):
    """``optim_step``: the trainer's ``step`` after it, the clipped-from ``grad_norm``,
    ``skipped`` (no gradients were pending) and the applied ``lr``."""

    step: int = 0
    grad_norm: float | None = None
    skipped: bool = False
    lr: float | None = None

    _repr_fields = ("step", "grad_norm", "skipped", "lr")

    @property
    def metrics(self) -> AttrDict:
        """Dict-like view of step metrics (``step``, ``grad_norm``, ``lr`` and any server metrics)."""
        out: dict[str, Any] = {}
        raw_metrics = self.raw.get("metrics") if isinstance(self.raw, Mapping) else None
        if isinstance(raw_metrics, Mapping):
            out.update(raw_metrics)
        out.setdefault("step", self.step)
        if self.grad_norm is not None:
            out.setdefault("grad_norm", self.grad_norm)
        if self.lr is not None:
            out.setdefault("lr", self.lr)
        return AttrDict(out)


@dataclass(frozen=True)
class StepResult:
    """Result of one pipelined ``forward_backward`` + ``optim_step`` via :meth:`Trainer.train_step`.

    ``metrics`` holds the server-side ``forward_backward`` diagnostics (such as ``token_accuracy``,
    ``margin_mean``, or ``kl_ref``).
    """

    step: int
    loss: float
    grad_norm: float | None
    metrics: AttrDict
    forward_backward: ForwardBackwardResult
    optim_step: OptimStepResult


@dataclass(kw_only=True, repr=False, eq=False)
class Sample(APIObject):
    """One sample: ``tokens`` (a stop token included), their ``logprobs``, optional per-token
    ``top_logprobs`` (list of ``[{"token_id": int, "logprob": float}, ...]``), ``text``,
    ``finish_reason`` (``stop``, ``length`` or ``context_full``), the parsed assistant
    ``message`` (OpenAI form: ``content``, ``reasoning_content``, ``tool_calls``) and ``parsed``
    (False when the reply had malformed markup: ``message.content`` is then the raw text)."""

    tokens: Any = None
    logprobs: Any = None
    top_logprobs: list[list[dict[str, Any]]] | None = None
    text: str = ""
    finish_reason: str | None = None
    message: AttrDict | None = None
    parsed: bool = True

    _repr_fields = ("text", "finish_reason")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {
        "tokens": _tensor,
        "logprobs": _tensor,
        "message": _attrdict,
    }


def _samples(value: Any, client: Any) -> Any:
    return [Sample.from_api(v, client) for v in value]


@dataclass(kw_only=True, repr=False, eq=False)
class SampledPrompt(APIObject):
    """One prompt's ``prompt_tokens`` (a chat as rendered with its generation header; a
    ``continue`` as its tokens plus the new turns), optional ``prompt_logprobs`` (float32,
    index 0 is 0.0, when ``prompt_logprobs=True``) and its ``samples``. ``reset`` says a
    ``continue``'s template rewrote earlier turns, so ``prompt_tokens`` are a fresh render.
    Train on them with ``Datum.from_sample(prompt, sample)``."""

    prompt_tokens: Any = None
    prompt_logprobs: Any = None
    reset: bool = False
    samples: list[Sample] = field(default_factory=list)
    media: list[MediaItem] = field(default_factory=list)

    _repr_fields = ("samples",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {
        "prompt_tokens": _tensor,
        "prompt_logprobs": _opt_tensor,
        "samples": _samples,
    }


def _prompts(value: Any, client: Any) -> Any:
    return [SampledPrompt.from_api(v, client) for v in value]


@dataclass(kw_only=True, repr=False, eq=False)
class SampleResult(APIObject):
    """``sample``: ``results[i]`` for prompt ``i``; ``samples`` lists every sample in order."""

    results: list[SampledPrompt] = field(default_factory=list)

    _repr_fields = ("results",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"results": _prompts}

    @property
    def prompts(self) -> builtins.list[SampledPrompt]:
        """Alias for :attr:`results` (one :class:`SampledPrompt` per prompt)."""
        return self.results

    @property
    def samples(self) -> builtins.list[Sample]:
        """Every prompt's samples, prompt by prompt."""
        return [s for r in self.results for s in r.samples]

    @property
    def texts(self) -> builtins.list[str]:
        """Text of every sample in order (shorthand for ``[s.text for s in result.samples]``)."""
        return [s.text for s in self.samples]

    @property
    def text(self) -> str:
        """Text of the first sample, or ``""`` when there are no samples."""
        samples = self.samples
        return samples[0].text if samples else ""


def _checkpoint(value: Any, client: Any) -> Checkpoint:
    if isinstance(value, Checkpoint):
        return value
    if isinstance(value, Mapping):
        return Checkpoint.from_api(value, client)
    return Checkpoint(id="")


@dataclass(kw_only=True, repr=False, eq=False)
class SaveStateResult(APIObject):
    """``save_state``: bound :class:`grad.Checkpoint` (``id``, ``step``, ``.update(...)``); pass it to ``client.trainers.resume``."""

    checkpoint: Checkpoint = field(default_factory=lambda: Checkpoint(id=""))

    _repr_fields = ("checkpoint",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"checkpoint": _checkpoint}

    @property
    def id(self) -> str:
        """The saved checkpoint's id (shorthand for ``checkpoint.id``, matching :class:`ExportResult`)."""
        return self.checkpoint.id

    @property
    def checkpoint_id(self) -> str:
        """The saved checkpoint's id (shorthand for ``checkpoint.id``)."""
        return self.checkpoint.id

    @property
    def step(self) -> int:
        """The optimizer step of the saved checkpoint (shorthand for ``checkpoint.step``)."""
        return self.checkpoint.step


@dataclass(kw_only=True, repr=False, eq=False)
class ExportResult(APIObject):
    """``export``: the released :class:`grad.Artifact`."""

    artifact: Artifact | None = None

    _repr_fields = ("artifact",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"artifact": lambda v, c: Artifact.from_api(v, c)}

    @property
    def id(self) -> str:
        """The exported artifact's id (``name@version``)."""
        if self.artifact is None:
            raise ValueError("ExportResult has no artifact.")
        return self.artifact.id

    @property
    def ref(self) -> str:
        """The exported artifact's reference (``name@version``)."""
        if self.artifact is None:
            raise ValueError("ExportResult has no artifact.")
        return self.artifact.ref


def _rendered(value: Any, _client: Any) -> Any:
    return [
        RenderedDatum(
            tokens=decode_tensor(d["tokens"]),
            weights=decode_tensor(d["weights"]),
            truncated=bool(d.get("truncated")),
            media=[MediaItem.from_dict(m) for m in d["media"]] if d.get("media") else None,
        )
        for d in value
    ]


@dataclass(kw_only=True, repr=False, eq=False)
class RenderResult(APIObject):
    """``render``: per chat, the :class:`RenderedDatum` (tokens, weights) a messages datum trains."""

    data: list[RenderedDatum] = field(default_factory=list)

    _repr_fields = ("data",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"data": _rendered}


# ----------------------------------------------------------------------------- futures


class Future(Generic[T]):
    """An op's pending result. ``result(timeout=None)`` waits for it (and raises the op's
    error); ``done()`` checks without waiting. ``op`` is the wire op once known.

    In asyncio, ``await fut`` waits without blocking the event loop; ``fut.future()`` is the
    same op as a :class:`concurrent.futures.Future` (``as_completed``, ``asyncio.wrap_future``).
    Both are served by one background long-poll per trainer, however many ops are awaited.
    """

    def __init__(self, trainer: TrainerSession, seq: int | None, op_type: str, decode: Callable[[Any], T]) -> None:
        self.seq = seq
        self.type = op_type
        self.op: dict[str, Any] | None = None
        self._trainer = trainer
        self._decode = decode
        self._done = False
        self._value: Any = None
        self._error: BaseException | None = None
        self._bridge: concurrent.futures.Future[T] | None = None

    def __repr__(self) -> str:
        state = "failed" if self._error is not None else "done" if self._done else "pending"
        where = "sample lane" if self.seq is None else f"seq={self.seq}"
        return f"Future({self.type}, {where}, {state})"

    @property
    def op_id(self) -> str | None:
        """The op's id (``op_...``), once the server has it."""
        return None if self.op is None else self.op.get("id")

    def done(self) -> bool:
        """True once the op finished (or its POST was refused); asks the server once, without waiting."""
        if not self._done:
            with contextlib.suppress(GradError):
                self._trainer._poll(0)
        return self._done

    def result(self, timeout: float | None = None) -> T:
        """Wait for the op (``timeout`` seconds, default 24 h) and return its result.

        Raises :class:`grad.TrainerOpError` when the op failed, the API error when its POST was
        refused (``budget_exceeded``, ``datum_too_long``, ...), and :class:`grad.WaitTimeoutError`
        when it is still running at the timeout (it keeps running; call ``result()`` again).
        """
        if not self._done:
            self._trainer._wait(self, timeout)
        if self._error is not None:
            raise self._error
        return self._value  # type: ignore[no-any-return]

    def exception(self, timeout: float | None = None) -> BaseException | None:
        """The op's error (``None`` when it succeeded), after waiting like :meth:`result`."""
        try:
            self.result(timeout)
        except WaitTimeoutError:
            raise
        except GradError as exc:
            return exc
        return None

    def future(self) -> concurrent.futures.Future[T]:
        """This op as a :class:`concurrent.futures.Future` (reused until cancelled or failed by
        a transient poll error). It resolves in the background, so nothing has to call ``result()``."""
        trainer = self._trainer
        with trainer._bridge_lock:
            stale = self._bridge is not None and (
                self._bridge.cancelled() or (self._bridge.done() and not self._done)
            )
            if self._bridge is None or stale:
                self._bridge = concurrent.futures.Future()
                if self._done:
                    self._publish()
                else:
                    if self not in trainer._bridged:
                        trainer._bridged.append(self)
                    trainer._start_pump()
            return self._bridge

    def __await__(self) -> Any:
        return asyncio.wrap_future(self.future()).__await__()

    def _publish(self, *, error: BaseException | None = None) -> None:
        """Copy the outcome to the bridged future (caller holds the trainer's bridge lock)."""
        cf = self._bridge
        if cf is None or cf.done() or not cf.set_running_or_notify_cancel():
            return
        exc = self._error if error is None else error
        if exc is not None:
            cf.set_exception(exc)
        else:
            cf.set_result(self._value)

    def _fail(self, error: BaseException) -> None:
        with self._trainer._bridge_lock:
            self._done, self._error = True, error
            if self._bridge is not None:
                self._publish()

    def _resolve(self, value: Any) -> None:
        with self._trainer._bridge_lock:
            self._done, self._value = True, value
            if self._bridge is not None:
                self._publish()


# --------------------------------------------------------------------------- snapshots


@dataclass(frozen=True)
class SampleDelta:
    """One incremental token chunk from ``sample_stream(...)``."""

    index: int
    text: str
    tokens: builtins.list[int]
    logprobs: builtins.list[float] = field(default_factory=list)
    done: bool = False
    seq: int = 0


class SampleStream:
    """Live token-by-token SSE stream for a streaming ``sample`` op.

    Iterate over ``stream`` to receive :class:`SampleDelta` chunks as the worker generates
    tokens, then call ``stream.result()`` for the exact final :class:`SampleResult` (including
    exact ``tokens``, ``logprobs``, ``prompt_tokens``, and parsed ``message``).
    """

    def __init__(self, trainer: Trainer, future: Future[SampleResult], *, timeout: float | None = None) -> None:
        self._trainer = trainer
        self._future = future
        self._timeout = timeout
        self._closed = False
        self._exhausted = False
        self._resp: httpx.Response | None = None

    @property
    def op_id(self) -> str | None:
        return self._future.op_id

    @property
    def future(self) -> Future[SampleResult]:
        return self._future

    def __enter__(self) -> SampleStream:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._closed = True
        resp = self._resp
        self._resp = None
        if resp is not None:
            with contextlib.suppress(Exception):
                resp.close()

    def __iter__(self) -> Iterator[SampleDelta]:
        if self._exhausted:
            return
        self._exhausted = True
        # If the initial POST itself failed, surface it right away.
        if self._future._done and self._future._error is not None:
            raise self._future._error
        op_id = self._future.op_id
        if not op_id:
            self._future.result(timeout=self._timeout)
            return
        client = self._trainer._need_client()
        clock = client._transport.clock
        deadline = None if self._timeout is None else clock.monotonic() + self._timeout
        last_event_id: str | None = None
        last_stream_id: tuple[int, int] | None = None
        last_numeric_seq: int | None = None
        seq_counter = 0
        failures = 0
        connected = False
        try:
            while not self._closed:
                read_timeout = SSE_READ_TIMEOUT
                if deadline is not None:
                    rem = deadline - clock.monotonic()
                    if rem <= 0:
                        raise WaitTimeoutError(f"Sample stream for op {op_id} timed out.", resource=self._trainer)
                    read_timeout = min(read_timeout, max(1.0, rem))
                try:
                    with client._transport.poll_deadline(deadline):
                        resp = client.wire.stream_trainer_op_stream(
                            self._trainer.id,
                            op_id,
                            last_event_id=last_event_id,
                            timeout=read_timeout,
                        )
                except PollExpired as exc:
                    raise WaitTimeoutError(f"Sample stream for op {op_id} timed out.", resource=self._trainer) from exc
                except (APIConnectionError, GradAPIError, LoginUnavailable) as exc:
                    if (not connected and not isinstance(exc, LoginUnavailable)) or not _transient(exc) or failures >= 10:
                        raise
                    failures += 1
                    delay = min(2.0, 0.25 * failures)
                    clock.sleep(delay if deadline is None else min(delay, max(0.0, deadline - clock.monotonic())))
                    continue
                self._resp = resp
                connected = True
                try:
                    for sse in iter_sse(resp.iter_lines(), SSEDecoder()):
                        if self._closed:
                            return
                        if not sse.data:
                            continue
                        payload = json.loads(sse.data)
                        ev_name = sse.event or "delta"
                        if ev_name == "delta":
                            raw_id = sse.id.strip() if sse.id else ""
                            if raw_id:
                                parts = raw_id.split("-", 1)
                                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                                    cur_stream_id = (int(parts[0]), int(parts[1]))
                                    if last_stream_id is not None and cur_stream_id <= last_stream_id:
                                        continue
                                    last_stream_id = cur_stream_id
                                    last_event_id = raw_id
                                    seq_counter += 1
                                    seq_val = seq_counter
                                elif raw_id.isdigit():
                                    num = int(raw_id)
                                    if last_numeric_seq is not None and num <= last_numeric_seq:
                                        continue
                                    last_numeric_seq = num
                                    last_event_id = raw_id
                                    seq_val = num
                                    seq_counter = max(seq_counter, seq_val)
                                else:
                                    if last_event_id == raw_id:
                                        continue
                                    last_event_id = raw_id
                                    seq_counter += 1
                                    seq_val = seq_counter
                            else:
                                seq_counter += 1
                                seq_val = seq_counter
                            failures = 0
                            yield SampleDelta(
                                index=int(payload.get("index", 0)),
                                text=str(payload.get("delta_text", "")),
                                tokens=[int(t) for t in (payload.get("delta_tokens") or [])],
                                logprobs=[float(x) for x in (payload.get("delta_logprobs") or [])],
                                done=bool(payload.get("done", False)),
                                seq=seq_val,
                            )
                        elif ev_name == "done":
                            if isinstance(payload, Mapping):
                                self._trainer._settle(self._future, payload)
                            return
                        elif ev_name == "error":
                            if isinstance(payload, Mapping) and (
                                payload.get("status") == "failed" or isinstance(payload.get("error"), Mapping)
                            ):
                                err_op: dict[str, Any] = dict(payload)
                            else:
                                err_body = (
                                    dict(payload)
                                    if isinstance(payload, Mapping)
                                    else {"code": "op_failed", "message": str(payload)}
                                )
                                err_op = {
                                    **(self._future.op or {}),
                                    "id": op_id,
                                    "trainer_id": self._trainer.id,
                                    "type": self._future.type,
                                    "seq": self._future.seq,
                                    "status": "failed",
                                    "error": err_body,
                                }
                            self._trainer._settle(self._future, err_op)
                            if self._future._error is not None:
                                raise self._future._error
                            raise TrainerOpError(err_op)
                except (httpx.TransportError, APIConnectionError):
                    if self._closed:
                        return
                finally:
                    self._resp = None
                    with contextlib.suppress(Exception):
                        resp.close()
                if self._future._done:
                    if self._future._error is not None:
                        raise self._future._error
                    return
                failures += 1
                if failures > 10:
                    raise APIConnectionError(
                        f"Lost the sample stream for op {op_id} {failures} times in a row.",
                        method="GET",
                        url=client._transport.url(f"/v1/trainers/{self._trainer.id}/ops/{op_id}/stream"),
                    )
                clock.sleep(min(2.0, 0.25 * failures))
        finally:
            self.close()

    def result(self, timeout: float | None = None) -> SampleResult:
        """Wait for and return the final :class:`SampleResult` (draining any unread deltas if needed)."""
        if not self._future._done and not self._exhausted and not self._closed:
            for _ in self:
                pass
        return self._future.result(timeout=self._timeout if timeout is None else timeout)


def _sample_weights(weights: Any) -> str | None:
    if weights is None:
        return None
    weights = _resolved(weights)
    if isinstance(weights, SaveStateResult):
        ckpt = weights.checkpoint
        cid = ckpt.id if hasattr(ckpt, "id") else (ckpt.get("id") if isinstance(ckpt, Mapping) else None)
        if not isinstance(cid, str) or not cid:
            raise TypeError("SaveStateResult has no checkpoint id.")
        return f"checkpoint:{cid}"
    if isinstance(weights, Checkpoint):
        return f"checkpoint:{weights.id}"
    if isinstance(weights, ExportResult):
        art = weights.artifact
        if art is None:
            raise TypeError("ExportResult has no artifact.")
        return f"artifact:{art.id}"
    if isinstance(weights, Artifact):
        return f"artifact:{weights.id}"
    if isinstance(weights, str):
        if "@" in weights and not weights.startswith(("artifact:", "checkpoint:", "snapshot:")):
            return f"artifact:{weights}"
        return weights
    raise TypeError(
        "weights must be 'current', 'base', 'initial', 'checkpoint:<id>', 'artifact:<id>', "
        f"Checkpoint, Artifact, SaveStateResult, or ExportResult; got {type(weights).__name__}."
    )


def _sample_body(
    prompts: Any,
    max_tokens: int,
    num_samples: int,
    temperature: float,
    top_p: float,
    stop: Sequence[str | int] | None,
    seed: int | None,
    top_k: int | None = None,
    top_logprobs: int | None = None,
    prompt_logprobs: bool = False,
    weights: Any = None,
    stream: bool = False,
    thinking: Any = None,
    reasoning_effort: Any = None,
) -> dict[str, Any]:
    if isinstance(prompts, (str, bytes)):
        raise TypeError("sample takes token arrays or chats, not text: pass [{'role': 'user', 'content': ...}].")
    items = [prompts] if _one_prompt(prompts) else list(prompts)
    if not items:
        raise ValueError("Pass at least one prompt.")
    encoded_prompts = [_prompt(p) for p in items]
    if thinking is not None:
        from .recipes import _thinking

        thinking_mode = "off" if thinking is False else ("on" if thinking is True else str(_thinking(thinking)))
        for p in encoded_prompts:
            if isinstance(p, dict) and "messages" in p and "thinking" not in p:
                p["thinking"] = thinking_mode
    if reasoning_effort is not None:
        from .recipes import _reasoning_effort

        effort = str(_reasoning_effort(reasoning_effort))
        for p in encoded_prompts:
            if isinstance(p, dict) and "messages" in p and "reasoning_effort" not in p:
                p["reasoning_effort"] = effort
            elif isinstance(p, dict) and "continue" in p and "reasoning_effort" not in p["continue"]:
                p["continue"]["reasoning_effort"] = effort
    body: dict[str, Any] = {
        "prompts": encoded_prompts,
        "num_samples": num_samples,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if top_k is not None:
        body["top_k"] = top_k
    if top_logprobs is not None and top_logprobs != 0:
        body["top_logprobs"] = top_logprobs
    if prompt_logprobs:
        body["prompt_logprobs"] = True
    if stop is not None:
        body["stop"] = list(stop)
    if seed is not None:
        body["seed"] = seed
    resolved_weights = _sample_weights(weights)
    if resolved_weights is not None:
        body["weights"] = resolved_weights
    if stream:
        body["stream"] = True
    return body


@dataclass(kw_only=True, repr=False, eq=False)
class SnapshotInfo(APIObject):
    """A snapshot as the server has it: ``seq``, ``step`` (``None`` until applied), ``status``
    (``pending``, ``live`` or ``released``), ``created_at``, ``last_sample_at``, ``released_at``."""

    seq: int = 0
    step: int | None = None
    status: str = "pending"
    trainer_id: str | None = None
    created_at: str | None = None
    last_sample_at: str | None = None
    released_at: str | None = None

    _repr_fields = ("seq", "step", "status")

    def release(self) -> SnapshotInfo:
        """Release this snapshot on the server (idempotent)."""
        if not self.trainer_id:
            raise ValueError("SnapshotInfo has no trainer_id; call trainer.release_snapshot(info.seq).")
        raw = self._need_client().wire.release_trainer_snapshot(self.trainer_id, str(self.seq))
        updated = SnapshotInfo.from_api(raw, self._client)
        if not updated.trainer_id:
            updated.trainer_id = self.trainer_id
        self._update_from(updated)
        return self


def _build_turn_prompt(request: Any) -> dict[str, Any]:
    if request.tokens is None:
        prompt: dict[str, Any] = {"messages": request.messages}
        if request.tools:
            prompt["tools"] = request.tools
        if getattr(request, "thinking", None) is not None:
            prompt["thinking"] = request.thinking
        if getattr(request, "reasoning_effort", None) is not None:
            prompt["reasoning_effort"] = request.reasoning_effort
        return prompt
    cont: dict[str, Any] = {"tokens": request.tokens, "messages": request.messages}
    if request.tools:
        cont["tools"] = request.tools
    if getattr(request, "thinking", None) is not None:
        cont["thinking"] = request.thinking
    if getattr(request, "preserve_thinking", None) is not None:
        cont["preserve_thinking"] = bool(request.preserve_thinking)
    if getattr(request, "reasoning_effort", None) is not None:
        cont["reasoning_effort"] = request.reasoning_effort
    return {"continue": cont}


def _samples_to_turn_results(fut: Future[SampleResult], out: SampleResult) -> builtins.list[Any]:
    from .policies import TurnResult

    res = out.results[0]
    prompt_tokens = [int(t) for t in _values(res.prompt_tokens)]
    usage = (fut.op or {}).get("usage") or {}
    total_cost = float(usage.get("cost_usd") or 0.0)
    per_sample_cost = total_cost / max(1, len(res.samples))
    turns: builtins.list[Any] = []
    for smp in res.samples:
        tokens = [int(t) for t in _values(smp.tokens)]
        turns.append(
            TurnResult(
                message=dict(smp.message or {"role": "assistant", "content": smp.text}),
                finish_reason=str(smp.finish_reason or "stop"),
                parsed=bool(smp.parsed),
                text=smp.text,
                prompt_tokens=prompt_tokens,
                tokens=tokens,
                logprobs=[float(x) for x in _values(smp.logprobs)],
                reset=bool(res.reset),
                usage={"prompt_tokens": len(prompt_tokens), "completion_tokens": len(tokens), "cost_usd": per_sample_cost},
                media=list(res.media),
            )
        )
    return turns


class Snapshot:
    """Frozen weights of a trainer (``trainer.snapshot()``): an exact copy of the adapter after
    the ops before it, to sample from while training continues. ``seq`` is its id in the trainer
    (printed ``trn_…@step``); ``step`` waits until it is applied.

    ``sample()`` runs on the trainer's sample lane: it takes no seq, batches with other
    rollouts' turns and runs between training ops. A snapshot is also a policy
    (``env.rollout_groups(snapshot, ...)``). Release it (or leave its ``with`` block) when done.
    """

    def __init__(self, trainer: Trainer, op: Future[SnapshotInfo]) -> None:
        self.trainer = trainer
        self.seq: int = int(op.seq or 0)
        self._op = op
        self._released = False

    def __repr__(self) -> str:
        return f"Snapshot({self.label})"

    def __enter__(self) -> Snapshot:
        return self

    def __exit__(self, *exc: object) -> None:
        with contextlib.suppress(GradError):
            self.release()

    @property
    def step(self) -> int:
        """The trainer's optimizer step the snapshot froze (waits until it is applied)."""
        return int(self._op.result().step or 0)

    def _known_step(self) -> int | None:
        if self._op._done and self._op._error is None:
            return self._op._value.step  # type: ignore[no-any-return]
        return None

    @property
    def label(self) -> str:
        """``trn_…@<step>`` (``trn_…@snapshot:<seq>`` until it is applied)."""
        step = self._known_step()
        return f"{self.trainer.id}@{step}" if step is not None else f"{self.trainer.id}@snapshot:{self.seq}"

    def info(self) -> dict[str, Any]:
        """``Trajectory.policy`` of its rollouts."""
        return {"label": self.label, "trainer_id": self.trainer.id, "snapshot_seq": self.seq, "step": self._known_step()}

    def sample(
        self,
        prompts: Any,
        *,
        max_tokens: int,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        top_logprobs: int | None = None,
        prompt_logprobs: bool = False,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
        request_key: str | None = None,
        deadline_s: int = SAMPLE_DEADLINE_S,
        thinking: Any = None,
        reasoning_effort: Any = None,
    ) -> Future[SampleResult]:
        """Sample from the snapshot, like ``trainer.sample`` (prompts may also be
        ``{"continue": {"tokens", "messages", "tools"}}``). ``request_key`` (default: random)
        makes a resend return the same op; a sample still queued ``deadline_s`` after it was
        sent fails ``deadline_exceeded`` without running or billing."""
        if self._released:
            raise GradError(f"Snapshot {self.seq} of trainer {self.trainer.id} was released.", code="snapshot_released")
        body = _sample_body(
            prompts,
            max_tokens,
            num_samples,
            temperature,
            top_p,
            stop,
            seed,
            top_k=top_k,
            top_logprobs=top_logprobs,
            prompt_logprobs=prompt_logprobs,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )
        body["request_key"] = request_key or uuid.uuid4().hex
        body["deadline_s"] = int(deadline_s)
        return self.trainer._submit_lane(self.seq, body, self.trainer._sample_decoder(body))

    def sample_stream(
        self,
        prompts: Any,
        *,
        max_tokens: int,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        top_logprobs: int | None = None,
        prompt_logprobs: bool = False,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
        thinking: Any = None,
        reasoning_effort: Any = None,
        request_key: str | None = None,
        deadline_s: int = SAMPLE_DEADLINE_S,
        timeout: float | None = None,
    ) -> SampleStream:
        """Stream token-by-token deltas from this snapshot (returns a :class:`SampleStream`)."""
        if self._released:
            raise GradError(f"Snapshot {self.seq} of trainer {self.trainer.id} was released.", code="snapshot_released")
        body = _sample_body(
            prompts,
            max_tokens,
            num_samples,
            temperature,
            top_p,
            stop,
            seed,
            top_k=top_k,
            top_logprobs=top_logprobs,
            prompt_logprobs=prompt_logprobs,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            stream=True,
        )
        body["request_key"] = request_key or uuid.uuid4().hex
        body["deadline_s"] = int(deadline_s)
        fut = self.trainer._submit_lane(self.seq, body, self.trainer._sample_decoder(body))
        return SampleStream(self.trainer, fut, timeout=timeout)

    def _sample_turn_batch(self, request: Any, *, num_samples: int = 1) -> builtins.list[Any]:
        prompt = _build_turn_prompt(request)
        fut = self.sample(
            prompt,
            max_tokens=request.max_tokens,
            num_samples=num_samples,
            temperature=request.temperature,
            top_p=request.top_p,
            seed=request.seed,
            deadline_s=int(request.deadline_s),
        )
        out = fut.result(timeout=request.deadline_s + LONG_POLL_S)
        return _samples_to_turn_results(fut, out)

    def turn(self, request: Any) -> Any:
        """One rollout turn (the policy protocol): the chat on the first turn, then a ``continue``
        from the trajectory's own tokens, so sampled tokens are never re-tokenized."""
        return self._sample_turn_batch(request, num_samples=1)[0]

    @classmethod
    def _from_info(cls, trainer: Trainer, info: SnapshotInfo) -> Snapshot:
        """Attach to an existing live or pending snapshot on ``trainer``."""
        fut: Future[SnapshotInfo] = Future(trainer, int(info.seq), "snapshot", lambda x: x)
        fut._resolve(info)
        return cls(trainer, fut)

    def endpoint(
        self,
        *,
        ttl_s: int = 3600,
        thinking: Any = "auto",
        preserve_thinking: bool = False,
        reasoning_effort: Any = None,
    ) -> TrainerEndpoint:
        """Mint a scoped server-side OpenAI + Anthropic sampling endpoint bound to this snapshot."""
        return self.trainer.endpoint(
            snapshot=self,
            ttl_s=ttl_s,
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            reasoning_effort=reasoning_effort,
        )

    def trajectories(self, session_id: str | None = None) -> builtins.list[Trajectory]:
        """Fetch recorded token-aligned trajectories for this snapshot's trainer."""
        return self.trainer.trajectories(session_id)

    def clear_sessions(self, session_id: str | None = None) -> int:
        """Clear recorded endpoint session trajectories on this snapshot's trainer."""
        return self.trainer.clear_sessions(session_id)

    def release(self) -> SnapshotInfo | None:
        """Release it (idempotent): its queued samples fail ``snapshot_released``."""
        if self._released:
            return None
        if self._op._done and self._op._error is not None:  # never created
            self._released = True
            return None
        info = SnapshotInfo.from_api(self.trainer._need_client().wire.release_trainer_snapshot(self.trainer.id, str(self.seq)), self.trainer._client)
        self._released = True
        return info


@dataclass
class TrainerEndpoint:
    """Server-side OpenAI + Anthropic-compatible sampling endpoint for a trainer or snapshot.

    Point any external harness (OpenAI SDK, Anthropic SDK, Claude Code, Codex, LangGraph) at
    ``openai_base_url`` or ``anthropic_base_url`` with ``api_key``, then fetch token-aligned
    trajectories via ``trajectories()``.
    """

    trainer_id: str
    snapshot_seq: int | None
    openai_base_url: str
    anthropic_base_url: str
    api_key: str
    expires_at: str
    trainer: Trainer = field(repr=False)
    snapshot: Snapshot | None = field(default=None, repr=False)
    _own_snapshot: bool = field(default=False, repr=False)
    _closed: bool = field(default=False, repr=False)

    @property
    def openai_url(self) -> str:
        """Alias for ``openai_base_url``."""
        return self.openai_base_url

    @property
    def anthropic_url(self) -> str:
        """Alias for ``anthropic_base_url``."""
        return self.anthropic_base_url

    @property
    def base_url(self) -> str:
        """Server root for this endpoint (same as ``anthropic_base_url``)."""
        return self.anthropic_base_url

    def trajectories(self, session_id: str | None = None) -> builtins.list[Trajectory]:
        """Fetch recorded token-aligned :class:`grad.Trajectory` objects for this trainer."""
        return self.trainer.trajectories(session_id)

    def clear_sessions(self, session_id: str | None = None) -> int:
        """Clear recorded session trajectories (all sessions, or one ``session_id``)."""
        return self.trainer.clear_sessions(session_id)

    def close(self) -> None:
        """Release the snapshot if this endpoint implicitly created one (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self.snapshot_seq is None:
            self.trainer._mark_seq_stale(unpinned_closed=True)
        if self._own_snapshot and self.snapshot is not None:
            with contextlib.suppress(GradError):
                self.snapshot.release()

    def __enter__(self) -> TrainerEndpoint:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _resolve_endpoint_url(base_url: str, raw_url: str) -> str:
    """Resolve a server-returned endpoint URL against the client's base URL.

    Preserves ``https://`` when the client connected over HTTPS and a TLS-terminating
    proxy caused the server to advertise ``http://`` on the same host.
    """
    if not raw_url.startswith(("http://", "https://")):
        return f"{base_url}{raw_url}"
    if base_url.startswith("https://") and raw_url.startswith("http://"):
        base_parsed = urllib.parse.urlsplit(base_url)
        raw_parsed = urllib.parse.urlsplit(raw_url)
        if (
            base_parsed.hostname
            and raw_parsed.hostname == base_parsed.hostname
            and raw_parsed.port in (None, 80, base_parsed.port)
        ):
            return urllib.parse.urlunsplit(
                ("https", base_parsed.netloc, raw_parsed.path, raw_parsed.query, raw_parsed.fragment)
            )
    return raw_url


def _decode_session_trajectory(raw: Mapping[str, Any]) -> Trajectory:
    segments: builtins.list[TokenSegment] = []
    for raw_seg in raw.get("segments") or []:
        if not isinstance(raw_seg, Mapping):
            continue
        toks = [int(x) for x in _values(decode_tensor(raw_seg["tokens"]))]
        wts = [float(x) for x in _values(decode_tensor(raw_seg["weights"]))]
        lps = [float(x) for x in _values(decode_tensor(raw_seg["sampling_logprobs"]))]
        tids = [int(x) for x in _values(decode_tensor(raw_seg["turn_ids"]))]
        media = [coerce_media_item(m) for m in (raw_seg.get("media") or [])]
        segments.append(
            TokenSegment(
                tokens=toks,
                weights=wts,
                sampling_logprobs=lps,
                turn_ids=tids,
                media=media,
            )
        )
    raw_tools = raw.get("tools")
    tools = [dict(t) for t in raw_tools] if isinstance(raw_tools, list) else None
    return Trajectory(
        messages=[dict(m) for m in (raw.get("messages") or []) if isinstance(m, Mapping)],
        session_id=str(raw.get("session_id")) if raw.get("session_id") is not None else None,
        tools=tools,
        segments=segments,
        turns=int(raw.get("turns") or 0),
        finish_reason=str(raw.get("finish_reason")) if raw.get("finish_reason") is not None else None,
        policy=dict(raw.get("policy") or {}),
        sampling=dict(raw.get("sampling") or {}),
        usage=dict(raw.get("usage") or {}),
        metrics={str(k): float(v) for k, v in (raw.get("metrics") or {}).items()},
        rollout_id=str(raw.get("rollout_id")) if raw.get("rollout_id") is not None else None,
    )


# ----------------------------------------------------------------------------- trainer


def _definite(exc: BaseException) -> bool:
    """A refused POST that created nothing (a 4xx other than 408/429)."""
    return isinstance(exc, GradAPIError) and 400 <= (exc.status or 0) < 500 and exc.status not in (408, 429)


def _transient(exc: BaseException) -> bool:
    """A poll error that may pass (connection, timeout, 408, 429 or 5xx)."""
    if isinstance(exc, (APIConnectionError, LoginUnavailable)):
        return True
    if isinstance(exc, GradAPIError):
        if exc.code == "inference_unavailable":
            return False
        return exc.status in (408, 429) or (exc.status is not None and exc.status >= 500)
    return False


@dataclass(kw_only=True, repr=False, eq=False)
class TrainerSession(APIObject):
    """Lifecycle, progress and ordered operations shared by interactive trainers.

    Every op method returns a :class:`Future` at once. Use it as a context manager: a clean
    exit closes it (running the ops already submitted and waiting for the final checkpoint);
    an exception closes it with ``abort=True`` and re-raises. Ops are billed per token at
    ``price_per_million_tokens`` and capped by ``max_cost_usd``; a parked trainer (idle for
    ``idle_timeout_s``) holds no GPU and resumes on the next op.
    """

    id: str
    name: str = ""
    model: str = ""
    project_id: str | None = None
    modalities: list[str] = field(default_factory=lambda: ["text"])
    mode: str = "train"
    adapter: AttrDict = field(default_factory=AttrDict)
    status: str = "queued"
    """``queued``, ``loading``, ``ready``, ``parked``, ``closed`` or ``failed``."""
    step: int = 0
    total_steps: int | None = None
    next_seq: int = 1
    pending_ops: int = 0
    closing: bool = False
    checkpoint_ttl_s: int | None = None
    utilization: AttrDict = field(default_factory=AttrDict)
    max_cost_usd: float = 0.0
    reserved_cost_usd: float = 0.0
    price_per_million_tokens: float = 0.0
    calibrated_lrs: dict[str, float] = field(default_factory=dict)
    idle_timeout_s: int = 0
    max_seq_len: int = 0
    tokenizer: AttrDict | None = None
    template_revision: str | None = None
    queue_message: str | None = None
    from_artifact: str | None = None
    from_checkpoint: str | None = None
    last_checkpoint: str | None = None
    """The latest saved state: what ``client.trainers.resume`` takes after a failure."""
    error: str | None = None
    created_at: str | None = None
    closed_at: str | None = None
    logged_metrics: list[AttrDict] = field(default_factory=list)
    console_url: str | None = None

    _repr_fields = ("id", "name", "status", "step")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {
        "adapter": _attrdict,
        "tokenizer": _attrdict,
        "sample_queue": _attrdict,
        "utilization": _attrdict,
        "logged_metrics": lambda value, _: [AttrDict(x) for x in value] if isinstance(value, list) else [],
    }

    @property
    def cost_usd(self) -> float:
        """Total USD billed on this trainer so far (from the last server snapshot of ``usage``)."""
        raw_usage = self.raw.get("usage") if isinstance(self.raw, Mapping) else None
        raw_cost = raw_usage.get("cost_usd") if isinstance(raw_usage, Mapping) else None
        return float(raw_cost) if isinstance(raw_cost, (int, float)) else 0.0

    @property
    def tokens_processed(self) -> int:
        """Total tokens billed on this trainer so far (from the last server snapshot of ``usage``)."""
        raw_usage = self.raw.get("usage") if isinstance(self.raw, Mapping) else None
        raw_tokens = raw_usage.get("tokens") if isinstance(raw_usage, Mapping) else None
        return int(raw_tokens) if isinstance(raw_tokens, (int, float)) else 0

    def __post_init__(self) -> None:
        self._send_lock = threading.RLock()
        self._poll_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._seq: int | None = self.next_seq
        self._pending: dict[int, Future[Any]] = {}
        self._bridge_lock = threading.Lock()
        self._bridged: builtins.list[Future[Any]] = []
        self._pump: threading.Thread | None = None
        self._lane: dict[str, Future[Any]] = {}  # snapshot samples by op id (they have no seq)
        self._optim_seqs: builtins.list[int] = []
        self._unpinned_endpoints: int = 0

    # -- lifecycle

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is None:
            self.close()
        else:
            with contextlib.suppress(GradError):
                self.close(abort=True)

    def refresh(self) -> Self:
        """Reload from the server (in place)."""
        self._update_from(type(self).from_api(self._need_client().wire.get_trainer(self.id), self._client))
        return self

    def wait_ready(self, timeout_s: float = 300.0, *, poll_interval: float = 0.5) -> Self:
        """Block until the trainer's status is ``"ready"``.

        Raises :class:`grad.GradError` if the trainer terminates (``"failed"`` or ``"closed"``)
        and :class:`grad.WaitTimeoutError` if ``timeout_s`` elapses first.
        """
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}.")
        if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)) or not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError(f"poll_interval must be a positive finite number, got {poll_interval!r}.")
        clock = self._need_client()._transport.clock
        deadline = clock.monotonic() + float(timeout_s)
        while True:
            if self.status == "ready":
                return self
            if self.status in _CLOSED:
                detail = f": {self.error}" if self.error else ""
                code = "trainer_failed" if self.status == "failed" else "trainer_closed"
                raise GradError(f"Trainer {self.id} ended with status {self.status!r} before becoming ready{detail}.", code=code)
            remaining = deadline - clock.monotonic()
            if remaining <= 0:
                raise WaitTimeoutError(
                    f"Trainer {self.id} did not become ready within {timeout_s}s (status={self.status!r}).",
                    resource=self,
                )
            clock.sleep(min(float(poll_interval), remaining))
            self.refresh()

    def usage(self) -> AttrDict:
        """Running totals for the trainer (``tokens``, ``cost_usd``), fresh from the server."""
        self.refresh()
        return AttrDict(self.raw.get("usage") or {})

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        *,
        step: int | None = None,
        timestamp: str | None = None,
    ) -> AttrDict:
        """Log client-side scalar metrics (e.g. ``{"mean_reward": 0.8}``) at ``step`` (defaults to ``self.step``)."""
        eff_step = self.step if step is None else step
        if isinstance(eff_step, bool) or not isinstance(eff_step, int) or eff_step < 0:
            raise ValueError(f"step must be a non-negative integer, got {eff_step!r}.")
        if not isinstance(metrics, Mapping):
            raise TypeError(f"metrics must be a mapping of str -> float, got {type(metrics).__name__}.")
        clean: dict[str, float] = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"Metric key must be a non-empty string, got {key!r}.")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"Metric {key!r} must be a finite number, got {value!r}.")
            clean[key] = float(value)
        if not clean:
            raise ValueError("metrics must contain at least one finite scalar metric.")
        body: dict[str, Any] = {"step": eff_step, "metrics": clean}
        if timestamp is not None:
            body["timestamp"] = timestamp
        return AttrDict(self._need_client().wire.log_trainer_metrics(self.id, body))

    def _upcoming_step(self) -> int:
        """Step index for the upcoming optimizer step (current step + in-flight optim_steps + 1)."""
        with self._state_lock:
            pending_optims = sum(1 for fut in self._pending.values() if fut.type == "optim_step")
            return self.step + pending_optims + 1

    def _forward_batch_metrics(self, raw_metrics: Mapping[str, Any]) -> None:
        """Best-effort auto-forwarding of finite scalar ``Batch.metrics`` to ``/metrics``."""
        if self._client is None or not raw_metrics:
            return
        clean = {
            str(k): float(v)
            for k, v in raw_metrics.items()
            if isinstance(k, str)
            and k.strip()
            and not isinstance(v, bool)
            and isinstance(v, (int, float))
            and math.isfinite(float(v))
        }
        if not clean:
            return
        step = self._upcoming_step()
        try:
            self.log_metrics(clean, step=step)
        except Exception as exc:
            warnings.warn(
                f"Failed to auto-log batch metrics for trainer {self.id} at step {step}: {exc}",
                RuntimeWarning,
                stacklevel=3,
            )

    def close(self, *, abort: bool = False, timeout: float | None = None) -> Self:
        """Close the trainer (idempotent). It runs the ops already submitted, saves the final
        state as a checkpoint (``last_checkpoint``) and releases the GPU; this waits for that
        (``timeout`` seconds, default 24 h). ``abort=True`` fails the ops the worker has not
        taken yet (``trainer_closed``) instead and returns at once; the ones it took (the op it
        runs and the next) finish, since the final state includes them.
        """
        client = self._need_client()
        self._update_from(type(self).from_api(client.wire.close_trainer(self.id, {"abort": abort}), client))
        if abort:
            return self
        clock = client._transport.clock
        deadline = clock.monotonic() + (DEFAULT_WAIT_TIMEOUT if timeout is None else timeout)
        with self._state_lock:
            pending = list(self._pending.values())
        for fut in sorted(pending, key=lambda f: f.seq or 0, reverse=True):  # the last one settles the rest
            with contextlib.suppress(TrainerOpError, GradAPIError):
                fut.result(max(0.0, deadline - clock.monotonic()))
        while self.status not in _CLOSED:
            if clock.monotonic() >= deadline:
                raise WaitTimeoutError(f"Trainer {self.id} is still {self.status} after close(); it keeps closing server-side.", resource=self)
            clock.sleep(CLOSE_POLL_S)
            self.refresh()
        return self

    # -- ops

    def optim_step(self, optimizer: AdamWSpec | Mapping[str, Any]) -> Future[OptimStepResult]:
        """One AdamW step from the accumulated gradients: ``optim.AdamW(lr=5e-4, ...)``."""
        return self._submit("optim_step", _optim(optimizer), self._decoder(OptimStepResult))

    def save_state(
        self,
        name: str | None = None,
        *,
        ttl_s: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Future[SaveStateResult]:
        """Save the weights, optimizer, pending gradients and step as a checkpoint.

        ``ttl_s`` (300–7776000 s) expires the checkpoint after that duration; omitted or ``None``
        keeps it permanent. ``metadata`` is an optional JSON object (up to 16 KiB serialized).
        """
        body: dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if ttl_s is not None:
            body["ttl_s"] = ttl_s
        if metadata is not None:
            body["metadata"] = dict(metadata)
        return self._submit("save_state", body, self._decoder(SaveStateResult))

    def export(self, name: str | None = None) -> Future[ExportResult]:
        """Release the trained weights as an artifact (``name`` defaults to the trainer's)."""
        return self._submit("export", {} if name is None else {"name": name}, self._decoder(ExportResult))

    # -- the op machinery

    def _decoder(self, cls: Any) -> Callable[[Any], Any]:
        return lambda result: cls.from_api(result, self._client)

    def _submit(self, op_type: str, body: dict[str, Any], decode: Callable[[Any], T]) -> Future[T]:
        """POST one op with the next seq (one POST at a time) and return its future."""
        wire = self._need_client().wire
        send = getattr(wire, f"trainer_{op_type}")
        with self._send_lock:
            try:
                if self._seq is None or self._unpinned_endpoints > 0:
                    # An earlier POST's fate was unknown, or an unpinned server-side endpoint may have advanced next_seq.
                    self._seq = int(wire.get_trainer(self.id)["next_seq"])
            except GradError as exc:
                fut: Future[T] = Future(self, -1, op_type, decode)
                fut._fail(exc)
                return fut
            seq = self._seq
            fut = Future(self, seq, op_type, decode)
            payload = {"seq": seq, **body}
            try:
                op = send(self.id, payload)
            except (GradAPIError, APIConnectionError, GradConfigError) as exc:
                # Login renewal can fail on a retry after the first POST landed.
                if _definite(exc):  # refused: nothing was created and the seq is still free
                    if getattr(exc, "code", None) == "seq_conflict":
                        self._seq = None  # another sender (or a lost POST) moved next_seq: re-read it next time
                    fut._fail(exc)
                    return fut
                # Unknown (connection, 5xx, 429 after the transport's retries): the op exists
                # if the trainer's next_seq moved past it; a resend then returns it.
                try:
                    created = int(wire.get_trainer(self.id)["next_seq"]) > seq
                    op = send(self.id, payload) if created else None
                except GradError:
                    self._seq = None
                    op = None
                if op is None:
                    fut._fail(exc)
                    return fut
            except BaseException:
                # KeyboardInterrupt (a notebook's interrupt) or another error mid-POST: the op may
                # exist, so the next op re-reads next_seq instead of reusing this seq forever.
                self._seq = None
                raise
            self._seq = seq + 1
            if op_type == "optim_step":
                self._optim_seqs.append(seq)
            fut.op = dict(op)
            if op.get("status") in _FINISHED:
                self._settle(fut, op)
            else:
                with self._state_lock:
                    self._pending[seq] = fut
            return fut

    def _settle(self, fut: Future[Any], op: Mapping[str, Any]) -> None:
        if fut._done:
            return
        fut.op = dict(op)
        try:
            if op.get("status") == "failed" or op.get("error"):
                fut._fail(TrainerOpError(op))
            else:
                result = op.get("result")
                try:
                    if result is None and op.get("result_url"):
                        # A large result: a presigned GET, without the API key.
                        try:
                            result = self._need_client()._transport.request("GET", str(op["result_url"]), auth=False)
                        except (NotFoundError, PermissionDeniedError) as exc:
                            raise GradError(
                                f"Trainer op {op.get('id')}'s result is gone (large results are kept 24 h).",
                                code="result_expired",
                            ) from exc
                    if result is None:
                        raise GradError(
                            f"Trainer op {op.get('id')} is done without a result; this is a server bug.",
                            code="missing_result",
                        )
                    decoded = fut._decode(result)
                    if fut.type == "optim_step" and isinstance(result, Mapping):  # keep trainer.step current without a refresh()
                        with self._state_lock:
                            self.step = max(self.step, int(result.get("step") or 0))
                            if fut.seq is not None:
                                self._pending.pop(fut.seq, None)
                    fut._resolve(decoded)
                except GradError as exc:
                    fut._fail(exc)
                except Exception as exc:
                    op_id = op.get("id")
                    fut._fail(
                        InvalidResponseError(
                            f"Failed to decode result of trainer op {op_id} ({fut.type}): {type(exc).__name__}: {exc}",
                            method="GET",
                            url=f"/v1/trainers/{self.id}/ops/{op_id}",
                            status=200,
                            request_id=None,
                        )
                    )
        finally:
            with self._state_lock:
                if fut.seq is None:
                    self._lane.pop(str(op.get("id")), None)
                else:
                    self._pending.pop(fut.seq, None)

    def _poll(self, wait: float, target: Future[Any] | None = None) -> None:
        """Resolve every outstanding future whose op finished, waiting up to ``wait`` seconds for
        ``target`` (default: the lowest outstanding one). For the lowest that is one list long-poll;
        for a later one it long-polls that op, then lists once without waiting (ops finish in seq
        order, so every earlier one has finished too): two requests however many ops are queued."""
        with self._poll_lock:
            if target is not None and target._done:
                return  # another thread's poll settled it while this one waited for the lock
            with self._state_lock:
                has_lane = bool(self._lane)
                pending_keys = list(self._pending)
            if has_lane:
                self._wait_ops(wait, target)
                return
            if not pending_keys:
                return
            wire = self._need_client().wire
            timeout = wait + self._need_client()._transport.timeout
            low = min(pending_keys)
            if target is not None and target.seq is not None and target.seq > low and target.op_id and target.seq in pending_keys:
                op = wire.get_trainer_op(self.id, target.op_id, wait=wait, timeout=timeout)
                if op.get("status") not in _FINISHED:
                    return
                self._settle(target, op)
                wait = 0
            page = wire.list_trainer_ops(self.id, after_seq=low - 1, wait=wait, limit=OPS_PAGE_LIMIT, timeout=timeout)
            finished = [op for op in page.get("data") or [] if op.get("status") in _FINISHED]
            for op in finished:
                with self._state_lock:
                    fut = self._pending.get(int(op["seq"]))
                if fut is not None:
                    self._settle(fut, op)
            with self._state_lock:
                first = self._pending.get(low)
            if finished and first is not None and first.op_id:
                # Later ops finished first (an abort, a lost worker): wait on the lowest by id,
                # or the list would answer at once again.
                op = wire.get_trainer_op(self.id, first.op_id, wait=wait, timeout=timeout)
                if op.get("status") in _FINISHED:
                    self._settle(first, op)

    def _wait_ops(self, wait: float, target: Future[Any] | None) -> None:
        """While snapshot samples are outstanding: one ``ops/wait`` over every outstanding op of
        both lanes (the target first), which answers as soon as one of them finished."""
        wire = self._need_client().wire
        ids: builtins.list[str] = []
        seen: set[str] = set()
        if target is not None and target.op_id:
            ids.append(target.op_id)
            seen.add(target.op_id)
        with self._state_lock:
            lane_ids = list(self._lane)
            pending_items = sorted(self._pending.items())
        for i in lane_ids:
            if i not in seen:
                ids.append(i)
                seen.add(i)
        for _, f in pending_items:
            if f.op_id and f.op_id not in seen:
                ids.append(f.op_id)
                seen.add(f.op_id)
        ids = ids[:WAIT_IDS_MAX]
        if not ids:
            return
        wait = min(wait, LANE_POLL_S)
        page = wire.wait_trainer_ops(self.id, {"ids": ids, "wait_s": wait}, timeout=wait + self._need_client()._transport.timeout)
        for op in page.get("data") or []:
            if op.get("status") not in _FINISHED:
                continue
            with self._state_lock:
                fut = self._lane.get(str(op.get("id"))) if op.get("seq") is None else self._pending.get(int(op["seq"]))
            if fut is not None:
                self._settle(fut, op)

    def _start_pump(self) -> None:
        """Start the background poller for awaited / ``future()`` ops (caller holds the bridge lock)."""
        if self._pump is None:
            self._pump = threading.Thread(target=self._run_pump, name=f"grad-trainer-{self.id}", daemon=True)
            self._pump.start()

    def _run_pump(self) -> None:
        """Long-poll until every bridged op has settled. A poll that keeps failing (each already
        retried by the transport) fails the bridged futures after ``MAX_POLL_FAILURES`` in a row."""
        clock = self._need_client()._transport.clock
        failures = 0
        try:
            while True:
                with self._bridge_lock:
                    self._bridged = [f for f in self._bridged if not f._done and f._bridge is not None and not f._bridge.cancelled()]
                    if not self._bridged:
                        self._pump = None
                        return
                    target = min(self._bridged, key=lambda f: (f.seq is not None, f.seq or 0))
                try:
                    self._poll(LONG_POLL_S, target)
                    failures = 0
                except GradError as exc:
                    failures += 1
                    if not _transient(exc) or failures >= MAX_POLL_FAILURES:
                        with self._bridge_lock:
                            for fut in self._bridged:
                                if not fut._done:
                                    fut._publish(error=exc)  # the op itself may still finish; result() / future() keeps polling
                            self._bridged, self._pump = [], None
                        return
                    clock.sleep(min(10.0, 0.5 * 2 ** (failures - 1)))
        except BaseException as exc:
            with self._bridge_lock:
                for fut in self._bridged:
                    if not fut._done:
                        fut._publish(error=exc)
                self._bridged, self._pump = [], None
            raise

    def _wait(self, fut: Future[Any], timeout: float | None) -> None:
        clock = self._need_client()._transport.clock
        deadline = clock.monotonic() + (DEFAULT_WAIT_TIMEOUT if timeout is None else timeout)
        failures = 0
        while not fut._done:
            remaining = deadline - clock.monotonic()
            if remaining <= 0:
                where = "a snapshot sample" if fut.seq is None else f"seq {fut.seq}"
                raise WaitTimeoutError(
                    f"The {fut.type} op ({where}) of trainer {self.id} has not finished after {timeout}s; "
                    "it keeps running (call result() again).",
                    resource=fut,
                )
            try:
                self._poll(min(LONG_POLL_S, remaining), fut)
                failures = 0
            except GradError as exc:
                failures += 1
                if not _transient(exc) or failures >= MAX_POLL_FAILURES:
                    raise
                left = deadline - clock.monotonic()
                if left <= 0:
                    continue
                clock.sleep(min(left, min(10.0, 0.5 * 2 ** (failures - 1))))


@dataclass(kw_only=True, repr=False, eq=False)
class Trainer(TrainerSession):
    """Language model training, generation and snapshots."""

    task: ClassVar[Literal["language"]] = "language"
    max_snapshots: int = 4
    snapshot_ttl_s: int = 600
    sample_queue: AttrDict = field(default_factory=AttrDict)
    stop_token_ids: list[int] | None = None

    def forward_backward(self, data: Any, loss: Any = None, *, temperature: float | None = None) -> Future[ForwardBackwardResult]:
        """Add the gradient of ``loss`` over ``data`` (gradients accumulate until ``optim_step``).

        ``loss`` is ``losses.CrossEntropy()`` (the default), ``losses.Linear()``,
        ``losses.ImportanceSampling()``, ``losses.PPO()``, ``losses.CISPO()``, ``losses.DRO()``,
        ``losses.StableReinforce()``, ``losses.SimPO()``, ``losses.ORPO()``, ``losses.KTO()``,
        ``losses.NPO()``, ``losses.KLAnchor()`` or a :class:`losses.CustomLoss`. A custom
        loss blocks until its ``forward`` (and, for chats, ``render``) results are back, then
        returns the ``forward_backward`` future.

        ``temperature`` divides the logits before the log-softmax; the RL losses need the
        sampling temperature. ``data`` from ``grad.with_advantages`` carries it (an explicit
        different value is refused), and its result's metrics add ``staleness_mean`` and
        ``staleness_max``: optimizer steps between each rollout's snapshot and this call.
        An empty batch (every group skipped) resolves at once without a request.
        """
        from ._rl import Batch

        loss = losses.CrossEntropy() if loss is None else loss
        staleness: builtins.list[int] = []
        batch_metrics: Mapping[str, Any] | None = None
        if isinstance(data, Batch):
            if temperature is not None and temperature != data.temperature:
                raise ValueError(f"This batch was sampled at temperature {data.temperature}; forward_backward(temperature={temperature}) would mis-score it.")
            temperature = data.temperature
            if not data:
                fut: Future[ForwardBackwardResult] = Future(self, -1, "forward_backward", self._decoder(ForwardBackwardResult))
                fut._resolve(ForwardBackwardResult(metrics=AttrDict({"tokens": 0, "trained_tokens": 0})))
                return fut
            staleness = self._staleness(data)
            if data.metrics:
                batch_metrics = data.metrics
        if isinstance(loss, losses.CustomLoss):
            fut_custom = _custom_forward_backward(self, data, loss, temperature=temperature, staleness=staleness)
            if batch_metrics is not None:
                self._forward_batch_metrics(batch_metrics)
            return fut_custom
        wire_loss = _loss(loss)
        if not isinstance(data, Batch) and wire_loss["type"] in RL_LOSSES and temperature is None:
            temperature = 1.0
        body: dict[str, Any] = {"data": [_datum(d) for d in _items(data)], "loss": wire_loss}
        if temperature is not None:
            body["temperature"] = temperature
        decode = self._decoder(ForwardBackwardResult)
        if staleness:

            def with_staleness(result: Any) -> ForwardBackwardResult:
                out: ForwardBackwardResult = decode(result)
                out.metrics["staleness_mean"] = sum(staleness) / len(staleness)
                out.metrics["staleness_max"] = max(staleness)
                return out

            fut_res = self._submit("forward_backward", body, with_staleness)
        else:
            fut_res = self._submit("forward_backward", body, decode)
        if batch_metrics is not None:
            self._forward_batch_metrics(batch_metrics)
        return fut_res

    def forward(self, data: Any, weights: str | Snapshot = "current", *, temperature: float | None = None) -> Future[ForwardResult]:
        """Per-token log-probs of ``data`` under the ``current`` adapter, the ``base`` model, the
        ``initial`` adapter (the one the trainer started from) or a live snapshot
        (``"snapshot:<seq>"``, or pass the :class:`Snapshot`); no gradient. ``temperature``
        scores the tokens as sampled at that temperature."""
        if isinstance(weights, Snapshot):
            if weights.trainer is not self and weights.trainer.id != self.id:
                raise ValueError(
                    f"Snapshot {weights.seq} belongs to trainer {weights.trainer.id!r}, not {self.id!r}."
                )
            weights = f"snapshot:{weights.seq}"
        body: dict[str, Any] = {"data": [_datum(d) for d in _items(data)], "weights": weights}
        if temperature is not None:
            body["temperature"] = temperature
        return self._submit("forward", body, self._decoder(ForwardResult))

    def train_step(
        self,
        data: Any,
        *,
        optim: Any,
        loss: Any = None,
        temperature: float | None = None,
        metrics: Mapping[str, float] | None = None,
        log: bool = True,
        timeout: float | None = None,
    ) -> StepResult:
        """Pipeline ``forward_backward`` + ``optim_step``, wait for both, optionally log
        ``{"loss": fb.loss, **metrics}`` (best-effort) at ``optim_step.step``, and return a
        :class:`StepResult`. ``loss`` defaults to :meth:`losses.CrossEntropy`."""
        from ._rl import Batch

        if isinstance(data, Batch) and not data:
            raise ValueError(
                "Cannot run train_step on an empty Batch (no groups had non-zero advantages); skip it with `if not batch: continue`."
            )
        fb = self.forward_backward(data, loss=loss, temperature=temperature)
        opt = self.optim_step(optim)
        fb_res = fb.result(timeout=timeout)
        opt_res = opt.result(timeout=timeout)
        if log:
            to_log: dict[str, float] = {"loss": fb_res.loss, **(metrics or {})}
            try:
                self.log_metrics(to_log, step=opt_res.step)
            except Exception as exc:
                warnings.warn(
                    f"Failed to log metrics for trainer {self.id} at step {opt_res.step}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return StepResult(
            step=opt_res.step,
            loss=fb_res.loss,
            grad_norm=opt_res.grad_norm,
            metrics=fb_res.metrics,
            forward_backward=fb_res,
            optim_step=opt_res,
        )

    async def train_step_async(
        self,
        data: Any,
        *,
        optim: Any,
        loss: Any = None,
        temperature: float | None = None,
        metrics: Mapping[str, float] | None = None,
        log: bool = True,
    ) -> StepResult:
        """Async counterpart to :meth:`train_step`. ``loss`` defaults to :meth:`losses.CrossEntropy`."""
        from ._rl import Batch

        if isinstance(data, Batch) and not data:
            raise ValueError(
                "Cannot run train_step_async on an empty Batch (no groups had non-zero advantages); skip it with `if not batch: continue`."
            )
        fb = self.forward_backward(data, loss=loss, temperature=temperature)
        opt = self.optim_step(optim)
        fb_res = await fb
        opt_res = await opt
        if log:
            to_log: dict[str, float] = {"loss": fb_res.loss, **(metrics or {})}
            try:
                await asyncio.to_thread(self.log_metrics, to_log, step=opt_res.step)
            except Exception as exc:
                warnings.warn(
                    f"Failed to log metrics for trainer {self.id} at step {opt_res.step}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return StepResult(
            step=opt_res.step,
            loss=fb_res.loss,
            grad_norm=opt_res.grad_norm,
            metrics=fb_res.metrics,
            forward_backward=fb_res,
            optim_step=opt_res,
        )

    def sample(
        self,
        prompts: Any,
        *,
        max_tokens: int,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        top_logprobs: int | None = None,
        prompt_logprobs: bool = False,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
        weights: Any = None,
        thinking: Any = None,
        reasoning_effort: Any = None,
    ) -> Future[SampleResult]:
        """Sample from the current weights, in op order. ``prompts`` is one prompt or a list of
        them; a prompt is a token array (list, numpy or torch), a ``Datum`` or a chat (a list of
        messages, ``Record(messages=...)`` or ``{"messages": ...}``). ``top_k`` truncates the
        sampling distribution to the top K tokens; ``top_logprobs`` (0–20) returns per-token top-K
        log-probs; ``prompt_logprobs=True`` returns per-prompt-token log-probs (index 0 is 0.0).
        ``stop`` (strings and token ids) replaces the base's stop tokens. ``weights`` selects
        ``"current"``, ``"base"``, ``"initial"``, or (on ``mode="sample"`` sessions) a hot-swapped
        ``"checkpoint:<id>"`` / ``"artifact:<id>"`` (or a :class:`Checkpoint` / :class:`Artifact`).
        ``thinking`` (``"auto"`` / ``"on"`` / ``"off"`` or ``True`` / ``False``) sets the default
        thinking mode for chat prompts that don't specify one. ``reasoning_effort``
        (``"low"`` / ``"medium"`` / ``"xhigh"``) sets the default reasoning effort for chat prompts
        that don't specify one (supported by templates such as ``qwen3.8@1``).
        Each result's ``prompt_tokens`` are what to train on (``Datum.from_sample``)."""
        body = _sample_body(
            prompts,
            max_tokens,
            num_samples,
            temperature,
            top_p,
            stop,
            seed,
            top_k=top_k,
            top_logprobs=top_logprobs,
            prompt_logprobs=prompt_logprobs,
            weights=weights,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )
        return self._submit("sample", body, self._sample_decoder(body))

    def sample_stream(
        self,
        prompts: Any,
        *,
        max_tokens: int,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        top_logprobs: int | None = None,
        prompt_logprobs: bool = False,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
        weights: Any = None,
        thinking: Any = None,
        reasoning_effort: Any = None,
        timeout: float | None = None,
    ) -> SampleStream:
        """Stream token-by-token deltas from this trainer (returns a :class:`SampleStream`)."""
        body = _sample_body(
            prompts,
            max_tokens,
            num_samples,
            temperature,
            top_p,
            stop,
            seed,
            top_k=top_k,
            top_logprobs=top_logprobs,
            prompt_logprobs=prompt_logprobs,
            weights=weights,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            stream=True,
        )
        fut = self._submit("sample", body, self._sample_decoder(body))
        return SampleStream(self, fut, timeout=timeout)

    def _sample_decoder(self, body: Mapping[str, Any]) -> Callable[[Any], SampleResult]:
        prompt_media = [extract_prompt_media(p) for p in body["prompts"]]
        base_decode = self._decoder(SampleResult)

        def _decode(raw: Any) -> SampleResult:
            res: SampleResult = base_decode(raw)
            for sp, media in zip(res.results, prompt_media):
                if media:
                    sp.media = list(media)
            return res

        return _decode

    def render(self, data: Any) -> Future[RenderResult]:
        """Render chats with the base's chat template: exactly the tokens and weights they train."""
        return self._submit("render", {"data": [_datum(d) for d in _items(data)]}, self._decoder(RenderResult))

    def snapshot(self) -> Snapshot:
        """Freeze the adapter as it is after the ops submitted so far, to sample from while
        training goes on. Usable at once (its samples queue until it is applied); use it as a
        context manager to release it on exit. A trainer holds ``max_snapshots`` (4) at most:
        another is refused (``too_many_snapshots``) until one is released, and the server
        releases one that has had no sample for ``snapshot_ttl_s`` (600 s)."""
        def _decode_snap(r: Any) -> SnapshotInfo:
            info = SnapshotInfo.from_api(dict((r or {}).get("snapshot") or {}), self._client)
            if not info.trainer_id:
                info.trainer_id = self.id
            return info

        fut: Future[SnapshotInfo] = self._submit("snapshot", {}, _decode_snap)
        if fut._done and fut._error is not None:  # the POST was refused
            fut.result()
        return Snapshot(self, fut)

    def snapshots(self) -> builtins.list[SnapshotInfo]:
        """The trainer's pending and live snapshots."""
        data = self._need_client().wire.list_trainer_snapshots(self.id).get("data") or []
        out: builtins.list[SnapshotInfo] = []
        for d in data:
            info = SnapshotInfo.from_api(d, self._client)
            if not info.trainer_id:
                info.trainer_id = self.id
            out.append(info)
        return out

    def release_snapshot(self, snapshot: int | Snapshot | SnapshotInfo) -> SnapshotInfo:
        """Release a snapshot by ``seq``, :class:`Snapshot` or :class:`SnapshotInfo`."""
        if isinstance(snapshot, Snapshot):
            if snapshot.trainer is not self and snapshot.trainer.id != self.id:
                raise ValueError(f"Snapshot {snapshot.seq} belongs to trainer {snapshot.trainer.id!r}, not {self.id!r}.")
            seq = snapshot.seq
        elif isinstance(snapshot, SnapshotInfo):
            seq = int(snapshot.seq)
        elif isinstance(snapshot, int) and not isinstance(snapshot, bool) and snapshot >= 1:
            seq = snapshot
        else:
            raise TypeError(f"release_snapshot takes a snapshot seq (int), Snapshot or SnapshotInfo, got {snapshot!r}.")
        raw = self._need_client().wire.release_trainer_snapshot(self.id, str(seq))
        info = SnapshotInfo.from_api(raw, self._client)
        if not info.trainer_id:
            info.trainer_id = self.id
        if isinstance(snapshot, Snapshot):
            snapshot._released = True
        elif isinstance(snapshot, SnapshotInfo):
            snapshot._update_from(info)
        return info

    def release_snapshots(self) -> builtins.list[SnapshotInfo]:
        """Release all pending and live snapshots on this trainer."""
        released: builtins.list[SnapshotInfo] = []
        for info in self.snapshots():
            if info.status != "released":
                released.append(self.release_snapshot(info))
        return released

    def endpoint(
        self,
        *,
        snapshot: int | Snapshot | SnapshotInfo | None = None,
        ttl_s: int = 3600,
        thinking: Any = "auto",
        preserve_thinking: bool = False,
        reasoning_effort: Any = None,
    ) -> TrainerEndpoint:
        """Mint a scoped server-side OpenAI + Anthropic sampling endpoint for this trainer (or snapshot)."""
        from .recipes import _reasoning_effort, _thinking

        client = self._need_client()
        snap_obj: Snapshot | None = snapshot if isinstance(snapshot, Snapshot) else None
        snap_seq: int | None = (
            int(snapshot.seq)
            if isinstance(snapshot, (Snapshot, SnapshotInfo))
            else (int(snapshot) if snapshot is not None else None)
        )
        thinking_mode = str(_thinking(thinking)) if thinking is not None else "auto"
        body: dict[str, Any] = {
            "ttl_s": int(ttl_s),
            "thinking": thinking_mode,
            "preserve_thinking": bool(preserve_thinking),
        }
        if reasoning_effort is not None:
            body["reasoning_effort"] = str(_reasoning_effort(reasoning_effort))
        if snap_seq is not None:
            body["snapshot_seq"] = snap_seq
        resp = client.wire.create_trainer_endpoint_token(self.id, body)
        base = str(getattr(client, "base_url", "") or "").rstrip("/")
        openai_base_url = _resolve_endpoint_url(base, str(resp["openai_base_url"]))
        anthropic_base_url = _resolve_endpoint_url(base, str(resp["anthropic_base_url"]))
        if resp["snapshot_seq"] is None:
            with self._send_lock:
                self._unpinned_endpoints += 1
                self._seq = None
        return TrainerEndpoint(
            trainer_id=str(resp["trainer_id"]),
            snapshot_seq=resp["snapshot_seq"],
            openai_base_url=openai_base_url,
            anthropic_base_url=anthropic_base_url,
            api_key=str(resp["token"]),
            expires_at=str(resp["expires_at"]),
            trainer=self,
            snapshot=snap_obj,
            _own_snapshot=False,
        )

    def _mark_seq_stale(self, *, unpinned_closed: bool = False) -> None:
        with self._send_lock:
            self._seq = None
            if unpinned_closed and self._unpinned_endpoints > 0:
                self._unpinned_endpoints -= 1

    def trajectories(self, session_id: str | None = None) -> builtins.list[Trajectory]:
        """Fetch recorded token-aligned :class:`grad.Trajectory` objects captured on this trainer's endpoint."""
        client = self._need_client()
        if session_id is not None:
            resp = client.wire.get_trainer_session_trajectories(self.id, session_id)
        else:
            resp = client.wire.list_trainer_session_trajectories(self.id)
        if self._unpinned_endpoints > 0:
            self._mark_seq_stale()
        return [_decode_session_trajectory(item) for item in (resp.get("data") or [])]

    def clear_sessions(self, session_id: str | None = None) -> int:
        """Clear recorded endpoint session trajectories (all sessions, or one ``session_id``)."""
        client = self._need_client()
        if session_id is not None:
            resp = client.wire.delete_trainer_session(self.id, session_id)
        else:
            resp = client.wire.clear_trainer_sessions(self.id)
        return int(resp.get("cleared") or 0)

    def _staleness(self, batch: Any) -> builtins.list[int]:
        """Optimizer steps submitted between each datum's snapshot op and now (exact: ops run in seq order)."""
        out = []
        for trainer_id, seq in batch.sources:
            if trainer_id == self.id and seq is not None:
                out.append(sum(1 for s in self._optim_seqs if s > seq))
        return out

    def _submit_lane(self, snapshot_seq: int, body: dict[str, Any], decode: Callable[[Any], T]) -> Future[T]:
        """POST a snapshot sample (no seq; its ``request_key`` makes a resend return the same op)."""
        wire = self._need_client().wire
        fut: Future[T] = Future(self, None, "sample", decode)
        try:
            try:
                op = wire.sample_trainer_snapshot(self.id, str(snapshot_seq), body)
            except (APIConnectionError, GradAPIError) as exc:
                if _definite(exc):
                    raise
                op = wire.sample_trainer_snapshot(self.id, str(snapshot_seq), body)  # same request_key: the same op
        except GradError as exc:
            fut._fail(exc)
            return fut
        fut.op = dict(op)
        if op.get("status") in _FINISHED:
            self._settle(fut, op)
        else:
            op_id = str(op["id"])
            with self._state_lock:
                existing = self._lane.get(op_id)
                if existing is not None:
                    return existing
                self._lane[op_id] = fut
        return fut


# -------------------------------------------------------------------------- custom loss


def _torch() -> Any:
    torch = _optional("torch")
    if torch is None:
        raise ImportError("losses.CustomLoss needs PyTorch: pip install 'grad-sdk[torch]'.")
    return torch


class CustomLossOutput:
    """What ``CustomLoss.compute(data, out)`` reads, one entry per datum: ``logprobs`` (float32,
    ``requires_grad``), ``weights`` (float32; ones after index 0 when the datum had none),
    ``tokens`` (int64), and ``ref_logprobs`` (detached float32 tensors when
    ``CustomLoss.include_ref_logprobs`` is True, else ``None``), each of length T."""

    def __init__(
        self,
        torch: Any,
        datums: Sequence[Mapping[str, Any]],
        logprobs: Sequence[Any],
        ref_logprobs: Sequence[Any] | None = None,
    ) -> None:
        self.tokens = [torch.tensor(_values(d["tokens"]), dtype=torch.int64) for d in datums]
        self.logprobs = [torch.tensor(_values(lp), dtype=torch.float32, requires_grad=True) for lp in logprobs]
        self.ref_logprobs: list[Any] | None = (
            [torch.tensor(_values(lp), dtype=torch.float32) for lp in ref_logprobs]
            if ref_logprobs is not None
            else None
        )
        self.weights = []
        for d, tokens in zip(datums, self.tokens):
            if "weights" in d:
                self.weights.append(torch.tensor(_values(d["weights"]), dtype=torch.float32))
            else:
                ones = torch.ones(len(tokens), dtype=torch.float32)
                ones[0] = 0.0
                self.weights.append(ones)

    def mask(self, i: int) -> Any:
        """Datum ``i``'s weights (the loss mask for 0/1 weights)."""
        return self.weights[i]

    def __len__(self) -> int:
        return len(self.logprobs)


def _custom_forward_backward(
    trainer: Trainer,
    data: Any,
    loss: Any,
    *,
    temperature: float | None = None,
    staleness: Sequence[int] = (),
) -> Future[ForwardBackwardResult]:
    """render (chats) -> forward (+ initial forward if include_ref_logprobs) -> compute() with autograd -> forward_backward(linear, coefficients)."""
    torch = _torch()
    outputs = tuple(getattr(loss, "outputs", ("logprobs",)))
    if outputs != ("logprobs",):
        raise NotAvailableInV0Error(f"CustomLoss outputs={outputs!r}", 'phase 1 custom losses read outputs=("logprobs",) only.')
    want_ref = bool(getattr(loss, "include_ref_logprobs", False))
    items = _items(data)
    datums = [_datum(d) for d in items]
    decode = trainer._decoder(ForwardBackwardResult)
    staleness_list = list(staleness)
    # One seq run: no op of this client lands between the forward and its forward_backward
    # (another client's would make the forward_backward fail with seq_conflict).
    with trainer._send_lock:
        try:
            chats = [i for i, d in enumerate(datums) if "messages" in d]
            if chats:
                rendered = trainer.render([datums[i] for i in chats]).result()
                for i, r in zip(chats, rendered.data):
                    datums[i] = r.to_dict()
            fwd_fut = trainer.forward(datums, temperature=temperature)
            ref_fut = trainer.forward(datums, weights="initial", temperature=temperature) if want_ref else None
            forward = fwd_fut.result()
            ref_logprobs = ref_fut.result().logprobs if ref_fut is not None else None
        except (GradAPIError, APIConnectionError, TrainerOpError) as exc:
            failed: Future[ForwardBackwardResult] = Future(trainer, -1, "forward_backward", decode)
            failed._fail(exc)
            return failed
        out = CustomLossOutput(torch, datums, forward.logprobs, ref_logprobs=ref_logprobs)
        value = loss.compute(items, out)
        if not torch.is_tensor(value) or value.numel() != 1 or not value.requires_grad:
            raise TypeError(f"{type(loss).__name__}.compute() must return a scalar tensor computed from out.logprobs, got {value!r}.")
        value.backward()
        body = []
        for d, lp in zip(datums, out.logprobs):
            grad = lp.grad.detach().clone() if lp.grad is not None else torch.zeros_like(lp)
            grad[0] = 0.0  # nothing predicts token 0
            entry: dict[str, Any] = {"tokens": d["tokens"], "coefficients": encode_tensor(grad, "float32")}
            if d.get("media"):
                entry["media"] = d["media"]
            body.append(entry)
        local = float(value.detach())
        fb_body: dict[str, Any] = {"data": body, "loss": {"type": "linear"}}
        if temperature is not None:
            fb_body["temperature"] = temperature

        def reported(result: Any) -> ForwardBackwardResult:
            out: ForwardBackwardResult = decode(result)
            out.loss = local  # the server's is sum(coefficients * logprob); report the custom loss
            if staleness_list:
                out.metrics["staleness_mean"] = sum(staleness_list) / len(staleness_list)
                out.metrics["staleness_max"] = max(staleness_list)
            return out

        return trainer._submit("forward_backward", fb_body, reported)


def masked_mean(x: Any, mask: Any) -> Any:
    """``sum(x * mask) / sum(mask)`` (0 when the mask is all zeros), for torch or numpy arrays."""
    total = mask.sum()
    return (x * mask).sum() / (total if float(total) != 0 else 1)


# --------------------------------------------------------------------------- resource


def _resolved(value: Any) -> Any:
    return value.result() if isinstance(value, Future) else value


def _start(model: Any) -> dict[str, str]:
    model = _resolved(model)
    if isinstance(model, ExportResult):
        model = model.artifact
    if isinstance(model, Artifact):
        return {"from_artifact": model.ref}
    if isinstance(model, str) and model:
        return {"from_artifact": model} if "@" in model else {"model": model}
    raise TypeError(f"model= takes a catalog model id, an artifact ('name@version' or an Artifact), got {type(model).__name__}.")


def _checkpoint_id(checkpoint: Any) -> str:
    checkpoint = _resolved(checkpoint)
    if isinstance(checkpoint, SaveStateResult):
        checkpoint = checkpoint.checkpoint
    if isinstance(checkpoint, Mapping):
        checkpoint = checkpoint.get("id")
    checkpoint = getattr(checkpoint, "id", checkpoint)
    if not isinstance(checkpoint, str) or not checkpoint:
        raise TypeError("resume() takes a checkpoint id, a save_state() result (or its future) or a Checkpoint.")
    return checkpoint


def _adapter(adapter: Any) -> dict[str, Any]:
    spec = dict(adapter.to_dict() if isinstance(adapter, AdapterSpec) else adapter)
    if spec.get("kind", "lora") != "lora":
        raise NotAvailableInV0Error(f"adapters.{spec.get('kind')} on a trainer", "language trainers train a LoRA (adapters.LoRA(rank=, alpha=)).")
    if spec.pop("merge_on_export", False):
        raise ValueError("merge_on_export is a recipe setting; a trainer's export() writes a PEFT LoRA.")
    return {
        "kind": "lora",
        **{k: spec[k] for k in ("rank", "alpha", "train_multimodal_projector") if spec.get(k) is not None},
    }


def _check_max_cost_usd(max_cost_usd: float) -> float:
    if isinstance(max_cost_usd, bool) or not isinstance(max_cost_usd, (int, float)) or not math.isfinite(max_cost_usd) or max_cost_usd <= 0:
        raise ValueError(f"max_cost_usd must be a positive finite number, got {max_cost_usd!r}.")
    return float(max_cost_usd)


class SamplingPolicy:
    """A :class:`grad.policies.Policy` bound to a :class:`SamplingClient` with optional hot-swapped
    ``weights`` (``"base"``, ``"current"``, ``"initial"``, :class:`Artifact`, :class:`Checkpoint`, ...).

    Supports multi-turn ``continue``, ``tools``, ``thinking``, and ``preserve_thinking`` just like
    :class:`Snapshot`, and works directly in ``env.rollout_groups(...)`` and ``client.evals.create(...)``.
    """

    def __init__(self, sampler: SamplingClient, weights: Any = None, *, label: str | None = None) -> None:
        self._sampler = sampler
        self._weights = _sample_weights(weights)
        if label is not None:
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Policy label must be a non-empty string.")
            self.label = label.strip()
        elif self._weights == "base":
            self.label = "base"
        elif self._weights is not None:
            self.label = f"{sampler.id}:{self._weights}"
        else:
            self.label = sampler.id

    def __repr__(self) -> str:
        return f"SamplingPolicy(label={self.label!r}, weights={self._weights!r})"

    @property
    def weights(self) -> str | None:
        return self._weights

    def info(self) -> dict[str, Any]:
        out: dict[str, Any] = {"label": self.label, "trainer_id": self._sampler.id, "model": self._sampler.model}
        if self._weights is not None:
            out["weights"] = self._weights
        return out

    def _sample_turn_batch(self, request: Any, *, num_samples: int = 1) -> builtins.list[Any]:
        prompt = _build_turn_prompt(request)
        fut = self._sampler.sample(
            prompt,
            max_tokens=request.max_tokens,
            num_samples=num_samples,
            temperature=request.temperature,
            top_p=request.top_p,
            seed=request.seed,
            weights=self._weights,
        )
        out = fut.result(timeout=request.deadline_s + LONG_POLL_S)
        return _samples_to_turn_results(fut, out)

    def turn(self, request: Any) -> Any:
        """One rollout turn using this sampler and its configured ``weights``."""
        return self._sample_turn_batch(request, num_samples=1)[0]


class SamplingClient:
    """Decoupled sample-only client wrapping a ``mode="sample"`` :class:`Trainer`.

    Allocates no optimizer or gradient buffers and skips training ops. Exposes
    :meth:`sample`, :meth:`forward`, :meth:`render`, :meth:`snapshot`, :meth:`policy`, :meth:`proxy`
    and :meth:`close`, and works as a context manager or policy for ``env.rollout_groups``.
    """

    def __init__(self, trainer: Trainer) -> None:
        self.trainer = trainer

    def __repr__(self) -> str:
        return f"SamplingClient(id={self.trainer.id!r}, model={self.trainer.model!r}, status={self.trainer.status!r})"

    def __enter__(self) -> SamplingClient:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is None:
            self.close()
        else:
            with contextlib.suppress(GradError):
                self.close(abort=True)

    @property
    def id(self) -> str:
        return self.trainer.id

    @property
    def model(self) -> str:
        return self.trainer.model

    @property
    def modalities(self) -> builtins.list[str]:
        return self.trainer.modalities

    @property
    def mode(self) -> str:
        return self.trainer.mode

    @property
    def status(self) -> str:
        return self.trainer.status

    @property
    def console_url(self) -> str | None:
        return self.trainer.console_url

    @property
    def raw(self) -> dict[str, Any]:
        return self.trainer.raw

    def policy(self, weights: Any = None, *, label: str | None = None) -> SamplingPolicy:
        """Return a :class:`SamplingPolicy` bound to ``weights`` (``"base"``, ``"current"``,
        an :class:`Artifact`, a :class:`Checkpoint`, etc.) for ``rollout_groups`` and ``evals.create``."""
        return SamplingPolicy(self, weights=weights, label=label)

    def refresh(self) -> SamplingClient:
        """Reload the underlying sample-only trainer from the server."""
        self.trainer.refresh()
        return self

    def wait_ready(self, timeout_s: float = 300.0, *, poll_interval: float = 0.5) -> SamplingClient:
        """Block until the underlying sample-only trainer is ``"ready"``."""
        self.trainer.wait_ready(timeout_s=timeout_s, poll_interval=poll_interval)
        return self

    def usage(self) -> AttrDict:
        """Running totals (``tokens``, ``prompt_tokens``, ``sampled_tokens``, ``cost_usd``)."""
        return self.trainer.usage()

    def sample(
        self,
        prompts: Any,
        *,
        max_tokens: int,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        top_logprobs: int | None = None,
        prompt_logprobs: bool = False,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
        weights: Any = None,
        thinking: Any = None,
        reasoning_effort: Any = None,
    ) -> Future[SampleResult]:
        """Sample completions from the loaded or hot-swapped weights (``"base"``,
        ``"checkpoint:<id>"``, ``"artifact:<id>"``, or a :class:`Checkpoint` / :class:`Artifact`)."""
        return self.trainer.sample(
            prompts,
            max_tokens=max_tokens,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            top_logprobs=top_logprobs,
            prompt_logprobs=prompt_logprobs,
            stop=stop,
            seed=seed,
            weights=weights,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )

    def sample_stream(
        self,
        prompts: Any,
        *,
        max_tokens: int,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        top_logprobs: int | None = None,
        prompt_logprobs: bool = False,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
        weights: Any = None,
        thinking: Any = None,
        reasoning_effort: Any = None,
        timeout: float | None = None,
    ) -> SampleStream:
        """Stream token-by-token deltas from this sampling session (supports hot-swap ``weights``)."""
        return self.trainer.sample_stream(
            prompts,
            max_tokens=max_tokens,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            top_logprobs=top_logprobs,
            prompt_logprobs=prompt_logprobs,
            stop=stop,
            seed=seed,
            weights=weights,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )

    def forward(self, data: Any, weights: str | Snapshot = "current", *, temperature: float | None = None) -> Future[ForwardResult]:
        """Score per-token log-probs without allocating gradients."""
        return self.trainer.forward(data, weights=weights, temperature=temperature)

    def render(self, data: Any) -> Future[RenderResult]:
        """Render chats with the model's chat template."""
        return self.trainer.render(data)

    def snapshot(self) -> Snapshot:
        """Take a snapshot for concurrent sample-lane rollouts."""
        return self.trainer.snapshot()

    def snapshots(self) -> builtins.list[SnapshotInfo]:
        """List pending and live snapshots."""
        return self.trainer.snapshots()

    def release_snapshot(self, snapshot: int | Snapshot | SnapshotInfo) -> SnapshotInfo:
        """Release a snapshot by ``seq``, :class:`Snapshot` or :class:`SnapshotInfo`."""
        return self.trainer.release_snapshot(snapshot)

    def release_snapshots(self) -> builtins.list[SnapshotInfo]:
        """Release all pending and live snapshots on this sampler."""
        return self.trainer.release_snapshots()

    def endpoint(
        self,
        *,
        snapshot: int | Snapshot | SnapshotInfo | None = None,
        ttl_s: int = 3600,
        thinking: Any = "auto",
        preserve_thinking: bool = False,
        reasoning_effort: Any = None,
    ) -> TrainerEndpoint:
        """Mint a scoped server-side OpenAI + Anthropic sampling endpoint backed by this sampler."""
        return self.trainer.endpoint(
            snapshot=snapshot,
            ttl_s=ttl_s,
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            reasoning_effort=reasoning_effort,
        )

    def trajectories(self, session_id: str | None = None) -> builtins.list[Trajectory]:
        """Fetch recorded token-aligned trajectories from this sampler's endpoint."""
        return self.trainer.trajectories(session_id)

    def clear_sessions(self, session_id: str | None = None) -> int:
        """Clear recorded endpoint session trajectories on this sampler."""
        return self.trainer.clear_sessions(session_id)

    def close(self, *, abort: bool = False, timeout: float | None = None) -> SamplingClient:
        """Close the sample-only trainer and release its GPU."""
        self.trainer.close(abort=abort, timeout=timeout)
        return self


@dataclass
class EmbeddingResult:
    embeddings: list[list[float]]


class EncoderTrainer(TrainerSession):
    """Full-encoder session. Each backward call defines its own pool of negatives."""

    task: ClassVar[Literal["embedding"]] = "embedding"

    def embed(self, texts: Sequence[str], *, input_type: Literal["query", "document"] = "query") -> Future[EmbeddingResult]:
        """Embed in order with the saved query or document prefix."""
        if input_type not in ("query", "document"):
            raise ValueError("input_type must be 'query' or 'document'.")
        if isinstance(texts, str) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Pass a list of non-empty strings.")
        return self._submit(
            "forward",
            {"data": [{input_type: text} for text in texts]},
            lambda result: EmbeddingResult(result["embeddings"]),
        )

    def forward_backward(
        self, data: Iterable[Triplet | Mapping[str, Any]], loss: LossSpec | None = None,
    ) -> Future[ForwardBackwardResult]:
        """Accumulate gradients using the other positives in this call as negatives."""
        spec = (loss or losses.InfoNCE()).to_dict()
        if spec.get("kind") != "infonce":
            raise ValueError("Encoder training requires losses.InfoNCE().")
        rows = []
        for item in data:
            row = item.to_dict() if isinstance(item, Triplet) else item
            if not isinstance(row, Mapping) or "query" not in row or "positive" not in row:
                raise ValueError("Each example needs a query and a positive.")
            rows.append({k: row[k] for k in ("query", "positive", "negatives") if k in row})
        if not rows:
            raise ValueError("Pass at least one training example.")
        body = {"data": rows, "loss": {"type": "infonce", "temp": spec["temp"]}}
        return self._submit("forward_backward", body, self._decoder(ForwardBackwardResult))


_H = TypeVar("_H", bound=TrainerSession)


class _TrainerRecord:
    """Choose the public handle at the wire boundary, including each page of list()."""

    @staticmethod
    def from_api(data: Mapping[str, Any], client: Any) -> Trainer | EncoderTrainer:
        task = data.get("task")
        if task is None:  # Older servers only returned the update strategy.
            task = "embedding" if (data.get("adapter") or {}).get("kind") == "encoder_full" else "language"
        if task == EncoderTrainer.task:
            return EncoderTrainer.from_api(data, client)
        if task == Trainer.task:
            return Trainer.from_api(data, client)
        raise ValueError(f"Unknown trainer task {task!r}. Upgrade the Grad SDK.")


class Trainers(_Resource):
    """``client.trainers``: start, resume, get, list and close trainers."""

    def create_encoder(
        self,
        model: str | Artifact | ExportResult | Future[ExportResult] = "baai/bge-small-en-v1.5",
        *,
        max_cost_usd: float,
        name: str | None = None, idle_timeout_s: int | None = None, autosave_every: int | None = None,
        checkpoint_ttl_s: int | None = None, total_steps: int | None = None,
        idempotency_key: str | None = None,
    ) -> EncoderTrainer:
        """Start a full encoder from a catalog model or an encoder artifact."""
        body: dict[str, Any] = {**_start(model), "max_cost_usd": _check_max_cost_usd(max_cost_usd)}
        body["task"] = EncoderTrainer.task
        return self._create(
            body, EncoderTrainer, idle_timeout_s=idle_timeout_s, autosave_every=autosave_every,
            checkpoint_ttl_s=checkpoint_ttl_s, total_steps=total_steps, name=name, key=idempotency_key,
        )

    def resume_encoder(
        self,
        checkpoint: str | Checkpoint | SaveStateResult | Future[SaveStateResult] | Mapping[str, Any],
        *,
        max_cost_usd: float,
        name: str | None = None, idle_timeout_s: int | None = None, autosave_every: int | None = None,
        checkpoint_ttl_s: int | None = None, total_steps: int | None = None,
        idempotency_key: str | None = None,
    ) -> EncoderTrainer:
        """Continue a saved encoder, including gradients and optimizer state."""
        body = {
            "from_checkpoint": _checkpoint_id(checkpoint),
            "max_cost_usd": _check_max_cost_usd(max_cost_usd),
            "task": EncoderTrainer.task,
        }
        return self._create(
            body, EncoderTrainer, idle_timeout_s=idle_timeout_s, autosave_every=autosave_every,
            checkpoint_ttl_s=checkpoint_ttl_s, total_steps=total_steps, name=name, key=idempotency_key,
        )

    def create(
        self,
        model: Any,
        *,
        max_cost_usd: float,
        mode: Literal["train", "sample"] | None = None,
        adapter: Any = None,
        idle_timeout_s: int | None = None,
        autosave_every: int | None = None,
        max_snapshots: int | None = None,
        snapshot_ttl_s: int | None = None,
        checkpoint_ttl_s: int | None = None,
        total_steps: int | None = None,
        name: str | None = None,
        project_id: str | None = None,
        launch: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> Trainer:
        """Start a trainer on ``model``: a catalog id (a fresh LoRA), or an artifact
        (``"name@version"``, an :class:`grad.Artifact` or an ``export()`` result: its weights
        with a fresh optimizer). ``max_cost_usd`` is a hard cap. Pass ``mode="sample"`` (or use
        :meth:`open_sampler`) for a sample-only session with no optimizer/gradient buffers.
        ``adapter`` defaults to ``adapters.LoRA(32, alpha=32)``; ``idle_timeout_s`` (300) parks
        an idle trainer; ``autosave_every`` saves the state every N optimizer steps;
        ``max_snapshots`` (1–8, default 4) caps concurrent snapshots; ``snapshot_ttl_s``
        (30–86400, default 600) releases an unused one; ``checkpoint_ttl_s`` (300–7776000) sets
        TTL for automatic ``autosave`` and ``park`` checkpoints; ``total_steps`` optionally sets
        a target step count for console/TUI progress bars.
        """
        body: dict[str, Any] = {**_start(model), "max_cost_usd": _check_max_cost_usd(max_cost_usd)}
        if project_id is not None:
            body["project_id"] = project_id
        if launch is not None:
            body["launch"] = dict(launch)
        if mode is not None:
            if mode not in ("train", "sample"):
                raise ValueError(f"mode must be 'train' or 'sample', got {mode!r}.")
            body["mode"] = mode
        if adapter is not None:
            body["adapter"] = _adapter(adapter)
        return self._create(
            body, Trainer, idle_timeout_s=idle_timeout_s, autosave_every=autosave_every,
            max_snapshots=max_snapshots, snapshot_ttl_s=snapshot_ttl_s,
            checkpoint_ttl_s=checkpoint_ttl_s, total_steps=total_steps, name=name, key=idempotency_key,
        )

    def resume(
        self,
        checkpoint: Any,
        *,
        max_cost_usd: float,
        mode: Literal["train", "sample"] | None = None,
        idle_timeout_s: int | None = None,
        autosave_every: int | None = None,
        max_snapshots: int | None = None,
        snapshot_ttl_s: int | None = None,
        checkpoint_ttl_s: int | None = None,
        total_steps: int | None = None,
        name: str | None = None,
        project_id: str | None = None,
        launch: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> Trainer:
        """A new trainer from a trainer's saved state (weights, AdamW state, pending gradients,
        step): a ``save_state()`` result or future, or a checkpoint id such as a failed
        trainer's ``last_checkpoint``."""
        body: dict[str, Any] = {"from_checkpoint": _checkpoint_id(checkpoint), "max_cost_usd": _check_max_cost_usd(max_cost_usd)}
        if project_id is not None:
            body["project_id"] = project_id
        if launch is not None:
            body["launch"] = dict(launch)
        if mode is not None:
            if mode not in ("train", "sample"):
                raise ValueError(f"mode must be 'train' or 'sample', got {mode!r}.")
            body["mode"] = mode
        return self._create(
            body, Trainer, idle_timeout_s=idle_timeout_s, autosave_every=autosave_every,
            max_snapshots=max_snapshots, snapshot_ttl_s=snapshot_ttl_s,
            checkpoint_ttl_s=checkpoint_ttl_s, total_steps=total_steps, name=name, key=idempotency_key,
        )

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
        """Open a decoupled sample-only client (``mode="sample"``) on a model, artifact or checkpoint."""
        _check_max_cost_usd(max_cost_usd)
        if (model is None) == (checkpoint is None):
            raise ValueError("open_sampler() takes either model= or checkpoint= (not both or neither).")
        if checkpoint is not None:
            trainer = self.resume(
                checkpoint,
                max_cost_usd=max_cost_usd,
                mode="sample",
                idle_timeout_s=idle_timeout_s,
                max_snapshots=max_snapshots,
                snapshot_ttl_s=snapshot_ttl_s,
                name=name,
                idempotency_key=idempotency_key,
            )
        else:
            trainer = self.create(
                model,
                max_cost_usd=max_cost_usd,
                mode="sample",
                idle_timeout_s=idle_timeout_s,
                max_snapshots=max_snapshots,
                snapshot_ttl_s=snapshot_ttl_s,
                name=name,
                idempotency_key=idempotency_key,
            )
        return SamplingClient(trainer)

    def _create(
        self,
        body: dict[str, Any],
        expected: type[_H],
        *,
        idle_timeout_s: int | None = None,
        autosave_every: int | None = None,
        max_snapshots: int | None = None,
        snapshot_ttl_s: int | None = None,
        checkpoint_ttl_s: int | None = None,
        total_steps: int | None = None,
        name: str | None,
        key: str | None,
    ) -> _H:
        for field_name, value in (
            ("idle_timeout_s", idle_timeout_s),
            ("autosave_every", autosave_every),
            ("max_snapshots", max_snapshots),
            ("snapshot_ttl_s", snapshot_ttl_s),
            ("checkpoint_ttl_s", checkpoint_ttl_s),
            ("total_steps", total_steps),
            ("name", name),
        ):
            if value is not None:
                body[field_name] = value
        from ._projects import prepare

        prepare(self._client, body)
        handle = _TrainerRecord.from_api(self._wire.create_trainer(body, idempotency_key=key), self._client)
        if not isinstance(handle, expected):
            raise ValueError(f"Expected {expected.__name__}, got {type(handle).__name__} ({handle.id}).")
        return handle

    def get(self, trainer_id: str) -> Trainer | EncoderTrainer:
        """A trainer by id; it can submit ops too (its seqs continue from ``next_seq``)."""
        return _TrainerRecord.from_api(self._wire.get_trainer(trainer_id), self._client)

    def list(self, *, search: str | None = None, limit: int | None = None) -> Page[Trainer | EncoderTrainer]:
        """Trainers, newest first; ``search`` names containing it or the exact id."""
        return self._page(_TrainerRecord, lambda cursor: self._wire.list_trainers(limit=limit, cursor=cursor, q=search))

    def close(self, trainer_id: str | TrainerSession, *, abort: bool = False) -> Trainer | EncoderTrainer:
        """Close a trainer by id (idempotent). ``abort=True`` fails pending ops instead of running them."""
        tid = trainer_id.id if isinstance(trainer_id, TrainerSession) else str(trainer_id)
        return _TrainerRecord.from_api(self._wire.close_trainer(tid, {"abort": abort}), self._client)
