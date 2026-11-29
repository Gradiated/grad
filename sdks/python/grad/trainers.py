"""``client.trainers``: a LoRA on one GPU that you drive op by op (``docs/TRAINER_API.md``).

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
import numbers
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, TypeVar

from ._errors import APIConnectionError, GradAPIError, GradError, NotAvailableInV0Error, TrainerOpError, WaitTimeoutError
from ._models import APIObject, Artifact, AttrDict, Page, _attrdict
from ._resources import DEFAULT_WAIT_TIMEOUT, _Resource
from .records import PreferencePair, Record
from .specs import AdamWSpec, AdapterSpec, losses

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
    "SampleResult",
    "SampledPrompt",
    "SaveStateResult",
    "Trainer",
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
    """A token datum: ``tokens`` (length T) with optional per-token ``weights`` and ``coefficients``.

    Index ``i`` means token ``i`` in every array: ``weights[i]`` weights predicting ``tokens[i]``
    from ``tokens[:i]`` (cross-entropy) and ``coefficients[i]`` is the linear loss's
    d(loss)/d(logprob). Nothing predicts token 0, so ``weights[0]`` and ``coefficients[0]``
    must be 0. Arrays may be lists, ``array.array``, numpy or torch arrays. For chats pass
    ``Record(messages=...)`` or ``{"messages": ..., "train_on": ..., "thinking": ...}``.
    """

    tokens: Any
    weights: Any = None
    coefficients: Any = None

    def to_dict(self) -> dict[str, Any]:
        """The wire form (tensors base64-encoded)."""
        out: dict[str, Any] = {"tokens": encode_tensor(self.tokens, "int32")}
        if self.weights is not None:
            out["weights"] = encode_tensor(self.weights, "float32")
        if self.coefficients is not None:
            out["coefficients"] = encode_tensor(self.coefficients, "float32")
        return out

    @classmethod
    def from_sample(cls, prompt_tokens: Any, sample: Any) -> Datum:
        """Train on a sample exactly as it was generated: ``prompt_tokens + sample.tokens``,
        weight 0 on the prompt and 1 on the sample.

        ``prompt_tokens`` is the prompt's token array or the :class:`SampledPrompt` it came
        from (``result.results[i]``); never re-render the chat.
        """
        prompt = _values(getattr(prompt_tokens, "prompt_tokens", prompt_tokens))
        sampled = _values(sample["tokens"] if isinstance(sample, Mapping) else sample.tokens)
        return cls(tokens=prompt + sampled, weights=[0.0] * len(prompt) + [1.0] * len(sampled))


@dataclass
class RenderedDatum(Datum):
    """A chat as the trainer renders it (``trainer.render``): what a messages datum trains.
    ``truncated`` when it was cut at the trainer's ``max_seq_len``."""

    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return Datum(self.tokens, self.weights, self.coefficients).to_dict()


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
            "and pair them in your CustomLoss (out.logprobs[2k], out.logprobs[2k + 1])."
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
    if isinstance(item, (Datum, Record, Mapping)):
        wire = _datum(item)
        if "tokens" in wire:
            return {"tokens": wire["tokens"]}
        return {k: wire[k] for k in ("messages", "tools", "thinking") if k in wire}
    if isinstance(item, (list, tuple)) and item and isinstance(item[0], Mapping):  # a chat
        return {"messages": list(item)}
    return {"tokens": encode_tensor(item, "int32")}


def _loss(loss: Any) -> dict[str, Any]:
    spec = dict(loss.to_dict() if hasattr(loss, "to_dict") else loss)
    kind = spec.pop("kind", None) or spec.pop("type", None)
    if kind not in ("cross_entropy", "linear"):
        raise NotAvailableInV0Error(
            f"loss {kind!r} on a trainer",
            "phase 1 trainers take losses.CrossEntropy(scale=), losses.Linear(scale=) or a losses.CustomLoss subclass.",
        )
    scale = spec.pop("scale", None)
    if spec:
        raise ValueError(
            f"{', '.join(sorted(spec))}= is a recipe setting; a trainer's loss takes scale= only "
            "(cross-entropy defaults to 1/sum(weights) of the call: the mean over trained tokens)."
        )
    return {"type": kind} if scale is None else {"type": kind, "scale": scale}


def _optim(opt: Any) -> dict[str, Any]:
    if isinstance(opt, Mapping):
        return dict(opt)
    if not isinstance(opt, AdamWSpec):
        raise TypeError(f"optim_step takes optim.AdamW(lr=...), got {type(opt).__name__}.")
    if opt.lr == "auto":
        raise NotAvailableInV0Error(
            'optim.AdamW(lr="auto") on a trainer',
            "a trainer's optim_step needs a number.",
            alternative="Typical LoRA rates: SFT 5e-4, RL 5e-5, DPO 2e-5.",
        )
    return {
        "lr": opt.lr,
        "beta1": opt.betas[0],
        "beta2": opt.betas[1],
        "eps": opt.eps,
        "weight_decay": opt.weight_decay,
        "grad_clip_norm": opt.grad_clip,
    }


# ----------------------------------------------------------------------------- results


def _tensor(value: Any, _client: Any) -> Any:
    return decode_tensor(value)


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
    """``optim_step``: the trainer's ``step`` after it, the clipped-from ``grad_norm`` and
    ``skipped`` (no gradients were pending)."""

    step: int = 0
    grad_norm: float | None = None
    skipped: bool = False

    _repr_fields = ("step", "grad_norm", "skipped")


@dataclass(kw_only=True, repr=False, eq=False)
class Sample(APIObject):
    """One sample: ``tokens`` (a stop token included), their ``logprobs``, ``text`` and
    ``finish_reason`` (``stop`` or ``length``)."""

    tokens: Any = None
    logprobs: Any = None
    text: str = ""
    finish_reason: str | None = None

    _repr_fields = ("text", "finish_reason")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"tokens": _tensor, "logprobs": _tensor}


def _samples(value: Any, client: Any) -> Any:
    return [Sample.from_api(v, client) for v in value]


@dataclass(kw_only=True, repr=False, eq=False)
class SampledPrompt(APIObject):
    """One prompt's ``prompt_tokens`` (a chat as rendered with its generation header) and its
    ``samples``. Train on them with ``Datum.from_sample(prompt, sample)``."""

    prompt_tokens: Any = None
    samples: list[Sample] = field(default_factory=list)

    _repr_fields = ("samples",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"prompt_tokens": _tensor, "samples": _samples}


def _prompts(value: Any, client: Any) -> Any:
    return [SampledPrompt.from_api(v, client) for v in value]


@dataclass(kw_only=True, repr=False, eq=False)
class SampleResult(APIObject):
    """``sample``: ``results[i]`` for prompt ``i``; ``samples`` lists every sample in order."""

    results: list[SampledPrompt] = field(default_factory=list)

    _repr_fields = ("results",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"results": _prompts}

    @property
    def samples(self) -> builtins.list[Sample]:
        """Every prompt's samples, prompt by prompt."""
        return [s for r in self.results for s in r.samples]


@dataclass(kw_only=True, repr=False, eq=False)
class SaveStateResult(APIObject):
    """``save_state``: ``checkpoint`` (``id``, ``step``); pass it to ``client.trainers.resume``."""

    checkpoint: AttrDict = field(default_factory=AttrDict)

    _repr_fields = ("checkpoint",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"checkpoint": _attrdict}


@dataclass(kw_only=True, repr=False, eq=False)
class ExportResult(APIObject):
    """``export``: the released ``peft_lora`` :class:`grad.Artifact`."""

    artifact: Artifact | None = None

    _repr_fields = ("artifact",)
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"artifact": lambda v, c: Artifact.from_api(v, c)}


def _rendered(value: Any, _client: Any) -> Any:
    return [RenderedDatum(tokens=decode_tensor(d["tokens"]), weights=decode_tensor(d["weights"]), truncated=bool(d.get("truncated"))) for d in value]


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

    def __init__(self, trainer: Trainer, seq: int, op_type: str, decode: Callable[[Any], T]) -> None:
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
        return f"Future({self.type}, seq={self.seq}, {state})"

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
        """This op as a :class:`concurrent.futures.Future` (the same object on every call). It
        resolves in the background, so nothing has to call ``result()``."""
        trainer = self._trainer
        with trainer._bridge_lock:
            if self._bridge is None:
                self._bridge = concurrent.futures.Future()
                if self._done:
                    self._publish()
                else:
                    trainer._bridged.append(self)
                    trainer._start_pump()
            return self._bridge

    def __await__(self) -> Any:
        return asyncio.wrap_future(self.future()).__await__()

    def _publish(self) -> None:
        """Copy the outcome to the bridged future (caller holds the trainer's bridge lock)."""
        cf = self._bridge
        if cf is None or cf.done() or not cf.set_running_or_notify_cancel():
            return
        if self._error is not None:
            cf.set_exception(self._error)
        else:
            cf.set_result(self._value)

    def _fail(self, error: BaseException) -> None:
        self._done, self._error = True, error
        if self._bridge is not None:
            with self._trainer._bridge_lock:
                self._publish()

    def _resolve(self, value: Any) -> None:
        self._done, self._value = True, value
        if self._bridge is not None:
            with self._trainer._bridge_lock:
                self._publish()


# ----------------------------------------------------------------------------- trainer


def _definite(exc: BaseException) -> bool:
    """A refused POST that created nothing (a 4xx other than 408/429)."""
    return isinstance(exc, GradAPIError) and 400 <= (exc.status or 0) < 500 and exc.status not in (408, 429)


@dataclass(kw_only=True, repr=False, eq=False)
class Trainer(APIObject):
    """A trainer: a LoRA on one GPU worker that you drive op by op.

    Every op method returns a :class:`Future` at once. Use it as a context manager: a clean
    exit closes it (running the ops already submitted and waiting for the final checkpoint);
    an exception closes it with ``abort=True`` and re-raises. Ops are billed per token at
    ``price_per_million_tokens`` and capped by ``max_cost_usd``; a parked trainer (idle for
    ``idle_timeout_s``) holds no GPU and resumes on the next op.
    """

    id: str
    name: str = ""
    model: str = ""
    adapter: AttrDict = field(default_factory=AttrDict)
    status: str = "queued"
    """``queued``, ``loading``, ``ready``, ``parked``, ``closed`` or ``failed``."""
    step: int = 0
    next_seq: int = 1
    pending_ops: int = 0
    max_cost_usd: float = 0.0
    reserved_cost_usd: float = 0.0
    price_per_million_tokens: float = 0.0
    idle_timeout_s: int = 0
    max_seq_len: int = 0
    tokenizer: AttrDict | None = None
    template_revision: str | None = None
    stop_token_ids: list[int] | None = None
    queue_message: str | None = None
    from_artifact: str | None = None
    from_checkpoint: str | None = None
    last_checkpoint: str | None = None
    """The latest saved state: what ``client.trainers.resume`` takes after a failure."""
    error: str | None = None
    created_at: str | None = None
    closed_at: str | None = None

    _repr_fields = ("id", "name", "status", "step")
    _converters: ClassVar[dict[str, Callable[[Any, Any], Any]]] = {"adapter": _attrdict, "tokenizer": _attrdict}

    def __post_init__(self) -> None:
        self._send_lock = threading.RLock()
        self._poll_lock = threading.Lock()
        self._seq: int | None = self.next_seq
        self._pending: dict[int, Future[Any]] = {}
        self._bridge_lock = threading.Lock()
        self._bridged: builtins.list[Future[Any]] = []
        self._pump: threading.Thread | None = None

    # -- lifecycle

    def __enter__(self) -> Trainer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is None:
            self.close()
        else:
            with contextlib.suppress(GradError):
                self.close(abort=True)

    def refresh(self) -> Trainer:
        """Reload from the server (in place)."""
        self._update_from(Trainer.from_api(self._need_client().wire.get_trainer(self.id), self._client))
        return self

    def usage(self) -> AttrDict:
        """Running totals for the trainer (``tokens``, ``cost_usd``), fresh from the server."""
        self.refresh()
        return AttrDict(self.raw.get("usage") or {})

    def close(self, *, abort: bool = False, timeout: float | None = None) -> Trainer:
        """Close the trainer (idempotent). It runs the ops already submitted, saves the final
        state as a checkpoint (``last_checkpoint``) and releases the GPU; this waits for that
        (``timeout`` seconds, default 24 h). ``abort=True`` fails the ops not finished yet
        (``trainer_closed``) instead and returns at once.
        """
        client = self._need_client()
        self._update_from(Trainer.from_api(client.wire.close_trainer(self.id, {"abort": abort}), client))
        if abort:
            return self
        clock = client._transport.clock
        deadline = clock.monotonic() + (DEFAULT_WAIT_TIMEOUT if timeout is None else timeout)
        for fut in sorted(self._pending.values(), key=lambda f: f.seq, reverse=True):  # the last one settles the rest
            with contextlib.suppress(TrainerOpError, GradAPIError):
                fut.result(max(0.0, deadline - clock.monotonic()))
        while self.status not in _CLOSED:
            if clock.monotonic() >= deadline:
                raise WaitTimeoutError(f"Trainer {self.id} is still {self.status} after close(); it keeps closing server-side.", resource=self)
            clock.sleep(CLOSE_POLL_S)
            self.refresh()
        return self

    # -- ops

    def forward_backward(self, data: Any, loss: Any = None) -> Future[ForwardBackwardResult]:
        """Add the gradient of ``loss`` over ``data`` (gradients accumulate until ``optim_step``).

        ``loss`` is ``losses.CrossEntropy()`` (the default), ``losses.Linear()`` or a
        :class:`losses.CustomLoss`. A custom loss blocks until its ``forward`` (and, for chats,
        ``render``) results are back, then returns the ``forward_backward`` future.
        """
        loss = losses.CrossEntropy() if loss is None else loss
        if isinstance(loss, losses.CustomLoss):
            return _custom_forward_backward(self, data, loss)
        return self._submit("forward_backward", {"data": [_datum(d) for d in _items(data)], "loss": _loss(loss)}, self._decoder(ForwardBackwardResult))

    def forward(self, data: Any, weights: Literal["current", "base", "initial"] = "current") -> Future[ForwardResult]:
        """Per-token log-probs of ``data`` under the ``current`` adapter, the ``base`` model or the
        ``initial`` adapter (the one the trainer started from); no gradient."""
        return self._submit("forward", {"data": [_datum(d) for d in _items(data)], "weights": weights}, self._decoder(ForwardResult))

    def optim_step(self, optimizer: Any) -> Future[OptimStepResult]:
        """One AdamW step from the accumulated gradients: ``optim.AdamW(lr=5e-4, ...)``."""
        return self._submit("optim_step", _optim(optimizer), self._decoder(OptimStepResult))

    def sample(
        self,
        prompts: Any,
        *,
        max_tokens: int,
        num_samples: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
    ) -> Future[SampleResult]:
        """Sample from the current weights, in op order. ``prompts`` is one prompt or a list of
        them; a prompt is a token array (list, numpy or torch), a ``Datum`` or a chat (a list of
        messages, ``Record(messages=...)`` or ``{"messages": ...}``). ``stop`` (strings and token
        ids) replaces the base's stop tokens. Each result's ``prompt_tokens`` are what
        to train on (``Datum.from_sample``)."""
        if isinstance(prompts, (str, bytes)):
            raise TypeError("sample takes token arrays or chats, not text: pass [{'role': 'user', 'content': ...}].")
        items = [prompts] if _one_prompt(prompts) else list(prompts)
        if not items:
            raise ValueError("Pass at least one prompt.")
        body: dict[str, Any] = {
            "prompts": [_prompt(p) for p in items],
            "num_samples": num_samples,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop is not None:
            body["stop"] = list(stop)
        if seed is not None:
            body["seed"] = seed
        return self._submit("sample", body, self._decoder(SampleResult))

    def save_state(self, name: str | None = None) -> Future[SaveStateResult]:
        """Save the weights, optimizer, pending gradients and step as a checkpoint."""
        return self._submit("save_state", {} if name is None else {"name": name}, self._decoder(SaveStateResult))

    def export(self, name: str | None = None) -> Future[ExportResult]:
        """Release the current adapter as a ``peft_lora`` artifact (``name`` defaults to the trainer's)."""
        return self._submit("export", {} if name is None else {"name": name}, self._decoder(ExportResult))

    def render(self, data: Any) -> Future[RenderResult]:
        """Render chats with the base's chat template: exactly the tokens and weights they train."""
        return self._submit("render", {"data": [_datum(d) for d in _items(data)]}, self._decoder(RenderResult))

    # -- the op machinery

    def _decoder(self, cls: Any) -> Callable[[Any], Any]:
        return lambda result: cls.from_api(result, self._client)

    def _submit(self, op_type: str, body: dict[str, Any], decode: Callable[[Any], T]) -> Future[T]:
        """POST one op with the next seq (one POST at a time) and return its future."""
        wire = self._need_client().wire
        send = getattr(wire, f"trainer_{op_type}")
        with self._send_lock:
            try:
                if self._seq is None:  # an earlier POST's fate was unknown: ask the server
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
            except (GradAPIError, APIConnectionError) as exc:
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
            fut.op = dict(op)
            if op.get("status") in _FINISHED:
                self._settle(fut, op)
            else:
                self._pending[seq] = fut
            return fut

    def _settle(self, fut: Future[Any], op: Mapping[str, Any]) -> None:
        fut.op = dict(op)
        if op.get("status") == "failed":
            fut._fail(TrainerOpError(op))
        else:
            result = op.get("result")
            if result is None and op.get("result_url"):
                # A large result: a presigned GET, without the API key.
                result = self._need_client()._transport.request("GET", str(op["result_url"]), auth=False)
            fut._resolve(fut._decode(result))
            if fut.type == "optim_step":  # keep trainer.step current without a refresh()
                self.step = max(self.step, int((result or {}).get("step") or 0))
        self._pending.pop(fut.seq, None)

    def _poll(self, wait: float, target: Future[Any] | None = None) -> None:
        """Resolve every outstanding future whose op finished, waiting up to ``wait`` seconds for
        ``target`` (default: the lowest outstanding one). For the lowest that is one list long-poll;
        for a later one it long-polls that op, then lists once without waiting (ops finish in seq
        order, so every earlier one has finished too): two requests however many ops are queued."""
        with self._poll_lock:
            if not self._pending:
                return
            wire = self._need_client().wire
            timeout = wait + self._need_client()._transport.timeout
            low = min(self._pending)
            if target is not None and target.seq > low and target.op_id and target.seq in self._pending:
                op = wire.get_trainer_op(self.id, target.op_id, wait=wait, timeout=timeout)
                if op.get("status") not in _FINISHED:
                    return
                self._settle(target, op)
                wait = 0
            page = wire.list_trainer_ops(self.id, after_seq=low - 1, wait=wait, limit=OPS_PAGE_LIMIT, timeout=timeout)
            finished = [op for op in page.get("data") or [] if op.get("status") in _FINISHED]
            for op in finished:
                fut = self._pending.get(int(op["seq"]))
                if fut is not None:
                    self._settle(fut, op)
            first = self._pending.get(low)
            if finished and first is not None and first.op_id:
                # Later ops finished first (an abort, a lost worker): wait on the lowest by id,
                # or the list would answer at once again.
                op = wire.get_trainer_op(self.id, first.op_id, wait=wait, timeout=timeout)
                if op.get("status") in _FINISHED:
                    self._settle(first, op)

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
        while True:
            with self._bridge_lock:
                self._bridged = [f for f in self._bridged if not f._done]
                if not self._bridged:
                    self._pump = None
                    return
                target = min(self._bridged, key=lambda f: f.seq)
            try:
                self._poll(LONG_POLL_S, target)
                failures = 0
            except GradError as exc:
                failures += 1
                if failures >= MAX_POLL_FAILURES:
                    with self._bridge_lock:
                        for fut in self._bridged:
                            fut._error = exc
                            fut._publish()
                            fut._error = None  # the op itself may still finish; result() keeps polling
                        self._bridged, self._pump = [], None
                    return
                clock.sleep(min(30.0, 0.5 * 2**failures))

    def _wait(self, fut: Future[Any], timeout: float | None) -> None:
        clock = self._need_client()._transport.clock
        deadline = clock.monotonic() + (DEFAULT_WAIT_TIMEOUT if timeout is None else timeout)
        while not fut._done:
            remaining = deadline - clock.monotonic()
            if remaining <= 0:
                raise WaitTimeoutError(
                    f"The {fut.type} op (seq {fut.seq}) of trainer {self.id} has not finished after {timeout}s; "
                    "it keeps running (call result() again).",
                    resource=fut,
                )
            self._poll(min(LONG_POLL_S, remaining), fut)


# -------------------------------------------------------------------------- custom loss


def _torch() -> Any:
    torch = _optional("torch")
    if torch is None:
        raise ImportError("losses.CustomLoss needs PyTorch: pip install 'grad-sdk[torch]'.")
    return torch


class CustomLossOutput:
    """What ``CustomLoss.compute(data, out)`` reads, one entry per datum: ``logprobs`` (float32,
    ``requires_grad``), ``weights`` (float32; ones after index 0 when the datum had none) and
    ``tokens`` (int64), each of length T."""

    def __init__(self, torch: Any, datums: Sequence[Mapping[str, Any]], logprobs: Sequence[Any]) -> None:
        self.tokens = [torch.tensor(_values(d["tokens"]), dtype=torch.int64) for d in datums]
        self.logprobs = [torch.tensor(_values(lp), dtype=torch.float32, requires_grad=True) for lp in logprobs]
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


def _custom_forward_backward(trainer: Trainer, data: Any, loss: Any) -> Future[ForwardBackwardResult]:
    """render (chats) -> forward -> compute() with autograd -> forward_backward(linear, coefficients)."""
    torch = _torch()
    outputs = tuple(getattr(loss, "outputs", ("logprobs",)))
    if outputs != ("logprobs",):
        raise NotAvailableInV0Error(f"CustomLoss outputs={outputs!r}", 'phase 1 custom losses read outputs=("logprobs",) only.')
    items = _items(data)
    datums = [_datum(d) for d in items]
    decode = trainer._decoder(ForwardBackwardResult)
    # One seq run: no op of this client lands between the forward and its forward_backward
    # (another client's would make the forward_backward fail with seq_conflict).
    with trainer._send_lock:
        try:
            chats = [i for i, d in enumerate(datums) if "messages" in d]
            if chats:
                rendered = trainer.render([datums[i] for i in chats]).result()
                for i, r in zip(chats, rendered.data):
                    datums[i] = r.to_dict()
            forward = trainer.forward(datums).result()
        except (GradAPIError, APIConnectionError, TrainerOpError) as exc:
            failed: Future[ForwardBackwardResult] = Future(trainer, -1, "forward_backward", decode)
            failed._fail(exc)
            return failed
        out = CustomLossOutput(torch, datums, forward.logprobs)
        value = loss.compute(items, out)
        if not torch.is_tensor(value) or value.numel() != 1 or not value.requires_grad:
            raise TypeError(f"{type(loss).__name__}.compute() must return a scalar tensor computed from out.logprobs, got {value!r}.")
        value.backward()
        body = []
        for d, lp in zip(datums, out.logprobs):
            grad = lp.grad.detach().clone() if lp.grad is not None else torch.zeros_like(lp)
            grad[0] = 0.0  # nothing predicts token 0
            body.append({"tokens": d["tokens"], "coefficients": encode_tensor(grad, "float32")})
        local = float(value.detach())

        def reported(result: Any) -> ForwardBackwardResult:
            out: ForwardBackwardResult = decode(result)
            out.loss = local  # the server's is sum(coefficients * logprob); report the custom loss
            return out

        return trainer._submit("forward_backward", {"data": body, "loss": {"type": "linear"}}, reported)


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
        raise NotAvailableInV0Error(f"adapters.{spec.get('kind')} on a trainer", "trainers train a LoRA (adapters.LoRA(rank=, alpha=)).")
    if spec.pop("merge_on_export", False):
        raise ValueError("merge_on_export is a recipe setting; a trainer's export() writes a PEFT LoRA.")
    return {"kind": "lora", **{k: spec[k] for k in ("rank", "alpha") if spec.get(k) is not None}}


class Trainers(_Resource):
    """``client.trainers``: start, resume, get and list trainers."""

    def create(
        self,
        model: Any,
        *,
        max_cost_usd: float,
        adapter: Any = None,
        idle_timeout_s: int | None = None,
        autosave_every: int | None = None,
        name: str | None = None,
        idempotency_key: str | None = None,
    ) -> Trainer:
        """Start a trainer on ``model``: a catalog id (a fresh LoRA), or an artifact
        (``"name@version"``, an :class:`grad.Artifact` or an ``export()`` result: its weights
        with a fresh optimizer). ``max_cost_usd`` is a hard cap. ``adapter`` defaults to
        ``adapters.LoRA(32, alpha=32)``; ``idle_timeout_s`` (300) parks an idle trainer;
        ``autosave_every`` saves the state every N optimizer steps.
        """
        body: dict[str, Any] = {**_start(model), "max_cost_usd": max_cost_usd}
        if adapter is not None:
            body["adapter"] = _adapter(adapter)
        return self._create(body, idle_timeout_s, autosave_every, name, idempotency_key)

    def resume(
        self,
        checkpoint: Any,
        *,
        max_cost_usd: float,
        idle_timeout_s: int | None = None,
        autosave_every: int | None = None,
        name: str | None = None,
        idempotency_key: str | None = None,
    ) -> Trainer:
        """A new trainer from a trainer's saved state (weights, AdamW state, pending gradients,
        step): a ``save_state()`` result or future, or a checkpoint id such as a failed
        trainer's ``last_checkpoint``."""
        body: dict[str, Any] = {"from_checkpoint": _checkpoint_id(checkpoint), "max_cost_usd": max_cost_usd}
        return self._create(body, idle_timeout_s, autosave_every, name, idempotency_key)

    def _create(self, body: dict[str, Any], idle_timeout_s: int | None, autosave_every: int | None, name: str | None, key: str | None) -> Trainer:
        for field_name, value in (("idle_timeout_s", idle_timeout_s), ("autosave_every", autosave_every), ("name", name)):
            if value is not None:
                body[field_name] = value
        return Trainer.from_api(self._wire.create_trainer(body, idempotency_key=key), self._client)

    def get(self, trainer_id: str) -> Trainer:
        """A trainer by id; it can submit ops too (its seqs continue from ``next_seq``)."""
        return Trainer.from_api(self._wire.get_trainer(trainer_id), self._client)

    def list(self, *, search: str | None = None, limit: int | None = None) -> Page[Trainer]:
        """Trainers, newest first; ``search`` names containing it or the exact id."""
        return self._page(Trainer, lambda cursor: self._wire.list_trainers(limit=limit, cursor=cursor, q=search))
