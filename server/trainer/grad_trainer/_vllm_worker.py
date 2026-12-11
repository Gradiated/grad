"""Isolated vLLM sampling subprocess for ``VLLMSampler``.

Standalone (stdlib + ``vllm`` only, no ``grad_trainer`` imports) so it runs identically
under either the trainer's own Python (Path 1) or an isolated ``/opt/vllm-venv/bin/python``
(Path 2). Communicates with the parent over a private ``AF_UNIX`` ``socketpair`` passed via
``--ipc-fd`` (length-prefixed UTF-8 JSON); stdout is redirected to stderr so vLLM logs can
never corrupt IPC or the parent's structured JSON stdout.
"""

from __future__ import annotations

import argparse
import ctypes
import inspect
import json
import math
import os
import re
import select
import signal
import socket
import struct
import sys
import time
from typing import Any, Callable, Sequence

MAX_FRAME_BYTES = 64 * 1024 * 1024
DEFAULT_CUDAGRAPH_CAPTURE_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
_REQUIRED_ENGINE_ARGS = ("logprobs_mode", "generation_config")
_PR_SET_PDEATHSIG = 1
_STREAM_BATCH_TOKENS = 4
_STREAM_FLUSH_INTERVAL_S = 0.04
_VLLM_MIN_MAX_MODEL_LEN = 1024
_KV_CAPACITY_RE = re.compile(
    r"estimated maximum model length is\s*(\d+)"
    r"|can be stored in kv cache\s*\(\s*(\d+)\s*\)"
    r"|kv cache\s*\(\s*(\d+)\s*\)",
    re.IGNORECASE,
)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC socket closed")
        buf.extend(chunk)
    return bytes(buf)


def send_msg(sock: socket.socket, obj: dict[str, Any]) -> None:
    payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_FRAME_BYTES:
        raise ValueError(f"IPC frame too large to send: {len(payload)} bytes")
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def recv_msg(sock: socket.socket) -> dict[str, Any]:
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"IPC frame too large: {length} bytes")
    data = _recv_exact(sock, length)
    return json.loads(data.decode("utf-8"))


def _extract_logprobs(token_ids: Sequence[int], raw_logprobs: Any) -> list[float]:
    """Extract per-token log-probs across vLLM's flat and dict logprob representations."""
    if not token_ids:
        return []
    if raw_logprobs is None:
        raise RuntimeError("vLLM completion output is missing logprobs.")
    if len(raw_logprobs) != len(token_ids):
        raise RuntimeError(
            f"vLLM returned {len(raw_logprobs)} logprobs for {len(token_ids)} tokens."
        )
    out: list[float] = []
    for tok_id, entry in zip(token_ids, raw_logprobs):
        tid = int(tok_id)
        if isinstance(entry, (int, float)):
            out.append(float(entry))
        elif hasattr(entry, "logprob"):
            out.append(float(entry.logprob))
        else:
            lp = entry.get(tid) if hasattr(entry, "get") else entry[tid]
            if lp is None:
                raise RuntimeError(f"vLLM logprobs missing sampled token id {tid}.")
            out.append(float(lp.logprob if hasattr(lp, "logprob") else lp))
    return out


def _extract_top_logprobs(
    token_ids: Sequence[int], raw_logprobs: Any, k: int
) -> list[list[dict[str, Any]]]:
    """Extract per-token top-k ``{token_id, logprob}`` lists sorted by descending logprob."""
    if not token_ids:
        return []
    if raw_logprobs is None:
        raise RuntimeError("vLLM completion output is missing logprobs for top_logprobs.")
    if len(raw_logprobs) != len(token_ids):
        raise RuntimeError(
            f"vLLM returned {len(raw_logprobs)} logprobs for {len(token_ids)} tokens."
        )
    out: list[list[dict[str, Any]]] = []
    for entry in raw_logprobs:
        if not hasattr(entry, "items"):
            raise RuntimeError("vLLM top_logprobs requires dict logprob entries.")
        pairs: list[tuple[int, float]] = []
        for tid, val in entry.items():
            lp = float(val.logprob if hasattr(val, "logprob") else val)
            if math.isfinite(lp):
                pairs.append((int(tid), lp))
        pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        out.append([{"token_id": tid, "logprob": lp} for tid, lp in pairs[:k]])
    return out


def _extract_prompt_logprobs(prompt_tokens: Sequence[int], raw_prompt_logprobs: Any) -> list[float]:
    """Extract per-token prompt log-probs (index 0 is 0.0, matching ``LoraEngine.forward``)."""
    if not prompt_tokens:
        return []
    if raw_prompt_logprobs is None:
        raise RuntimeError("vLLM request output is missing prompt_logprobs.")
    if len(raw_prompt_logprobs) != len(prompt_tokens):
        raise RuntimeError(
            f"vLLM returned {len(raw_prompt_logprobs)} prompt_logprobs for {len(prompt_tokens)} prompt tokens."
        )
    out: list[float] = [0.0]
    for tok_id, entry in zip(prompt_tokens[1:], raw_prompt_logprobs[1:]):
        tid = int(tok_id)
        if entry is None:
            raise RuntimeError(f"vLLM prompt_logprobs missing entry for token id {tid}.")
        if isinstance(entry, (int, float)):
            out.append(float(entry))
        elif hasattr(entry, "logprob"):
            out.append(float(entry.logprob))
        else:
            lp = entry.get(tid) if hasattr(entry, "get") else entry[tid]
            if lp is None:
                raise RuntimeError(f"vLLM prompt_logprobs missing prompt token id {tid}.")
            out.append(float(lp.logprob if hasattr(lp, "logprob") else lp))
    return out


def _final_only_output_kind() -> Any:
    """Return ``RequestOutputKind.FINAL_ONLY`` when vLLM exposes it (required in vLLM V1 so
    ``n > 1`` aggregates all ``n`` child outputs into the finished ``RequestOutput``)."""
    try:
        from vllm.sampling_params import RequestOutputKind

        return RequestOutputKind.FINAL_ONLY
    except Exception:
        return None


def _delta_output_kind() -> Any:
    """Return ``RequestOutputKind.DELTA`` when vLLM exposes it (for low-latency token streaming)."""
    try:
        from vllm.sampling_params import RequestOutputKind

        return RequestOutputKind.DELTA
    except Exception:
        return None


def _build_sampling_params(item: dict[str, Any], sampling_params_cls: Any) -> Any:
    stop_strings = [s for s in (item.get("stop_strings") or []) if s]
    stop_ids = [int(i) for i in (item.get("stop_ids") or [])]
    temperature = float(item["temperature"])
    greedy = temperature == 0.0
    raw_top_k = item.get("top_k")
    top_k = int(raw_top_k) if (raw_top_k is not None and not greedy) else -1
    top_p = 1.0 if greedy else float(item["top_p"])
    num_samples = 1 if greedy else int(item["num_samples"])
    top_logprobs = int(item.get("top_logprobs") or 0)
    want_prompt_logprobs = bool(item.get("prompt_logprobs", False))
    want_stream = bool(item.get("stream", False))
    base_kwargs: dict[str, Any] = {
        "n": num_samples,
        "max_tokens": int(item["max_tokens"]),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "ignore_eos": True,
        "stop_token_ids": stop_ids,
        "stop": stop_strings or None,
        "include_stop_str_in_output": True,
        "detokenize": bool(stop_strings),
        "seed": item.get("seed"),
    }
    accepted = _accepted_kwargs(sampling_params_cls)
    output_kind = _delta_output_kind() if want_stream else _final_only_output_kind()
    if output_kind is None and want_stream:
        output_kind = _final_only_output_kind()
    if output_kind is not None and (accepted is None or "output_kind" in accepted):
        base_kwargs["output_kind"] = output_kind
    if want_prompt_logprobs:
        base_kwargs["prompt_logprobs"] = 1
    if top_logprobs > 0:
        return sampling_params_cls(**base_kwargs, logprobs=top_logprobs)
    for lp_count in (0, 1):
        try:
            try:
                return sampling_params_cls(**base_kwargs, logprobs=lp_count, flat_logprobs=True)
            except TypeError:
                return sampling_params_cls(**base_kwargs, logprobs=lp_count)
        except ValueError:
            if lp_count == 1:
                raise
    raise AssertionError("unreachable")  # pragma: no cover


def _accepted_kwargs(cls: Any) -> set[str] | None:
    """Return parameter/field names accepted by ``cls``, or None if it takes ``**kwargs``."""
    fields = getattr(cls, "__dataclass_fields__", None)
    if fields:
        return set(fields)
    struct_fields = getattr(cls, "__struct_fields__", None)
    if struct_fields:
        return set(struct_fields)
    sig = inspect.signature(cls)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return None
    return set(sig.parameters)


class _KVCapacityRetryError(RuntimeError):
    def __init__(self, retry_max_model_len: int, message: str) -> None:
        super().__init__(message)
        self.retry_max_model_len = retry_max_model_len


def _is_kv_capacity_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return ("kv cache" in msg or "estimated maximum model length" in msg) and (
        "max seq len" in msg
        or "max_model_len" in msg
        or "maximum number of tokens" in msg
        or "estimated maximum model length" in msg
    )


def _next_retry_max_model_len(current_len: int, exc: Exception) -> int | None:
    if current_len <= _VLLM_MIN_MAX_MODEL_LEN:
        return None
    m = _KV_CAPACITY_RE.search(str(exc))
    if m is not None:
        raw = m.group(1) or m.group(2) or m.group(3)
        if raw:
            cap = int(raw)
            if cap > 0:
                candidate = (min(cap, current_len - 1) // 256) * 256
                candidate = max(_VLLM_MIN_MAX_MODEL_LEN, candidate)
                if candidate < current_len:
                    return candidate
    halved = max(_VLLM_MIN_MAX_MODEL_LEN, ((current_len // 2) // 256) * 256)
    return halved if halved < current_len else None


def _create_vllm_engine(cfg: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    """Construct ``(LLMEngine, SamplingParams, TokensPrompt, LoRARequest)`` from init config."""
    from vllm import EngineArgs, LLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    capture_sizes = list(cfg.get("cudagraph_capture_sizes") or DEFAULT_CUDAGRAPH_CAPTURE_SIZES)
    raw_kwargs: dict[str, Any] = {
        "model": str(cfg["model"]),
        "trust_remote_code": False,
        "dtype": str(cfg.get("dtype", "bfloat16")),
        "lora_dtype": str(cfg.get("lora_dtype", "bfloat16")),
        "enable_lora": True,
        "max_loras": int(cfg.get("max_loras", 2)),
        "max_cpu_loras": int(cfg.get("max_cpu_loras", 4)),
        "max_lora_rank": int(cfg["max_lora_rank"]),
        "max_model_len": int(cfg["max_model_len"]),
        "enable_prefix_caching": True,
        "logprobs_mode": "processed_logprobs",
        "max_logprobs": 20,
        "generation_config": "vllm",
        "enable_sleep_mode": bool(cfg.get("enable_sleep_mode", False)),
        "gpu_memory_utilization": float(cfg["gpu_memory_utilization"]),
    }
    if cfg.get("limit_mm_per_prompt"):
        raw_kwargs["limit_mm_per_prompt"] = dict(cfg["limit_mm_per_prompt"])
    accepted = _accepted_kwargs(EngineArgs)
    if accepted is not None:
        missing = [k for k in _REQUIRED_ENGINE_ARGS if k not in accepted]
        if missing:
            raise RuntimeError(
                f"vLLM EngineArgs is missing required RL-parity parameter(s): {', '.join(missing)}"
            )
    if accepted is None or "cudagraph_capture_sizes" in accepted:
        raw_kwargs["cudagraph_capture_sizes"] = capture_sizes
    elif "compilation_config" in accepted:
        raw_kwargs["compilation_config"] = {"cudagraph_capture_sizes": capture_sizes}
    if accepted is None or "disable_log_stats" in accepted:
        raw_kwargs["disable_log_stats"] = True
    if accepted is not None:
        raw_kwargs = {k: v for k, v in raw_kwargs.items() if k in accepted}
    has_max_len = "max_model_len" in raw_kwargs
    allow_retry = bool(cfg.get("allow_kv_len_retry", False)) and has_max_len
    current_len = int(raw_kwargs["max_model_len"]) if has_max_len else 0
    args = EngineArgs(**raw_kwargs)
    try:
        engine = LLMEngine.from_engine_args(args)
        actual_len = getattr(getattr(engine, "model_config", None), "max_model_len", None)
        if isinstance(actual_len, int) and actual_len > 0:
            cfg["max_model_len"] = actual_len
        elif has_max_len:
            cfg["max_model_len"] = current_len
        return engine, SamplingParams, TokensPrompt, LoRARequest
    except Exception as exc:
        if allow_retry and _is_kv_capacity_error(exc):
            next_len = _next_retry_max_model_len(current_len, exc)
            if next_len is not None:
                raise _KVCapacityRetryError(next_len, str(exc)) from exc
        raise


def _abort_pending(engine: Any, pending: dict[str, int]) -> None:
    """Abort every still-pending request id in ``engine`` so no orphaned request leaks."""
    for rid in list(pending):
        try:
            engine.abort_request(rid)
        except Exception:
            pass
    pending.clear()
    if engine.has_unfinished_requests():
        try:
            engine.step()
        except Exception:
            pass


def _poll_abort(sock: socket.socket, req_seq: int) -> bool:
    """Non-blocking check for a matching ``abort`` command from the parent between steps."""
    while True:
        readable, _, _ = select.select([sock], [], [], 0.0)
        if not readable:
            return False
        msg = recv_msg(sock)
        if msg.get("cmd") == "abort":
            target = msg.get("req_seq")
            if target is None or int(target) == req_seq:
                return True


_PCM_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_IEEE_FLOAT_GUID = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_MAX_IMAGE_BYTES = 5 * 1024 * 1024
_MAX_AUDIO_BYTES = 10 * 1024 * 1024
_MAX_IMAGE_PIXELS = 16_777_216
_MAX_IMAGE_DIM = 4096
_MAX_IMAGE_ASPECT_RATIO = 200.0
_MIN_AUDIO_DURATION_S = 0.05
_MAX_AUDIO_DURATION_S = 30.0
_MIN_AUDIO_SAMPLE_RATE = 8_000
_MAX_AUDIO_SAMPLE_RATE = 96_000


class _InvalidMediaError(ValueError):
    """Client-supplied image/audio failed security or format validation (maps to ``invalid_datum``)."""


def _load_wav_file(path: str) -> tuple[Any, int]:
    """Standalone RIFF/WAVE loader (no grad_trainer imports): returns ``(float32_mono, sr)``."""
    import numpy as np

    with open(path, "rb") as f:
        raw = f.read(_MAX_AUDIO_BYTES + 1)
    if len(raw) > _MAX_AUDIO_BYTES:
        raise _InvalidMediaError(f"Audio payload exceeds {_MAX_AUDIO_BYTES} bytes.")
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise _InvalidMediaError(f"Invalid WAV file: {path}")
    fmt_info: tuple[int, int, int, int] | None = None
    data_bytes: bytes | None = None
    pos = 12
    end = len(raw)
    while pos + 8 <= end:
        cid, csize = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        if pos + csize > end:
            raise _InvalidMediaError(f"Truncated WAV chunk {cid!r}")
        chunk = raw[pos : pos + csize]
        pos += csize + (csize & 1)
        if cid == b"fmt ":
            if csize < 16:
                raise _InvalidMediaError("Invalid WAV fmt chunk: too short.")
            afmt, ch, sr, _br, _ba, bits = struct.unpack_from("<HHIIHH", chunk, 0)
            if afmt == 0xFFFE:
                if csize < 40:
                    raise _InvalidMediaError("Invalid WAVE_FORMAT_EXTENSIBLE fmt chunk.")
                sub = chunk[24:40]
                if sub == _PCM_GUID:
                    afmt = 1
                elif sub == _IEEE_FLOAT_GUID:
                    afmt = 3
                else:
                    raise _InvalidMediaError("Unsupported WAVE_FORMAT_EXTENSIBLE subformat.")
            fmt_info = (afmt, ch, sr, bits)
        elif cid == b"data":
            data_bytes = chunk
            if fmt_info is not None:
                break
    if fmt_info is None or data_bytes is None:
        raise _InvalidMediaError(f"WAV missing fmt or data chunk: {path}")
    afmt, ch, sr, bits = fmt_info
    if ch not in (1, 2):
        raise _InvalidMediaError(f"WAV channels must be 1 or 2, got {ch}.")
    if not (_MIN_AUDIO_SAMPLE_RATE <= sr <= _MAX_AUDIO_SAMPLE_RATE):
        raise _InvalidMediaError(
            f"WAV sample rate {sr} Hz outside allowed range [{_MIN_AUDIO_SAMPLE_RATE}, {_MAX_AUDIO_SAMPLE_RATE}]."
        )
    if afmt == 1:
        if bits not in (8, 16, 24, 32):
            raise _InvalidMediaError(f"Unsupported PCM bit depth {bits}.")
    elif afmt == 3:
        if bits != 32:
            raise _InvalidMediaError(f"Unsupported IEEE float bit depth {bits}.")
    else:
        raise _InvalidMediaError(f"Unsupported WAV format={afmt} bits={bits}")
    frame_bytes = ch * (bits // 8)
    if not data_bytes or len(data_bytes) % frame_bytes != 0:
        raise _InvalidMediaError("Invalid WAV data chunk: empty or truncated frame.")
    n_frames = len(data_bytes) // frame_bytes
    duration = n_frames / float(sr)
    if duration < _MIN_AUDIO_DURATION_S or duration > _MAX_AUDIO_DURATION_S:
        raise _InvalidMediaError(
            f"WAV duration {duration:.3f}s outside allowed range [{_MIN_AUDIO_DURATION_S}s, {_MAX_AUDIO_DURATION_S}s]."
        )
    if afmt == 1 and bits == 8:
        arr = (np.frombuffer(data_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif afmt == 1 and bits == 16:
        arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif afmt == 1 and bits == 24:
        b = np.frombuffer(data_bytes, dtype=np.uint8).reshape(-1, 3)
        raw_i32 = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        raw_i32 = np.where(raw_i32 & 0x800000, raw_i32 - 0x1000000, raw_i32)
        arr = raw_i32.astype(np.float32) / 8388608.0
    elif afmt == 1 and bits == 32:
        arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(data_bytes, dtype="<f4").copy()
        if not np.isfinite(arr).all():
            raise _InvalidMediaError("WAV float32 data contains NaN or Inf.")
        arr = np.clip(arr, -1.0, 1.0)
    if ch == 2:
        arr = arr.reshape(n_frames, 2).mean(axis=1).astype(np.float32)
    return arr.astype(np.float32, copy=False), int(sr)


def _load_media_data(refs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Load staged ``/dev/shm`` media descriptors into vLLM's ``multi_modal_data`` dict."""
    images: list[Any] = []
    audios: list[tuple[Any, int]] = []
    for ref in refs:
        kind = ref.get("kind")
        path = str(ref["path"])
        if kind == "image":
            from PIL import Image, ImageOps, UnidentifiedImageError

            Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS
            try:
                if os.path.getsize(path) > _MAX_IMAGE_BYTES:
                    raise _InvalidMediaError(f"Image payload exceeds {_MAX_IMAGE_BYTES} bytes.")
                with Image.open(path) as img:
                    fmt = (img.format or "").upper()
                    if fmt not in ("PNG", "JPEG", "WEBP"):
                        raise _InvalidMediaError(f"Unsupported image format {fmt!r}; expected PNG, JPEG, or WEBP.")
                    w, h = img.size
                    if w < 1 or h < 1 or w > _MAX_IMAGE_DIM or h > _MAX_IMAGE_DIM:
                        raise _InvalidMediaError(
                            f"Image dimensions {w}x{h} outside allowed range [1..{_MAX_IMAGE_DIM}]x[1..{_MAX_IMAGE_DIM}]."
                        )
                    if w * h > _MAX_IMAGE_PIXELS:
                        raise _InvalidMediaError(
                            f"Image has {w * h} pixels, exceeding the {_MAX_IMAGE_PIXELS}-pixel limit."
                        )
                    if max(w, h) / min(w, h) > _MAX_IMAGE_ASPECT_RATIO:
                        raise _InvalidMediaError(
                            f"Image aspect ratio {max(w, h) / min(w, h):.1f}:1 exceeds {_MAX_IMAGE_ASPECT_RATIO:.0f}:1."
                        )
                    img.load()
                    images.append(ImageOps.exif_transpose(img).convert("RGB"))
            except _InvalidMediaError:
                raise
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
                raise _InvalidMediaError(f"Invalid image payload: {exc}") from exc
        elif kind == "audio":
            audios.append(_load_wav_file(path))
        else:
            raise _InvalidMediaError(f"Unsupported media kind in IPC payload: {kind!r}")
    mm_data: dict[str, Any] = {}
    if images:
        mm_data["image"] = images
    if audios:
        mm_data["audio"] = audios
    return mm_data


def _run_sample(
    sock: socket.socket,
    engine: Any,
    sampling_params_cls: Any,
    tokens_prompt_cls: Any,
    lora_request_cls: Any,
    msg: dict[str, Any],
) -> dict[str, Any]:
    req_seq = int(msg.get("req_seq", 0))
    items: list[dict[str, Any]] = list(msg.get("items") or [])
    lora = msg.get("lora")
    lora_req = (
        lora_request_cls(str(lora["name"]), int(lora["id"]), str(lora["path"]))
        if lora is not None
        else None
    )

    delta_kind = _delta_output_kind()
    pending: dict[str, int] = {}
    stream_states: dict[str, dict[str, Any]] = {}
    finished: list[list[dict[str, Any]] | None] = [None] * len(items)
    prompt_lps: list[list[float] | None] = [None] * len(items)
    any_prompt_lp = any(bool(it.get("prompt_logprobs", False)) for it in items)
    try:
        for idx, item in enumerate(items):
            rid = f"r{req_seq}-{idx}"
            media_refs = item.get("media")
            if media_refs:
                prompt = tokens_prompt_cls(
                    prompt_token_ids=[int(t) for t in item["prompt_tokens"]],
                    multi_modal_data=_load_media_data(media_refs),
                )
            else:
                prompt = tokens_prompt_cls(prompt_token_ids=[int(t) for t in item["prompt_tokens"]])
            params = _build_sampling_params(item, sampling_params_cls)
            engine.add_request(rid, prompt, params, lora_request=lora_req)
            pending[rid] = idx
            if bool(item.get("stream", False)):
                use_delta = delta_kind is not None and getattr(params, "output_kind", None) == delta_kind
                stream_states[rid] = {
                    "use_delta": use_delta,
                    "outputs": {},
                    "last_emit": time.monotonic(),
                    "prompt_logprobs": None,
                }

        def _flush_stream(rid: str, idx: int, *, force: bool) -> None:
            st = stream_states[rid]
            item = items[idx]
            now = time.monotonic()
            pending_toks = sum(len(acc["buf_tokens"]) for acc in st["outputs"].values())
            any_done_unsent = any(acc["done"] and not acc["done_sent"] for acc in st["outputs"].values())
            if not force and pending_toks < _STREAM_BATCH_TOKENS and not any_done_unsent:
                if pending_toks == 0 or (now - st["last_emit"]) < _STREAM_FLUSH_INTERVAL_S:
                    return
            want_n = int(item["num_samples"])
            greedy_dup = float(item["temperature"]) == 0.0 and want_n > 1
            chunks: list[dict[str, Any]] = []
            for out_idx in sorted(st["outputs"]):
                acc = st["outputs"][out_idx]
                bt = acc["buf_tokens"]
                bl = acc["buf_logprobs"]
                mark_done = bool(acc["done"] and not acc["done_sent"])
                if not bt and not mark_done:
                    continue
                target_indices = range(want_n) if (greedy_dup and out_idx == 0) else (out_idx,)
                for sample_idx in target_indices:
                    chunk: dict[str, Any] = {
                        "item_idx": idx,
                        "index": sample_idx,
                        "tokens": list(bt),
                        "logprobs": list(bl),
                    }
                    if mark_done:
                        chunk["done"] = True
                    chunks.append(chunk)
                bt.clear()
                bl.clear()
                if mark_done:
                    acc["done_sent"] = True
            if chunks:
                send_msg(sock, {"type": "delta", "req_seq": req_seq, "chunks": chunks})
                st["last_emit"] = now

        while engine.has_unfinished_requests():
            if _poll_abort(sock, req_seq):
                _abort_pending(engine, pending)
                return {"ok": False, "aborted": True, "req_seq": req_seq}
            for req_out in engine.step():
                rid = req_out.request_id
                if rid not in pending:
                    continue
                idx = pending[rid]
                item = items[idx]
                req_top_lp = int(item.get("top_logprobs") or 0)
                st = stream_states.get(rid)
                if st is not None:
                    raw_plp = getattr(req_out, "prompt_logprobs", None)
                    if raw_plp is not None and st["prompt_logprobs"] is None:
                        st["prompt_logprobs"] = raw_plp
                    req_finished = bool(getattr(req_out, "finished", False))
                    for o in sorted(req_out.outputs, key=lambda x: getattr(x, "index", 0)):
                        out_idx = int(getattr(o, "index", 0))
                        acc = st["outputs"].setdefault(
                            out_idx,
                            {
                                "tokens": [],
                                "logprobs": [],
                                "top_logprobs": [],
                                "finish_reason": None,
                                "buf_tokens": [],
                                "buf_logprobs": [],
                                "done": False,
                                "done_sent": False,
                            },
                        )
                        raw_tids = [int(t) for t in o.token_ids]
                        raw_lps = o.logprobs
                        if st["use_delta"]:
                            new_tids = raw_tids
                            new_raw_lps = raw_lps
                        else:
                            prev_n = len(acc["tokens"])
                            new_tids = raw_tids[prev_n:]
                            new_raw_lps = raw_lps[prev_n:] if raw_lps is not None else None
                        if new_tids:
                            new_lps = _extract_logprobs(new_tids, new_raw_lps)
                            acc["tokens"].extend(new_tids)
                            acc["logprobs"].extend(new_lps)
                            if req_top_lp > 0:
                                acc["top_logprobs"].extend(
                                    _extract_top_logprobs(new_tids, new_raw_lps, req_top_lp)
                                )
                            acc["buf_tokens"].extend(new_tids)
                            acc["buf_logprobs"].extend(new_lps)
                        o_fr = getattr(o, "finish_reason", None)
                        if o_fr is not None:
                            acc["finish_reason"] = o_fr
                            acc["done"] = True
                        elif req_finished:
                            acc["done"] = True
                    _flush_stream(rid, idx, force=req_finished)
                    if req_finished:
                        pending.pop(rid)
                        if bool(item.get("prompt_logprobs", False)):
                            expected_prompt_tokens = item.get("expanded_prompt_tokens") or item["prompt_tokens"]
                            prompt_lps[idx] = _extract_prompt_logprobs(
                                expected_prompt_tokens, st["prompt_logprobs"]
                            )
                        group: list[dict[str, Any]] = []
                        for out_idx in sorted(st["outputs"]):
                            acc = st["outputs"][out_idx]
                            entry: dict[str, Any] = {
                                "tokens": list(acc["tokens"]),
                                "logprobs": list(acc["logprobs"]),
                                "finish_reason": "stop" if acc["finish_reason"] == "stop" else "length",
                            }
                            if req_top_lp > 0:
                                entry["top_logprobs"] = list(acc["top_logprobs"])
                            group.append(entry)
                        want_n = int(item["num_samples"])
                        if float(item["temperature"]) == 0.0 and len(group) == 1 and want_n > 1:
                            group = [dict(group[0]) for _ in range(want_n)]
                        if len(group) != want_n:
                            raise RuntimeError(
                                f"vLLM returned {len(group)} completions for request with num_samples={want_n}."
                            )
                        finished[idx] = group
                elif getattr(req_out, "finished", False):
                    pending.pop(rid)
                    if bool(item.get("prompt_logprobs", False)):
                        expected_prompt_tokens = item.get("expanded_prompt_tokens") or item["prompt_tokens"]
                        prompt_lps[idx] = _extract_prompt_logprobs(
                            expected_prompt_tokens, getattr(req_out, "prompt_logprobs", None)
                        )
                    ordered = sorted(req_out.outputs, key=lambda o: getattr(o, "index", 0))
                    group = []
                    for o in ordered:
                        entry = {
                            "tokens": [int(t) for t in o.token_ids],
                            "logprobs": _extract_logprobs(o.token_ids, o.logprobs),
                            "finish_reason": "stop" if o.finish_reason == "stop" else "length",
                        }
                        if req_top_lp > 0:
                            entry["top_logprobs"] = _extract_top_logprobs(o.token_ids, o.logprobs, req_top_lp)
                        group.append(entry)
                    want_n = int(item["num_samples"])
                    if float(item["temperature"]) == 0.0 and len(group) == 1 and want_n > 1:
                        group = [dict(group[0]) for _ in range(want_n)]
                    if len(group) != want_n:
                        raise RuntimeError(
                            f"vLLM returned {len(group)} completions for request with num_samples={want_n}."
                        )
                    finished[idx] = group
    except BaseException:
        if pending:
            _abort_pending(engine, pending)
        raise

    if any(group is None for group in finished):
        raise RuntimeError("vLLM engine finished with incomplete sample outputs.")
    reply: dict[str, Any] = {"ok": True, "req_seq": req_seq, "results": finished}
    if any_prompt_lp:
        reply["prompt_logprobs"] = prompt_lps
    return reply


def serve_loop(
    sock: socket.socket,
    *,
    create_engine: Callable[[dict[str, Any]], tuple[Any, Any, Any, Any]] = _create_vllm_engine,
) -> None:
    """Main RPC loop over ``sock`` until ``shutdown`` or EOF."""
    engine: Any = None
    sampling_params_cls: Any = None
    tokens_prompt_cls: Any = None
    lora_request_cls: Any = None

    while True:
        try:
            msg = recv_msg(sock)
        except EOFError:
            return
        cmd = msg.get("cmd")
        if cmd == "abort":
            # Stale abort that arrived after the sample already completed.
            continue
        try:
            if cmd == "init":
                engine, sampling_params_cls, tokens_prompt_cls, lora_request_cls = create_engine(msg)
                init_reply: dict[str, Any] = {"ok": True}
                if "max_model_len" in msg:
                    init_reply["max_model_len"] = int(msg["max_model_len"])
                send_msg(sock, init_reply)
            elif cmd == "sample":
                if engine is None:
                    raise RuntimeError("vLLM worker received sample before init.")
                reply = _run_sample(
                    sock, engine, sampling_params_cls, tokens_prompt_cls, lora_request_cls, msg
                )
                send_msg(sock, reply)
            elif cmd == "sleep":
                if engine is not None:
                    engine.sleep(level=int(msg.get("level", 1)))
                send_msg(sock, {"ok": True})
            elif cmd == "wake_up":
                if engine is not None:
                    engine.wake_up()
                send_msg(sock, {"ok": True})
            elif cmd == "remove_lora":
                if engine is not None and hasattr(engine, "remove_lora"):
                    engine.remove_lora(int(msg["lora_int_id"]))
                send_msg(sock, {"ok": True})
            elif cmd == "shutdown":
                send_msg(sock, {"ok": True})
                return
            else:
                send_msg(sock, {"ok": False, "error": f"Unknown command: {cmd!r}"})
        except Exception as exc:
            err_reply: dict[str, Any] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "req_seq": msg.get("req_seq"),
            }
            if isinstance(exc, _InvalidMediaError):
                err_reply["code"] = "invalid_datum"
                err_reply["error"] = str(exc)
            elif isinstance(exc, _KVCapacityRetryError):
                err_reply["code"] = "kv_capacity"
                err_reply["retry_max_model_len"] = exc.retry_max_model_len
                err_reply["error"] = str(exc)
            try:
                send_msg(sock, err_reply)
            except (BrokenPipeError, OSError):
                return


def _bind_parent_death_signal(parent_pid: int | None) -> bool:
    """Ask Linux to SIGTERM this worker if the parent trainer dies; return False if already orphaned."""
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
        except OSError:  # pragma: no cover
            pass
    return parent_pid is None or os.getppid() == parent_pid


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated vLLM sampler worker")
    parser.add_argument("--ipc-fd", type=int, required=True)
    args = parser.parse_args(argv)
    # Route any vLLM stdout spam to stderr so the parent's JSON stdout stays clean.
    os.dup2(2, 1)
    raw_ppid = os.environ.get("GRAD_VLLM_PARENT_PID", "").strip()
    parent_pid = int(raw_ppid) if raw_ppid.isdigit() else None
    sock = socket.socket(fileno=args.ipc_fd)
    try:
        if not _bind_parent_death_signal(parent_pid):
            return 0
        serve_loop(sock)
    finally:
        sock.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
