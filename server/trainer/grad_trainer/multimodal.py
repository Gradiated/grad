"""Multimodal (vision + audio) decoding, placeholder expansion, and batch collation.

Keeps dependencies minimal: pure Pillow for PNG/JPEG/WebP decoding (with decompression-bomb
and EXIF-orientation guards), pure Python + NumPy for RIFF/WAVE decoding and band-limited
FFT resampling to 16 kHz, and transformers' pure-PIL ``AutoProcessor(..., backend="pil")``
(zero torchvision, librosa, soundfile, scipy, or ffmpeg).
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import re
import shutil
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping, Sequence

import numpy as np

from .errors import RecipeDataError

if TYPE_CHECKING:
    import torch

    from .models import ResolvedModel
    from .templates import RenderedChat, TokenizedExample

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_777_216
MAX_IMAGE_DIM = 4096
MAX_IMAGE_ASPECT_RATIO = 200.0
MIN_AUDIO_DURATION_S = 0.05
MAX_AUDIO_DURATION_S = 30.0
MIN_AUDIO_SAMPLE_RATE = 8_000
MAX_AUDIO_SAMPLE_RATE = 96_000
DEFAULT_AUDIO_SAMPLE_RATE = 16_000
MAX_IMAGES_PER_DATUM = 8
MAX_AUDIO_PER_DATUM = 4
MAX_MEDIA_ITEMS_PER_DATUM = 8
MAX_MEDIA_BYTES_PER_OP = 20 * 1024 * 1024
MAX_MM_IMAGES_PER_MICROBATCH = 16
MAX_MM_AUDIOS_PER_MICROBATCH = 8

_IMAGE_DATA_URI_RE = re.compile(r"^data:(image/(?:png|jpeg|jpg|webp));base64,([A-Za-z0-9+/]+={0,2})$")
MEDIA_ID_RE = re.compile(r"^med_[0-9a-f]{24}$")
GRAD_MEDIA_URI_RE = re.compile(r"^grad://media/(med_[0-9a-f]{24})$")
_ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})
_PCM_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_IEEE_FLOAT_GUID = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"

MediaResolver = Callable[[str, Literal["image", "audio"]], "MediaItem"]


class MediaCache:
    """Thread-safe bounded LRU cache for downloaded `med_...` media blobs."""

    def __init__(self, *, max_bytes: int = 256 * 1024 * 1024, max_items: int = 256) -> None:
        self._max_bytes = max(1, int(max_bytes))
        self._max_items = max(1, int(max_items))
        self._lock = threading.Lock()
        self._items: OrderedDict[str, MediaItem] = OrderedDict()
        self._bytes = 0

    def get(self, media_id: str) -> MediaItem | None:
        with self._lock:
            item = self._items.get(media_id)
            if item is not None:
                self._items.move_to_end(media_id)
            return item

    def put(self, media_id: str, item: MediaItem) -> None:
        size = len(item.raw_bytes)
        if size > self._max_bytes:
            return
        with self._lock:
            prev = self._items.pop(media_id, None)
            if prev is not None:
                self._bytes -= len(prev.raw_bytes)
            while self._items and (
                len(self._items) >= self._max_items or self._bytes + size > self._max_bytes
            ):
                _, evicted = self._items.popitem(last=False)
                self._bytes -= len(evicted.raw_bytes)
            self._items[media_id] = item
            self._bytes += size

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def _detect_media_mime(raw: bytes, kind: Literal["image", "audio"]) -> str:
    if kind == "audio":
        return "audio/wav"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    raise RecipeDataError("Downloaded image blob has unrecognized image magic bytes.")


def make_media_resolver(
    media_urls: Mapping[str, str] | None,
    fetch_bytes: Callable[[str, int], bytes],
    cache: MediaCache | None = None,
) -> MediaResolver | None:
    """Resolve `med_...` references via `cache` and presigned `media_urls`."""
    if not media_urls and cache is None:
        return None
    urls = dict(media_urls or {})

    def _resolve(media_id: str, expected_kind: Literal["image", "audio"]) -> MediaItem:
        if not MEDIA_ID_RE.match(media_id):
            raise RecipeDataError(f"Invalid media_id {media_id!r}.")
        if cache is not None:
            cached = cache.get(media_id)
            if cached is not None:
                if cached.kind != expected_kind:
                    raise RecipeDataError(
                        f"media_id '{media_id}' has kind '{cached.kind}', expected '{expected_kind}'."
                    )
                return cached
        url = urls.get(media_id)
        if not url:
            raise RecipeDataError(f"Missing presigned download URL for media_id '{media_id}'.")
        max_bytes = MAX_IMAGE_BYTES if expected_kind == "image" else MAX_AUDIO_BYTES
        raw = fetch_bytes(url, max_bytes)
        if not raw:
            raise RecipeDataError(f"Downloaded media '{media_id}' is empty.")
        if len(raw) > max_bytes:
            raise RecipeDataError(
                f"Downloaded media '{media_id}' ({len(raw)} bytes) exceeds the {max_bytes}-byte limit."
            )
        mime = _detect_media_mime(raw, expected_kind)
        item = MediaItem(kind=expected_kind, mime=mime, raw_bytes=raw)
        if cache is not None:
            cache.put(media_id, item)
        return item

    return _resolve


class MediaTruncationError(RecipeDataError):
    """Raised when truncating a multimodal sequence to ``max_len`` would split or drop media tokens."""


def _decode_base64_bounded(b64: Any, *, max_bytes: int, label: str, where: str) -> bytes:
    if not isinstance(b64, str) or len(b64) < 4 or len(b64) % 4 != 0:
        raise RecipeDataError(f"{where}: {label} must be standard base64.")
    pad = 2 if b64.endswith("==") else (1 if b64.endswith("=") else 0)
    est = (len(b64) // 4) * 3 - pad
    if est <= 0:
        raise RecipeDataError(f"{where}: {label} payload is empty.")
    if est > max_bytes:
        raise RecipeDataError(f"{where}: {label} is {est} decoded bytes, exceeding the {max_bytes}-byte limit.")
    try:
        raw = base64.b64decode(b64, validate=True)
    except ValueError as exc:
        raise RecipeDataError(f"{where}: invalid base64 {label} payload: {exc}") from exc
    if not raw:
        raise RecipeDataError(f"{where}: {label} payload is empty.")
    if len(raw) > max_bytes:
        raise RecipeDataError(f"{where}: {label} is {len(raw)} bytes, exceeding the {max_bytes}-byte limit.")
    return raw


@dataclass(frozen=True)
class MediaItem:
    """In-memory compressed image (PNG/JPEG/WebP) or raw WAV audio item."""

    kind: Literal["image", "audio"]
    mime: str
    raw_bytes: bytes

    def to_wire(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "mime": self.mime,
            "data": base64.b64encode(self.raw_bytes).decode("ascii"),
        }

    @classmethod
    def from_wire(
        cls,
        obj: Mapping[str, Any],
        *,
        where: str = "media",
        media_resolver: MediaResolver | None = None,
    ) -> MediaItem:
        if not isinstance(obj, Mapping):
            raise RecipeDataError(f"{where}: media entry must be an object.")
        kind = obj.get("kind")
        mime = obj.get("mime")
        has_data = obj.get("data") is not None
        has_id = obj.get("media_id") is not None
        if has_data and has_id:
            raise RecipeDataError(f"{where}: provide either 'data' or 'media_id', not both.")
        if kind == "image":
            if mime == "image/jpg":
                mime = "image/jpeg"
            if mime not in _ALLOWED_IMAGE_MIMES:
                raise RecipeDataError(f"{where}: image media requires mime image/png, image/jpeg, or image/webp.")
            if has_id:
                mid = str(obj.get("media_id") or "")
                if media_resolver is None:
                    raise RecipeDataError(f"{where}: media_id '{mid}' requires a media resolver.")
                return media_resolver(mid, "image")
            raw = _decode_base64_bounded(obj.get("data"), max_bytes=MAX_IMAGE_BYTES, label="image", where=where)
            return cls(kind="image", mime=str(mime), raw_bytes=raw)
        if kind == "audio":
            if mime != "audio/wav":
                raise RecipeDataError(f"{where}: audio media requires mime 'audio/wav'.")
            if has_id:
                mid = str(obj.get("media_id") or "")
                if media_resolver is None:
                    raise RecipeDataError(f"{where}: media_id '{mid}' requires a media resolver.")
                return media_resolver(mid, "audio")
            raw = _decode_base64_bounded(obj.get("data"), max_bytes=MAX_AUDIO_BYTES, label="audio", where=where)
            return cls(kind="audio", mime="audio/wav", raw_bytes=raw)
        raise RecipeDataError(f"{where}: unsupported media kind {kind!r}; expected 'image' or 'audio'.")

    @classmethod
    def from_data_uri(
        cls,
        url: Any,
        *,
        where: str = "image_url",
        media_resolver: MediaResolver | None = None,
    ) -> MediaItem:
        if not isinstance(url, str) or not url:
            raise RecipeDataError(f"{where}: image_url.url must be a non-empty base64 data URI or grad://media/med_... reference.")
        if url.startswith("grad://"):
            media_match = GRAD_MEDIA_URI_RE.match(url)
            if not media_match:
                raise RecipeDataError(f"{where}: invalid grad media URI {url!r}; expected 'grad://media/med_<24-hex>'.")
            if media_resolver is None:
                raise RecipeDataError(f"{where}: grad media URI '{url}' requires a media resolver.")
            return media_resolver(media_match.group(1), "image")
        if not url.startswith("data:"):
            raise RecipeDataError(
                f"{where}: Remote image URLs are not fetched by the server; embed base64 data URIs (data:image/png;base64,...) or upload via POST /v1/media."
            )
        match = _IMAGE_DATA_URI_RE.match(url)
        if not match:
            raise RecipeDataError(
                f"{where}: image_url.url must be a base64 data URI with mime image/png, image/jpeg, or image/webp."
            )
        mime = "image/jpeg" if match.group(1) == "image/jpg" else match.group(1)
        raw = _decode_base64_bounded(match.group(2), max_bytes=MAX_IMAGE_BYTES, label="image", where=where)
        return cls(kind="image", mime=mime, raw_bytes=raw)

    @classmethod
    def from_audio_part(
        cls,
        audio: Any,
        *,
        where: str = "input_audio",
        media_resolver: MediaResolver | None = None,
    ) -> MediaItem:
        if not isinstance(audio, Mapping):
            raise RecipeDataError(f"{where}: input_audio must be an object with 'format' and either 'data' or 'media_id'.")
        fmt = str(audio.get("format") or "").strip().lower()
        if fmt != "wav":
            raise RecipeDataError(f"{where}: unsupported audio format {fmt!r}; only 'wav' is supported.")
        has_data = audio.get("data") is not None
        has_id = audio.get("media_id") is not None
        if has_data and has_id:
            raise RecipeDataError(f"{where}: input_audio cannot specify both 'data' and 'media_id'.")
        if has_id:
            mid = str(audio.get("media_id") or "")
            if not MEDIA_ID_RE.match(mid):
                raise RecipeDataError(f"{where}: invalid media_id {mid!r}.")
            if media_resolver is None:
                raise RecipeDataError(f"{where}: media_id '{mid}' requires a media resolver.")
            return media_resolver(mid, "audio")
        raw = _decode_base64_bounded(audio.get("data"), max_bytes=MAX_AUDIO_BYTES, label="audio", where=where)
        return cls(kind="audio", mime="audio/wav", raw_bytes=raw)


def media_limit_error(items: Sequence[MediaItem]) -> str | None:
    """Return the first exceeded single-datum media limit, if any."""
    images = sum(1 for m in items if m.kind == "image")
    audios = sum(1 for m in items if m.kind == "audio")
    if images > MAX_IMAGES_PER_DATUM:
        return f"{images} images exceed the maximum of {MAX_IMAGES_PER_DATUM} per item."
    if audios > MAX_AUDIO_PER_DATUM:
        return f"{audios} audio clips exceed the maximum of {MAX_AUDIO_PER_DATUM} per item."
    if images + audios > MAX_MEDIA_ITEMS_PER_DATUM:
        return f"{images + audios} media items exceed the maximum of {MAX_MEDIA_ITEMS_PER_DATUM} per item."
    return None


def check_media_counts(items: Sequence[MediaItem], *, where: str = "datum") -> None:
    if error := media_limit_error(items):
        raise RecipeDataError(f"{where}: {error}")


def parse_media_list(
    raw: Any,
    *,
    where: str = "media",
    media_resolver: MediaResolver | None = None,
) -> tuple[MediaItem, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise RecipeDataError(f"{where}: media must be a list of media items.")
    items = tuple(
        MediaItem.from_wire(entry, where=f"{where}[{i}]", media_resolver=media_resolver)
        for i, entry in enumerate(raw)
    )
    check_media_counts(items, where=where)
    return items


def check_op_media_bytes(groups: Iterable[Sequence[MediaItem]], *, where: str = "op") -> None:
    total = sum(len(m.raw_bytes) for group in groups for m in group)
    if total > MAX_MEDIA_BYTES_PER_OP:
        raise RecipeDataError(
            f"{where}: total decoded media ({total} bytes) exceeds the {MAX_MEDIA_BYTES_PER_OP}-byte per-op limit."
        )


def decode_image(item: MediaItem) -> Any:
    """Decode ``MediaItem`` into an EXIF-oriented RGB ``PIL.Image.Image`` with bomb/dimension guards."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    if item.kind != "image":
        raise RecipeDataError(f"Expected image media item, got {item.kind!r}.")
    if len(item.raw_bytes) > MAX_IMAGE_BYTES:
        raise RecipeDataError(f"Image payload ({len(item.raw_bytes)} bytes) exceeds {MAX_IMAGE_BYTES} bytes.")
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(item.raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ("PNG", "JPEG", "WEBP"):
                raise RecipeDataError(f"Unsupported image format {fmt!r}; expected PNG, JPEG, or WEBP.")
            w, h = img.size
            if w < 1 or h < 1 or w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
                raise RecipeDataError(
                    f"Image dimensions {w}x{h} outside allowed range [1..{MAX_IMAGE_DIM}]x[1..{MAX_IMAGE_DIM}]."
                )
            if w * h > MAX_IMAGE_PIXELS:
                raise RecipeDataError(f"Image has {w * h} pixels, exceeding the {MAX_IMAGE_PIXELS}-pixel limit.")
            if max(w, h) / min(w, h) > MAX_IMAGE_ASPECT_RATIO:
                raise RecipeDataError(
                    f"Image aspect ratio {max(w, h) / min(w, h):.1f}:1 exceeds {MAX_IMAGE_ASPECT_RATIO:.0f}:1."
                )
            img.load()
            oriented = ImageOps.exif_transpose(img)
            return oriented.convert("RGB")
    except RecipeDataError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise RecipeDataError(f"Invalid image payload: {exc}") from exc


def _resample_fft(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Band-limited FFT resampling in pure NumPy (no scipy/librosa)."""
    if orig_sr == target_sr:
        return wav.astype(np.float32, copy=False)
    orig_len = len(wav)
    target_len = max(1, int(round(orig_len * target_sr / orig_sr)))
    spec = np.fft.rfft(wav.astype(np.float64))
    target_bins = target_len // 2 + 1
    if len(spec) >= target_bins:
        new_spec = spec[:target_bins]
    else:
        new_spec = np.zeros(target_bins, dtype=np.complex128)
        new_spec[: len(spec)] = spec
    out = np.fft.irfft(new_spec, n=target_len) * (target_len / orig_len)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def decode_wav_bytes(raw: bytes, target_sr: int | None = DEFAULT_AUDIO_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Parse a RIFF/WAVE payload (PCM 8/16/24/32-bit or IEEE float32, 1-2 ch, 8-96 kHz, 0.05-30 s)
    into mono float32 samples in ``[-1, 1]``, optionally resampled to ``target_sr``."""
    if len(raw) > MAX_AUDIO_BYTES:
        raise RecipeDataError(f"Audio payload ({len(raw)} bytes) exceeds {MAX_AUDIO_BYTES} bytes.")
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise RecipeDataError("Invalid audio payload: expected RIFF/WAVE header.")

    fmt_info: tuple[int, int, int, int] | None = None
    data_bytes: bytes | None = None
    pos = 12
    end = len(raw)
    while pos + 8 <= end:
        chunk_id, chunk_size = struct.unpack_from("<4sI", raw, pos)
        pos += 8
        if pos + chunk_size > end:
            raise RecipeDataError(f"Invalid WAV chunk {chunk_id!r}: declared size {chunk_size} exceeds file length.")
        chunk = raw[pos : pos + chunk_size]
        pos += chunk_size + (chunk_size & 1)
        if chunk_id == b"fmt ":
            if chunk_size < 16:
                raise RecipeDataError("Invalid WAV fmt chunk: too short.")
            audio_fmt, channels, sample_rate, _byte_rate, _block_align, bits = struct.unpack_from("<HHIIHH", chunk, 0)
            if audio_fmt == 0xFFFE:
                if chunk_size < 40:
                    raise RecipeDataError("Invalid WAVE_FORMAT_EXTENSIBLE fmt chunk.")
                subfmt = chunk[24:40]
                if subfmt == _PCM_GUID:
                    audio_fmt = 1
                elif subfmt == _IEEE_FLOAT_GUID:
                    audio_fmt = 3
                else:
                    raise RecipeDataError("Unsupported WAVE_FORMAT_EXTENSIBLE subformat; expected PCM or IEEE float.")
            fmt_info = (audio_fmt, channels, sample_rate, bits)
        elif chunk_id == b"data":
            data_bytes = chunk
            if fmt_info is not None:
                break

    if fmt_info is None or data_bytes is None:
        raise RecipeDataError("Invalid WAV file: missing fmt or data chunk.")

    audio_fmt, channels, sample_rate, bits = fmt_info
    if channels not in (1, 2):
        raise RecipeDataError(f"WAV channels must be 1 or 2, got {channels}.")
    if not (MIN_AUDIO_SAMPLE_RATE <= sample_rate <= MAX_AUDIO_SAMPLE_RATE):
        raise RecipeDataError(
            f"WAV sample rate {sample_rate} Hz outside allowed range [{MIN_AUDIO_SAMPLE_RATE}, {MAX_AUDIO_SAMPLE_RATE}]."
        )
    if audio_fmt == 1:
        if bits not in (8, 16, 24, 32):
            raise RecipeDataError(f"Unsupported PCM bit depth {bits}; expected 8, 16, 24, or 32.")
    elif audio_fmt == 3:
        if bits != 32:
            raise RecipeDataError(f"Unsupported IEEE float bit depth {bits}; expected 32.")
    else:
        raise RecipeDataError(f"Unsupported WAV audio format {audio_fmt}; expected PCM (1) or IEEE float32 (3).")

    sample_bytes = bits // 8
    frame_bytes = channels * sample_bytes
    if not data_bytes or len(data_bytes) % frame_bytes != 0:
        raise RecipeDataError("Invalid WAV data chunk: empty or truncated frame.")
    n_frames = len(data_bytes) // frame_bytes
    duration = n_frames / float(sample_rate)
    if duration < MIN_AUDIO_DURATION_S or duration > MAX_AUDIO_DURATION_S:
        raise RecipeDataError(
            f"WAV duration {duration:.3f}s outside allowed range [{MIN_AUDIO_DURATION_S}s, {MAX_AUDIO_DURATION_S}s]."
        )

    if audio_fmt == 1 and bits == 8:
        arr = (np.frombuffer(data_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif audio_fmt == 1 and bits == 16:
        arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_fmt == 1 and bits == 24:
        b = np.frombuffer(data_bytes, dtype=np.uint8).reshape(-1, 3)
        raw_i32 = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        raw_i32 = np.where(raw_i32 & 0x800000, raw_i32 - 0x1000000, raw_i32)
        arr = raw_i32.astype(np.float32) / 8388608.0
    elif audio_fmt == 1 and bits == 32:
        arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(data_bytes, dtype="<f4").copy()
        if not np.isfinite(arr).all():
            raise RecipeDataError("WAV float32 data contains NaN or Inf.")
        arr = np.clip(arr, -1.0, 1.0)

    if channels == 2:
        arr = arr.reshape(n_frames, 2).mean(axis=1).astype(np.float32)

    if target_sr is not None and sample_rate != target_sr:
        return _resample_fft(arr, sample_rate, target_sr), target_sr
    return arr.astype(np.float32, copy=False), sample_rate


def decode_audio(item: MediaItem, target_sr: int = DEFAULT_AUDIO_SAMPLE_RATE) -> np.ndarray:
    if item.kind != "audio":
        raise RecipeDataError(f"Expected audio media item, got {item.kind!r}.")
    wav, _ = decode_wav_bytes(item.raw_bytes, target_sr=target_sr)
    return wav


def _audio_target_sr(processor: Any) -> int:
    fe = getattr(processor, "feature_extractor", None)
    return int(getattr(fe, "sampling_rate", DEFAULT_AUDIO_SAMPLE_RATE) or DEFAULT_AUDIO_SAMPLE_RATE)


class MultimodalProcessor:
    """Pure-PIL / pure-NumPy multimodal processor built from ``AutoImageProcessor(..., backend="pil")``
    and ``AutoFeatureExtractor`` without importing ``torchvision`` or ``AutoVideoProcessor``."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        image_processor: Any = None,
        feature_extractor: Any = None,
        config: Mapping[str, Any] | None = None,
        source_dir: Path | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.feature_extractor = feature_extractor
        self.source_dir = source_dir
        cfg = config or {}

        def _tid(cfg_key: str, tok_attr: str, fallback_token: str | None = None) -> int | None:
            val = cfg.get(cfg_key)
            if isinstance(val, int) and val >= 0:
                return val
            tval = getattr(tokenizer, f"{tok_attr}_id", None)
            if isinstance(tval, int) and tval >= 0:
                return tval
            tok_str = getattr(tokenizer, tok_attr, None) or fallback_token
            if isinstance(tok_str, str) and tok_str:
                cid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(cid, int) and cid >= 0 and cid != getattr(tokenizer, "unk_token_id", -1):
                    return cid
            return None

        def _tstr(tid: int | None, tok_attr: str, fallback: str | None = None) -> str | None:
            if tid is not None:
                s = tokenizer.convert_ids_to_tokens(tid)
                if isinstance(s, str) and s:
                    return s
            tval = getattr(tokenizer, tok_attr, None)
            return str(tval) if isinstance(tval, str) and tval else fallback

        self.image_token_id = _tid("image_token_id", "image_token")
        self.image_token = _tstr(self.image_token_id, "image_token")
        self.boi_token_id = _tid("boi_token_id", "boi_token")
        self.boi_token = _tstr(self.boi_token_id, "boi_token") or ""
        self.eoi_token_id = _tid("eoi_token_id", "eoi_token")
        self.eoi_token = _tstr(self.eoi_token_id, "eoi_token") or ""
        self.vision_start_token_id = _tid("vision_start_token_id", "vision_start_token")
        self.vision_end_token_id = _tid("vision_end_token_id", "vision_end_token")

        self.audio_token_id = _tid("audio_token_id", "audio_token")
        self.audio_token = _tstr(self.audio_token_id, "audio_token")
        self.boa_token_id = _tid("boa_token_id", "boa_token")
        self.boa_token = _tstr(self.boa_token_id, "boa_token") or ""
        self.eoa_token_id = _tid("eoa_token_id", "eoa_token")
        self.eoa_token = _tstr(self.eoa_token_id, "eoa_token") or ""

    def _process_images(self, images: Sequence[Any]) -> tuple[Any, list[str]]:
        if self.image_processor is None or not self.image_token:
            raise RecipeDataError("This model does not support image inputs.")
        img_out = self.image_processor(list(images), return_tensors="pt")
        counts = _expected_image_token_counts(self, img_out, len(images))
        if "num_soft_tokens_per_image" in img_out:
            repls = [f"{self.boi_token}{self.image_token * n}{self.eoi_token}" for n in counts]
        else:
            repls = [self.image_token * n for n in counts]
        return img_out, repls

    def _process_audio(self, audios: Sequence[np.ndarray]) -> tuple[Any, list[str]]:
        if self.feature_extractor is None or not self.audio_token:
            raise RecipeDataError("This model does not support audio inputs.")
        aud_out = self.feature_extractor(list(audios), return_tensors="pt")
        counts = _expected_audio_token_counts(aud_out, len(audios))
        repls = [f"{self.boa_token}{self.audio_token * n}{self.eoa_token}" for n in counts]
        return aud_out, repls

    def create_mm_token_type_ids(self, input_ids: Sequence[Sequence[int]]) -> list[list[int]]:
        img_ids = [self.image_token_id] if isinstance(self.image_token_id, int) else []
        aud_ids = [self.audio_token_id] if isinstance(self.audio_token_id, int) else []
        out: list[list[int]] = []
        for seq in input_ids:
            arr = np.asarray(seq, dtype=np.int64)
            types = np.zeros_like(arr)
            if img_ids:
                types[np.isin(arr, img_ids)] = 1
            if aud_ids:
                types[np.isin(arr, aud_ids)] = 3
            out.append(types.tolist())
        return out

    def save_pretrained(self, directory: str | Path) -> None:
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=True)
        copied = False
        if self.source_dir is not None:
            for name in ("processor_config.json", "preprocessor_config.json"):
                src = self.source_dir / name
                if src.is_file():
                    shutil.copy2(src, dest / name)
                    copied = True
        if not copied and self.image_processor is not None:
            self.image_processor.save_pretrained(str(dest))


def load_processor(resolved: ResolvedModel, tokenizer: Any | None = None) -> MultimodalProcessor | None:
    """Load pure-PIL image processor and optional audio feature extractor for multimodal models.

    Returns None for text-only models (zero overhead) or minimal text-only test fixtures lacking
    processor config files.
    """
    if resolved.modalities == ("text",):
        return None
    has_proc_cfg = any(
        (resolved.path / name).is_file()
        for name in ("processor_config.json", "preprocessor_config.json")
    )
    if not has_proc_cfg:
        return None
    from transformers import AutoFeatureExtractor, AutoImageProcessor

    from .backends import torch_common as tc

    tok = tokenizer if tokenizer is not None else tc.load_tokenizer(resolved)
    try:
        cfg = json.loads((resolved.path / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        cfg = {}

    image_processor = None
    if "image" in resolved.modalities:
        image_processor = AutoImageProcessor.from_pretrained(
            str(resolved.path), backend="pil", trust_remote_code=False
        )
    feature_extractor = None
    if "audio" in resolved.modalities:
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            str(resolved.path), trust_remote_code=False
        )
    return MultimodalProcessor(
        tokenizer=tok,
        image_processor=image_processor,
        feature_extractor=feature_extractor,
        config=cfg,
        source_dir=resolved.path,
    )


def _require_processor(processor: Any | None, media: Sequence[MediaItem]) -> Any:
    if processor is None:
        raise RecipeDataError("This model does not have a multimodal processor configured.")
    if any(m.kind == "image" for m in media):
        if getattr(processor, "image_processor", None) is None or getattr(processor, "image_token", None) is None:
            raise RecipeDataError("This model does not support image inputs.")
    if any(m.kind == "audio" for m in media):
        if getattr(processor, "feature_extractor", None) is None or getattr(processor, "audio_token", None) is None:
            raise RecipeDataError("This model does not support audio inputs.")
    return processor


def expand_rendered(rendered: RenderedChat, processor: Any) -> RenderedChat:
    """Expand unexpanded image/audio placeholders per ``Segment`` via ``processor`` so
    assistant-turn loss masks remain exact to the single token."""
    from .templates import RenderedChat, Segment

    if not rendered.media:
        return rendered
    proc = _require_processor(processor, rendered.media)
    images = [decode_image(m) for m in rendered.media if m.kind == "image"]
    audios = [decode_audio(m, _audio_target_sr(proc)) for m in rendered.media if m.kind == "audio"]

    image_repls: list[str] = []
    audio_repls: list[str] = []
    if images:
        _, image_repls = proc._process_images(images)
    if audios:
        _, audio_repls = proc._process_audio(audios)

    token_groups: list[str] = []
    image_token = getattr(proc, "image_token", None)
    audio_token = getattr(proc, "audio_token", None)
    if image_repls and image_token:
        token_groups.append(f"(?P<image>{re.escape(str(image_token))})")
    if audio_repls and audio_token:
        token_groups.append(f"(?P<audio>{re.escape(str(audio_token))})")
    pattern = re.compile("|".join(token_groups)) if token_groups else None

    img_iter = iter(image_repls)
    aud_iter = iter(audio_repls)
    img_used = 0
    aud_used = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal img_used, aud_used
        if match.lastgroup == "image":
            try:
                repl = next(img_iter)
            except StopIteration:
                raise RecipeDataError("More image placeholders in prompt text than image media items.") from None
            img_used += 1
            return repl
        try:
            repl = next(aud_iter)
        except StopIteration:
            raise RecipeDataError("More audio placeholders in prompt text than audio media items.") from None
        aud_used += 1
        return repl

    expanded_segs: list[Segment] = []
    for seg in rendered.segments:
        if pattern is None:
            expanded_segs.append(seg)
            continue
        if seg.trained:
            if pattern.search(seg.text):
                raise RecipeDataError("Media placeholders cannot appear in trained assistant segments.")
            expanded_segs.append(seg)
        else:
            expanded_segs.append(Segment(pattern.sub(_replace, seg.text), False))

    if img_used != len(image_repls) or aud_used != len(audio_repls):
        raise RecipeDataError(
            f"Media placeholder count mismatch: consumed {img_used}/{len(image_repls)} images and "
            f"{aud_used}/{len(audio_repls)} audio clips."
        )
    return RenderedChat(
        segments=tuple(expanded_segs),
        template_revision=rendered.template_revision,
        media=rendered.media,
    )


def _media_special_token_ids(processor: Any) -> set[int]:
    ids: set[int] = set()
    for attr in (
        "image_token_id",
        "audio_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "boi_token_id",
        "eoi_token_id",
        "boa_token_id",
        "eoa_token_id",
    ):
        val = getattr(processor, attr, None)
        if isinstance(val, int) and val >= 0:
            ids.add(val)
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        unk_id = getattr(tok, "unk_token_id", -1)
        for attr in ("image_token_id", "audio_token_id", "boi_token_id", "eoi_token_id", "boa_token_id", "eoa_token_id"):
            val = getattr(tok, attr, None)
            if isinstance(val, int) and val >= 0:
                ids.add(val)
        for token_attr in ("image_token", "audio_token", "boi_token", "eoi_token", "boa_token", "eoa_token"):
            tok_str = getattr(processor, token_attr, None)
            if isinstance(tok_str, str) and tok_str:
                tid = tok.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    ids.add(tid)
    return ids


def tokenize_multimodal(
    rendered: RenderedChat,
    processor: Any | None,
    tokenizer: Any,
    *,
    max_len: int | None = None,
) -> TokenizedExample:
    """Tokenize ``rendered`` with exact segment-aligned loss masks and media truncation guard."""
    from .templates import TokenizedExample, _tokenized, tokenize_rendered

    if not rendered.media:
        return tokenize_rendered(rendered, tokenizer, max_len=max_len)
    proc = _require_processor(processor, rendered.media)
    expanded = expand_rendered(rendered, proc)
    enc = tokenizer(expanded.text, add_special_tokens=False, return_offsets_mapping=True)
    tok = _tokenized(expanded, enc["input_ids"], enc["offset_mapping"], max_len=None)
    if max_len is not None and len(tok.input_ids) > max_len:
        mm_ids = _media_special_token_ids(proc)
        tail = tok.input_ids[max_len:]
        if mm_ids and np.isin(tail, list(mm_ids)).any():
            raise MediaTruncationError(
                f"Multimodal datum exceeds max_seq_len ({max_len}) and cannot be truncated without splitting media tokens."
            )
        return TokenizedExample(
            input_ids=tok.input_ids[:max_len].copy(),
            trained=tok.trained[:max_len].copy(),
            truncated=True,
            media=rendered.media,
            trained_before_truncation=tok.trained_before_truncation,
        )
    return TokenizedExample(
        input_ids=tok.input_ids,
        trained=tok.trained,
        truncated=False,
        media=rendered.media,
        trained_before_truncation=tok.trained_before_truncation,
    )


def _expected_image_token_counts(processor: Any, img_out: Mapping[str, Any], n_images: int) -> list[int]:
    if "num_soft_tokens_per_image" in img_out:
        raw = img_out["num_soft_tokens_per_image"]
        return [int(x) for x in (raw.tolist() if hasattr(raw, "tolist") else raw)]
    if "image_grid_thw" in img_out:
        merge = int(getattr(processor.image_processor, "merge_size", 1)) ** 2
        grid = img_out["image_grid_thw"]
        return [int(grid[i].prod().item() if hasattr(grid[i], "prod") else np.prod(grid[i])) // merge for i in range(n_images)]
    return []


def _expected_audio_token_counts(aud_out: Mapping[str, Any], n_audios: int) -> list[int]:
    if "input_features_mask" not in aud_out:
        return []
    masks = aud_out["input_features_mask"]
    counts: list[int] = []
    for i in range(n_audios):
        mask = masks[i]
        t = len(mask)
        for _ in range(2):
            t_out = (t + 2 - 3) // 2 + 1
            mask = mask[::2][:t_out]
            t = len(mask)
        counts.append(int(mask.sum().item() if hasattr(mask, "sum") else sum(mask)))
    return counts


def _accepted_model_forward_params(lm: Any) -> set[str]:
    sig = inspect.signature(lm.model.forward)
    return {
        name
        for name, param in sig.parameters.items()
        if param.kind != inspect.Parameter.VAR_KEYWORD
        and name not in ("self", "input_ids", "attention_mask", "position_ids")
    }


def build_mm_inputs(
    processor: Any | None,
    lm: Any,
    input_ids: torch.Tensor,
    row_media: Sequence[tuple[MediaItem, ...]],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build verified, dtype-aligned multimodal tensors for one padded micro-batch or generate chunk."""
    import torch

    if not any(row_media):
        return {}
    all_media = [m for row in row_media for m in row]
    proc = _require_processor(processor, all_media)

    batch_images: list[Any] = []
    batch_audios: list[np.ndarray] = []
    row_img_counts: list[int] = []
    row_aud_counts: list[int] = []
    target_sr = _audio_target_sr(proc)
    for row in row_media:
        ni, na = 0, 0
        for item in row:
            if item.kind == "image":
                batch_images.append(decode_image(item))
                ni += 1
            else:
                batch_audios.append(decode_audio(item, target_sr))
                na += 1
        row_img_counts.append(ni)
        row_aud_counts.append(na)

    raw_mm: dict[str, Any] = {}
    if batch_images:
        img_out = proc.image_processor(batch_images, return_tensors="pt")
        exp_img = _expected_image_token_counts(proc, img_out, len(batch_images))
        img_tid = getattr(proc, "image_token_id", None)
        if exp_img and isinstance(img_tid, int):
            cursor = 0
            for r, ni in enumerate(row_img_counts):
                want = sum(exp_img[cursor : cursor + ni])
                cursor += ni
                got = int((input_ids[r] == img_tid).sum().item())
                if got != want:
                    raise RecipeDataError(
                        f"Row {r} has {got} image placeholder tokens in tokens, expected {want} for {ni} image(s)."
                    )
        raw_mm.update(img_out)

    if batch_audios:
        aud_out = proc.feature_extractor(batch_audios, return_tensors="pt")
        exp_aud = _expected_audio_token_counts(aud_out, len(batch_audios))
        aud_tid = getattr(proc, "audio_token_id", None)
        if exp_aud and isinstance(aud_tid, int):
            cursor = 0
            for r, na in enumerate(row_aud_counts):
                want = sum(exp_aud[cursor : cursor + na])
                cursor += na
                got = int((input_ids[r] == aud_tid).sum().item())
                if got != want:
                    raise RecipeDataError(
                        f"Row {r} has {got} audio placeholder tokens in tokens, expected {want} for {na} audio clip(s)."
                    )
        raw_mm.update(aud_out)

    if hasattr(proc, "create_mm_token_type_ids"):
        mm_types = proc.create_mm_token_type_ids(input_ids.detach().cpu().tolist())
        raw_mm["mm_token_type_ids"] = torch.tensor(mm_types, dtype=torch.long)

    accepted = _accepted_model_forward_params(lm)
    model_dtype = next(lm.parameters()).dtype
    out: dict[str, torch.Tensor] = {}
    for key, value in raw_mm.items():
        if key not in accepted or not isinstance(value, torch.Tensor):
            continue
        if value.is_floating_point():
            out[key] = value.to(device=device, dtype=model_dtype)
        else:
            out[key] = value.to(device=device)
    return out


def group_mm_rows(
    rows: list[list[int]],
    lengths: Sequence[int],
    media_counts: Sequence[tuple[int, int]],
    max_tokens: int,
    *,
    max_images: int = MAX_MM_IMAGES_PER_MICROBATCH,
    max_audios: int = MAX_MM_AUDIOS_PER_MICROBATCH,
) -> list[list[list[int]]]:
    """Group single-example padded rows respecting token, image, and audio micro-batch caps."""
    groups: list[list[list[int]]] = []
    current: list[list[int]] = []
    width = 0
    imgs = 0
    auds = 0
    for row in rows:
        row_len = sum(lengths[i] for i in row)
        r_img = sum(media_counts[i][0] for i in row)
        r_aud = sum(media_counts[i][1] for i in row)
        new_width = max(width, row_len)
        if current and (
            new_width * (len(current) + 1) > max_tokens
            or imgs + r_img > max_images
            or auds + r_aud > max_audios
        ):
            groups.append(current)
            current, width, imgs, auds = [], 0, 0, 0
            new_width = row_len
        current.append(row)
        width = new_width
        imgs += r_img
        auds += r_aud
    if current:
        groups.append(current)
    return groups


def collapse_mm_placeholders(
    prompt_tokens: Sequence[int],
    processor: Any,
    lm: Any = None,
) -> list[int]:
    """Collapse expanded image/audio placeholder runs back to single unexpanded placeholder tokens.

    ``grad_trainer`` stores already-expanded placeholder runs in ``prompt_tokens`` so token
    indices align 1:1 with ``LoraEngine.forward``. When handing ``TokensPrompt`` +
    ``multi_modal_data`` to vLLM, vLLM's multimodal processor re-expands each placeholder token
    itself; passing already-expanded runs causes vLLM to double-expand every media item.
    """
    if not prompt_tokens or processor is None:
        return [int(t) for t in prompt_tokens]
    cfg = getattr(lm, "config", lm) if lm is not None else None

    def _opt_id(attr: str) -> int | None:
        val = getattr(processor, attr, None)
        if (not isinstance(val, int) or isinstance(val, bool)) and cfg is not None:
            val = getattr(cfg, attr, None)
        return int(val) if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None

    img_id = _opt_id("image_token_id")
    boi_id = _opt_id("boi_token_id")
    eoi_id = _opt_id("eoi_token_id")
    aud_id = _opt_id("audio_token_id")
    boa_id = _opt_id("boa_token_id")
    eoa_id = _opt_id("eoa_token_id")

    specs: dict[int, tuple[int | None, int | None]] = {}
    if img_id is not None:
        specs[img_id] = (boi_id, eoi_id)
    if aud_id is not None:
        specs[aud_id] = (boa_id, eoa_id)
    if not specs:
        return [int(t) for t in prompt_tokens]

    toks = [int(t) for t in prompt_tokens]
    out: list[int] = []
    i = 0
    n = len(toks)
    while i < n:
        tid = toks[i]
        if tid in specs:
            start_id, end_id = specs[tid]
            j = i + 1
            while j < n and toks[j] == tid:
                j += 1
            # Inverse of processor expansion: strip matching [boi, ..., eoi] / [boa, ..., eoa] wrappers
            if (
                start_id is not None
                and end_id is not None
                and out
                and out[-1] == start_id
                and j < n
                and toks[j] == end_id
            ):
                out.pop()
                out.append(tid)
                i = j + 1
            else:
                out.append(tid)
                i = j
        else:
            out.append(tid)
            i += 1
    return out
