"""Multimodal media helpers for the Python SDK (zero extra dependencies).

Construct OpenAI-compatible ``image_url`` (PNG/JPEG/WebP base64 data URI) and
``input_audio`` (WAV base64) content parts and wire ``MediaItem`` objects::

    img = grad.Image.from_file("chart.png")
    aud = grad.Audio.from_file("clip.wav")
    record = grad.Record(messages=[
        {"role": "user", "content": [
            {"type": "text", "text": "Describe the chart and audio."},
            img.to_content_part(),
            aud.to_content_part(),
        ]},
        {"role": "assistant", "content": "..."},
    ])
"""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "Audio",
    "Image",
    "MediaItem",
    "audio_part",
    "extract_media",
    "extract_prompt_media",
    "image_part",
]

ImageMime = Literal["image/png", "image/jpeg", "image/webp"]
MediaMime = Literal["image/png", "image/jpeg", "image/webp", "audio/wav"]

_ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})
_IMAGE_DATA_URI_RE = re.compile(r"^data:(image/(?:png|jpeg|jpg|webp));base64,([A-Za-z0-9+/]+={0,2})$")
_MEDIA_ID_RE = re.compile(r"^med_[0-9a-f]{24}$")
_GRAD_MEDIA_URI_RE = re.compile(r"^grad://media/(med_[0-9a-f]{24})$")
_EXT_TO_MIME: dict[str, ImageMime] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def _detect_image_mime(raw: bytes, hint: str | None = None) -> ImageMime:
    if hint is not None:
        normalized = "image/jpeg" if hint.strip().lower() == "image/jpg" else hint.strip().lower()
        if normalized not in _ALLOWED_IMAGE_MIMES:
            raise ValueError(f"Unsupported image mime {hint!r}; expected image/png, image/jpeg, or image/webp.")
        return normalized  # type: ignore[return-value]
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Could not detect image format (expected PNG, JPEG, or WebP magic bytes); pass mime= explicitly.")


def _validate_wav_header(raw: bytes) -> None:
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Audio bytes must be a RIFF/WAVE (.wav) file.")


@dataclass(frozen=True)
class MediaItem:
    """Wire media item aligned with expanded placeholder tokens in a ``Datum`` or ``SamplePrompt``."""

    kind: Literal["image", "audio"]
    mime: str
    data: str | None = None  # standard base64
    media_id: str | None = None  # content-addressed media ref (med_...)

    def __post_init__(self) -> None:
        has_data = bool(self.data)
        has_id = bool(self.media_id)
        if has_data == has_id:
            raise ValueError("MediaItem requires exactly one of 'data' or 'media_id'.")
        if self.media_id is not None and not _MEDIA_ID_RE.match(self.media_id):
            raise ValueError(f"Invalid media_id {self.media_id!r}; expected 'med_' + 24 hex chars.")

    def to_dict(self) -> dict[str, str]:
        if self.media_id is not None:
            return {"kind": self.kind, "mime": self.mime, "media_id": self.media_id}
        assert self.data is not None
        return {"kind": self.kind, "mime": self.mime, "data": self.data}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MediaItem:
        kind = raw.get("kind")
        mime = str(raw.get("mime") or "")
        raw_data = raw.get("data")
        raw_id = raw.get("media_id")
        data = str(raw_data) if isinstance(raw_data, str) and raw_data else None
        media_id = str(raw_id) if isinstance(raw_id, str) and raw_id else None
        if kind == "image":
            if mime == "image/jpg":
                mime = "image/jpeg"
            if mime not in _ALLOWED_IMAGE_MIMES:
                raise ValueError(f"Invalid image MediaItem mime {mime!r}.")
            return cls(kind="image", mime=mime, data=data, media_id=media_id)
        if kind == "audio":
            if mime != "audio/wav":
                raise ValueError(f"Invalid audio MediaItem mime {mime!r}; expected 'audio/wav'.")
            return cls(kind="audio", mime="audio/wav", data=data, media_id=media_id)
        raise ValueError(f"Invalid MediaItem kind {kind!r}; expected 'image' or 'audio'.")


@dataclass(frozen=True)
class Image:
    """Image payload (inline PNG/JPEG/WebP or uploaded ``med_...`` ref) for multimodal chats and ``Datum``s."""

    data: bytes
    mime: ImageMime
    media_id: str | None = None

    @classmethod
    def from_bytes(cls, data: bytes, *, mime: str | None = None) -> Image:
        if not data:
            raise ValueError("Image bytes cannot be empty.")
        return cls(data=bytes(data), mime=_detect_image_mime(data, mime))

    @classmethod
    def from_file(cls, path: str | Path, *, mime: str | None = None) -> Image:
        p = Path(path)
        raw = p.read_bytes()
        hint = mime or _EXT_TO_MIME.get(p.suffix.lower())
        return cls.from_bytes(raw, mime=hint if raw[:4] not in (b"\x89PNG", b"RIFF") and not raw.startswith(b"\xff\xd8\xff") else (mime or None))

    @classmethod
    def from_data_uri(cls, uri: str) -> Image:
        if not uri.startswith("data:"):
            raise ValueError(
                "Remote image URLs are not supported; load a local file with Image.from_file(...) or pass a data:image/...;base64,... URI."
            )
        match = _IMAGE_DATA_URI_RE.match(uri)
        if not match:
            raise ValueError("Image data URI must have mime image/png, image/jpeg, or image/webp and standard base64.")
        mime: ImageMime = "image/jpeg" if match.group(1) == "image/jpg" else match.group(1)  # type: ignore[assignment]
        raw = base64.b64decode(match.group(2), validate=True)
        return cls(data=raw, mime=mime)

    @classmethod
    def from_media_id(cls, media_id: str, *, mime: ImageMime = "image/png") -> Image:
        if not _MEDIA_ID_RE.match(media_id):
            raise ValueError(f"Invalid media_id {media_id!r}; expected 'med_' + 24 hex chars.")
        return cls(data=b"", mime=mime, media_id=media_id)

    @classmethod
    def upload(cls, client: Any, source: str | Path | bytes | Image, *, mime: str | None = None) -> Image:
        """Upload an image via ``POST /v1/media`` and return an :class:`Image` referencing its ``med_...`` id."""
        if isinstance(source, Image):
            img = source
        elif isinstance(source, bytes):
            img = cls.from_bytes(source, mime=mime)
        elif isinstance(source, (str, Path)):
            if isinstance(source, str) and source.startswith("data:"):
                img = cls.from_data_uri(source)
            else:
                img = cls.from_file(source, mime=mime)
        else:
            raise TypeError(f"Image.upload expects a path, bytes, data URI, or Image; got {type(source).__name__}.")
        if img.media_id is not None and not img.data:
            return img
        uploaded = client.media.upload(img)
        return cls(data=img.data, mime=img.mime, media_id=str(uploaded.id))

    @property
    def b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_uri(self) -> str:
        return f"data:{self.mime};base64,{self.b64}"

    @property
    def media_uri(self) -> str | None:
        return f"grad://media/{self.media_id}" if self.media_id is not None else None

    def to_content_part(self, *, detail: Literal["auto", "low", "high"] | None = None) -> dict[str, Any]:
        url = self.media_uri if self.media_id is not None else self.data_uri
        inner: dict[str, Any] = {"url": url}
        if detail is not None:
            inner["detail"] = detail
        return {"type": "image_url", "image_url": inner}

    def to_media_item(self) -> MediaItem:
        if self.media_id is not None:
            return MediaItem(kind="image", mime=self.mime, media_id=self.media_id)
        return MediaItem(kind="image", mime=self.mime, data=self.b64)


@dataclass(frozen=True)
class Audio:
    """WAV audio payload (inline or uploaded ``med_...`` ref) for multimodal chats and ``Datum``s."""

    data: bytes
    format: Literal["wav"] = "wav"
    media_id: str | None = None

    @classmethod
    def from_bytes(cls, data: bytes) -> Audio:
        raw = bytes(data)
        _validate_wav_header(raw)
        return cls(data=raw)

    @classmethod
    def from_file(cls, path: str | Path) -> Audio:
        return cls.from_bytes(Path(path).read_bytes())

    @classmethod
    def from_media_id(cls, media_id: str) -> Audio:
        if not _MEDIA_ID_RE.match(media_id):
            raise ValueError(f"Invalid media_id {media_id!r}; expected 'med_' + 24 hex chars.")
        return cls(data=b"", media_id=media_id)

    @classmethod
    def upload(cls, client: Any, source: str | Path | bytes | Audio) -> Audio:
        """Upload WAV audio via ``POST /v1/media`` and return an :class:`Audio` referencing its ``med_...`` id."""
        if isinstance(source, Audio):
            aud = source
        elif isinstance(source, bytes):
            aud = cls.from_bytes(source)
        elif isinstance(source, (str, Path)):
            aud = cls.from_file(source)
        else:
            raise TypeError(f"Audio.upload expects a path, bytes, or Audio; got {type(source).__name__}.")
        if aud.media_id is not None and not aud.data:
            return aud
        uploaded = client.media.upload(aud)
        return cls(data=aud.data, media_id=str(uploaded.id))

    @property
    def b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    def to_content_part(self) -> dict[str, Any]:
        if self.media_id is not None:
            return {"type": "input_audio", "input_audio": {"media_id": self.media_id, "format": "wav"}}
        return {"type": "input_audio", "input_audio": {"data": self.b64, "format": "wav"}}

    def to_media_item(self) -> MediaItem:
        if self.media_id is not None:
            return MediaItem(kind="audio", mime="audio/wav", media_id=self.media_id)
        return MediaItem(kind="audio", mime="audio/wav", data=self.b64)


def image_part(
    source: str | Path | bytes | Image,
    *,
    mime: str | None = None,
    detail: Literal["auto", "low", "high"] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI ``image_url`` base64 data-URI content part from a path, bytes, data URI, or :class:`Image`."""
    if isinstance(source, Image):
        img = source
    elif isinstance(source, bytes):
        img = Image.from_bytes(source, mime=mime)
    elif isinstance(source, Path):
        img = Image.from_file(source, mime=mime)
    elif isinstance(source, str):
        lower = source.lower()
        if lower.startswith(("http://", "https://", "ftp://", "s3://", "file://")):
            raise ValueError(
                "Remote image URLs are not fetched by the server; pass a local file path, bytes, or a data:image/...;base64,... URI."
            )
        if source.startswith("data:"):
            img = Image.from_data_uri(source)
        elif source.startswith("grad://media/"):
            match = _GRAD_MEDIA_URI_RE.match(source)
            if not match:
                raise ValueError(f"Invalid grad://media/ URI {source!r}; expected grad://media/med_<24 hex>.")
            img = Image.from_media_id(match.group(1))
        else:
            img = Image.from_file(source, mime=mime)
    else:
        raise TypeError(f"image_part expects a file path, bytes, data URI, or Image; got {type(source).__name__}.")
    return img.to_content_part(detail=detail)


def audio_part(source: str | Path | bytes | Audio, *, format: Literal["wav"] = "wav") -> dict[str, Any]:
    """Build an OpenAI ``input_audio`` WAV content part from a file path, bytes, or :class:`Audio`."""
    if format.lower() != "wav":
        raise ValueError(f"Unsupported audio format {format!r}; only 'wav' is supported.")
    if isinstance(source, Audio):
        aud = source
    elif isinstance(source, bytes):
        aud = Audio.from_bytes(source)
    elif isinstance(source, Path):
        aud = Audio.from_file(source)
    elif isinstance(source, str):
        lower = source.lower()
        if lower.startswith(("http://", "https://", "ftp://", "s3://", "file://")):
            raise ValueError(
                "Remote audio URLs are not fetched by the server; pass a local .wav file path, WAV bytes, or Audio."
            )
        aud = Audio.from_file(source)
    else:
        raise TypeError(f"audio_part expects a file path, bytes, or Audio; got {type(source).__name__}.")
    return aud.to_content_part()


def coerce_media_item(item: MediaItem | Image | Audio | Mapping[str, Any]) -> MediaItem:
    if isinstance(item, MediaItem):
        return item
    if isinstance(item, (Image, Audio)):
        return item.to_media_item()
    if isinstance(item, Mapping):
        return MediaItem.from_dict(item)
    raise TypeError(f"Expected MediaItem, Image, Audio, or dict; got {type(item).__name__}.")


def extract_media(messages: Sequence[Mapping[str, Any]]) -> list[MediaItem]:
    """Extract ordered ``MediaItem``s from OpenAI content parts in ``messages``."""
    items: list[MediaItem] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            ptype = part.get("type")
            if ptype == "image_url":
                img_url = part.get("image_url")
                url = img_url.get("url") if isinstance(img_url, Mapping) else None
                if isinstance(url, str):
                    match = _IMAGE_DATA_URI_RE.match(url)
                    if match:
                        mime = "image/jpeg" if match.group(1) == "image/jpg" else match.group(1)
                        items.append(MediaItem(kind="image", mime=mime, data=match.group(2)))
                    else:
                        ref_match = _GRAD_MEDIA_URI_RE.match(url)
                        if ref_match:
                            items.append(MediaItem(kind="image", mime="image/png", media_id=ref_match.group(1)))
            elif ptype == "input_audio":
                aud = part.get("input_audio")
                if isinstance(aud, Mapping):
                    fmt = str(aud.get("format") or "").strip().lower()
                    data = aud.get("data")
                    media_id = aud.get("media_id")
                    if fmt == "wav" and isinstance(data, str) and data:
                        items.append(MediaItem(kind="audio", mime="audio/wav", data=data))
                    elif fmt == "wav" and isinstance(media_id, str) and _MEDIA_ID_RE.match(media_id):
                        items.append(MediaItem(kind="audio", mime="audio/wav", media_id=media_id))
    return items


def extract_prompt_media(wire_prompt: Any) -> list[MediaItem]:
    """Extract client-side ``MediaItem``s from a wire ``SamplePrompt`` (no server base64 echo)."""
    if not isinstance(wire_prompt, Mapping):
        return []
    if "media" in wire_prompt and isinstance(wire_prompt["media"], list):
        return [coerce_media_item(m) for m in wire_prompt["media"]]
    if "messages" in wire_prompt and isinstance(wire_prompt["messages"], list):
        return extract_media(wire_prompt["messages"])
    cont = wire_prompt.get("continue")
    if isinstance(cont, Mapping) and isinstance(cont.get("messages"), list):
        return extract_media(cont["messages"])
    return []
