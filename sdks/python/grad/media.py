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
_AUDIO_DATA_URI_RE = re.compile(r"^data:audio/(?:wav|x-wav|wave);base64,([A-Za-z0-9+/]+={0,2})$")
_MEDIA_ID_RE = re.compile(r"^med_[0-9a-f]{24}$")
_GRAD_MEDIA_URI_RE = re.compile(r"^grad://media/(med_[0-9a-f]{24})$")
_EXT_TO_MIME: dict[str, ImageMime] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def _extract_media_id(value: str) -> str | None:
    if _MEDIA_ID_RE.match(value):
        return value
    match = _GRAD_MEDIA_URI_RE.match(value)
    return match.group(1) if match else None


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
    mime: str | None = None
    data: str | None = None  # standard base64
    media_id: str | None = None  # content-addressed media ref (med_...)

    def __post_init__(self) -> None:
        has_data = bool(self.data)
        has_id = bool(self.media_id)
        if has_data == has_id:
            raise ValueError("MediaItem requires exactly one of 'data' or 'media_id'.")
        if self.media_id is not None and not _MEDIA_ID_RE.match(self.media_id):
            raise ValueError(f"Invalid media_id {self.media_id!r}; expected 'med_' + 24 hex chars.")
        if self.mime is not None:
            normalized = "image/jpeg" if self.mime.strip().lower() == "image/jpg" else self.mime.strip().lower()
            if self.kind == "image" and normalized not in _ALLOWED_IMAGE_MIMES:
                raise ValueError(f"Invalid image MediaItem mime {self.mime!r}.")
            if self.kind == "audio" and normalized != "audio/wav":
                raise ValueError(f"Invalid audio MediaItem mime {self.mime!r}; expected 'audio/wav'.")
            if normalized != self.mime:
                object.__setattr__(self, "mime", normalized)
        elif has_data:
            raise ValueError("MediaItem with inline 'data' requires 'mime'.")

    def to_dict(self) -> dict[str, str]:
        if self.media_id is not None:
            out: dict[str, str] = {"kind": self.kind, "media_id": self.media_id}
            if self.mime is not None:
                out["mime"] = self.mime
            return out
        assert self.data is not None and self.mime is not None
        return {"kind": self.kind, "mime": self.mime, "data": self.data}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MediaItem:
        kind = raw.get("kind")
        raw_mime = raw.get("mime")
        mime: str | None = str(raw_mime).strip().lower() if isinstance(raw_mime, str) and raw_mime.strip() else None
        raw_data = raw.get("data")
        raw_id = raw.get("media_id")
        data = str(raw_data) if isinstance(raw_data, str) and raw_data else None
        media_id = str(raw_id) if isinstance(raw_id, str) and raw_id else None
        if kind == "image":
            if mime == "image/jpg":
                mime = "image/jpeg"
            if mime is not None and mime not in _ALLOWED_IMAGE_MIMES:
                raise ValueError(f"Invalid image MediaItem mime {mime!r}.")
            if mime is None and media_id is None:
                raise ValueError(f"Invalid image MediaItem mime {raw_mime!r}.")
            return cls(kind="image", mime=mime, data=data, media_id=media_id)
        if kind == "audio":
            if mime is not None and mime != "audio/wav":
                raise ValueError(f"Invalid audio MediaItem mime {mime!r}; expected 'audio/wav'.")
            if mime is None and media_id is None:
                raise ValueError(f"Invalid audio MediaItem mime {raw_mime!r}; expected 'audio/wav'.")
            return cls(kind="audio", mime=mime, data=data, media_id=media_id)
        raise ValueError(f"Invalid MediaItem kind {kind!r}; expected 'image' or 'audio'.")


@dataclass(frozen=True)
class Image:
    """Image payload (inline PNG/JPEG/WebP or uploaded ``med_...`` ref) for multimodal chats and ``Datum``s."""

    data: bytes
    mime: ImageMime | None = None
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
    def from_media_id(cls, media_id: str, *, mime: ImageMime | None = None) -> Image:
        if not _MEDIA_ID_RE.match(media_id):
            raise ValueError(f"Invalid media_id {media_id!r}; expected 'med_' + 24 hex chars.")
        resolved_mime: ImageMime | None = None
        if mime is not None:
            resolved_mime = _detect_image_mime(b"", mime)
        return cls(data=b"", mime=resolved_mime, media_id=media_id)

    @classmethod
    def upload(cls, client: Any, source: str | Path | bytes | Image, *, mime: str | None = None) -> Image:
        """Upload an image via ``POST /v1/media`` and return an :class:`Image` referencing its ``med_...`` id."""
        if isinstance(source, Image):
            img = source
        elif isinstance(source, bytes):
            img = cls.from_bytes(source, mime=mime)
        elif isinstance(source, (str, Path)):
            if isinstance(source, str):
                existing_id = _extract_media_id(source)
                if existing_id is not None:
                    resolved = _detect_image_mime(b"", mime) if mime is not None else None
                    return cls.from_media_id(existing_id, mime=resolved)
                if source.startswith("data:"):
                    img = cls.from_data_uri(source)
                else:
                    img = cls.from_file(source, mime=mime)
            else:
                img = cls.from_file(source, mime=mime)
        else:
            raise TypeError(f"Image.upload expects a path, bytes, data URI, or Image; got {type(source).__name__}.")
        if img.media_id is not None:
            return img
        uploaded = client.media.upload(img)
        return cls(data=img.data, mime=img.mime, media_id=str(uploaded.id))

    @property
    def b64(self) -> str:
        if not self.data and self.media_id is not None:
            raise ValueError(
                f"Image(media_id={self.media_id!r}) has no inline bytes; use .media_uri or .to_content_part() instead."
            )
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_uri(self) -> str:
        if not self.data:
            raise ValueError(
                f"Image(media_id={self.media_id!r}) has no inline bytes for data_uri; use .media_uri or .to_content_part() instead."
            )
        assert self.mime is not None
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
    def from_data_uri(cls, uri: str) -> Audio:
        if not uri.startswith("data:"):
            raise ValueError(
                "Remote audio URLs are not supported; load a local .wav file with Audio.from_file(...) or pass a data:audio/wav;base64,... URI."
            )
        match = _AUDIO_DATA_URI_RE.match(uri)
        if not match:
            raise ValueError("Audio data URI must have mime audio/wav and standard base64.")
        raw = base64.b64decode(match.group(1), validate=True)
        return cls.from_bytes(raw)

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
            if isinstance(source, str):
                existing_id = _extract_media_id(source)
                if existing_id is not None:
                    return cls.from_media_id(existing_id)
                if source.startswith("data:"):
                    aud = cls.from_data_uri(source)
                else:
                    aud = cls.from_file(source)
            else:
                aud = cls.from_file(source)
        else:
            raise TypeError(f"Audio.upload expects a path, bytes, data URI, or Audio; got {type(source).__name__}.")
        if aud.media_id is not None:
            return aud
        uploaded = client.media.upload(aud)
        return cls(data=aud.data, media_id=str(uploaded.id))

    @property
    def b64(self) -> str:
        if not self.data and self.media_id is not None:
            raise ValueError(
                f"Audio(media_id={self.media_id!r}) has no inline bytes; use .media_uri or .to_content_part() instead."
            )
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_uri(self) -> str:
        if not self.data:
            raise ValueError(
                f"Audio(media_id={self.media_id!r}) has no inline bytes for data_uri; use .media_uri or .to_content_part() instead."
            )
        return f"data:audio/wav;base64,{self.b64}"

    @property
    def media_uri(self) -> str | None:
        return f"grad://media/{self.media_id}" if self.media_id is not None else None

    def to_content_part(self) -> dict[str, Any]:
        if self.media_id is not None:
            return {"type": "input_audio", "input_audio": {"media_id": self.media_id, "format": "wav"}}
        return {"type": "input_audio", "input_audio": {"data": self.b64, "format": "wav"}}

    def to_media_item(self) -> MediaItem:
        if self.media_id is not None:
            return MediaItem(kind="audio", mime="audio/wav", media_id=self.media_id)
        return MediaItem(kind="audio", mime="audio/wav", data=self.b64)


def image_part(
    source: Any,
    *,
    mime: str | None = None,
    detail: Literal["auto", "low", "high"] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI ``image_url`` content part from a path, bytes, data URI, ``grad://media/...``/``med_...``, :class:`Image`, or :class:`MediaObject`."""
    if isinstance(source, Image):
        return source.to_content_part(detail=detail)
    to_part = getattr(source, "to_content_part", None)
    if callable(to_part) and getattr(source, "id", None) and getattr(source, "kind", None) is not None:
        if getattr(source, "kind", None) != "image":
            raise ValueError(f"image_part expects image media, got kind={getattr(source, 'kind', None)!r}.")
        part: dict[str, Any] = to_part(detail=detail)
        return part
    if isinstance(source, bytes):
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
            resolved = _detect_image_mime(b"", mime) if mime is not None else None
            img = Image.from_media_id(match.group(1), mime=resolved)
        elif _MEDIA_ID_RE.match(source):
            resolved = _detect_image_mime(b"", mime) if mime is not None else None
            img = Image.from_media_id(source, mime=resolved)
        else:
            img = Image.from_file(source, mime=mime)
    else:
        raise TypeError(
            f"image_part expects a file path, bytes, data URI, media id/URI, Image, or MediaObject; got {type(source).__name__}."
        )
    return img.to_content_part(detail=detail)


def audio_part(source: Any, *, format: Literal["wav"] = "wav") -> dict[str, Any]:
    """Build an OpenAI ``input_audio`` WAV content part from a file path, bytes, data URI, ``grad://media/...``/``med_...``, :class:`Audio`, or :class:`MediaObject`."""
    if format.lower() != "wav":
        raise ValueError(f"Unsupported audio format {format!r}; only 'wav' is supported.")
    if isinstance(source, Audio):
        return source.to_content_part()
    to_part = getattr(source, "to_content_part", None)
    if callable(to_part) and getattr(source, "id", None) and getattr(source, "kind", None) is not None:
        if getattr(source, "kind", None) != "audio":
            raise ValueError(f"audio_part expects audio media, got kind={getattr(source, 'kind', None)!r}.")
        part: dict[str, Any] = to_part()
        return part
    if isinstance(source, bytes):
        aud = Audio.from_bytes(source)
    elif isinstance(source, Path):
        aud = Audio.from_file(source)
    elif isinstance(source, str):
        lower = source.lower()
        if lower.startswith(("http://", "https://", "ftp://", "s3://", "file://")):
            raise ValueError(
                "Remote audio URLs are not fetched by the server; pass a local .wav file path, WAV bytes, or Audio."
            )
        if source.startswith("data:"):
            aud = Audio.from_data_uri(source)
        elif source.startswith("grad://media/"):
            match = _GRAD_MEDIA_URI_RE.match(source)
            if not match:
                raise ValueError(f"Invalid grad://media/ URI {source!r}; expected grad://media/med_<24 hex>.")
            aud = Audio.from_media_id(match.group(1))
        elif _MEDIA_ID_RE.match(source):
            aud = Audio.from_media_id(source)
        else:
            aud = Audio.from_file(source)
    else:
        raise TypeError(
            f"audio_part expects a file path, bytes, data URI, media id/URI, Audio, or MediaObject; got {type(source).__name__}."
        )
    return aud.to_content_part()


def coerce_media_item(item: Any) -> MediaItem:
    if isinstance(item, MediaItem):
        return item
    to_item = getattr(item, "to_media_item", None)
    if callable(to_item):
        out = to_item()
        if isinstance(out, MediaItem):
            return out
    if isinstance(item, str):
        mid = _extract_media_id(item)
        if mid is not None:
            return MediaItem(kind="image", mime=None, media_id=mid)
        if item.startswith("data:audio/"):
            return Audio.from_data_uri(item).to_media_item()
        if item.startswith("data:"):
            return Image.from_data_uri(item).to_media_item()
        raise ValueError(
            f"Unsupported media reference {item!r}; expected MediaItem, Image, Audio, MediaObject, data: URI, grad://media/<id>, or med_<24 hex>."
        )
    if isinstance(item, Mapping):
        return MediaItem.from_dict(item)
    raise TypeError(f"Expected MediaItem, Image, Audio, MediaObject, media URI/id, or dict; got {type(item).__name__}.")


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
                            items.append(MediaItem(kind="image", mime=None, media_id=ref_match.group(1)))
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
