"""Tests for Phase 11 Wave 1B Python SDK: streaming sample_stream + live SnapshotProxy SSE,
content-addressed media uploads (client.media, Image.upload, Audio.upload), and hot-swap weights."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

import _fakes  # noqa: F401
from _fakes import Reply, Sent, json_reply, make_client
from test_trainers import TID, f32, i32, trainer_json

import grad
from grad import (
    Artifact,
    Audio,
    Checkpoint,
    Image,
    MediaItem,
    SampleDelta,
    SampleStream,
    TrainerOpError,
)
from grad.media import extract_media, image_part
from grad.trainers import Future, Sample, SampledPrompt, SampleResult

TINY_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
    "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082"
)


def _tiny_wav() -> bytes:
    sr = 16000
    n = 1600
    pcm = b"\x00\x00" * n
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    return b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(pcm)) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm


TINY_WAV = _tiny_wav()


def _sse_reply(frames: list[tuple[str | None, str | None, Any]]) -> Reply:
    lines: list[str] = []
    for fid, ev, data in frames:
        if fid is not None:
            lines.append(f"id: {fid}")
        if ev is not None:
            lines.append(f"event: {ev}")
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")
    return Reply(
        200,
        headers={"content-type": "text/event-stream"},
        chunks=[("\n".join(lines) + "\n").encode("utf-8")],
    )


class MediaUploadTests(unittest.TestCase):
    def test_upload_get_and_content_parts(self) -> None:
        media_id_img = "med_" + "a" * 24
        media_id_wav = "med_" + "b" * 24
        seen: list[Sent] = []

        def handler(req: Sent) -> Any:
            seen.append(req)
            if req.method == "POST" and req.path == "/v1/media":
                ctype = req.headers.get("content-type", "")
                if ctype.startswith("application/json"):
                    body = req.json
                    kind, mime, sz = body["kind"], body["mime"], 123
                else:
                    mime = ctype.split(";", 1)[0].strip()
                    kind = "audio" if mime.startswith("audio/") else "image"
                    sz = len(req.body)
                mid = media_id_wav if kind == "audio" else media_id_img
                return json_reply(
                    {
                        "id": mid,
                        "kind": kind,
                        "mime": mime,
                        "size_bytes": sz,
                        "sha256": "0" * 64,
                        "created_at": "2026-01-01T00:00:00Z",
                    },
                    status=201,
                )
            if req.method == "GET" and req.path == f"/v1/media/{media_id_img}":
                return json_reply(
                    {
                        "id": media_id_img,
                        "kind": "image",
                        "mime": "image/png",
                        "size_bytes": 123,
                        "sha256": "0" * 64,
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                )
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client, _, _ = make_client(handler=handler)
        try:
            img = Image.upload(client, TINY_PNG)
            self.assertEqual(img.media_id, media_id_img)
            self.assertEqual(img.to_content_part(), {"type": "image_url", "image_url": {"url": f"grad://media/{media_id_img}"}})
            self.assertEqual(img.to_media_item().to_dict(), {"kind": "image", "mime": "image/png", "media_id": media_id_img})

            with tempfile.TemporaryDirectory() as td:
                wav_path = Path(td) / "clip.wav"
                wav_path.write_bytes(TINY_WAV)
                aud = Audio.upload(client, wav_path)
            self.assertEqual(aud.media_id, media_id_wav)
            self.assertEqual(aud.to_content_part(), {"type": "input_audio", "input_audio": {"media_id": media_id_wav, "format": "wav"}})
            self.assertEqual(aud.to_media_item().to_dict(), {"kind": "audio", "mime": "audio/wav", "media_id": media_id_wav})

            meta = client.media.get(media_id_img)
            self.assertEqual(meta.id, media_id_img)
            self.assertEqual(meta.uri, f"grad://media/{media_id_img}")

            # Raw bytes + path upload directly via client.media.upload
            obj_bytes = client.media.upload(TINY_PNG)
            self.assertEqual(obj_bytes.id, media_id_img)
            obj_wav = client.media.upload(TINY_WAV)
            self.assertEqual(obj_wav.id, media_id_wav)

            # extract_media & image_part understand grad://media/ and input_audio.media_id
            part = image_part(f"grad://media/{media_id_img}")
            self.assertEqual(part["image_url"]["url"], f"grad://media/{media_id_img}")
            extracted = extract_media(
                [
                    {
                        "role": "user",
                        "content": [img.to_content_part(), aud.to_content_part()],
                    }
                ]
            )
            self.assertEqual([m.media_id for m in extracted], [media_id_img, media_id_wav])

            with self.assertRaises(ValueError):
                MediaItem(kind="image", mime="image/png", data="AAAA", media_id=media_id_img)
        finally:
            client.close()


class SampleStreamAndHotSwapTests(unittest.TestCase):
    def test_sample_stream_and_hotswap_weights(self) -> None:
        sent_bodies: list[dict[str, Any]] = []
        op_id = "op_stream123"
        final_op = {
            "id": op_id,
            "seq": 1,
            "type": "sample",
            "status": "done",
            "result": {
                "results": [
                    {
                        "prompt_tokens": i32([1, 2]),
                        "reset": False,
                        "samples": [
                            {
                                "tokens": i32([10, 11, 12]),
                                "logprobs": f32([-0.1, -0.2, -0.05]),
                                "text": "Hello",
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Hello"},
                                "parsed": True,
                            }
                        ],
                    }
                ]
            },
            "result_url": None,
            "error": None,
            "usage": {"tokens": 5, "cost_usd": 0.001},
        }

        def handler(req: Sent) -> Any:
            if req.method == "POST" and req.path == "/v1/trainers":
                return json_reply({**trainer_json(), "mode": "sample"}, status=202)
            if req.method == "POST" and req.path == f"/v1/trainers/{TID}/sample":
                body = req.json
                sent_bodies.append(body)
                if body.get("stream"):
                    return json_reply({"id": op_id, "seq": body["seq"], "type": "sample", "status": "queued"}, status=202)
                return json_reply({**final_op, "seq": body["seq"]}, status=202)
            if req.method == "GET" and req.path == f"/v1/trainers/{TID}/ops/{op_id}/stream":
                return _sse_reply(
                    [
                        ("1", "delta", {"index": 0, "delta_tokens": [10, 11], "delta_text": "Hel", "delta_logprobs": [-0.1, -0.2]}),
                        ("2", "delta", {"index": 0, "delta_tokens": [12], "delta_text": "lo", "delta_logprobs": [-0.05], "done": True}),
                        (None, "done", final_op),
                    ]
                )
            if req.method == "POST" and req.path == f"/v1/trainers/{TID}/close":
                return json_reply({**trainer_json(), "status": "closed"})
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client, _, _ = make_client(handler=handler)
        try:
            sampler = client.open_sampler(model="test/tiny-qwen3", max_cost_usd=5.0)
            # 1. Streaming sample_stream + hot-swap checkpoint object
            ckpt = Checkpoint.from_api({"id": "ckpt_abc123", "run_id": None})
            deltas: list[SampleDelta] = []
            with sampler.sample_stream([1, 2], max_tokens=8, weights=ckpt) as stream:
                self.assertIsInstance(stream, SampleStream)
                for d in stream:
                    deltas.append(d)
                res = stream.result()
            self.assertEqual("".join(d.text for d in deltas), "Hello")
            self.assertEqual([t for d in deltas for t in d.tokens], [10, 11, 12])
            self.assertEqual(res.results[0].samples[0].text, "Hello")
            self.assertEqual(sent_bodies[0]["weights"], "checkpoint:ckpt_abc123")
            self.assertTrue(sent_bodies[0]["stream"])

            # 2. Hot-swap Artifact object & "base" string + sample_stream thinking= forwarding
            art = Artifact.from_api({"id": "art_xyz789", "name": "a", "version": 1})
            sampler.sample([1, 2], max_tokens=4, weights=art).result()
            sampler.sample([1, 2], max_tokens=4, weights="base").result()
            self.assertEqual(sent_bodies[1]["weights"], "artifact:art_xyz789")
            self.assertEqual(sent_bodies[2]["weights"], "base")
            with sampler.sample_stream(
                [{"role": "user", "content": "hi"}], max_tokens=4, thinking="off"
            ) as stream_chat:
                list(stream_chat)
            self.assertEqual(sent_bodies[3]["prompts"][0]["thinking"], "off")
            self.assertTrue(sent_bodies[3]["stream"])
        finally:
            client.close()

    def test_sample_stream_error_event_raises_trainer_op_error(self) -> None:
        op_id = "op_err1"

        def handler(req: Sent) -> Any:
            if req.method == "POST" and req.path == "/v1/trainers":
                return json_reply(trainer_json(), status=202)
            if req.method == "POST" and req.path == f"/v1/trainers/{TID}/sample":
                return json_reply({"id": op_id, "seq": 1, "type": "sample", "status": "queued"}, status=202)
            if req.method == "GET" and req.path == f"/v1/trainers/{TID}/ops/{op_id}/stream":
                return _sse_reply(
                    [
                        (
                            None,
                            "error",
                            {
                                "id": op_id,
                                "seq": 1,
                                "type": "sample",
                                "status": "failed",
                                "error": {"code": "op_failed", "message": "gpu boom"},
                            },
                        )
                    ]
                )
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client, _, _ = make_client(handler=handler)
        try:
            tr = client.trainers.create("test/tiny-qwen3", max_cost_usd=5.0)
            with self.assertRaises(TrainerOpError):
                list(tr.sample_stream([1, 2], max_tokens=4))
        finally:
            client.close()


class StreamAndMediaRegressionTests(unittest.TestCase):
    def test_p11_r1_valkey_stream_id_reconnect_and_flat_error_and_upload_idempotency(self) -> None:
        # 1. Valkey Stream ID reconnect sends exact Last-Event-ID and deduplicates replayed entries
        op_id = "op_valkey1"
        last_event_ids: list[str | None] = []
        stream_calls = {"n": 0}
        outages = iter([True, False, True, False])
        final_op = {
            "id": op_id,
            "seq": 1,
            "type": "sample",
            "status": "done",
            "result": {
                "results": [
                    {
                        "prompt_tokens": i32([1, 2]),
                        "reset": False,
                        "samples": [
                            {
                                "tokens": i32([10, 11]),
                                "logprobs": f32([-0.1, -0.2]),
                                "text": "Hello",
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Hello"},
                                "parsed": True,
                            }
                        ],
                    }
                ]
            },
            "result_url": None,
            "error": None,
            "usage": {"tokens": 4, "cost_usd": 0.001},
        }

        def handler(req: Sent) -> Any:
            if req.method == "POST" and req.path == "/v1/trainers":
                return json_reply(trainer_json(), status=202)
            if req.method == "POST" and req.path == f"/v1/trainers/{TID}/sample":
                return json_reply({"id": op_id, "seq": req.json["seq"], "type": "sample", "status": "queued"}, status=202)
            if req.method == "GET" and req.path == f"/v1/trainers/{TID}/ops/{op_id}/stream":
                if next(outages):
                    raise grad.LoginUnavailable("temporary outage")
                last_event_ids.append(req.headers.get("last-event-id"))
                stream_calls["n"] += 1
                if stream_calls["n"] == 1:
                    # Drops after first Valkey stream ID without sending done
                    return _sse_reply(
                        [("1732971234567-0", "delta", {"index": 0, "delta_tokens": [10], "delta_text": "Hel", "delta_logprobs": [-0.1]})]
                    )
                # Replays 1732971234567-0 (must be deduped) + sends 1732971234567-1 + done
                return _sse_reply(
                    [
                        ("1732971234567-0", "delta", {"index": 0, "delta_tokens": [10], "delta_text": "Hel", "delta_logprobs": [-0.1]}),
                        ("1732971234567-1", "delta", {"index": 0, "delta_tokens": [11], "delta_text": "lo", "delta_logprobs": [-0.2], "done": True}),
                        (None, "done", final_op),
                    ]
                )
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client, _, _ = make_client(handler=handler)
        try:
            tr = client.trainers.create("test/tiny-qwen3", max_cost_usd=5.0)
            with tr.sample_stream([1, 2], max_tokens=8) as stream:
                deltas = list(stream)
                out = stream.result()
            self.assertEqual(last_event_ids, [None, "1732971234567-0"])
            self.assertEqual([d.text for d in deltas], ["Hel", "lo"])
            self.assertEqual(out.results[0].samples[0].text, "Hello")
        finally:
            client.close()

        # 2. Flat server `event: error` payload (`{"code", "message"}`) raises TrainerOpError with real code
        err_op_id = "op_flat_err"

        def err_handler(req: Sent) -> Any:
            if req.method == "POST" and req.path == "/v1/trainers":
                return json_reply(trainer_json(), status=202)
            if req.method == "POST" and req.path == f"/v1/trainers/{TID}/sample":
                return json_reply({"id": err_op_id, "seq": 1, "type": "sample", "status": "queued"}, status=202)
            if req.method == "GET" and req.path == f"/v1/trainers/{TID}/ops/{err_op_id}/stream":
                return _sse_reply([(None, "error", {"code": "datum_too_long", "message": "prompt exceeds 32768"})])
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client_err, _, _ = make_client(handler=err_handler)
        try:
            tr_err = client_err.trainers.create("test/tiny-qwen3", max_cost_usd=5.0)
            with self.assertRaises(TrainerOpError) as ctx:
                list(tr_err.sample_stream([1, 2], max_tokens=4))
            self.assertEqual(ctx.exception.code, "datum_too_long")
            self.assertIn("prompt exceeds 32768", str(ctx.exception))
        finally:
            client_err.close()

        # 3. Image.upload / Audio.upload short-circuit on already-uploaded objects (zero duplicate POSTs)
        upload_posts = {"n": 0}

        def media_handler(req: Sent) -> Any:
            if req.method == "POST" and req.path == "/v1/media":
                upload_posts["n"] += 1
                ctype = req.headers.get("content-type", "")
                if ctype.startswith("application/json"):
                    kind, mime = req.json["kind"], req.json["mime"]
                else:
                    mime = ctype.split(";", 1)[0].strip()
                    kind = "audio" if mime.startswith("audio/") else "image"
                mid = "med_" + ("a" if kind == "image" else "b") * 24
                return json_reply({"id": mid, "kind": kind, "mime": mime, "size_bytes": len(req.body), "sha256": "0" * 64}, status=201)
            raise AssertionError(f"Unexpected {req.method} {req.path}")

        client_m, _, _ = make_client(handler=media_handler)
        try:
            img = Image.upload(client_m, TINY_PNG)
            img2 = Image.upload(client_m, img)
            aud = Audio.upload(client_m, TINY_WAV)
            aud2 = Audio.upload(client_m, aud)
            self.assertIs(img2, img)
            self.assertIs(aud2, aud)
            self.assertEqual(upload_posts["n"], 2)
        finally:
            client_m.close()


if __name__ == "__main__":
    unittest.main()
