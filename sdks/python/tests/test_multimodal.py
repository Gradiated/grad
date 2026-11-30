"""Multimodal helpers (Image, Audio, image_part, audio_part, MediaItem) and Trainer/Rollout/Proxy plumbing."""

from __future__ import annotations

import base64
import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any

from _fakes import Reply, json_reply, make_client, reset

from grad import (
    Audio,
    Datum,
    Image,
    MediaItem,
    Sample,
    SampledPrompt,
    SampleResult,
    TokenSegment,
    Trajectory,
    audio_part,
    extract_media,
    image_part,
)
from grad.media import coerce_media_item, extract_prompt_media
from grad.proxy import SnapshotProxy
from grad.trainers import _datum

PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00"
JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10"
WEBP_BYTES = b"RIFF\x10\x00\x00\x00WEBP"
WAV_BYTES = b"RIFF\x24\x00\x00\x00WAVEfmt "


def _f32(values: list[float]) -> dict[str, str]:
    return {"dtype": "float32", "b64": base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()}


def _i32(values: list[int]) -> dict[str, str]:
    return {"dtype": "int32", "b64": base64.b64encode(struct.pack(f"<{len(values)}i", *values)).decode()}


class MediaHelpersTests(unittest.TestCase):
    def test_image_from_bytes_file_and_data_uri(self) -> None:
        img_png = Image.from_bytes(PNG_BYTES)
        self.assertEqual(img_png.mime, "image/png")
        self.assertTrue(img_png.data_uri.startswith("data:image/png;base64,"))
        self.assertEqual(img_png.to_media_item(), MediaItem(kind="image", mime="image/png", data=img_png.b64))

        img_jpg = Image.from_bytes(JPEG_BYTES)
        self.assertEqual(img_jpg.mime, "image/jpeg")
        part = img_jpg.to_content_part(detail="low")
        self.assertEqual(part["image_url"]["detail"], "low")

        img_webp = Image.from_bytes(WEBP_BYTES)
        self.assertEqual(img_webp.mime, "image/webp")

        from_uri = Image.from_data_uri(f"data:image/jpg;base64,{base64.b64encode(JPEG_BYTES).decode()}")
        self.assertEqual(from_uri.mime, "image/jpeg")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.png"
            p.write_bytes(PNG_BYTES)
            from_file = Image.from_file(p)
            self.assertEqual(from_file.mime, "image/png")
            self.assertEqual(image_part(p), from_file.to_content_part())
            self.assertEqual(image_part(str(p)), from_file.to_content_part())

        self.assertEqual(image_part(img_png), img_png.to_content_part())
        self.assertEqual(image_part(PNG_BYTES), img_png.to_content_part())
        self.assertEqual(image_part(img_png.data_uri), img_png.to_content_part())

    def test_image_rejects_remote_urls_and_bad_bytes(self) -> None:
        for bad in ("https://example.com/a.png", "http://169.254.169.254/latest", "file:///etc/passwd", "data:text/plain;base64,QQ=="):
            with self.assertRaises(ValueError):
                image_part(bad)
            with self.assertRaises(ValueError):
                Image.from_data_uri(bad)
        with self.assertRaises(ValueError):
            Image.from_bytes(b"")
        with self.assertRaises(ValueError):
            Image.from_bytes(b"not-an-image")
        with self.assertRaises(ValueError):
            Image.from_bytes(PNG_BYTES, mime="image/gif")
        with self.assertRaises(FileNotFoundError):
            Image.from_file("/nonexistent/grad-missing.png")

    def test_audio_from_bytes_file_and_rejections(self) -> None:
        aud = Audio.from_bytes(WAV_BYTES)
        self.assertEqual(aud.to_media_item(), MediaItem(kind="audio", mime="audio/wav", data=aud.b64))
        part = aud.to_content_part()
        self.assertEqual(part["type"], "input_audio")
        self.assertEqual(part["input_audio"]["format"], "wav")
        self.assertEqual(audio_part(aud), part)
        self.assertEqual(audio_part(WAV_BYTES), part)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.wav"
            p.write_bytes(WAV_BYTES)
            self.assertEqual(Audio.from_file(p).data, aud.data)
            self.assertEqual(audio_part(p), part)
            self.assertEqual(audio_part(str(p)), part)

        for bad in ("https://example.com/a.wav", "file:///tmp/a.wav"):
            with self.assertRaises(ValueError):
                audio_part(bad)
        with self.assertRaises(ValueError):
            Audio.from_bytes(b"ID3mp3")
        with self.assertRaises(ValueError):
            audio_part(WAV_BYTES, format="mp3")  # type: ignore[arg-type]

    def test_extract_media_and_coerce(self) -> None:
        img = image_part(PNG_BYTES)
        aud = audio_part(WAV_BYTES)
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}, img, aud]},
        ]
        items = extract_media(msgs)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].kind, "image")
        self.assertEqual(items[0].mime, "image/png")
        self.assertEqual(items[1].kind, "audio")
        self.assertEqual(items[1].mime, "audio/wav")

        self.assertEqual(coerce_media_item(items[0]), items[0])
        self.assertEqual(coerce_media_item(items[0].to_dict()), items[0])
        self.assertEqual(coerce_media_item(Image.from_bytes(PNG_BYTES)), items[0])
        self.assertEqual(coerce_media_item(Audio.from_bytes(WAV_BYTES)), items[1])
        with self.assertRaises(ValueError):
            coerce_media_item({"kind": "video", "mime": "video/mp4", "data": "AA=="})

        self.assertEqual(extract_prompt_media({"messages": msgs}), items)
        self.assertEqual(extract_prompt_media({"continue": {"tokens": [1], "messages": msgs}}), items)
        self.assertEqual(extract_prompt_media({"tokens": [1], "media": [items[0]]}), [items[0]])
        self.assertEqual(extract_prompt_media([1, 2, 3]), [])


class MultimodalTrainerPlumbingTests(unittest.TestCase):
    def setUp(self) -> None:
        reset()

    def test_datum_from_sample_and_from_trajectory_carry_media(self) -> None:
        item = Image.from_bytes(PNG_BYTES).to_media_item()
        sample = Sample(tokens=[3, 4], logprobs=[-0.1, -0.2], text="cat", finish_reason="stop")
        prompt = SampledPrompt(prompt_tokens=[1, 2], samples=[sample], media=[item])

        datum = Datum.from_sample(prompt, sample)
        self.assertEqual(datum.tokens, [1, 2, 3, 4])
        self.assertEqual(datum.weights, [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(datum.media, [item])
        wire = _datum(datum)
        self.assertEqual(wire["media"], [item.to_dict()])

        seg = TokenSegment(
            tokens=[1, 2, 3, 4],
            weights=[0.0, 0.0, 1.0, 1.0],
            sampling_logprobs=[0.0, 0.0, -0.1, -0.2],
            turn_ids=[-1, -1, 0, 0],
            media=[item],
        )
        traj = Trajectory(messages=[], segments=[seg])
        datums = Datum.from_trajectory(traj, advantage=1.5)
        self.assertEqual(len(datums), 1)
        self.assertEqual(datums[0].media, [item])
        self.assertEqual(datums[0].advantages, [0.0, 0.0, 1.5, 1.5])

    def test_trainer_render_sample_and_snapshot_sample_propagate_media(self) -> None:
        img = image_part(PNG_BYTES)
        want_item = Image.from_bytes(PNG_BYTES).to_media_item()
        captured: dict[str, Any] = {}
        tid = "trn_0123456789abcdef01234567"

        def handler(sent: Any) -> Reply:
            body = json.loads(sent.body.decode()) if sent.body else {}
            if sent.path == "/v1/trainers" and sent.method == "POST":
                return json_reply(
                    {
                        "id": tid,
                        "name": "mm",
                        "model": "qwen/qwen3.5-2b",
                        "modalities": ["text", "image"],
                        "adapter": {"kind": "lora", "rank": 8, "alpha": 16},
                        "status": "ready",
                        "step": 0,
                        "next_seq": 1,
                        "pending_ops": 0,
                        "usage": {"tokens": 0, "cost_usd": 0},
                        "max_cost_usd": 5,
                        "reserved_cost_usd": 0,
                        "price_per_million_tokens": 0.5,
                        "idle_timeout_s": 300,
                        "max_seq_len": 8192,
                        "last_checkpoint": None,
                        "created_at": "2026-11-29T12:00:00.000Z",
                    },
                    status=202,
                )
            if sent.path == f"/v1/trainers/{tid}/render":
                captured["render"] = body
                return json_reply(
                    {
                        "id": "op_1",
                        "seq": 1,
                        "type": "render",
                        "status": "done",
                        "result": {
                            "type": "render",
                            "data": [
                                {
                                    "tokens": _i32([1, 2, 3]),
                                    "weights": _f32([0.0, 0.0, 1.0]),
                                    "truncated": False,
                                    "media": [want_item.to_dict()],
                                }
                            ],
                        },
                    },
                    status=202,
                )
            if sent.path == f"/v1/trainers/{tid}/sample":
                captured["sample"] = body
                return json_reply(
                    {
                        "id": "op_2",
                        "seq": 2,
                        "type": "sample",
                        "status": "done",
                        "result": {
                            "type": "sample",
                            "results": [
                                {
                                    "prompt_tokens": _i32([1, 2]),
                                    "reset": False,
                                    "samples": [
                                        {
                                            "tokens": _i32([3, 4]),
                                            "logprobs": _f32([-0.1, -0.2]),
                                            "text": "cat",
                                            "finish_reason": "stop",
                                        }
                                    ],
                                }
                            ],
                        },
                    },
                    status=202,
                )
            if sent.path == f"/v1/trainers/{tid}/forward_backward":
                captured["fb"] = body
                return json_reply(
                    {
                        "id": "op_3",
                        "seq": 3,
                        "type": "forward_backward",
                        "status": "done",
                        "result": {"type": "forward_backward", "loss": 0.5, "loss_sum": 1.0, "weight_sum": 2.0, "metrics": {}},
                    },
                    status=202,
                )
            if sent.path == f"/v1/trainers/{tid}/snapshot":
                return json_reply(
                    {"id": "op_4", "seq": 4, "type": "snapshot", "status": "done", "result": {"type": "snapshot", "snapshot": {"seq": 4, "step": 0}}},
                    status=202,
                )
            if sent.path == f"/v1/trainers/{tid}/snapshots/4/sample":
                captured["lane_sample"] = body
                return json_reply(
                    {
                        "id": "op_lane_1",
                        "seq": None,
                        "type": "sample",
                        "status": "done",
                        "result": {
                            "type": "sample",
                            "results": [
                                {
                                    "prompt_tokens": _i32([10, 11]),
                                    "reset": False,
                                    "samples": [
                                        {
                                            "tokens": _i32([12]),
                                            "logprobs": _f32([-0.2]),
                                            "text": "ok",
                                            "finish_reason": "stop",
                                        }
                                    ],
                                }
                            ],
                        },
                    },
                    status=202,
                )
            raise AssertionError(f"unexpected {sent.method} {sent.path}")

        client, _sender, _clock = make_client(handler=handler)
        trainer = client.trainers.create(model="qwen/qwen3.5-2b", max_cost_usd=5.0)
        self.assertEqual(trainer.modalities, ["text", "image"])

        rendered = trainer.render([{"messages": [{"role": "user", "content": [img]}, {"role": "assistant", "content": "cat"}]}]).result()
        self.assertEqual(rendered.data[0].media, [want_item])

        sampled = trainer.sample([{"messages": [{"role": "user", "content": [img]}]}], max_tokens=16).result()
        self.assertEqual(sampled.results[0].media, [want_item])

        datum = Datum.from_sample(sampled.results[0], sampled.results[0].samples[0])
        trainer.forward_backward([datum]).result()
        self.assertEqual(captured["fb"]["data"][0]["media"], [want_item.to_dict()])

        snap = trainer.snapshot()
        lane = snap.sample([{"tokens": [10, 11], "media": [want_item]}], max_tokens=8).result()
        self.assertEqual(lane.results[0].media, [want_item])
        self.assertEqual(captured["lane_sample"]["prompts"][0]["media"], [want_item.to_dict()])

    def test_snapshot_proxy_preserves_multimodal_content_and_segment_media(self) -> None:
        img = image_part(PNG_BYTES)
        want_item = Image.from_bytes(PNG_BYTES).to_media_item()

        class FakeFuture:
            def __init__(self, value: Any) -> None:
                self._value = value
                self.op = {"usage": {"cost_usd": 0.001}}

            def result(self, timeout: float | None = None) -> Any:
                return self._value

        class FakeSnapshot:
            def __init__(self) -> None:
                self.trainer = type("T", (), {"id": "trn_1", "model": "qwen/qwen3.5-2b"})()
                self.seq = 1
                self.seen_prompts: list[Any] = []

            def info(self) -> dict[str, Any]:
                return {"label": "trn_1@0", "trainer_id": "trn_1", "snapshot_seq": self.seq, "step": 0}

            def sample(self, prompts: Any, **kwargs: Any) -> FakeFuture:
                self.seen_prompts.append(prompts)
                sample = Sample(
                    tokens=[3, 4],
                    logprobs=[-0.1, -0.2],
                    text="a cat",
                    finish_reason="stop",
                    message={"role": "assistant", "content": "a cat"},
                    parsed=True,
                )
                return FakeFuture(SampleResult(results=[SampledPrompt(prompt_tokens=[1, 2], samples=[sample], media=[want_item])]))

        snap = FakeSnapshot()
        proxy = SnapshotProxy(snap)  # type: ignore[arg-type]
        try:
            import httpx

            resp = httpx.post(
                f"{proxy.openai_url}/chat/completions",
                json={
                    "model": "qwen/qwen3.5-2b",
                    "messages": [{"role": "user", "content": [img, {"type": "text", "text": "describe"}]}],
                },
            )
            self.assertEqual(resp.status_code, 200)
            traj = proxy.trajectories()[0]
            self.assertEqual(len(traj.segments), 1)
            self.assertEqual(traj.segments[0].media, [want_item])
            prompt = snap.seen_prompts[0]
            msg_list = prompt[0]["messages"] if isinstance(prompt, list) else prompt["messages"]
            self.assertIsInstance(msg_list[0]["content"], list)
        finally:
            proxy.close()

    def test_rl_kl_and_recompute_logprobs_preserve_media(self) -> None:
        import grad
        from grad.trainers import ForwardResult

        want_item = Image.from_bytes(PNG_BYTES).to_media_item()

        def make_traj(reward: float) -> Trajectory:
            seg = TokenSegment()
            seg.add([1, 2])
            seg.add([3, 4], turn=0, logprobs=[-0.5, -0.4])
            seg.media = [want_item]
            return Trajectory(
                messages=[{"role": "user", "content": [image_part(PNG_BYTES)]}, {"role": "assistant", "content": "ok"}],
                segments=[seg],
                reward=reward,
                finish_reason="done",
                sampling={"temperature": 1.0, "top_p": 1.0},
                policy={"trainer_id": "trn_mm", "snapshot_seq": 1},
                turns=1,
                rollout_id=f"ro_{reward}",
            )

        class _Resolved:
            def __init__(self, v: Any) -> None:
                self._v = v

            def result(self) -> Any:
                return self._v

        class _FakeTrainer:
            id = "trn_mm"

            def __init__(self) -> None:
                self.seen_media: list[Any] = []

            def forward(self, data: Any, weights: Any = "current", *, temperature: float | None = None) -> _Resolved:
                self.seen_media.append([d.media for d in data])
                return _Resolved(ForwardResult(logprobs=[[0.0, 0.0, -0.3, -0.2] for _ in data]))

        ft: Any = _FakeTrainer()
        batch = grad.with_advantages([[make_traj(1.0), make_traj(0.0)]], kl=grad.KL(ft, coef=0.1, weights="base"))
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0].media, [want_item])
        self.assertEqual(batch[1].media, [want_item])
        self.assertEqual(ft.seen_media[0], [[want_item], [want_item]])

        recomputed = grad.recompute_logprobs(ft, batch, weights="current")
        self.assertEqual(recomputed[0].media, [want_item])
        self.assertEqual(recomputed[1].media, [want_item])


if __name__ == "__main__":
    unittest.main()
