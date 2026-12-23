"""Comprehensive CPU tests for multimodal Vision + Audio support across grad_trainer."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from helpers import TempDirCase, TorchCase, run_recipe
from PIL import Image as PILImage

from grad_trainer import multimodal as mm
from grad_trainer import templates
from grad_trainer.errors import RecipeDataError
from grad_trainer.losses import Datum
from grad_trainer.models import BUILTIN_MODELS, _modalities_from_config, resolve_model

FIXTURES = Path(__file__).parent / "fixtures" / "tiny_configs"


def _make_img_bytes(width: int = 28, height: int = 28, color: tuple[int, int, int] = (200, 40, 20), mode: str = "RGB", fmt: str = "PNG") -> bytes:
    img = PILImage.new(mode, (width, height), color if mode == "RGB" else (*color, 255))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_img_b64(**kwargs: Any) -> str:
    return base64.b64encode(_make_img_bytes(**kwargs)).decode("ascii")


def _make_wav_bytes(
    *,
    sample_rate: int = 16000,
    duration_s: float = 0.25,
    channels: int = 1,
    bits_per_sample: int = 16,
    audio_format: int = 1,
    freq_hz: float = 440.0,
    extensible: bool = False,
    extra_junk: bool = False,
) -> bytes:
    n_frames = int(round(sample_rate * duration_s))
    t = np.arange(n_frames, dtype=np.float64) / sample_rate
    sig = 0.5 * np.sin(2.0 * math.pi * freq_hz * t)
    stereo = np.stack([sig, sig * 0.5], axis=1).reshape(-1) if channels == 2 else sig

    if audio_format == 3 and bits_per_sample == 32:
        data_bytes = stereo.astype("<f4").tobytes()
    elif bits_per_sample == 8:
        data_bytes = np.clip((stereo * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes()
    elif bits_per_sample == 16:
        data_bytes = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2").tobytes()
    elif bits_per_sample == 24:
        ints = np.clip(stereo * 8388607.0, -8388608, 8388607).astype(np.int32)
        raw = bytearray()
        for v in ints:
            raw.extend(int(v).to_bytes(4, "little", signed=True)[:3])
        data_bytes = bytes(raw)
    elif bits_per_sample == 32:
        data_bytes = np.clip(stereo * 2147483647.0, -2147483648, 2147483647).astype("<i4").tobytes()
    else:
        raise ValueError(f"unsupported test wav format {audio_format}/{bits_per_sample}")

    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    if extensible:
        sub_guid = struct.pack("<H", audio_format) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt_body = struct.pack(
            "<HHIIHHHHI",
            0xFFFE,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            22,
            bits_per_sample,
            0,
        ) + sub_guid
    else:
        fmt_body = struct.pack("<HHIIHH", audio_format, channels, sample_rate, byte_rate, block_align, bits_per_sample)

    chunks = [b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body]
    if extra_junk:
        junk = b"abc"
        chunks.append(b"JUNK" + struct.pack("<I", len(junk)) + junk + b"\x00")
    chunks.append(b"data" + struct.pack("<I", len(data_bytes)) + data_bytes)
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _make_wav_b64(**kwargs: Any) -> str:
    return base64.b64encode(_make_wav_bytes(**kwargs)).decode("ascii")


def _build_tiny_vlm_dir(root: Path, family: str) -> Path:
    """Create a tiny offline Qwen3.5 (vision) or Gemma4-E (vision+audio) model directory."""
    import torch
    from tokenizers import Tokenizer, decoders, models as tok_models, pre_tokenizers, trainers
    from transformers import (
        Gemma4AudioFeatureExtractor,
        Gemma4Config,
        Gemma4ForConditionalGeneration,
        Gemma4ImageProcessorPil,
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessorPil,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
    )

    torch.manual_seed(0)
    out = root / family
    out.mkdir(parents=True, exist_ok=True)
    corpus = [
        "user assistant model system Describe this image hear see cat dog chime hello world red blue tone next turn answer",
        "The red square image and chime audio tone are clear.",
    ] * 4

    def _make_bpe(specials: list[str], *, bos: str | None = None, eos: str, pad: str) -> PreTrainedTokenizerFast:
        tok = Tokenizer(tok_models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=384,
            special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(corpus, trainer)
        kwargs: dict[str, Any] = {"tokenizer_object": tok, "eos_token": eos, "pad_token": pad}
        if bos is not None:
            kwargs["bos_token"] = bos
        fast = PreTrainedTokenizerFast(**kwargs)
        fast.add_special_tokens({"additional_special_tokens": specials})
        return fast

    if family == "qwen3_5":
        cfg_dict = json.loads((FIXTURES / "qwen3_5.json").read_text())
        specials = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ]
        hf_tok = _make_bpe(specials, eos="<|im_end|>", pad="<|endoftext|>")
        cfg_dict["text_config"]["vocab_size"] = len(hf_tok)
        cfg_dict["vision_start_token_id"] = int(hf_tok.convert_tokens_to_ids("<|vision_start|>"))
        cfg_dict["vision_end_token_id"] = int(hf_tok.convert_tokens_to_ids("<|vision_end|>"))
        cfg_dict["image_token_id"] = int(hf_tok.convert_tokens_to_ids("<|image_pad|>"))
        cfg_dict["video_token_id"] = int(hf_tok.convert_tokens_to_ids("<|video_pad|>"))
        cfg = Qwen3_5Config(**cfg_dict)
        model = Qwen3_5ForConditionalGeneration(cfg)
        model.save_pretrained(out)
        hf_tok.save_pretrained(out)
        img_proc = Qwen2VLImageProcessorPil(patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=28 * 28, max_pixels=64 * 64)
        img_proc.save_pretrained(out)
        return out

    if family == "gemma4_e":
        cfg_dict = json.loads((FIXTURES / "gemma4_e.json").read_text())
        specials = [
            "<pad>",
            "<eos>",
            "<bos>",
            "<|turn>",
            "<turn|>",
            "<|image>",
            "<image|>",
            "<|image|>",
            "<|audio>",
            "<audio|>",
            "<|audio|>",
            "<|video|>",
            "<|thought>",
            "<thought|>",
        ]
        hf_tok = _make_bpe(specials, bos="<bos>", eos="<eos>", pad="<pad>")
        cfg_dict["text_config"]["vocab_size"] = len(hf_tok)
        cfg_dict["pad_token_id"] = int(hf_tok.convert_tokens_to_ids("<pad>"))
        cfg_dict["eos_token_id"] = int(hf_tok.convert_tokens_to_ids("<eos>"))
        cfg_dict["bos_token_id"] = int(hf_tok.convert_tokens_to_ids("<bos>"))
        cfg_dict["boi_token_id"] = int(hf_tok.convert_tokens_to_ids("<|image>"))
        cfg_dict["eoi_token_id"] = int(hf_tok.convert_tokens_to_ids("<image|>"))
        cfg_dict["image_token_id"] = int(hf_tok.convert_tokens_to_ids("<|image|>"))
        cfg_dict["boa_token_id"] = int(hf_tok.convert_tokens_to_ids("<|audio>"))
        cfg_dict["eoa_token_id"] = int(hf_tok.convert_tokens_to_ids("<audio|>"))
        cfg_dict["audio_token_id"] = int(hf_tok.convert_tokens_to_ids("<|audio|>"))
        cfg_dict["video_token_id"] = int(hf_tok.convert_tokens_to_ids("<|video|>"))
        cfg = Gemma4Config(**cfg_dict)
        model = Gemma4ForConditionalGeneration(cfg)
        model.save_pretrained(out)
        hf_tok.save_pretrained(out)
        img_proc = Gemma4ImageProcessorPil(patch_size=16, pooling_kernel_size=3, max_soft_tokens=70)
        aud_proc = Gemma4AudioFeatureExtractor(feature_size=128, sampling_rate=16000)
        img_dict = json.loads(img_proc.to_json_string())
        aud_dict = json.loads(aud_proc.to_json_string())
        (out / "processor_config.json").write_text(
            json.dumps(
                {
                    "processor_class": "Gemma4Processor",
                    "image_processor": img_dict,
                    "audio_processor": aud_dict,
                    "feature_extractor": aud_dict,
                },
                indent=2,
            )
        )
        return out

    raise ValueError(f"unknown family {family}")


class MultimodalUnitTests(TempDirCase):
    def test_catalog_and_config_modalities(self) -> None:
        self.assertEqual(BUILTIN_MODELS["gradiated/linden-1"].modalities, ("text",))
        self.assertEqual(BUILTIN_MODELS["qwen/qwen3.5-2b"].modalities, ("text", "image"))
        self.assertEqual(BUILTIN_MODELS["qwen/qwen3.8-27b"].modalities, ("text", "image"))

        d_v = self.tmpdir()
        (d_v / "config.json").write_text(json.dumps({"vision_config": {}}))
        self.assertEqual(_modalities_from_config(d_v, ("text",)), ("text", "image"))

        d_va = self.tmpdir()
        (d_va / "config.json").write_text(json.dumps({"vision_config": {}, "audio_config": {}}))
        self.assertEqual(_modalities_from_config(d_va, ("text",)), ("text", "image", "audio"))

        d_t = self.tmpdir()
        (d_t / "config.json").write_text(json.dumps({}))
        self.assertEqual(_modalities_from_config(d_t, ("text",)), ("text",))

    def test_decode_image_formats_and_safety_guards(self) -> None:
        for fmt, mime in [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")]:
            raw = _make_img_bytes(32, 32, fmt=fmt)
            img = mm.decode_image(mm.MediaItem(kind="image", mime=mime, raw_bytes=raw))
            self.assertEqual(img.mode, "RGB")
            self.assertEqual(img.size, (32, 32))

        # RGBA -> RGB conversion
        rgba = _make_img_bytes(24, 24, mode="RGBA", fmt="PNG")
        self.assertEqual(mm.decode_image(mm.MediaItem(kind="image", mime="image/png", raw_bytes=rgba)).mode, "RGB")

        # EXIF orientation 6 (90 deg rotation) swaps width/height via exif_transpose
        exif = PILImage.Exif()
        exif[274] = 6
        buf = io.BytesIO()
        PILImage.new("RGB", (32, 16), (10, 20, 30)).save(buf, format="JPEG", exif=exif)
        rot_img = mm.decode_image(mm.MediaItem(kind="image", mime="image/jpeg", raw_bytes=buf.getvalue()))
        self.assertEqual(rot_img.size, (16, 32))

        # Reject invalid kind / corrupt bytes / aspect ratio / max dim / GIF / >5MiB
        with self.assertRaises(RecipeDataError):
            mm.decode_image(mm.MediaItem(kind="audio", mime="audio/wav", raw_bytes=b"123"))
        with self.assertRaises(RecipeDataError):
            mm.decode_image(mm.MediaItem(kind="image", mime="image/png", raw_bytes=b"x" * (mm.MAX_IMAGE_BYTES + 1)))
        with self.assertRaises(RecipeDataError):
            mm.decode_image(mm.MediaItem(kind="image", mime="image/png", raw_bytes=_make_img_bytes(16, 16, fmt="GIF")))
        with self.assertRaises(RecipeDataError):
            mm.decode_image(mm.MediaItem(kind="image", mime="image/png", raw_bytes=b"corrupt"))
        with self.assertRaises(RecipeDataError):
            mm.decode_image(mm.MediaItem(kind="image", mime="image/png", raw_bytes=_make_img_bytes(500, 2)))
        with self.assertRaises(RecipeDataError):
            mm.decode_image(mm.MediaItem(kind="image", mime="image/png", raw_bytes=_make_img_bytes(4100, 300)))

    def test_decode_wav_all_formats_resampling_and_guards(self) -> None:
        for bits, fmt, ext in [
            (8, 1, False),
            (16, 1, False),
            (24, 1, False),
            (32, 1, False),
            (32, 3, False),
            (16, 1, True),
            (32, 3, True),
        ]:
            raw = _make_wav_bytes(sample_rate=16000, duration_s=0.2, channels=1, bits_per_sample=bits, audio_format=fmt, extensible=ext, extra_junk=True)
            arr, sr = mm.decode_wav_bytes(raw)
            self.assertEqual(sr, 16000)
            self.assertEqual(arr.dtype, np.float32)
            self.assertEqual(arr.shape, (3200,))
            self.assertLessEqual(float(np.max(np.abs(arr))), 1.05)

        # Stereo -> mono mixdown + FFT resample 8/22.05/44.1/48 kHz -> 16 kHz
        for sr_in in (8000, 22050, 44100, 48000):
            raw = _make_wav_bytes(sample_rate=sr_in, duration_s=0.5, channels=2, bits_per_sample=16)
            arr = mm.decode_audio(mm.MediaItem(kind="audio", mime="audio/wav", raw_bytes=raw))
            self.assertEqual(arr.dtype, np.float32)
            self.assertAlmostEqual(arr.shape[0], 8000, delta=4)

        # Error cases (truncated, non-RIFF, missing fmt/data, bad format, bad channels, bad bits, bad rate, too short, too long)
        for bad_wav in (
            b"NOT_A_WAV",
            b"RIFF\x04\x00\x00\x00XXXX",
            b"RIFF\x08\x00\x00\x00WAVEfmt \x02\x00\x00\x00\x01\x00",
            b"RIFF\x04\x00\x00\x00WAVE",
            b"RIFF\x1c\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + struct.pack("<HHIIHH", 7, 1, 16000, 16000, 1, 8),
            b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + struct.pack("<HHIIHH", 1, 3, 16000, 96000, 6, 16) + b"data\x00\x00\x00\x00",
            b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + struct.pack("<HHIIHH", 1, 1, 16000, 16000, 1, 12) + b"data\x00\x00\x00\x00",
            _make_wav_bytes(duration_s=0.01),
            _make_wav_bytes(sample_rate=8000, duration_s=31.0, bits_per_sample=8),
            _make_wav_bytes(sample_rate=4000, duration_s=0.2),
            _make_wav_bytes(sample_rate=192000, duration_s=0.2),
        ):
            with self.assertRaises(RecipeDataError):
                mm.decode_wav_bytes(bad_wav)
        with self.assertRaises(RecipeDataError):
            mm.decode_audio(mm.MediaItem(kind="image", mime="image/png", raw_bytes=b"123"))

    def test_wire_parsing_budget_and_grouping(self) -> None:
        png_raw = _make_img_bytes()
        wav_raw = _make_wav_bytes()
        png_b64 = base64.b64encode(png_raw).decode()
        wav_b64 = base64.b64encode(wav_raw).decode()
        img_item = mm.MediaItem.from_data_uri(f"data:image/png;base64,{png_b64}")
        aud_item = mm.MediaItem.from_audio_part({"data": wav_b64, "format": "wav"})
        self.assertEqual(img_item.kind, "image")
        self.assertEqual(aud_item.kind, "audio")

        # image/jpg normalization
        jpg_item = mm.MediaItem.from_wire({"kind": "image", "mime": "image/jpg", "data": png_b64})
        self.assertEqual(jpg_item.mime, "image/jpeg")

        parsed = mm.parse_media_list([img_item.to_wire(), aud_item.to_wire()])
        self.assertEqual(parsed, (img_item, aud_item))

        for bad_wire in (
            "not-a-dict",
            {"kind": "video", "mime": "video/mp4", "data": png_b64},
            {"kind": "image", "mime": "image/gif", "data": png_b64},
            {"kind": "audio", "mime": "audio/mp3", "data": wav_b64},
            {"kind": "image", "mime": "image/png", "data": ""},
            {"kind": "image", "mime": "image/png", "data": "!!!not-b64!!!"},
            {"kind": "image", "mime": "image/png", "data": 123},
        ):
            with self.assertRaises(RecipeDataError):
                mm.MediaItem.from_wire(bad_wire)  # type: ignore[arg-type]

        with self.assertRaises(RecipeDataError):
            mm.parse_media_list("not-a-list")
        with self.assertRaises(RecipeDataError):
            mm.MediaItem.from_data_uri("")
        with self.assertRaises(RecipeDataError):
            mm.MediaItem.from_data_uri("https://example.com/a.png")
        with self.assertRaises(RecipeDataError):
            mm.MediaItem.from_data_uri("data:text/plain;base64,QQ==")
        with self.assertRaises(RecipeDataError):
            mm.MediaItem.from_audio_part("not-a-dict")
        with self.assertRaises(RecipeDataError):
            mm.MediaItem.from_audio_part({"data": "AA==", "format": "mp3"})

        # Media count caps (> 8 images, > 4 audios, > 8 total)
        with self.assertRaises(RecipeDataError):
            mm.check_media_counts([img_item] * 9)
        with self.assertRaises(RecipeDataError):
            mm.check_media_counts([aud_item] * 5)
        with self.assertRaises(RecipeDataError):
            mm.check_media_counts([img_item] * 6 + [aud_item] * 3)

        # Op byte cap check (> 20 MiB)
        big = mm.MediaItem("image", "image/png", b"x" * (11 * 1024 * 1024))
        with self.assertRaises(RecipeDataError):
            mm.check_op_media_bytes([(big, big)])

        # Micro-batch media grouping caps 16 images / 8 audio clips
        groups = mm.group_mm_rows(
            [[0], [1], [2]],
            lengths=[10, 10, 10],
            media_counts=[(10, 0), (10, 0), (0, 0)],
            max_tokens=1000,
            max_images=16,
            max_audios=8,
        )
        self.assertEqual(groups, [[[0]], [[1], [2]]])

    def test_templates_qwen35_and_gemma4_placeholders_and_continuations(self) -> None:
        png = _make_img_b64()
        wav = _make_wav_b64()
        img_part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}
        aud_part = {"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}

        q_msgs = [
            {"role": "user", "content": [img_part, {"type": "text", "text": "What?"}]},
            {"role": "assistant", "content": "A cat."},
        ]
        qr = templates.render_chat(q_msgs, template_revision="qwen3.5@1", train_on="last")
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>What?", qr.text)
        self.assertEqual(len(qr.media), 1)
        self.assertEqual(qr.media[0].kind, "image")

        g_msgs = [
            {"role": "user", "content": [img_part, aud_part, {"type": "text", "text": "Both?"}]},
            {"role": "assistant", "content": "Cat and chime."},
        ]
        gr = templates.render_chat(g_msgs, template_revision="gemma4-e@1", train_on="last")
        self.assertIn("<|image|><|audio|>Both?", gr.text)
        self.assertEqual(len(gr.media), 2)
        self.assertEqual([m.kind for m in gr.media], ["image", "audio"])


class MultimodalEngineAndSFTE2ETests(TorchCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._model_root = Path(tempfile.mkdtemp(prefix="grad-mm-models-"))
        cls.qwen35_dir = _build_tiny_vlm_dir(cls._model_root, "qwen3_5")
        cls.gemma4_dir = _build_tiny_vlm_dir(cls._model_root, "gemma4_e")
        cls._model_paths = {
            "qwen/qwen3.5-2b": str(cls.qwen35_dir),
            "google/gemma-4-e2b-it": str(cls.gemma4_dir),
        }

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._model_root, ignore_errors=True)
        super().tearDownClass()

    def _with_model_paths(self) -> Any:
        return mock.patch.dict(os.environ, {"GRAD_MODEL_PATHS": json.dumps(self._model_paths)})

    def test_qwen35_vision_engine_session_and_sft(self) -> None:
        import torch
        from transformers import AutoTokenizer

        from grad_trainer.engine import LoraEngine
        from grad_trainer.session import Session, decode

        png = _make_img_b64(width=32, height=32, color=(220, 30, 30))
        img_part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}
        msgs = [
            {"role": "user", "content": [img_part, {"type": "text", "text": "Describe this image"}]},
            {"role": "assistant", "content": "red cat"},
        ]

        with self._with_model_paths():
            # 1. Pure-PIL processor + tokenization + truncation guard
            resolved = resolve_model("qwen/qwen3.5-2b")
            tok = AutoTokenizer.from_pretrained(str(self.qwen35_dir))
            proc = mm.load_processor(resolved, tok)
            self.assertIsNotNone(proc)
            assert proc is not None
            rendered = templates.render_chat(msgs, template_revision="qwen3.5@1", train_on="last")
            ex = mm.tokenize_multimodal(rendered, proc, tok, max_len=256)
            self.assertEqual(len(ex.media), 1)
            self.assertGreater(ex.num_trained, 0)
            self.assertFalse(ex.truncated)
            with self.assertRaises(mm.MediaTruncationError):
                mm.tokenize_multimodal(rendered, proc, tok, max_len=3)
            # Trailing text truncation that keeps all media intact succeeds with truncated=True
            long_msgs = [
                {"role": "user", "content": [img_part, {"type": "text", "text": "Describe"}]},
                {"role": "assistant", "content": " ".join(["cat"] * 40)},
            ]
            long_rendered = templates.render_chat(long_msgs, template_revision="qwen3.5@1", train_on="last")
            trunc_ex = mm.tokenize_multimodal(long_rendered, proc, tok, max_len=24)
            self.assertTrue(trunc_ex.truncated)
            self.assertEqual(len(trunc_ex.input_ids), 24)
            self.assertGreater(trunc_ex.trained_before_truncation, 0)
            self.assertEqual(ex.trained_before_truncation, ex.num_trained)
            # expand_rendered error branches: no media passthrough, missing processor, media in trained seg, count mismatch
            plain_r = templates.RenderedChat(segments=(templates.Segment("hello", False),), template_revision="qwen3.5@1", media=())
            self.assertIs(mm.expand_rendered(plain_r, proc), plain_r)
            with self.assertRaises(RecipeDataError):
                mm.expand_rendered(rendered, None)
            bad_trained = templates.RenderedChat(
                segments=(templates.Segment("<|image_pad|>", True),),
                template_revision="qwen3.5@1",
                media=rendered.media,
            )
            with self.assertRaises(RecipeDataError):
                mm.expand_rendered(bad_trained, proc)
            extra_ph = templates.RenderedChat(
                segments=(templates.Segment("<|image_pad|><|image_pad|>", False),),
                template_revision="qwen3.5@1",
                media=rendered.media,
            )
            with self.assertRaises(RecipeDataError):
                mm.expand_rendered(extra_ph, proc)
            missing_ph = templates.RenderedChat(
                segments=(templates.Segment("no placeholder", False),),
                template_revision="qwen3.5@1",
                media=rendered.media,
            )
            with self.assertRaises(RecipeDataError):
                mm.expand_rendered(missing_ph, proc)

            # 2. LoraEngine + Session E2E
            engine = LoraEngine.load(
                "qwen/qwen3.5-2b",
                {"kind": "lora", "rank": 4, "alpha": 8},
                device=torch.device("cpu"),
                seed=42,
                max_seq_len=128,
            )
            session = Session(engine)

            # render op
            r_res = session.run("render", {"data": [{"messages": msgs}]}).result
            self.assertEqual(len(r_res["data"]), 1)
            self.assertEqual(len(r_res["data"][0]["media"]), 1)

            # mixed multimodal + text-only forward
            txt_msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
            fwd = session.run("forward", {"data": [{"messages": msgs}, {"messages": txt_msgs}], "weights": "current"}).result
            self.assertEqual(len(fwd["logprobs"]), 2)
            fwd_base = session.run("forward", {"data": [{"messages": msgs}], "weights": "base"}).result
            self.assertEqual(len(fwd_base["logprobs"]), 1)

            # forward_backward CE + optim_step
            fb = session.run("forward_backward", {"data": [{"messages": msgs}], "loss": {"type": "cross_entropy"}}).result
            self.assertTrue(math.isfinite(fb["loss"]))
            step = session.run("optim_step", {"lr": 1e-3}).result
            self.assertEqual(step["step"], 1)

            # RL losses (PPO, CISPO, DRO) with raw tokens + media
            from grad_trainer.losses import from_wire

            toks = ex.input_ids.tolist()
            n = len(toks)
            rl_datum = Datum(
                tokens=toks,
                weights=[1.0 if bool(t) else 0.0 for t in ex.trained.tolist()],
                sampling_logprobs=[0.0] + [-1.0] * (n - 1),
                advantages=[0.0] + [0.5] * (n - 1),
                media=ex.media,
            )
            for loss_spec in ({"type": "ppo"}, {"type": "cispo"}, {"type": "dro", "beta": 0.05}):
                out = engine.forward_backward([rl_datum], from_wire(loss_spec))
                self.assertTrue(math.isfinite(out["loss"]))
                session.run("optim_step", {"lr": 1e-4})

            # sample with prompt_logprobs + top_logprobs (zero base64 echo!)
            sample_prompt = [{"role": "user", "content": [img_part, {"type": "text", "text": "Describe"}]}]
            smp = session.run(
                "sample",
                {
                    "prompts": [{"messages": sample_prompt}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "prompt_logprobs": True,
                    "top_logprobs": 2,
                },
            ).result
            res0 = smp["results"][0]
            self.assertNotIn("media", res0)
            self.assertIn("prompt_logprobs", res0)
            self.assertEqual(len(res0["samples"][0]["top_logprobs"]), len(decode(res0["samples"][0]["tokens"])))

            # Verify prompt_logprobs matches forward()
            ptoks = decode(res0["prompt_tokens"]).tolist()
            plps = decode(res0["prompt_logprobs"]).tolist()
            fwd_lps, _ = engine.forward([Datum(tokens=ptoks, media=ex.media)], weights="current")
            for a, b in zip(plps, fwd_lps[0].tolist()):
                self.assertAlmostEqual(a, b, delta=1e-3)

            # Placeholder mismatch in raw tokens + media raises RecipeDataError
            with self.assertRaises(RecipeDataError):
                engine.forward([Datum(tokens=[10, 11, 12], media=ex.media)])

            # Multi-turn continue prompt with new image (previous turn ended at <|im_end|>)
            from grad_trainer.session import encode

            prev_turn_tokens = encode(ptoks + [10, tok.convert_tokens_to_ids("<|im_end|>")], "int32")
            cont_msgs = sample_prompt + [
                {"role": "assistant", "content": "red"},
                {"role": "user", "content": [img_part, {"type": "text", "text": "next"}]},
            ]
            cont_res = session.run(
                "sample",
                {
                    "prompts": [{"continue": {"tokens": prev_turn_tokens, "messages": cont_msgs}}],
                    "max_tokens": 3,
                    "temperature": 0.0,
                },
            ).result
            self.assertEqual(len(cont_res["results"][0]["samples"]), 1)

            # 3. SFTTask E2E with merge_on_export=True saves processor config
            sft_records = [{"schema": "grad.trajectory/1", "messages": msgs} for _ in range(4)]
            sft_out = run_recipe(
                "sft",
                {
                    "model": "qwen/qwen3.5-2b",
                    "epochs": 2,
                    "batch_size": 2,
                    "learning_rate": 1e-2,
                    "max_seq_len": 128,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8, "merge_on_export": True},
                },
                sft_records,
                self.tmpdir(),
            )
            self.assertTrue((sft_out.artifact_dir / "preprocessor_config.json").exists())
            self.assertEqual(sft_out.manifest["modalities"], ["text", "image"])

    def test_gemma4_vision_and_audio_e2e(self) -> None:
        import torch

        from grad_trainer.engine import LoraEngine
        from grad_trainer.session import Session

        png = _make_img_b64(width=32, height=32, color=(30, 80, 220))
        wav = _make_wav_b64(sample_rate=16000, duration_s=0.25, freq_hz=440.0)
        img_part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}
        aud_part = {"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}
        msgs = [
            {"role": "user", "content": [img_part, aud_part, {"type": "text", "text": "Describe"}]},
            {"role": "assistant", "content": "blue chime"},
        ]

        with self._with_model_paths():
            engine = LoraEngine.load(
                "google/gemma-4-e2b-it",
                {"kind": "lora", "rank": 4, "alpha": 8},
                device=torch.device("cpu"),
                seed=42,
                max_seq_len=256,
            )
            session = Session(engine)

            r_res = session.run("render", {"data": [{"messages": msgs}]}).result
            self.assertEqual(len(r_res["data"][0]["media"]), 2)
            self.assertEqual([m["kind"] for m in r_res["data"][0]["media"]], ["image", "audio"])

            fb = session.run("forward_backward", {"data": [{"messages": msgs}], "loss": {"type": "cross_entropy"}}).result
            self.assertTrue(math.isfinite(fb["loss"]))
            step = session.run("optim_step", {"lr": 1e-3}).result
            self.assertEqual(step["step"], 1)

            smp = session.run(
                "sample",
                {
                    "prompts": [{"messages": [{"role": "user", "content": [img_part, aud_part, {"type": "text", "text": "Describe"}]}]}],
                    "max_tokens": 3,
                    "temperature": 0.0,
                    "prompt_logprobs": True,
                },
            ).result
            self.assertNotIn("media", smp["results"][0])
            self.assertEqual(len(smp["results"][0]["samples"]), 1)

            # SFTTask E2E on Gemma 4 vision + audio
            sft_records = [{"schema": "grad.trajectory/1", "messages": msgs} for _ in range(2)]
            sft_out = run_recipe(
                "sft",
                {
                    "model": "google/gemma-4-e2b-it",
                    "epochs": 1,
                    "batch_size": 2,
                    "learning_rate": 1e-2,
                    "max_seq_len": 256,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
                },
                sft_records,
                self.tmpdir(),
            )
            self.assertEqual(sft_out.manifest["modalities"], ["text", "image", "audio"])


class VLLMMultimodalIPCTests(TempDirCase):
    def test_vllm_worker_standalone_wav_loader_and_media_data(self) -> None:
        from grad_trainer._vllm_worker import _load_media_data, _load_wav_file

        p16 = self.tmpdir() / "pcm16.wav"
        p16.write_bytes(_make_wav_bytes(sample_rate=48000, duration_s=0.25, channels=2, bits_per_sample=16))
        arr, sr = _load_wav_file(str(p16))
        self.assertEqual(sr, 48000)
        self.assertEqual(arr.dtype, np.float32)
        self.assertEqual(arr.shape, (12000,))

        pf32 = self.tmpdir() / "f32.wav"
        pf32.write_bytes(_make_wav_bytes(sample_rate=16000, duration_s=0.2, channels=1, bits_per_sample=32, audio_format=3))
        arr2, sr2 = _load_wav_file(str(pf32))
        self.assertEqual(sr2, 16000)
        self.assertEqual(arr2.shape, (3200,))

        for bits, fmt, ext in [(8, 1, False), (24, 1, False), (32, 1, False), (16, 1, True)]:
            p = self.tmpdir() / f"w_{bits}_{fmt}_{ext}.wav"
            p.write_bytes(_make_wav_bytes(sample_rate=16000, duration_s=0.1, channels=1, bits_per_sample=bits, audio_format=fmt, extensible=ext, extra_junk=True))
            a, s = _load_wav_file(str(p))
            self.assertEqual(s, 16000)
            self.assertEqual(a.shape, (1600,))

        bad_p = self.tmpdir() / "bad.wav"
        bad_p.write_bytes(b"NOT_RIFF")
        with self.assertRaises(ValueError):
            _load_wav_file(str(bad_p))

        png_path = self.tmpdir() / "tiny.png"
        png_path.write_bytes(_make_img_bytes(24, 24))
        mm_data = _load_media_data([{"kind": "image", "path": str(png_path)}, {"kind": "audio", "path": str(pf32)}])
        self.assertIn("image", mm_data)
        self.assertIn("audio", mm_data)
        self.assertEqual(mm_data["image"][0].size, (24, 24))
        self.assertEqual(mm_data["audio"][0][1], 16000)

    def test_vllm_sampler_shm_dedup_cleanup_and_auto_fallback(self) -> None:
        from grad_trainer.sampler import SampleItem, VLLMSampler

        png_raw = _make_img_bytes()
        wav_raw = _make_wav_bytes()
        m_img = mm.MediaItem("image", "image/png", png_raw)
        m_aud = mm.MediaItem("audio", "audio/wav", wav_raw)

        lora_root = self.tmpdir() / "lora"
        lora_root.mkdir()

        sampler = object.__new__(VLLMSampler)
        sampler.engine = mock.Mock()
        sampler.engine.tokenizer.decode = lambda toks, skip_special_tokens=True: "ok"
        sampler.engine.resolved.modalities = ("text", "image", "audio")
        sampler.memory_mode = "colocate"
        sampler.mode = "auto"
        sampler.strict = False
        sampler._hf_sample_batch_tokens = 1024
        sampler._asleep = False
        sampler._fallback = None
        sampler._req_seq = 0
        sampler._lora_root = lora_root
        sampler._ensure_lora_root = lambda: lora_root  # type: ignore[method-assign]
        sampler._validate_weights = lambda w: None  # type: ignore[method-assign]
        sampler._ensure_worker_or_fallback = lambda: True  # type: ignore[method-assign]
        sampler._resolve_lora = lambda w: None  # type: ignore[method-assign]

        staged_dirs: list[Path] = []

        def fake_sample_rpc(req: dict[str, Any], abort: Any = None) -> dict[str, Any]:
            img_paths = []
            for p in req["items"]:
                for m in p.get("media", []):
                    path = Path(m["path"])
                    self.assertTrue(path.exists())
                    staged_dirs.append(path.parent)
                    if m["kind"] == "image":
                        img_paths.append(str(path))
            # Both prompts share the identical image -> sha256 deduplicated to 1 path!
            self.assertEqual(len(img_paths), 2)
            self.assertEqual(img_paths[0], img_paths[1])
            return {
                "results": [
                    [{"tokens": [1, 2], "logprobs": [-0.1, -0.2], "finish_reason": "stop"}]
                    for _ in req["items"]
                ]
            }

        sampler._sample_rpc = fake_sample_rpc  # type: ignore[method-assign]

        items = [
            SampleItem(prompt_tokens=[10, 11], num_samples=1, max_tokens=4, temperature=0.0, top_p=1.0, stop_ids=[], stop_strings=[], seed=1, media=(m_img,)),
            SampleItem(prompt_tokens=[10, 12], num_samples=1, max_tokens=4, temperature=0.0, top_p=1.0, stop_ids=[], stop_strings=[], seed=2, media=(m_img, m_aud)),
        ]
        res = sampler.sample_many(items, weights="current")
        self.assertEqual(len(res), 2)
        self.assertTrue(len(staged_dirs) > 0)
        for d in staged_dirs:
            self.assertFalse(d.exists())

        # Error during _sample_rpc cleans up staging dir AND falls back to HFSampler in auto mode!
        err_dirs: list[Path] = []

        def failing_rpc(req: dict[str, Any], abort: Any = None) -> dict[str, Any]:
            for p in req["items"]:
                for m in p.get("media", []):
                    err_dirs.append(Path(m["path"]).parent)
            raise RuntimeError("vllm mm boom")

        sampler._sample_rpc = failing_rpc  # type: ignore[method-assign]
        sampler._cleanup_worker = lambda graceful=False: None  # type: ignore[method-assign]

        fallback_calls: list[int] = []

        class FakeHF:
            def sample_many(self, items: Any, *, weights: str, abort: Any = None) -> list[list[dict[str, Any]]]:
                fallback_calls.append(len(items))
                return [[{"tokens": [9], "text": "fb", "logprobs": [-0.5], "finish_reason": "stop"}] for _ in items]

        with mock.patch("grad_trainer.sampler.HFSampler", return_value=FakeHF()):
            fb_res = sampler.sample_many([items[0]], weights="current")
        self.assertEqual(fallback_calls, [1])
        self.assertEqual(fb_res[0][0]["text"], "fb")
        self.assertTrue(len(err_dirs) > 0)
        for d in err_dirs:
            self.assertFalse(d.exists())

    def test_vllm_worker_media_security_guards_and_no_fallback_on_invalid_datum(self) -> None:
        import socket
        import struct
        import threading

        from PIL import Image

        from grad_trainer._vllm_worker import (
            _InvalidMediaError,
            _load_media_data,
            _load_wav_file,
            serve_loop,
        )
        from grad_trainer.sampler import SampleItem, VLLMSampler

        # Disguised GIF must be rejected
        gif_path = self.tmpdir() / "fake.gif"
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="GIF")
        gif_path.write_bytes(buf.getvalue())
        with self.assertRaises(_InvalidMediaError):
            _load_media_data([{"kind": "image", "path": str(gif_path)}])

        # Oversized dimensions (>4096) rejected before pixel decode
        huge_path = self.tmpdir() / "huge.png"
        big_buf = io.BytesIO()
        Image.new("1", (4097, 2)).save(big_buf, format="PNG")
        huge_path.write_bytes(big_buf.getvalue())
        with self.assertRaises(_InvalidMediaError):
            _load_media_data([{"kind": "image", "path": str(huge_path)}])

        # Bad WAV: 0 channels, out-of-range sample rate, >30s duration, NaN float32, truncated frame
        def write_wav(name: str, raw: bytes) -> str:
            p = self.tmpdir() / name
            p.write_bytes(raw)
            return str(p)

        def raw_wav(afmt: int, ch: int, sr: int, bits: int, data: bytes) -> bytes:
            fmt = struct.pack("<HHIIHH", afmt, ch, sr, sr * max(ch, 1) * (bits // 8), max(ch, 1) * (bits // 8), bits)
            body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
            return b"RIFF" + struct.pack("<I", len(body)) + body

        with self.assertRaises(_InvalidMediaError):
            _load_wav_file(write_wav("ch0.wav", raw_wav(1, 0, 16000, 16, b"\x00\x00" * 1600)))
        with self.assertRaises(_InvalidMediaError):
            _load_wav_file(write_wav("sr4k.wav", raw_wav(1, 1, 4000, 16, b"\x00\x00" * 1600)))
        with self.assertRaises(_InvalidMediaError):
            # 31s of 8-bit 8kHz mono = 248,000 bytes (< 10 MiB!)
            _load_wav_file(write_wav("long.wav", raw_wav(1, 1, 8000, 8, b"\x80" * (8000 * 31))))
        with self.assertRaises(_InvalidMediaError):
            _load_wav_file(write_wav("nan.wav", raw_wav(3, 1, 16000, 32, struct.pack("<f", float("nan")) * 1600)))
        with self.assertRaises(_InvalidMediaError):
            _load_wav_file(write_wav("trunc.wav", raw_wav(1, 1, 16000, 16, b"\x00" * 3201)))

        # Real socketpair: invalid client media returns code="invalid_datum" -> VLLMSampler raises
        # RecipeDataError WITHOUT killing the worker or falling back to HFSampler!
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)

        class DummyEngine:
            def add_request(self, *args: Any, **kwargs: Any) -> None:
                raise AssertionError("should not reach engine.add_request on invalid media")

            def has_unfinished_requests(self) -> bool:
                return False

        def fake_create(_cfg: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
            return DummyEngine(), lambda **kw: kw, lambda **kw: kw, lambda *a: a

        t = threading.Thread(target=serve_loop, args=(child_sock,), kwargs={"create_engine": fake_create}, daemon=True)
        t.start()
        try:
            lora_root = self.tmpdir() / "vllm-invalid-media"
            lora_root.mkdir()
            sampler = object.__new__(VLLMSampler)
            sampler.engine = mock.Mock()
            sampler.engine.resolved.modalities = ("text", "image")
            sampler.memory_mode = "coresident"
            sampler.strict = False
            sampler._hf_sample_batch_tokens = 1024
            sampler._proc = None
            sampler._sock = parent_sock
            sampler._asleep = False
            sampler._fallback = None
            sampler._req_seq = 0
            sampler._lora_root = lora_root
            sampler._ensure_lora_root = lambda: lora_root  # type: ignore[method-assign]
            sampler._validate_weights = lambda w: None  # type: ignore[method-assign]
            sampler._ensure_worker_or_fallback = lambda: True  # type: ignore[method-assign]
            sampler._resolve_lora = lambda w: None  # type: ignore[method-assign]
            sampler._rpc({"cmd": "init", "model": "m", "max_lora_rank": 8, "max_model_len": 128, "gpu_memory_utilization": 0.5})

            bad_item = SampleItem(
                prompt_tokens=[1, 2],
                num_samples=1,
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                stop_ids=[],
                stop_strings=[],
                seed=1,
                media=(mm.MediaItem("image", "image/png", buf.getvalue()),),
            )
            with self.assertRaises(RecipeDataError):
                sampler.sample_many([bad_item], weights="current")
            # Worker remained alive and did NOT permanently downgrade to HFSampler!
            self.assertIsNone(sampler._fallback)
            sampler._rpc({"cmd": "shutdown"})
        finally:
            parent_sock.close()
            child_sock.close()
            t.join(timeout=5)

    def test_serve_prefetch_renderer_wires_multimodal_processor(self) -> None:
        """Regression test: session.serve() must pass processor to prefetch_renderer so live
        multimodal render/sample ops do not fail on the prefetch thread."""
        import threading

        from grad_trainer.models import ResolvedModel
        from grad_trainer.session import serve

        model_dir = _build_tiny_vlm_dir(self.tmpdir(), "qwen3_5")
        img_uri = f"data:image/png;base64,{_make_img_b64(width=28, height=28)}"
        ops_queue: list[dict[str, Any]] = [
            {
                "op": {
                    "id": "op_render_1",
                    "seq": 1,
                    "type": "render",
                    "request": {
                        "data": [
                            {
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "image_url", "image_url": {"url": img_uri}},
                                            {"type": "text", "text": "describe"},
                                        ],
                                    },
                                    {"role": "assistant", "content": "red box"},
                                ]
                            }
                        ]
                    },
                },
                "close": False,
                "samples": 0,
                "snapshots": [],
            },
            {"op": None, "close": True, "samples": 0, "snapshots": []},
        ]
        posted_results: list[tuple[str, dict[str, Any]]] = []

        class FakeState:
            def __init__(self) -> None:
                self.job_id = "trn_mm_prefetch"
                self.stop = threading.Event()
                self.last_step_at = 0.0
                self.final_status = ""

        class FakeWorker:
            def _phase(self, _s: Any, _p: str) -> None:
                pass

            def _load_resume(self, _j: Any, _d: Path) -> Any:
                return None

            def _load_base(self, _j: Any, _d: Path) -> Any:
                return None

            def _ref(self, _s: Any) -> dict[str, Any]:
                return {}

            def _until_answered(self, _label: str, fn: Any) -> Any:
                return fn()

            def _post(self, _s: Any, path: str, body: dict[str, Any], attempts: int = 1) -> dict[str, Any]:
                if path == "ops/next":
                    return ops_queue.pop(0) if ops_queue else {"op": None, "close": True, "samples": 0, "snapshots": []}
                posted_results.append((path, body))
                return {"accepted": True}

            def _complete(self, _s: Any, body: dict[str, Any]) -> dict[str, Any]:
                return body

        resolved = ResolvedModel(
            model_id="qwen/qwen3.5-2b",
            repo=None,
            revision=None,
            family="causal_lm",
            path=model_dir,
            source="local",
            template_revision="qwen3.5@1",
            modalities=("text", "image"),
        )
        job = {
            "trainer": {
                "model": "qwen/qwen3.5-2b",
                "mode": "sample",
                "adapter": {"kind": "lora", "rank": 4, "alpha": 4},
                "max_seq_len": 128,
                "idle_timeout_s": 60,
                "applied_seq": 0,
            }
        }
        with mock.patch("grad_trainer.engine.resolve_model", return_value=resolved):
            out = serve(FakeWorker(), job, FakeState(), self.tmpdir() / "job")
        self.assertEqual(out["status"], "completed")
        op1 = [body for path, body in posted_results if path == "ops/1/result"]
        self.assertEqual(len(op1), 1)
        self.assertEqual(op1[0]["status"], "done", op1[0])
        self.assertEqual(len(op1[0]["result"]["data"][0]["media"]), 1)

    def test_media_special_token_ids_excludes_unk_token(self) -> None:
        class FakeTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, tok: str) -> int:
                return 0 if tok == "<|missing|>" else 42

        class FakeProc:
            image_token_id = 10
            boi_token_id = 11
            eoi_token_id = 12
            image_token = "<|missing|>"
            audio_token = "<|audio|>"
            tokenizer = FakeTok()

        ids = mm._media_special_token_ids(FakeProc())
        self.assertIn(10, ids)
        self.assertIn(11, ids)
        self.assertIn(12, ids)
        self.assertIn(42, ids)
        self.assertNotIn(0, ids)

    def test_vllm_collapse_mm_placeholders_and_expanded_prompt_logprobs(self) -> None:
        from types import SimpleNamespace
        from grad_trainer import _vllm_worker as vw
        from grad_trainer.sampler import SampleItem, VLLMSampler

        # Empty/None processor or no placeholder ids -> passthrough
        self.assertEqual(mm.collapse_mm_placeholders([], None), [])
        self.assertEqual(mm.collapse_mm_placeholders([1, 2], SimpleNamespace()), [1, 2])

        # Qwen3.5 style: vision_start (479) + image_token (486) * 4 + vision_end (481) -> 1 image_token
        qwen_proc = SimpleNamespace(image_token_id=486, audio_token_id=None, boi_token_id=None, eoi_token_id=None)
        self.assertEqual(
            mm.collapse_mm_placeholders([10, 479, 486, 486, 486, 486, 481, 11], qwen_proc),
            [10, 479, 486, 481, 11],
        )
        # Qwen3.5 back-to-back adjacent images with no separator text -> 2 distinct placeholders
        self.assertEqual(
            mm.collapse_mm_placeholders(
                [10, 479, 486, 486, 486, 481, 479, 486, 486, 486, 486, 481, 11], qwen_proc
            ),
            [10, 479, 486, 481, 479, 486, 481, 11],
        )

        # Gemma 4-E style: [boi, img*3, eoi] -> [img] and [boa, aud*4, eoa] -> [aud]
        gemma_proc = SimpleNamespace(
            image_token_id=486,
            boi_token_id=488,
            eoi_token_id=489,
            audio_token_id=487,
            boa_token_id=490,
            eoa_token_id=491,
        )
        expanded = [10, 488, 486, 486, 486, 489, 20, 490, 487, 487, 487, 487, 491, 30]
        self.assertEqual(
            mm.collapse_mm_placeholders(expanded, gemma_proc),
            [10, 486, 20, 487, 30],
        )
        # Gemma 4-E back-to-back adjacent images, adjacent audios, and mixed adjacent image+audio (no text between)
        self.assertEqual(
            mm.collapse_mm_placeholders(
                [10, 488, 486, 486, 489, 488, 486, 486, 486, 489, 490, 487, 487, 491, 490, 487, 491, 11],
                gemma_proc,
            ),
            [10, 486, 486, 487, 487, 11],
        )

        # VLLMSampler sends collapsed prompt_tokens + expanded_prompt_tokens when prompt_logprobs=True
        lora_root = self.tmpdir() / "lora-collapse"
        lora_root.mkdir()
        sampler = object.__new__(VLLMSampler)
        sampler.engine = mock.Mock()
        sampler.engine.processor = qwen_proc
        sampler.engine.lm = SimpleNamespace(config=SimpleNamespace())
        sampler.engine.tokenizer.decode = lambda toks, skip_special_tokens=True: "ok"
        sampler.memory_mode = "colocate"
        sampler.strict = True
        sampler._asleep = False
        sampler._fallback = None
        sampler._req_seq = 0
        sampler._lora_root = lora_root
        sampler._ensure_lora_root = lambda: lora_root  # type: ignore[method-assign]
        sampler._validate_weights = lambda w: None  # type: ignore[method-assign]
        sampler._ensure_worker_or_fallback = lambda: True  # type: ignore[method-assign]
        sampler._resolve_lora = lambda w: None  # type: ignore[method-assign]

        seen_reqs: list[dict[str, Any]] = []

        def fake_rpc(req: dict[str, Any], abort: Any = None) -> dict[str, Any]:
            seen_reqs.append(req)
            return {
                "results": [
                    [{"tokens": [7], "logprobs": [-0.1], "top_logprobs": [[{"token_id": 7, "logprob": -0.1}, {"token_id": 8, "logprob": -0.9}]], "finish_reason": "stop"}]
                    for _ in req["items"]
                ],
                "prompt_logprobs": [[0.0] + [-0.2] * (len(it.get("expanded_prompt_tokens") or it["prompt_tokens"]) - 1) for it in req["items"]],
            }

        sampler._sample_rpc = fake_rpc  # type: ignore[method-assign]
        m_img = mm.MediaItem("image", "image/png", _make_img_bytes())
        item = SampleItem(
            prompt_tokens=[10, 479, 486, 486, 486, 486, 481, 11],
            num_samples=1,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            stop_ids=[],
            stop_strings=[],
            seed=1,
            prompt_logprobs=True,
            top_logprobs=2,
            media=(m_img,),
        )
        # Non-multimodal item containing repeated image_token_id must NOT be collapsed or get expanded_prompt_tokens
        text_item = SampleItem(
            prompt_tokens=[10, 486, 486, 11],
            num_samples=1,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            stop_ids=[],
            stop_strings=[],
            seed=2,
            prompt_logprobs=True,
            top_logprobs=2,
            media=(),
        )
        out = sampler.sample_many([item, text_item], weights="current")
        self.assertEqual(seen_reqs[0]["items"][0]["prompt_tokens"], [10, 479, 486, 481, 11])
        self.assertEqual(seen_reqs[0]["items"][0]["expanded_prompt_tokens"], [10, 479, 486, 486, 486, 486, 481, 11])
        self.assertEqual(seen_reqs[0]["items"][1]["prompt_tokens"], [10, 486, 486, 11])
        self.assertNotIn("expanded_prompt_tokens", seen_reqs[0]["items"][1])
        self.assertEqual(len(out[0][0]["prompt_logprobs"]), 8)
        self.assertEqual(len(out[0][0]["top_logprobs"][0]), 2)
        self.assertEqual(len(out[1][0]["prompt_logprobs"]), 4)

        # _vllm_worker._run_sample uses expanded_prompt_tokens when extracting prompt_logprobs + top_logprobs
        class _FakeOutput:
            index = 0
            token_ids = [7]
            logprobs = [{7: -0.1, 8: -0.9}]
            finish_reason = "stop"

        class _FakeReqOut:
            request_id = "r1-0"
            finished = True
            outputs = [_FakeOutput()]
            prompt_logprobs = [None] + [{tid: -0.2} for tid in [479, 486, 486, 486, 486, 481, 11]]

        class _FakeEngine:
            def __init__(self) -> None:
                self.pending = False
                self.added: list[Any] = []

            def add_request(self, rid: str, prompt: Any, params: Any, lora_request: Any = None) -> None:
                self.added.append(prompt)
                self.pending = True

            def has_unfinished_requests(self) -> bool:
                return self.pending

            def step(self) -> list[Any]:
                self.pending = False
                return [_FakeReqOut()]

        class _FakePrompt:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class _FakeParams:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        img_path = self.tmpdir() / "img.bin"
        img_path.write_bytes(_make_img_bytes())
        eng = _FakeEngine()
        with mock.patch.object(vw, "_poll_abort", return_value=False):
            reply = vw._run_sample(
                mock.Mock(),
                eng,
                _FakeParams,
                _FakePrompt,
                mock.Mock(),
                {
                    "req_seq": 1,
                    "items": [
                        {
                            "prompt_tokens": [10, 479, 486, 481, 11],
                            "expanded_prompt_tokens": [10, 479, 486, 486, 486, 486, 481, 11],
                            "num_samples": 1,
                            "max_tokens": 4,
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "stop_ids": [],
                            "stop_strings": [],
                            "prompt_logprobs": True,
                            "top_logprobs": 2,
                            "media": [{"kind": "image", "path": str(img_path)}],
                        }
                    ],
                },
            )
        self.assertTrue(reply["ok"])
        self.assertEqual(len(reply["prompt_logprobs"][0]), 8)
        self.assertEqual(len(reply["results"][0][0]["top_logprobs"][0]), 2)
        self.assertEqual(eng.added[0].kwargs["prompt_token_ids"], [10, 479, 486, 481, 11])


class MultimodalProjectorAndRecipesTests(TorchCase):
    """Opt-in LoRA multimodal projector adaptation and multimodal DPO / Distill / Reward recipes."""

    _root: Path
    _qwen_dir: Path
    _gemma_dir: Path
    _text_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._root = Path(tempfile.mkdtemp(prefix="grad-mm-proj-rec-"))
        cls._qwen_dir = _build_tiny_vlm_dir(cls._root, "qwen3_5")
        cls._gemma_dir = _build_tiny_vlm_dir(cls._root, "gemma4_e")
        # Build a tiny text-only model fixture for negative projector validation
        import torch
        from tokenizers import Tokenizer, decoders, models as tok_models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        cls._text_dir = cls._root / "tiny_text"
        cls._text_dir.mkdir(parents=True, exist_ok=True)
        tok = Tokenizer(tok_models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(
            ["user assistant hello world cat dog"] * 4,
            trainers.BpeTrainer(
                vocab_size=256,
                special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                show_progress=False,
            ),
        )
        hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
        hf_tok.add_special_tokens({"additional_special_tokens": ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]})
        cfg = Qwen3Config(
            vocab_size=len(hf_tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        torch.manual_seed(0)
        Qwen3ForCausalLM(cfg).save_pretrained(cls._text_dir)
        hf_tok.save_pretrained(cls._text_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._root, ignore_errors=True)
        super().tearDownClass()

    def _env_paths(self) -> dict[str, str]:
        return {
            "GRAD_MODEL_PATHS": json.dumps(
                {
                    "qwen/qwen3.5-2b": str(self._qwen_dir),
                    "google/gemma-4-e2b-it": str(self._gemma_dir),
                    "qwen/qwen3-0.6b": str(self._text_dir),
                }
            )
        }

    def test_projector_lora_targeting_gradients_frozen_encoders_and_sampler_fallback(self) -> None:
        import torch

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import AdamW, LoraEngine
        from grad_trainer.errors import RecipeConfigError
        from grad_trainer.losses import CrossEntropy
        from grad_trainer.sampler import HFSampler, _plan_vllm, make_sampler

        img_uri = f"data:image/png;base64,{_make_img_b64(width=32, height=32, color=(210, 40, 20))}"
        wav_b64 = _make_wav_b64(duration_s=0.25, sample_rate=16000)

        with mock.patch.dict(os.environ, self._env_paths()):
            # 1. Text-only model rejects train_multimodal_projector=True
            with self.assertRaisesRegex(RecipeConfigError, "train_multimodal_projector"):
                LoraEngine.load(
                    "qwen/qwen3-0.6b",
                    {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": True},
                    device=torch.device("cpu"),
                    seed=0,
                )

            # 2. Qwen3.5: visual.merger.{linear_fc1,linear_fc2} get LoRA + grads; visual.blocks stay frozen
            for grad_ckpt in (False, True):
                q_eng = LoraEngine.load(
                    "qwen/qwen3.5-2b",
                    {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": True},
                    device=torch.device("cpu"),
                    seed=1,
                    gradient_checkpointing=grad_ckpt,
                )
                self.assertTrue(q_eng.lora["train_multimodal_projector"])
                self.assertIn("model.visual.merger.linear_fc1", q_eng.lora["target_modules"])
                self.assertIn("model.visual.merger.linear_fc2", q_eng.lora["target_modules"])
                for name, param in q_eng.model.named_parameters():
                    if ".visual.blocks." in name:
                        self.assertFalse(param.requires_grad, f"encoder param must stay frozen: {name}")
                datum, _ = q_eng.render(
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": img_uri}},
                                {"type": "text", "text": "Describe"},
                            ],
                        },
                        {"role": "assistant", "content": "red square"},
                    ]
                )
                stats = q_eng.forward_backward([datum], CrossEntropy())
                self.assertTrue(math.isfinite(stats["loss"]))
                merger_grads = [
                    p.grad
                    for n, p in q_eng.params.items()
                    if "visual.merger." in n and p.grad is not None and float(p.grad.abs().sum()) > 0
                ]
                self.assertGreater(len(merger_grads), 0, f"merger LoRA must receive gradients (grad_ckpt={grad_ckpt})")
                for name, param in q_eng.model.named_parameters():
                    if ".visual.blocks." in name:
                        self.assertIsNone(param.grad)
                q_eng.optim_step(AdamW(lr=1e-2))

                if not grad_ckpt:
                    # Save state -> reload state preserves train_multimodal_projector=True and exact weights
                    state_dir = self.tmpdir() / "qwen_proj_state"
                    q_eng.save_state(state_dir, last_applied_seq=3)
                    saved_lora = LoraEngine.saved_lora(state_dir)
                    self.assertTrue(saved_lora["train_multimodal_projector"])
                    self.assertIn("model.visual.merger.linear_fc1", saved_lora["target_modules"])
                    reloaded = LoraEngine.load(
                        "qwen/qwen3.5-2b",
                        {"kind": "lora", **saved_lora},
                        device=torch.device("cpu"),
                        seed=2,
                        adapter_dir=state_dir,
                    )
                    reloaded.load_state(state_dir)
                    self.assertTrue(reloaded.lora["train_multimodal_projector"])
                    self.assertEqual(set(reloaded.params), set(q_eng.params))
                    # Explicit mismatch raises RecipeConfigError
                    with self.assertRaisesRegex(RecipeConfigError, "train_multimodal_projector"):
                        LoraEngine.load(
                            "qwen/qwen3.5-2b",
                            {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": False},
                            device=torch.device("cpu"),
                            seed=2,
                            adapter_dir=state_dir,
                        )
                    # Sampler policy on mocked CUDA: auto falls back cleanly to HFSampler; vllm raises
                    fake_cuda_eng = mock.Mock(
                        device=torch.device("cuda:0"),
                        lora={"rank": 4, "alpha": 8, "train_multimodal_projector": True},
                        lm=q_eng.lm,
                    )
                    plan, reason = _plan_vllm(fake_cuda_eng)
                    self.assertIsNone(plan)
                    self.assertIn("train_multimodal_projector", reason)
                    with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "auto"}):
                        self.assertIsInstance(make_sampler(fake_cuda_eng), HFSampler)
                    with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "vllm"}):
                        with self.assertRaisesRegex(RecipeConfigError, "train_multimodal_projector"):
                            make_sampler(fake_cuda_eng)

            # 3. Gemma 4 E: embed_vision + embed_audio get LoRA + grads; vision_tower & audio_tower stay frozen
            g_eng = LoraEngine.load(
                "google/gemma-4-e2b-it",
                {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": True},
                device=torch.device("cpu"),
                seed=3,
            )
            self.assertTrue(g_eng.lora["train_multimodal_projector"])
            self.assertIn("model.embed_vision.embedding_projection", g_eng.lora["target_modules"])
            self.assertIn("model.embed_audio.embedding_projection", g_eng.lora["target_modules"])
            self.assertTrue(tc.adapter_has_projector_targets(g_eng.model, g_eng.lora["target_modules"]))
            for name, param in g_eng.model.named_parameters():
                if ".vision_tower." in name or ".audio_tower." in name:
                    self.assertFalse(param.requires_grad, f"encoder param must stay frozen: {name}")
            g_datum, _ = g_eng.render(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                            {"type": "text", "text": "Describe"},
                        ],
                    },
                    {"role": "assistant", "content": "red chime"},
                ]
            )
            g_stats = g_eng.forward_backward([g_datum], CrossEntropy())
            self.assertTrue(math.isfinite(g_stats["loss"]))
            vis_grads = [
                p.grad
                for n, p in g_eng.params.items()
                if "embed_vision." in n and p.grad is not None and float(p.grad.abs().sum()) > 0
            ]
            aud_grads = [
                p.grad
                for n, p in g_eng.params.items()
                if "embed_audio." in n and p.grad is not None and float(p.grad.abs().sum()) > 0
            ]
            self.assertGreater(len(vis_grads), 0)
            self.assertGreater(len(aud_grads), 0)
            for name, param in g_eng.model.named_parameters():
                if ".vision_tower." in name or ".audio_tower." in name:
                    self.assertIsNone(param.grad)

    def test_multimodal_dpo_distill_and_reward_recipes_e2e(self) -> None:
        img_red = f"data:image/png;base64,{_make_img_b64(width=32, height=32, color=(220, 30, 30))}"
        img_blue = f"data:image/png;base64,{_make_img_b64(width=32, height=32, color=(30, 40, 220))}"
        wav_b64 = _make_wav_b64(duration_s=0.25, sample_rate=16000)

        dpo_qwen_records = [
            {
                "id": f"dpo-{i}",
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_red if i % 2 == 0 else img_blue}},
                            {"type": "text", "text": "What color?"},
                        ],
                    }
                ],
                "chosen": [{"role": "assistant", "content": "red" if i % 2 == 0 else "blue"}],
                "rejected": [{"role": "assistant", "content": "blue" if i % 2 == 0 else "red"}],
            }
            for i in range(4)
        ]

        dpo_gemma_records = [
            {
                "id": f"g-dpo-{i}",
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_red}},
                            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                            {"type": "text", "text": "What did you see and hear?"},
                        ],
                    }
                ],
                "chosen": [{"role": "assistant", "content": "red chime"}],
                "rejected": [{"role": "assistant", "content": "blue dog"}],
            }
            for i in range(4)
        ]

        distill_records = [
            {
                "id": f"dist-{i}",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_red if i % 2 == 0 else img_blue}},
                            {"type": "text", "text": "Describe"},
                        ],
                    },
                    {"role": "assistant", "content": "red square" if i % 2 == 0 else "blue square"},
                ],
            }
            for i in range(4)
        ]

        reward_records = [
            {
                "id": f"rew-pair-{i}",
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_red}},
                            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                            {"type": "text", "text": "Describe"},
                        ],
                    }
                ],
                "chosen": [{"role": "assistant", "content": "red chime"}],
                "rejected": [{"role": "assistant", "content": "blue cat"}],
            }
            for i in range(3)
        ] + [
            {
                "id": f"rew-pt-{i}",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_blue}},
                            {"type": "text", "text": "Describe"},
                        ],
                    },
                    {"role": "assistant", "content": "blue square"},
                ],
                "scores": {"quality": 1.0 if i % 2 == 0 else 0.0},
            }
            for i in range(3)
        ]

        with mock.patch.dict(os.environ, self._env_paths()):
            # 1. Multimodal DPO on Qwen3.5 (images + train_multimodal_projector=True)
            dpo_q = run_recipe(
                "dpo",
                {
                    "model": "qwen/qwen3.5-2b",
                    "batch_size": 2,
                    "epochs": 1,
                    "lr": 1e-2,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": True},
                    "split": {"eval_fraction": 0.25, "seed": 1},
                },
                dpo_qwen_records,
                self.tmpdir() / "dpo_qwen",
            )
            self.assertEqual(dpo_q.status, "completed")
            self.assertEqual(dpo_q.manifest["modalities"], ["text", "image"])
            self.assertTrue(dpo_q.manifest["adapter"]["train_multimodal_projector"])
            self.assertIn("model.visual.merger.linear_fc1", dpo_q.manifest["adapter"]["target_modules"])
            self.assertIsNotNone(dpo_q.eval_report["eval_loss"])
            self.assertTrue(math.isfinite(dpo_q.eval_report["eval_loss"]))

            # 2. Multimodal DPO on Gemma 4 E (images + audio + train_multimodal_projector=True)
            dpo_g = run_recipe(
                "dpo",
                {
                    "model": "google/gemma-4-e2b-it",
                    "batch_size": 2,
                    "epochs": 1,
                    "lr": 1e-2,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": True},
                    "split": {"eval_fraction": 0.25, "seed": 1},
                },
                dpo_gemma_records,
                self.tmpdir() / "dpo_gemma",
            )
            self.assertEqual(dpo_g.status, "completed")
            self.assertEqual(dpo_g.manifest["modalities"], ["text", "image", "audio"])
            self.assertTrue(dpo_g.manifest["adapter"]["train_multimodal_projector"])
            self.assertIsNotNone(dpo_g.eval_report["eval_loss"])

            # 3. Multimodal DPO media-truncation guard
            long_mm_dpo = {
                "id": "dpo-mm-long",
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe image color " * 25},
                            {"type": "image_url", "image_url": {"url": img_red}},
                        ],
                    }
                ],
                "chosen": [{"role": "assistant", "content": "red"}],
                "rejected": [{"role": "assistant", "content": "blue"}],
            }
            dpo_trunc = run_recipe(
                "dpo",
                {
                    "model": "qwen/qwen3.5-2b",
                    "batch_size": 2,
                    "epochs": 1,
                    "lr": 1e-2,
                    "max_seq_len": 48,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
                    "split": {"eval_fraction": 0.0, "seed": 1},
                },
                [
                    long_mm_dpo,
                    {
                        "id": "text-ok",
                        "prompt": [{"role": "user", "content": "hi"}],
                        "chosen": [{"role": "assistant", "content": "red"}],
                        "rejected": [{"role": "assistant", "content": "blue"}],
                    },
                ],
                self.tmpdir() / "dpo_trunc",
            )
            self.assertEqual(dpo_trunc.eval_report["skipped_media_truncated"], 1)

            # 4. Multimodal Off-Policy Distill on Qwen3.5 (with train_multimodal_projector=True)
            dist_off = run_recipe(
                "distill",
                {
                    "model": "qwen/qwen3.5-2b",
                    "batch_size": 2,
                    "epochs": 1,
                    "lr": 1e-2,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": True},
                    "recipe_params": {"teacher": "qwen/qwen3.5-9b", "rollout": {"kind": "off_policy"}},
                    "split": {"eval_fraction": 0.25, "seed": 1},
                },
                distill_records,
                self.tmpdir() / "dist_off",
            )
            self.assertEqual(dist_off.status, "completed")
            self.assertEqual(dist_off.manifest["modalities"], ["text", "image"])
            self.assertTrue(dist_off.manifest["adapter"]["train_multimodal_projector"])
            self.assertEqual(dist_off.eval_report["rollout"], "off_policy")
            self.assertIsNotNone(dist_off.eval_report["eval_loss"])

            # 5. On-Policy Distill rejects multimodal records cleanly
            with self.assertRaisesRegex(RecipeDataError, "OffPolicy"):
                run_recipe(
                    "distill",
                    {
                        "model": "qwen/qwen3.5-2b",
                        "batch_size": 2,
                        "epochs": 1,
                        "lr": 1e-2,
                        "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
                        "recipe_params": {
                            "teacher": "qwen/qwen3.5-2b",
                            "context_text": "secret",
                            "rollout": {"kind": "on_policy", "max_new_tokens": 8},
                        },
                        "split": {"eval_fraction": 0.0, "seed": 1},
                    },
                    distill_records,
                    self.tmpdir() / "dist_on_bad",
                )

            # 6. Multimodal Reward (pairwise + pointwise on Gemma 4 E with images + audio + projector LoRA)
            rew_g = run_recipe(
                "reward",
                {
                    "model": "google/gemma-4-e2b-it",
                    "batch_size": 2,
                    "epochs": 1,
                    "lr": 1e-2,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": True},
                    "recipe_params": {"rubric": "quality"},
                    "split": {"eval_fraction": 0.25, "seed": 1},
                },
                reward_records,
                self.tmpdir() / "rew_gemma",
            )
            self.assertEqual(rew_g.status, "completed")
            self.assertEqual(rew_g.artifact_format, "reward_bundle")
            self.assertEqual(rew_g.manifest["modalities"], ["text", "image", "audio"])
            self.assertTrue(rew_g.manifest["adapter"]["train_multimodal_projector"])
            rew_cfg = json.loads((rew_g.artifact_dir / "reward_config.json").read_text())
            self.assertEqual(rew_cfg["modalities"], ["text", "image", "audio"])
            self.assertTrue(rew_cfg["adapter"]["train_multimodal_projector"])
            self.assertIsNotNone(rew_g.eval_report["eval_loss"])

            # 7. Multimodal Reward left-truncation guard skips records whose media tokens would be dropped
            rew_trunc = run_recipe(
                "reward",
                {
                    "model": "qwen/qwen3.5-2b",
                    "batch_size": 2,
                    "epochs": 1,
                    "lr": 1e-2,
                    "max_seq_len": 48,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
                    "recipe_params": {"rubric": "quality"},
                    "split": {"eval_fraction": 0.0, "seed": 1},
                },
                [
                    {
                        "id": "rew-mm-pair-long",
                        "prompt": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": img_red}},
                                    {"type": "text", "text": "describe image color " * 25},
                                ],
                            }
                        ],
                        "chosen": [{"role": "assistant", "content": "red"}],
                        "rejected": [{"role": "assistant", "content": "blue"}],
                    },
                    {
                        "id": "rew-mm-pt-long",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": img_red}},
                                    {"type": "text", "text": "describe image color " * 25},
                                ],
                            },
                            {"role": "assistant", "content": "red square"},
                        ],
                        "scores": {"quality": 1.0},
                    },
                    {
                        "id": "rew-text-ok",
                        "prompt": [{"role": "user", "content": "hi"}],
                        "chosen": [{"role": "assistant", "content": "red"}],
                        "rejected": [{"role": "assistant", "content": "blue"}],
                    },
                ],
                self.tmpdir() / "rew_trunc",
            )
            self.assertEqual(rew_trunc.eval_report["skipped_media_truncated"], 2)

            # 8. If chosen succeeds (with image + text truncation) but rejected raises MediaTruncationError,
            # the dropped pair must NOT inflate truncated or pollute observed_modalities.
            rew_half_drop = run_recipe(
                "reward",
                {
                    "model": "qwen/qwen3.5-2b",
                    "batch_size": 2,
                    "epochs": 1,
                    "lr": 1e-2,
                    "max_seq_len": 48,
                    "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
                    "split": {"eval_fraction": 0.0, "seed": 1},
                },
                [
                    {
                        "id": "rew-half-drop",
                        "prompt": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": img_red}},
                                    {"type": "text", "text": "ok"},
                                ],
                            }
                        ],
                        "chosen": [{"role": "assistant", "content": "red"}],
                        "rejected": [{"role": "assistant", "content": "blue " * 30}],
                    },
                    {
                        "id": "rew-text-only-survivor",
                        "prompt": [{"role": "user", "content": "hi"}],
                        "chosen": [{"role": "assistant", "content": "yes"}],
                        "rejected": [{"role": "assistant", "content": "no"}],
                    },
                ],
                self.tmpdir() / "rew_half_drop",
            )
            self.assertEqual(rew_half_drop.eval_report["skipped_media_truncated"], 1)
            self.assertEqual(rew_half_drop.eval_report["truncated"], 0)
            self.assertEqual(rew_half_drop.manifest["modalities"], ["text"])


if __name__ == "__main__":
    unittest.main()
