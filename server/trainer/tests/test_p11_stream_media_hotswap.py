"""Tests for Phase 11 Wave 1B trainer features: 32K context + Qwen3.5 vLLM default,
token-by-token streaming (HFSampler + VLLMSampler + _ChunkSender), content-addressed
media_id caching/resolution, and warm LoRA checkpoint/artifact hot-swapping."""

from __future__ import annotations

import base64
import io
import os
import socket
import struct
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch

from helpers import TorchCase
from test_engine import engine as build_engine


def _tiny_png_bytes() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(12, 34, 56)).save(buf, format="PNG")
    return buf.getvalue()


def _tiny_wav_bytes() -> bytes:
    sr = 16000
    n = int(sr * 0.1)
    pcm = struct.pack(f"<{n}h", *([0] * n))
    data_len = len(pcm)
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    riff_size = 4 + (8 + len(fmt)) + (8 + data_len)
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", data_len) + pcm


class ContextAndVllmDefaultTests(unittest.TestCase):
    def test_qwen35_in_default_vllm_allow_archs(self) -> None:
        from grad_trainer.sampler import DEFAULT_VLLM_ALLOW_ARCHS

        self.assertIn("Qwen3_5ForConditionalGeneration", DEFAULT_VLLM_ALLOW_ARCHS)
        self.assertIn("Qwen3ForCausalLM", DEFAULT_VLLM_ALLOW_ARCHS)

    def test_text_max_len_uses_model_max_position_embeddings(self) -> None:
        from grad_trainer.backends import torch_common as tc

        cfg_256k = SimpleNamespace(max_position_embeddings=262144)
        self.assertEqual(tc.text_max_len(cfg_256k, None), 262144)
        self.assertEqual(tc.text_max_len(cfg_256k, 16384), 16384)
        self.assertEqual(tc.text_max_len(cfg_256k, 65536), 65536)
        self.assertEqual(tc.text_max_len(cfg_256k, 300000), 262144)
        cfg_4k = SimpleNamespace(max_position_embeddings=4096)
        self.assertEqual(tc.text_max_len(cfg_4k, None), 4096)

    def test_vllm_max_model_len_and_env_override(self) -> None:
        from grad_trainer.errors import RecipeConfigError
        from grad_trainer.sampler import _vllm_max_model_len

        fake_engine = SimpleNamespace(
            max_len=262144,
            lm=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=262144)),
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GRAD_VLLM_MAX_MODEL_LEN", None)
            self.assertEqual(_vllm_max_model_len(fake_engine), 262144)  # type: ignore[arg-type]

        with mock.patch.dict(os.environ, {"GRAD_VLLM_MAX_MODEL_LEN": "12288"}):
            self.assertEqual(_vllm_max_model_len(fake_engine), 12288)  # type: ignore[arg-type]

        with mock.patch.dict(os.environ, {"GRAD_VLLM_MAX_MODEL_LEN": "0"}):
            with self.assertRaises(RecipeConfigError):
                _vllm_max_model_len(fake_engine)  # type: ignore[arg-type]

        with mock.patch.dict(os.environ, {"GRAD_VLLM_MAX_MODEL_LEN": "not-a-number"}):
            with self.assertRaises(RecipeConfigError):
                _vllm_max_model_len(fake_engine)  # type: ignore[arg-type]

    def test_vllm_max_model_len_respects_gpu_kv_budget(self) -> None:
        from grad_trainer.sampler import _GiB, _vllm_max_model_len

        # Qwen3.5-9B-like hybrid config: 32 layers, 8 full_attention, 4 KV heads, head_dim 256 -> 32 KiB/tok
        hybrid_cfg = SimpleNamespace(
            max_position_embeddings=262144,
            num_hidden_layers=32,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=256,
            layer_types=["linear_attention"] * 24 + ["full_attention"] * 8,
        )
        hybrid_engine = SimpleNamespace(max_len=262144, lm=SimpleNamespace(config=hybrid_cfg))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GRAD_VLLM_MAX_MODEL_LEN", None)
            # H100 80 GiB coresident (0.45 = 36 GiB): 18 GiB weights + 3 GiB overhead -> 15 GiB * 0.85 = 12.75 GiB -> fits full 256K
            self.assertEqual(
                _vllm_max_model_len(
                    hybrid_engine,  # type: ignore[arg-type]
                    total_vram=80 * _GiB,
                    gpu_memory_utilization=0.45,
                    base_bytes=18 * _GiB,
                ),
                262144,
            )

            # Dense 14B on H100 80 GiB sleep (0.55 = 44 GiB): 28 GiB weights, 160 KiB/tok -> ~11 GiB usable -> capped below 256K
            dense_cfg = SimpleNamespace(
                max_position_embeddings=262144,
                num_hidden_layers=40,
                num_attention_heads=40,
                num_key_value_heads=8,
                head_dim=128,
            )
            dense_engine = SimpleNamespace(max_len=262144, lm=SimpleNamespace(config=dense_cfg))
            capped = _vllm_max_model_len(
                dense_engine,  # type: ignore[arg-type]
                total_vram=80 * _GiB,
                gpu_memory_utilization=0.55,
                base_bytes=28 * _GiB,
            )
            self.assertGreaterEqual(capped, 65536)
            self.assertLess(capped, 262144)
            self.assertEqual(capped % 256, 0)

            # Explicit GRAD_VLLM_MAX_MODEL_LEN still overrides the KV-budget cap.
            with mock.patch.dict(os.environ, {"GRAD_VLLM_MAX_MODEL_LEN": "131072"}):
                self.assertEqual(
                    _vllm_max_model_len(
                        dense_engine,  # type: ignore[arg-type]
                        total_vram=80 * _GiB,
                        gpu_memory_utilization=0.55,
                        base_bytes=28 * _GiB,
                    ),
                    131072,
                )

    def test_estimate_kv_bytes_accounts_for_hybrid_linear_attention_layers(self) -> None:
        from grad_trainer.sampler import _estimate_kv_bytes_per_token

        hybrid_cfg = SimpleNamespace(
            num_hidden_layers=32,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=256,
            layer_types=["linear_attention"] * 24 + ["full_attention"] * 8,
        )
        # 8 full-attention layers * 2 (K+V) * 4 kv_heads * 256 head_dim * 2 bytes = 32768
        self.assertEqual(_estimate_kv_bytes_per_token(hybrid_cfg), 32768)

    def test_engine_varlen_packing_respects_micro_batch_tokens_at_256k_max_len(self) -> None:
        import numpy as np

        from grad_trainer.engine import Datum, LoraEngine

        eng = object.__new__(LoraEngine)
        eng.max_len = 262144
        eng.micro_batch_tokens = 16384
        eng.varlen = True

        # 32 examples of 2048 tokens (65536 total) must pack into 4 micro-batches of <=16384, not one 65536-token row.
        datums = [Datum(tokens=np.ones(2048, dtype=np.int64)) for _ in range(32)]
        masks = [np.ones(2048, dtype=bool) for _ in range(32)]
        _, groups = eng._plan_micro(datums, masks)
        self.assertEqual(len(groups), 4)
        for group in groups:
            total = sum(len(datums[i].tokens) for row in group for i in row)
            self.assertLessEqual(total, 16384)

        # A single 65536-token sequence exceeds micro_batch_tokens and lands alone while shorter examples stay packed to <=16384.
        mixed = [Datum(tokens=np.ones(65536, dtype=np.int64))] + [Datum(tokens=np.ones(2048, dtype=np.int64)) for _ in range(10)]
        mixed_masks = [np.ones(len(d.tokens), dtype=bool) for d in mixed]
        _, mixed_groups = eng._plan_micro(mixed, mixed_masks)
        group_totals = sorted(sum(len(mixed[i].tokens) for row in g for i in row) for g in mixed_groups)
        self.assertEqual(group_totals, [4096, 16384, 65536])

    def test_masked_media_keeps_text_packing(self) -> None:
        import numpy as np

        from grad_trainer.engine import Datum, LoraEngine
        from grad_trainer.multimodal import MediaItem

        eng = object.__new__(LoraEngine)
        eng.max_len = eng.micro_batch_tokens = 128
        eng.varlen = True
        tokens = np.arange(16)
        text = Datum(tokens=tokens)
        image = Datum(tokens=tokens, media=(MediaItem("image", "image/png", b""),))
        masks = [np.ones(16, bool)] * 4 + [np.zeros(16, bool)] * 2
        for paired in (False, True):
            examples, groups = eng._plan_micro([text] * 4 + [image, image], masks, paired=paired)
            self.assertEqual(list(examples), [0, 1, 2, 3])
            self.assertEqual(len(groups), 1)
            self.assertEqual(sum(groups[0], []), [0, 1, 2, 3])

        # Scoring still needs the image, but it must not change text packing.
        batch = [text, image, text, text]
        examples, scored = eng._plan_micro(batch, masks[:4])
        _, trained = eng._plan_micro(batch, [masks[0], masks[-1], masks[0], masks[0]])
        self.assertEqual(trained, [[[0, 2, 3]]])
        self.assertEqual(scored, trained + [[[1]]])
        # Exercise collation on CPU, stopping just before the attention kernels.
        from grad_trainer.backends.runtime import AdapterPrecision

        eng.device, eng.pad_id = torch.device("cpu"), 0
        eng.precision = AdapterPrecision(eng.device)
        eng.processor = eng.lm = None
        with (
            mock.patch("grad_trainer.engine.build_mm_inputs", return_value={}) as build_media,
            mock.patch("grad_trainer.engine.tc.packed_token_logprobs", side_effect=lambda lm, b, *a, **kw: b),
        ):
            packed, padded = eng._run_groups(batch, examples, scored, {}, grad=False, abort=None)
        self.assertEqual(packed.cu_seqlens.tolist(), [0, 16, 32, 48])
        self.assertIsNone(padded.cu_seqlens)
        build_media.assert_called_once()
        self.assertEqual(build_media.call_args.args[3], [image.media])

        _, paired_groups = eng._plan_micro(batch, masks[:4], paired=True)
        self.assertEqual(paired_groups, [[[0], [1]], [[2, 3]]])
        pairs = [text] * 4 + [image, text] + [text] * 4
        _, paired_groups = eng._plan_micro(pairs, [masks[0]] * len(pairs), paired=True)
        self.assertEqual(paired_groups, [[[0, 1], [2, 3]], [[4], [5]], [[6, 7], [8, 9]]])
        eng.varlen = False
        _, padded_groups = eng._plan_micro(batch, masks[:4])
        self.assertEqual(padded_groups, [[[0], [1], [2], [3]]])

    def test_vllm_kv_capacity_retry_helper_and_effective_sample_limit(self) -> None:
        from grad_trainer._vllm_worker import _is_kv_capacity_error, _next_retry_max_model_len
        from grad_trainer.session import _effective_sample_max_len

        err = ValueError(
            "The model's max seq len (72192) is larger than the maximum number of tokens "
            "that can be stored in KV cache (54016). Try decreasing max_model_len."
        )
        self.assertTrue(_is_kv_capacity_error(err))
        self.assertEqual(_next_retry_max_model_len(72192, err), 54016)
        v1_err = ValueError(
            "To serve at least one request with the models's max seq len (262144), "
            "(24.00 GiB KV cache is needed, which is larger than the available KV cache memory (4.00 GiB). "
            "Based on the available memory, the estimated maximum model length is 30000."
        )
        self.assertTrue(_is_kv_capacity_error(v1_err))
        self.assertEqual(_next_retry_max_model_len(262144, v1_err), 29952)
        self.assertEqual(
            _next_retry_max_model_len(72192, ValueError("max_model_len exceeds kv cache")),
            36096,
        )
        self.assertFalse(_is_kv_capacity_error(ValueError("unrelated error")))

        strict_eng = SimpleNamespace(
            max_len=262144,
            _sampler=SimpleNamespace(strict=True, max_model_len=72192),
        )
        auto_eng = SimpleNamespace(
            max_len=262144,
            _sampler=SimpleNamespace(strict=False, max_model_len=72192),
        )
        self.assertEqual(_effective_sample_max_len(strict_eng), 72192)  # type: ignore[arg-type]
        self.assertEqual(_effective_sample_max_len(auto_eng), 262144)  # type: ignore[arg-type]

    def test_estimate_kv_bytes_handles_heterogeneous_per_layer_config(self) -> None:
        from grad_trainer.sampler import _estimate_kv_bytes_per_token

        class _AmbiguousGlobalAttrError(ValueError):
            pass

        class _HeterogeneousTextConfig:
            def __init__(self) -> None:
                self.num_hidden_layers = 4
                self.num_attention_heads = 8
                self.num_key_value_heads = 1
                self.per_layer_config = [
                    SimpleNamespace(num_attention_heads=8, num_key_value_heads=1, head_dim=256),
                    SimpleNamespace(num_attention_heads=8, num_key_value_heads=1, head_dim=256),
                    SimpleNamespace(num_attention_heads=8, num_key_value_heads=1, head_dim=256),
                    SimpleNamespace(num_attention_heads=8, num_key_value_heads=1, head_dim=512),
                ]

            def __getattribute__(self, name: str) -> Any:
                if name == "head_dim":
                    raise _AmbiguousGlobalAttrError("'head_dim' is a per-layer attribute")
                return super().__getattribute__(name)

        class _CompositeConfig:
            def get_text_config(self) -> Any:
                return _HeterogeneousTextConfig()

        # 3 layers * (2 * 1 * 256 * 2) + 1 layer * (2 * 1 * 512 * 2) = 3072 + 2048 = 5120 bytes/tok
        self.assertEqual(_estimate_kv_bytes_per_token(_CompositeConfig()), 5120)

    def test_estimate_kv_bytes_edge_cases(self) -> None:
        from grad_trainer.sampler import _estimate_kv_bytes_per_token

        # Partial per_layer_config inherits global num_attention_heads/num_key_value_heads from text_cfg.
        partial_cfg = SimpleNamespace(
            num_hidden_layers=2,
            num_attention_heads=32,
            num_key_value_heads=4,
            hidden_size=4096,
            per_layer_config=[
                SimpleNamespace(head_dim=256),
                {"head_dim": 512},
            ],
        )
        # Layer 0: 2 * 4 * 256 * 2 = 4096; Layer 1: 2 * 4 * 512 * 2 = 8192 -> 12288
        self.assertEqual(_estimate_kv_bytes_per_token(partial_cfg), 12288)

        # head_dim=0 and non-divisible / tiny hidden_size < attn_heads never produce 0.
        tiny_cfg = SimpleNamespace(
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=2,
            hidden_size=12,
            head_dim=0,
        )
        # head_dim clamps to max(1, 12 // 16) = 1 -> 2 * 2 * 2 * 1 * 2 = 16
        self.assertEqual(_estimate_kv_bytes_per_token(tiny_cfg), 16)

        # Missing attributes entirely falls back cleanly to positive estimate.
        self.assertGreater(_estimate_kv_bytes_per_token(SimpleNamespace()), 0)

    def test_grpo_rollout_prompts_clips_when_strict_vllm_restarts_smaller(self) -> None:
        from grad_trainer.errors import RecipeConfigError
        from grad_trainer.recipes.grpo import GRPOTask

        current_limit = [100]
        task = GRPOTask.__new__(GRPOTask)
        task.max_len = 100
        task.settings = SimpleNamespace(max_tokens=20)
        task.engine = SimpleNamespace(sample_max_len=lambda: current_limit[0])

        items = [{"prompt_ids": list(range(70))}, {"prompt_ids": list(range(10))}]
        self.assertEqual(task._rollout_prompts(items), [list(range(70)), list(range(10))])

        # Worker restarts with a smaller profiled KV cache limit (60 -> prompt budget 40).
        current_limit[0] = 60
        self.assertEqual(task._rollout_prompts(items), [list(range(30, 70)), list(range(10))])

        # If the restarted limit no longer fits even max_tokens, raise a clear config error.
        current_limit[0] = 20
        with self.assertRaises(RecipeConfigError):
            task._rollout_prompts(items)



class StreamingTests(TorchCase):
    def test_incremental_decoder_holds_incomplete_utf8(self) -> None:
        from grad_trainer.sampler import _IncrementalDecoder

        class _FakeTok:
            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                if ids == [1]:
                    return "hi \ufffd"
                if ids == [1, 2]:
                    return "hi 😀"
                return ""

        dec = _IncrementalDecoder(_FakeTok())
        self.assertEqual(dec.push([1], final=False), "hi ")
        self.assertEqual(dec.push([2], final=True), "😀")

    def test_hf_sampler_streaming_matches_final_result(self) -> None:
        from grad_trainer.session import Session

        eng = build_engine(work_dir=self.tmpdir() / "hf-stream")
        try:
            sess = Session(eng)
            prompt = eng.prompt_tokens([{"role": "user", "content": "Say hello"}])
            b64_prompt = {
                "dtype": "int32",
                "b64": base64.b64encode(torch.tensor(prompt, dtype=torch.int32).numpy().tobytes()).decode("ascii"),
            }
            seen: list[dict[str, Any]] = []
            outcome = sess.sample(
                {
                    "prompts": [{"tokens": b64_prompt}],
                    "num_samples": 2,
                    "max_tokens": 8,
                    "temperature": 0.7,
                    "top_p": 1.0,
                    "seed": 42,
                    "stream": True,
                },
                on_chunk=lambda batch: seen.extend(batch),
            )
            self.assertTrue(seen, "Expected streaming chunks from HFSampler")
            samples = outcome.result["results"][0]["samples"]
            self.assertEqual(len(samples), 2)
            for idx, sample in enumerate(samples):
                toks = [t for c in seen if c["index"] == idx for t in c["delta_tokens"]]
                lps = [lp for c in seen if c["index"] == idx for lp in c["delta_logprobs"]]
                text = "".join(c["delta_text"] for c in seen if c["index"] == idx)
                done_flags = [c.get("done", False) for c in seen if c["index"] == idx]
                self.assertTrue(any(done_flags))
                final_toks = list(
                    torch.frombuffer(bytearray(base64.b64decode(sample["tokens"]["b64"])), dtype=torch.int32).tolist()
                )
                final_lps = list(
                    torch.frombuffer(bytearray(base64.b64decode(sample["logprobs"]["b64"])), dtype=torch.float32).tolist()
                )
                self.assertEqual(toks, final_toks)
                self.assertEqual(len(lps), len(final_lps))
                for a, b in zip(lps, final_lps):
                    self.assertAlmostEqual(a, b, places=4)
                self.assertEqual(text, sample["text"])

            # max_tokens == 0 still emits a done chunk cleanly.
            seen_zero: list[dict[str, Any]] = []
            sess.sample(
                {
                    "prompts": [{"tokens": b64_prompt}],
                    "num_samples": 1,
                    "max_tokens": 0,
                    "temperature": 0.0,
                    "stream": True,
                },
                on_chunk=lambda batch: seen_zero.extend(batch),
            )
            self.assertEqual(len(seen_zero), 1)
            self.assertTrue(seen_zero[0].get("done"))

            # Mixed context_full (budget <= 0) + active prompt under stream=True must not collide chunk indices.
            eot_id = int(eng.tokenizer.convert_tokens_to_ids("<|im_end|>"))
            full_tokens = [1, eot_id]
            full_b64 = {
                "dtype": "int32",
                "b64": base64.b64encode(torch.tensor(full_tokens, dtype=torch.int32).numpy().tobytes()).decode("ascii"),
            }
            seen_mixed: list[dict[str, Any]] = []
            mixed_out = sess.sample(
                {
                    "prompts": [
                        {
                            "continue": {
                                "tokens": full_b64,
                                "messages": [
                                    {"role": "user", "content": "hello " * eng.max_len},
                                    {"role": "assistant", "content": "ok"},
                                    {"role": "user", "content": "more"},
                                ],
                            }
                        },
                        {"tokens": b64_prompt},
                    ],
                    "num_samples": 1,
                    "max_tokens": 3,
                    "temperature": 0.0,
                    "stream": True,
                },
                on_chunk=lambda batch: seen_mixed.extend(batch),
            )
            self.assertEqual(mixed_out.result["results"][0]["samples"][0]["finish_reason"], "context_full")
            idx0 = [c for c in seen_mixed if c["index"] == 0]
            idx1 = [c for c in seen_mixed if c["index"] == 1]
            self.assertEqual(len(idx0), 1)
            self.assertEqual(idx0[0]["delta_tokens"], [])
            self.assertTrue(idx0[0].get("done"))
            self.assertTrue(any(c["delta_tokens"] for c in idx1))
            self.assertTrue(any(c.get("done") for c in idx1))
        finally:
            eng.close()

    def test_vllm_worker_delta_streaming_reconstructs_exact_final(self) -> None:
        from grad_trainer import _vllm_worker as vw

        class _FakeParams:
            def __init__(self, **kwargs: Any) -> None:
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class _FakePrompt:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class _FakeEngine:
            def __init__(self) -> None:
                self._reqs: dict[str, int] = {}

            def add_request(self, rid: str, prompt: Any, params: Any, lora_request: Any = None) -> None:
                self._reqs[rid] = 0

            def has_unfinished_requests(self) -> bool:
                return bool(self._reqs)

            def step(self) -> list[Any]:
                outs = []
                for rid in list(self._reqs):
                    step_i = self._reqs[rid]
                    self._reqs[rid] = step_i + 1
                    tok = 100 + step_i
                    lp = -0.1 * (step_i + 1)
                    finished = step_i == 5
                    if finished:
                        del self._reqs[rid]
                    outs.append(
                        SimpleNamespace(
                            request_id=rid,
                            finished=finished,
                            prompt_logprobs=[None, -0.5, -0.4] if step_i == 0 else None,
                            outputs=[
                                SimpleNamespace(
                                    index=0,
                                    token_ids=[tok],
                                    logprobs=[lp],
                                    finish_reason="stop" if finished else None,
                                )
                            ],
                        )
                    )
                return outs

        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        received_deltas: list[dict[str, Any]] = []
        result_box: list[dict[str, Any]] = []

        def _reader() -> None:
            while True:
                msg = vw.recv_msg(parent)
                if msg.get("type") == "delta":
                    received_deltas.extend(msg["chunks"])
                else:
                    result_box.append(msg)
                    return

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        try:
            with mock.patch.object(vw, "_delta_output_kind", return_value="DELTA"):
                reply = vw._run_sample(
                    child,
                    _FakeEngine(),
                    _FakeParams,
                    _FakePrompt,
                    lambda n, i, p: (n, i, p),
                    {
                        "req_seq": 7,
                        "items": [
                            {
                                "prompt_tokens": [1, 2, 3],
                                "num_samples": 1,
                                "max_tokens": 6,
                                "temperature": 0.8,
                                "top_p": 1.0,
                                "stop_ids": [],
                                "stop_strings": [],
                                "prompt_logprobs": True,
                                "stream": True,
                            }
                        ],
                    },
                )
            vw.send_msg(child, reply)
            t.join(timeout=5.0)
        finally:
            parent.close()
            child.close()

        self.assertTrue(result_box and result_box[0]["ok"])
        final = result_box[0]["results"][0][0]
        self.assertEqual(final["tokens"], [100, 101, 102, 103, 104, 105])
        self.assertEqual(final["finish_reason"], "stop")
        self.assertEqual(result_box[0]["prompt_logprobs"][0], [0.0, -0.5, -0.4])
        delta_toks = [tok for c in received_deltas for tok in c["tokens"]]
        self.assertEqual(delta_toks, [100, 101, 102, 103, 104, 105])
        self.assertTrue(any(c.get("done") for c in received_deltas))

    def test_chunk_sender_sequences_and_swallows_errors(self) -> None:
        from grad_trainer.session import _ChunkSender

        posted: list[tuple[str, int, list[dict[str, Any]]]] = []

        def _post(op_id: str, start_seq: int, chunks: list[dict[str, Any]]) -> None:
            if start_seq == 3:
                raise RuntimeError("transient post failure")
            posted.append((op_id, start_seq, chunks))

        with ThreadPoolExecutor(max_workers=1) as pool:
            sender = _ChunkSender(pool, _post, "op_1")
            sender.send([{"index": 0, "delta_tokens": [1], "delta_text": "a"}, {"index": 0, "delta_tokens": [2], "delta_text": "b"}])
            sender.send([{"index": 0, "delta_tokens": [3], "delta_text": "c"}])
            sender.send([{"index": 0, "delta_tokens": [4], "delta_text": "d", "done": True}])
            sender.flush()

        self.assertEqual([(op, seq) for op, seq, _ in posted], [("op_1", 1), ("op_1", 4)])


class MediaRefAndCacheTests(unittest.TestCase):
    def test_media_cache_lru_and_templates_resolution(self) -> None:
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.multimodal import MediaCache, MediaItem, make_media_resolver
        from grad_trainer.templates import render_chat

        png = _tiny_png_bytes()
        wav = _tiny_wav_bytes()
        fetches: list[str] = []

        def _fetch(url: str, max_bytes: int) -> bytes:
            fetches.append(url)
            if url.endswith("img"):
                return png
            return wav

        cache = MediaCache(max_items=2, max_bytes=1024 * 1024)
        resolver = make_media_resolver(
            {
                "med_aaaaaaaaaaaaaaaaaaaaaaaa": "https://s3.local/img",
                "med_bbbbbbbbbbbbbbbbbbbbbbbb": "https://s3.local/wav",
            },
            _fetch,
            cache=cache,
        )

        # Resolve image + audio refs via render_chat on gemma4-e@1
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "grad://media/med_aaaaaaaaaaaaaaaaaaaaaaaa"}},
                    {"type": "input_audio", "input_audio": {"media_id": "med_bbbbbbbbbbbbbbbbbbbbbbbb", "format": "wav"}},
                    {"type": "text", "text": "describe both"},
                ],
            }
        ]
        rendered1 = render_chat(messages, template_revision="gemma4-e@1", add_generation_prompt=True, media_resolver=resolver)
        rendered2 = render_chat(messages, template_revision="gemma4-e@1", add_generation_prompt=True, media_resolver=resolver)
        self.assertEqual(len(rendered1.media), 2)
        self.assertEqual(rendered1.media[0].kind, "image")
        self.assertEqual(rendered1.media[1].kind, "audio")
        self.assertEqual(rendered2.media[0].raw_bytes, png)
        # Cached across repeated turns: only fetched once each!
        self.assertEqual(len(fetches), 2)

        # MediaItem.from_wire accepts media_id and rejects data+media_id together.
        wire_item = MediaItem.from_wire(
            {"kind": "image", "mime": "image/png", "media_id": "med_aaaaaaaaaaaaaaaaaaaaaaaa"},
            where="test",
            media_resolver=resolver,
        )
        self.assertEqual(wire_item.raw_bytes, png)
        self.assertEqual(len(fetches), 2)

        with self.assertRaises(RecipeDataError):
            MediaItem.from_wire(
                {
                    "kind": "image",
                    "mime": "image/png",
                    "media_id": "med_aaaaaaaaaaaaaaaaaaaaaaaa",
                    "data": base64.b64encode(png).decode("ascii"),
                },
                where="test",
                media_resolver=resolver,
            )

        with self.assertRaises(RecipeDataError):
            MediaItem.from_data_uri("grad://media/med_cccccccccccccccccccccccc", where="test", media_resolver=resolver)


class HotSwapAdapterTests(TorchCase):
    def test_adapter_cache_lru_and_hotswap_on_base_and_peft_engines(self) -> None:
        from grad_trainer.bundles import bundle_directory
        from grad_trainer.engine import LoraEngine
        from grad_trainer.session import CheckpointExpired, _AdapterCache, failed_op

        # 1. Build a real trained PEFT adapter bundle from a tiny engine.
        root = self.tmpdir()
        train_eng = build_engine(work_dir=root / "train-src")
        adapter_dir = root / "exported-adapter"
        bundle_path = root / "adapter.grad.tar.gz"
        try:
            # Perturb LoRA B weights so the adapter differs measurably from base.
            with torch.no_grad():
                for name, p in train_eng.params.items():
                    if "lora_B" in name:
                        p.fill_(0.25)
            train_eng.export_peft(adapter_dir)
            bundle_directory(
                adapter_dir,
                bundle_path,
                manifest=train_eng.manifest()
                | {
                    "kind": "final",
                    "format": "peft_lora",
                    "recipe_kind": "sft",
                    "step": 1,
                    "provenance": {"source": "trainer", "trainer_id": "trn_test"},
                },
            )
        finally:
            train_eng.close()

        # 2. Verify _AdapterCache LRU eviction and 0o700 perms.
        evicted: list[str] = []
        cache = _AdapterCache(root / "cache", max_entries=2, on_evict=evicted.append)
        try:
            def _dl(url: str, dest: Path) -> None:
                dest.write_bytes(bundle_path.read_bytes())

            p1 = cache.get_or_load("checkpoint:chk_1", "https://s3/1", _dl)
            p2 = cache.get_or_load("checkpoint:chk_2", "https://s3/2", _dl)
            # Hit moves chk_1 to MRU; loading chk_3 evicts chk_2.
            self.assertEqual(cache.get_or_load("checkpoint:chk_1", "https://s3/1", _dl), p1)
            p3 = cache.get_or_load("artifact:art_3", "https://s3/3", _dl)
            self.assertEqual(evicted, ["checkpoint:chk_2"])
            self.assertFalse(p2.exists())
            self.assertTrue(p1.exists() and p3.exists())
            self.assertEqual(os.stat(p1).st_mode & 0o777, 0o700)

            # 3. Verify hot-swap on a base-only sample_only LoraEngine (no initial LoRA!).
            sample_eng = LoraEngine.load(
                train_eng.resolved.model_id,
                {"rank": 4, "alpha": 8, "dropout": 0.0},
                device=torch.device("cpu"),
                seed=0,
                adapter_dir=None,
                sample_only=True,
                resolved=train_eng.resolved,
            )
            try:
                self.assertEqual(sample_eng.params, {})
                sample_eng.register_external_adapter("checkpoint:chk_1", p1)
                prompt = [1, 2, 3, 4]
                base_out = sample_eng.sample([prompt], num_samples=1, max_tokens=4, temperature=0.0, top_p=1.0, weights="base")[0][0]
                swap_out = sample_eng.sample([prompt], num_samples=1, max_tokens=4, temperature=0.0, top_p=1.0, weights="checkpoint:chk_1")[0][0]
                after_out = sample_eng.sample([prompt], num_samples=1, max_tokens=4, temperature=0.0, top_p=1.0, weights="base")[0][0]
                # Hot-swapped adapter changes logprobs vs base, and base is restored cleanly after!
                self.assertNotEqual(base_out["logprobs"], swap_out["logprobs"])
                self.assertEqual(base_out["logprobs"], after_out["logprobs"])
                self.assertEqual(base_out["tokens"], after_out["tokens"])
                sample_eng.evict_external_adapter("checkpoint:chk_1")
            finally:
                sample_eng.close()

            # 4. Verify hot-swap on a PeftModel sample_only LoraEngine (started with an adapter).
            peft_sample_eng = LoraEngine.load(
                train_eng.resolved.model_id,
                {"rank": 4, "alpha": 8, "dropout": 0.0},
                device=torch.device("cpu"),
                seed=0,
                adapter_dir=adapter_dir,
                sample_only=True,
                resolved=train_eng.resolved,
            )
            try:
                peft_sample_eng.register_external_adapter("artifact:art_3", p3)
                cur_out = peft_sample_eng.sample([[1, 2, 3, 4]], num_samples=1, max_tokens=3, temperature=0.0, top_p=1.0, weights="current")[0][0]
                ext_out = peft_sample_eng.sample([[1, 2, 3, 4]], num_samples=1, max_tokens=3, temperature=0.0, top_p=1.0, weights="artifact:art_3")[0][0]
                self.assertEqual(cur_out["tokens"], ext_out["tokens"])
            finally:
                peft_sample_eng.close()
        finally:
            cache.close()

        # 5. Verify CheckpointExpired maps to error code checkpoint_expired.
        err = failed_op("sample", CheckpointExpired("expired"), torch.device("cpu"))
        self.assertEqual(err["code"], "checkpoint_expired")

    def test_vllm_sampler_resolve_external_lora_on_base_only_engine(self) -> None:
        from grad_trainer.sampler import VLLMSampler

        fake_eng = SimpleNamespace(
            params={},
            snapshots={},
            _external_adapters={"checkpoint:chk_9": Path("/tmp/ext-chk9")},
            sample_only=True,
            sample_batch_tokens=4096,
            device=torch.device("cpu"),
            work_dir=None,
        )
        sampler = VLLMSampler(
            fake_eng,  # type: ignore[arg-type]
            python_bin="python3",
            memory_mode="coresident",
            gpu_memory_utilization=0.5,
        )
        lora1 = sampler._resolve_lora("checkpoint:chk_9")
        lora2 = sampler._resolve_lora("checkpoint:chk_9")
        self.assertIsNotNone(lora1)
        assert lora1 is not None and lora2 is not None
        self.assertEqual(lora1["id"], lora2["id"])
        self.assertEqual(lora1["path"], "/tmp/ext-chk9")
        self.assertIsNone(sampler._resolve_lora("base"))
        sampler.evict_adapter("checkpoint:chk_9")
        self.assertNotIn("checkpoint:chk_9", sampler._external_loras)

    def test_adapter_cache_prunes_trainer_state_and_rejects_tar_slip(self) -> None:
        import gzip
        import json
        import tarfile

        from grad_trainer.bundles import bundle_directory
        from grad_trainer.session import _AdapterCache

        root = self.tmpdir()
        src = root / "state-src"
        src.mkdir()
        (src / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8}))
        (src / "adapter_model.safetensors").write_bytes(b"stub")
        (src / "trainer_state").mkdir()
        (src / "trainer_state" / "state.pt").write_bytes(b"x" * 1024)
        bundle = root / "ckpt.grad.tar.gz"
        bundle_directory(src, bundle, manifest={"kind": "checkpoint", "format": "peft_lora"}, validate=False)

        cache = _AdapterCache(root / "cache", max_entries=2)
        try:
            extracted = cache.get_or_load("checkpoint:chk_state", "https://s3/s", lambda _u, d: d.write_bytes(bundle.read_bytes()))
            self.assertTrue((extracted / "adapter_config.json").is_file())
            self.assertFalse((extracted / "trainer_state").exists())

            # Malicious tar-slip archive must be rejected and leave no extracted files behind.
            bad_bundle = root / "bad.grad.tar.gz"
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
                with tarfile.open(fileobj=gz, mode="w") as tf:
                    info = tarfile.TarInfo(name="../escape.txt")
                    info.size = 4
                    tf.addfile(info, io.BytesIO(b"evil"))
            bad_bundle.write_bytes(buf.getvalue())
            with self.assertRaises(ValueError):
                cache.get_or_load("checkpoint:chk_bad", "https://s3/bad", lambda _u, d: d.write_bytes(bad_bundle.read_bytes()))
            self.assertFalse((root / "escape.txt").exists())
        finally:
            cache.close()

    def test_vllm_sampler_hotswap_projector_adapter_fallback_and_callback_cleanup(self) -> None:
        import json

        from grad_trainer import _vllm_worker as vw
        from grad_trainer.errors import RecipeConfigError
        from grad_trainer.sampler import SampleItem, VLLMSampler

        root = self.tmpdir()
        ext_dir = root / "ext-proj"
        ext_dir.mkdir()
        (ext_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "target_modules": ["q_proj", "model.visual.merger.linear_fc1"]})
        )

        # Fake LM with a merger linear layer so adapter_has_projector_targets returns True.
        class _FakeMerger(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear_fc1 = torch.nn.Linear(4, 4)

        class _FakeVisual(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.merger = _FakeMerger()

        class _FakeDecoder(torch.nn.Module):
            pass

        class _FakeInner(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.visual = _FakeVisual()
                self.language_model = _FakeDecoder()

        class _FakeLM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = _FakeInner()

            def get_decoder(self) -> torch.nn.Module:
                return self.model.language_model

        fake_eng = SimpleNamespace(
            lm=_FakeLM(),
            params={},
            snapshots={},
            _external_adapters={"checkpoint:chk_proj": ext_dir},
            sample_only=True,
            sample_batch_tokens=4096,
            device=torch.device("cpu"),
            work_dir=None,
        )
        item = SampleItem(
            prompt_tokens=[1, 2],
            num_samples=1,
            max_tokens=2,
            temperature=0.0,
            top_p=1.0,
            stop_ids=[],
            stop_strings=[],
            seed=1,
        )

        strict_sampler = VLLMSampler(
            fake_eng,  # type: ignore[arg-type]
            python_bin="python3",
            memory_mode="coresident",
            gpu_memory_utilization=0.5,
            strict=True,
        )
        with self.assertRaisesRegex(RecipeConfigError, "projector"):
            strict_sampler.sample_many([item], weights="checkpoint:chk_proj")

        auto_sampler = VLLMSampler(
            fake_eng,  # type: ignore[arg-type]
            python_bin="python3",
            memory_mode="coresident",
            gpu_memory_utilization=0.5,
            strict=False,
        )
        hf_calls: list[str] = []

        class _FakeHF:
            def __init__(self, _eng: Any) -> None:
                pass

            def sample_many(self, items: Any, *, weights: str, abort: Any = None, on_chunk: Any = None) -> list[list[dict[str, Any]]]:
                hf_calls.append(weights)
                return [[{"tokens": [7], "text": "ok", "logprobs": [-0.1], "finish_reason": "stop"}] for _ in items]

        with mock.patch("grad_trainer.sampler.HFSampler", _FakeHF):
            res = auto_sampler.sample_many([item], weights="checkpoint:chk_proj")
        self.assertEqual(hf_calls, ["checkpoint:chk_proj"])
        self.assertEqual(res[0][0]["tokens"], [7])
        # Does NOT permanently downgrade the warm VLLMSampler to HFSampler.
        self.assertIsNone(auto_sampler._fallback)

        # Exception inside on_delta during _sample_rpc cleans up the worker socket so IPC cannot desync.
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        rpc_sampler = VLLMSampler(
            fake_eng,  # type: ignore[arg-type]
            python_bin="python3",
            memory_mode="coresident",
            gpu_memory_utilization=0.5,
        )
        rpc_sampler._sock = parent
        try:
            vw.send_msg(child, {"type": "delta", "req_seq": 1, "chunks": [{"item_idx": 0, "index": 0, "tokens": [5], "logprobs": [-0.1]}]})
            with self.assertRaisesRegex(RuntimeError, "callback boom"):
                rpc_sampler._sample_rpc(
                    {"cmd": "sample", "req_seq": 1, "items": []},
                    abort=None,
                    on_delta=lambda _c: (_ for _ in ()).throw(RuntimeError("callback boom")),
                )
            self.assertIsNone(rpc_sampler._sock)
        finally:
            child.close()
            parent.close()


if __name__ == "__main__":
    unittest.main()
