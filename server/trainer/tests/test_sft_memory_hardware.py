"""Opt-in local SFT calibration with cached weights and the trainer dependencies.

From server/trainer, with GRAD_TRAINER_DEVICE=mps or cuda:0 (defaults to auto):
    GRAD_SFT_MEMORY_CALIBRATE=1 PYTHONPATH=. python -m unittest discover -s tests -p test_sft_memory_hardware.py

Select another catalog model with GRAD_SFT_MEMORY_MODEL. Each JSON line compares
two training steps against the estimate for that shape. Metal sampling can miss
brief peaks and measures driver allocations, unlike the CUDA allocator high-water mark.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch


def _measure(task, runtime, metal: bool) -> int:
    runtime.synchronize()
    runtime.empty_cache()
    stop = Event()

    def sample_driver() -> int:
        peak = runtime.driver_allocated_memory()
        while not stop.wait(0.005):
            peak = max(peak, runtime.driver_allocated_memory())
        return max(peak, runtime.driver_allocated_memory())

    if not metal:
        runtime.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=1) as pool:
        samples = pool.submit(sample_driver) if metal else None
        try:
            # AdamW allocates its moments on step one. Step two retains them during backward.
            for _ in range(2):
                task.train_step(list(range(task.num_train_items())), task.spec.lr)
            runtime.synchronize()
        finally:
            stop.set()
        return samples.result() if samples else runtime.max_memory_reserved()


@unittest.skipUnless(os.environ.get("GRAD_SFT_MEMORY_CALIBRATE") == "1", "opt-in hardware calibration")
class SFTMemoryHardwareTests(unittest.TestCase):
    @patch.dict(os.environ, GRAD_OFFLINE="1", GRAD_MODELS_MIRROR="", GRAD_SAMPLER="hf")
    def test_sft_peak(self) -> None:
        import torch

        from grad_trainer.gpu import release_gpu_memory
        from grad_trainer.placement import resolve_device

        device = resolve_device(os.environ.get("GRAD_TRAINER_DEVICE", "auto"))
        if device.id != "mps" and not device.id.startswith("cuda:"):
            self.skipTest("requires Apple Metal or NVIDIA CUDA")
        device.activate()
        model = os.environ.get("GRAD_SFT_MEMORY_MODEL", "qwen/qwen3.5-0.8b")
        catalog = json.loads((Path(__file__).resolve().parents[3] / "core/data/catalog.json").read_text())
        entry = next(row for row in catalog if row["id"] == model)
        metal = device.id == "mps"
        runtime = torch.mps if metal else torch.cuda
        for width, batches in [(128, (1, 2)), (512, (1, 2)), (2048, (2, 8))]:
            for batch in batches:
                with self.subTest(width=width, batch=batch), tempfile.TemporaryDirectory() as work:
                    release_gpu_memory()
                    self._compare(device, runtime, entry, width, batch, Path(work))
        release_gpu_memory()

    def _compare(self, device, runtime, entry, width, batch, work) -> None:
        from grad_trainer.backends.torch_common import library_versions, pick_dtype
        from grad_trainer.config import parse_train_spec
        from grad_trainer.recipes.sft import SFTTask
        from grad_trainer.sft_memory import estimate

        config = {
            "recipe_kind": "sft", "model": entry["id"], "batch_size": batch, "max_seq_len": width,
            "adapter": {"kind": "lora", "rank": 32, "alpha": 32},
        }
        workload = {
            "max_tokens": width, "train_items": batch, "context_tokens": entry["max_context_tokens"],
            "weights_gb": entry["profile"]["weights_gb"], "param_billions": entry["param_billions"],
        }
        plan = estimate(config, workload, device)
        self.assertIsNotNone(plan)
        if plan["over_target"]:
            self.skipTest("predicted peak exceeds scheduling budget")
        config["micro_batch_tokens"] = plan["micro_batch_tokens"]
        # Truncate the synthetic assistant text to get identical, known padded row lengths.
        records = [{"prompt": "Repeat.", "completion": " word" * (2 * width)} for _ in range(batch)]
        task = SFTTask(parse_train_spec("sft", config), records, [], work)
        try:
            lengths = [task.item_tokens(i) for i in range(task.num_train_items())]
            self.assertEqual(lengths, [width] * batch)
            self.assertEqual(task.engine.micro_batch_tokens, plan["micro_batch_tokens"])
            task.engine.micro_batch_alignment = plan["row_alignment"]
            metal = device.id == "mps"
            measured = _measure(task, runtime, metal) / 2**30
            self.assertGreater(measured, 0)
            print(json.dumps({
                "device": device.id, "hardware": device.name, "budget_gib": device.memory_gib,
                "model": entry["id"], "rank": config["adapter"]["rank"], "dtype": str(pick_dtype(task.device)),
                "versions": library_versions(),
                "batch_size": batch, "row_tokens": lengths, "micro_batch_tokens": task.engine.micro_batch_tokens,
                "metric": "sampled_driver_allocated" if metal else "max_memory_reserved",
                "measured_gib": round(measured, 3), "estimated_gib": plan["peak_gib"],
                "error_pct": round(100 * (plan["peak_gib"] / measured - 1), 2),
            }), flush=True)
        finally:
            task.engine.close()


@unittest.skipUnless(os.environ.get("GRAD_SFT_STORAGE_PROBE") == "1", "opt-in FP32 storage probe")
class SavedStorageTests(unittest.TestCase):
    def test_reference_decoder_storage(self) -> None:
        """Reproduce the FP32 saved-tensor coefficients without model weights or a GPU."""
        import math

        import torch
        from peft import LoraConfig, get_peft_model
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextConfig

        from grad_trainer.sft_memory import _PROFILES

        for model, shape in _PROFILES.items():
            mlp, kv_heads, value_heads = {
                1024: (3584, 2, 16), 2048: (6144, 2, 16), 2560: (9216, 4, 32),
                4096: (12288, 4, 32), 5120: (17408, 4, 48),
            }[shape.hidden]
            saved = params = 0
            for kind, count in (("linear_attention", 3), ("full_attention", 1)):
                cfg = Qwen3_5TextConfig(
                    num_hidden_layers=1, layer_types=[kind], hidden_size=shape.hidden, intermediate_size=mlp,
                    num_attention_heads=shape.heads, num_key_value_heads=kv_heads, head_dim=256,
                    linear_num_key_heads=16, linear_num_value_heads=value_heads,
                    linear_key_head_dim=128, linear_value_head_dim=128,
                )
                cfg._attn_implementation = "sdpa"
                targets = ["gate_proj", "up_proj", "down_proj"]
                if kind == "full_attention":
                    targets.extend(["q_proj", "k_proj", "v_proj", "o_proj"])
                layer = get_peft_model(Qwen3_5DecoderLayer(cfg, 0), LoraConfig(r=32, target_modules=targets))
                params += count * sum(p.numel() for p in layer.parameters() if p.requires_grad) // 32
                per_token = []
                for width in (128, 512):
                    storage = {p.untyped_storage().data_ptr(): 0 for p in layer.parameters()}

                    def save(tensor):
                        buf = tensor.untyped_storage()
                        storage.setdefault(buf.data_ptr(), buf.nbytes())
                        return tensor

                    x = torch.randn(1, width, shape.hidden, requires_grad=True)
                    rope = torch.randn(1, width, 64)
                    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
                        output = layer(x, position_embeddings=(rope, rope))
                    per_token.append(sum(storage.values()) / width)
                    del output
                saved += count * max(per_token)
                del layer
            self.assertEqual(params * shape.layers // 4, shape.adapter_params_per_rank, model)
            self.assertEqual(math.ceil(saved * (shape.layers // 4) / 1024), shape.saved_kib_per_token, model)
