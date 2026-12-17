"""Local SFT estimates use synthetic shapes, including the reported Metal budget."""

import json
import sys
import types
import unittest
from unittest.mock import patch

from grad_trainer import direct
from grad_trainer.placement import Device
from grad_trainer.sft_memory import estimate

METAL = Device("mps", "Apple Metal", 25.9)
CUDA = Device("cuda:0", "H100", 79.6)
CONFIG = {"recipe_kind": "sft", "model": "qwen/qwen3.5-0.8b", "batch_size": 8, "adapter": {"rank": 32}}
WORK = {"max_tokens": 2048, "context_tokens": 262144, "train_items": 32, "weights_gb": 1.7, "param_billions": 0.8}


def preview(device=METAL, workload=WORK, **changes):
    return direct.plan({
        "resolved_config": {**CONFIG, **changes}, "sft_workload": workload,
        "min_gpu_memory_gb": 12, "warnings": [],
    }, device)


class SFTMemoryTests(unittest.TestCase):
    def test_metal_sizes_the_same_batch_without_loading_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            plan = preview()
            smaller = preview(batch_size=2)["sft_memory"]
        self.assertEqual(plan["resolved_config"], CONFIG)
        self.assertNotIn("sft_workload", plan)
        sizing = plan["sft_memory"]
        self.assertTrue(sizing["automatic"])
        self.assertEqual(sizing["micro_batch_tokens"], 2048)
        self.assertEqual(sizing["accumulation_steps"], 8)
        self.assertLessEqual(sizing["peak_gib"], sizing["target_gib"])
        self.assertLess(sizing["target_gib"], METAL.memory_gib)
        self.assertGreater(sizing["full_batch_gib"], METAL.memory_gib)
        self.assertLess(smaller["full_batch_gib"], sizing["full_batch_gib"])
        self.assertEqual(smaller["accumulation_steps"], 2)
        self.assertTrue(any("uncalibrated" in w for w in plan["warnings"]))
        self.assertEqual(json.loads(json.dumps(plan))["peak_training_memory_gib"], sizing["peak_gib"])

    def test_shorter_rows_and_smaller_batches_use_less_memory(self):
        short = {**WORK, "max_tokens": 256}
        a = preview(workload=short, batch_size=2)["sft_memory"]
        b = preview(workload=short)["sft_memory"]
        self.assertLess(a["peak_gib"], b["peak_gib"])
        self.assertEqual(b["accumulation_steps"], 1)
        self.assertEqual(a, preview(workload={**short, "train_items": 2})["sft_memory"])
        self.assertLess(a["peak_gib"], preview(batch_size=2, max_seq_len=512)["peak_training_memory_gib"])
        self.assertGreater(preview(adapter={"rank": 128})["peak_training_memory_gib"], preview()["peak_training_memory_gib"])

    def test_manual_override_and_indivisible_rows(self):
        large = preview(micro_batch_tokens=16384)
        self.assertEqual(large["sft_memory"]["micro_batch_tokens"], 16384)
        self.assertFalse(large["sft_memory"]["automatic"])
        self.assertGreater(large["peak_training_memory_gib"], METAL.memory_gib)
        self.assertIn("Omit --micro-batch-tokens", large["warnings"][-1])
        tiny = preview(micro_batch_tokens=1)
        self.assertEqual(tiny["peak_training_memory_gib"], preview()["peak_training_memory_gib"])
        self.assertIn("never split", tiny["warnings"][-1])
        long = preview(workload={**WORK, "max_tokens": 8192})
        self.assertTrue(long["sft_memory"]["single_row_over_target"])
        self.assertIn("Shorten", long["warnings"][-1])

    def test_cuda_reference_and_adaptation(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            is_bf16_supported=lambda: True, mem_get_info=lambda: (80 * 2**30, 80 * 2**30), memory_reserved=lambda: 0,
        ))
        with patch.dict(sys.modules, {"torch": torch}):
            sizing = preview(CUDA)["sft_memory"]
            self.assertAlmostEqual(sizing["peak_gib"], 6.9, delta=0.01)
            self.assertEqual(sizing["precision"], "bf16")
            self.assertEqual(sizing["micro_batch_tokens"], 16384)
            restricted = preview(Device("cuda:0", "GPU", 6.5))["sft_memory"]
            self.assertLess(restricted["micro_batch_tokens"], 16384)
            self.assertLessEqual(restricted["peak_gib"], restricted["target_gib"])
            torch.cuda.mem_get_info = lambda: (5 * 2**30, 80 * 2**30)
            torch.cuda.memory_reserved = lambda: 1.5 * 2**30
            self.assertEqual(preview(CUDA)["sft_memory"], restricted)
            torch.cuda.is_bf16_supported = lambda: False
            self.assertIsNone(estimate(CONFIG, WORK, CUDA))

    def test_unknown_backends_and_unsupported_workloads_keep_existing_defaults(self):
        for device in [Device("cpu", "CPU"), Device("rocm:0", "AMD", 48)]:
            self.assertIsNone(preview(device)["peak_training_memory_gib"])
        for changes in [{"recipe_kind": "dpo"}, {"model": "unknown"}, {"adapter": {"train_multimodal_projector": True}}]:
            self.assertNotIn("sft_memory", preview(**changes))
        self.assertNotIn("sft_memory", preview(CUDA, adapter={"quantization": "nf4"}))
        self.assertNotIn("sft_memory", preview(workload={}))
