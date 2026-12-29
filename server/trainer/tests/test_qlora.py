"""Opt-in NF4 SFT. Plain LoRA remains usable without the CUDA extension."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from helpers import QWEN_ID, TorchCase, run_recipe

from grad_trainer.config import parse_train_spec
from grad_trainer.errors import RecipeConfigError

ADAPTER = {"kind": "lora", "rank": 4, "alpha": 8, "quantization": "nf4"}
CONFIG = {"model": QWEN_ID, "adapter": ADAPTER, "batch_size": 1}
RECORDS = [{"prompt": "One plus one?", "completion": "Two."}]


class QuantizationConfigTests(unittest.TestCase):
    def test_incompatible_options(self):
        for kind, change in (
            ("reward", {}),
            ("sft", {"kind": "frozen_head"}),
            ("sft", {"quantization": "anything"}),
            ("sft", {"quantization": None}),
            ("sft", {"merge_on_export": True}),
            ("sft", {"train_multimodal_projector": True}),
        ):
            with self.subTest(kind=kind, change=change), self.assertRaises(RecipeConfigError):
                parse_train_spec(kind, {**CONFIG, "adapter": {**ADAPTER, **change}})


class QLoRATests(TorchCase):
    def test_unsupported_devices_rejected_before_model_resolution(self):
        import torch
        from grad_trainer.backends import torch_common as tc

        for device, hip in (("cpu", None), ("mps", None), ("cuda:0", "7.0")):
            with (
                self.subTest(device=device),
                patch.object(tc, "pick_device", return_value=torch.device(device)),
                patch.object(torch.version, "hip", hip),
                patch("grad_trainer.backends.torch_task.resolve_model") as resolve,
                self.assertRaisesRegex(RecipeConfigError, "NVIDIA CUDA"),
            ):
                run_recipe("sft", CONFIG, RECORDS, self.tmpdir())
            resolve.assert_not_called()

    def test_missing_extension(self):
        import torch
        from grad_trainer.backends.runtime import TorchRuntime

        with (
            patch.dict(sys.modules, {"bitsandbytes": None}),
            patch.object(torch.version, "hip", None),
            self.assertRaisesRegex(RecipeConfigError, "bitsandbytes"),
        ):
            TorchRuntime.for_device(torch.device("cuda:1"), quantization="nf4")

    def test_uses_selected_device_and_rejects_unquantized_base(self):
        import torch
        import transformers
        from grad_trainer.backends.runtime import TorchRuntime
        from grad_trainer.models import resolve_model

        device = torch.device("cuda:1")
        with (
            patch.object(torch.version, "hip", None),
            patch.dict(sys.modules, {"bitsandbytes": SimpleNamespace()}),
            patch.object(torch.cuda, "is_bf16_supported", return_value=True),
            patch.object(transformers, "BitsAndBytesConfig") as bits_config,
            patch.object(transformers.AutoModelForCausalLM, "from_pretrained") as load,
            patch("peft.prepare_model_for_kbit_training") as prepare,
        ):
            runtime = TorchRuntime.for_device(device, quantization="nf4")
            resolved = resolve_model(QWEN_ID)
            model = load.return_value
            model.is_loaded_in_4bit = False
            with self.assertRaisesRegex(RecipeConfigError, "4-bit"):
                runtime.adapter.load(resolved, runtime.backend, packed=False)
            prepare.assert_not_called()
            model.is_loaded_in_4bit = True
            result = runtime.adapter.load(resolved, runtime.backend, packed=False)
            self.assertIs(result, prepare.return_value)
            prepare.assert_called_once_with(model, use_gradient_checkpointing=False)
            model.to.assert_not_called()
            self.assertEqual(load.call_args.kwargs["device_map"], {"": device})
            self.assertIs(load.call_args.kwargs["quantization_config"], bits_config.return_value)
            bits_config.assert_called_with(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

    @unittest.skipUnless(importlib.util.find_spec("bitsandbytes"), "optional NF4 extension is not installed")
    def test_quantized_training_and_adapter_export(self):
        from grad_trainer.backends import torch_common as tc
        from grad_trainer.dev_models import build_qwen

        # The CPU reference path packs 64 values per NF4 block on AVX-512.
        # The shared fixture is only 32 wide. Production still requires CUDA.
        base = self.tmpdir()
        build_qwen(base, seed=1, hidden=64)
        with (
            patch.dict(os.environ, GRAD_MODEL_PATHS=json.dumps({QWEN_ID: str(base)})),
            patch.object(tc, "nvidia", return_value=True),
            patch.object(tc, "native_cuda_bf16", return_value=False),  # NF4 emulation still runs on CPU.
        ):
            output = run_recipe("sft", CONFIG, RECORDS, self.tmpdir())
        self.assertEqual(output.manifest["adapter"]["quantization"], "nf4")
        self.assertEqual(output.manifest["format"], "peft_lora")
        self.assertEqual(output.manifest["steps_completed"], 1)
