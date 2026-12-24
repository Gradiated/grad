"""Opt-in real MLX training and PEFT interoperability, using a cached pinned base."""

import os
import shutil
import unittest

from helpers import TempDirCase

from grad_trainer.direct import _check_mlx
from grad_trainer.placement import Device
from grad_trainer.runner_types import Budget, ResumeState, RunCallbacks

CONFIG = {
    "name": "mlx-test",
    "model": "qwen/qwen3.5-0.8b",
    "recipe_kind": "sft",
    "batch_size": 1,
    "epochs": 1,
    "warmup": 0.0,
    "lr": 1e-4,
    "thinking": "off",
    "adapter": {"rank": 4, "alpha": 8},
    "checkpoint_every_steps": 1,
    "split": {"eval_fraction": 0.0, "seed": 13},
}


class MLXTests(TempDirCase):
    @unittest.skipUnless(os.environ.get("GRAD_TEST_MLX") == "1", "requires MLX and local Qwen3.5 weights")
    def test_quantized_checkpoint_resume_and_peft(self):
        from unittest.mock import patch

        with patch.dict(CONFIG, mlx_bits=4):
            self.test_real_checkpoint_resume_and_peft()

    def test_preview_rejects_unsupported_plans(self):
        mac = Device("mps", "Apple")
        _check_mlx(CONFIG, mac)
        for change in (
            {"recipe_kind": "dpo"},
            {"model": "test/tiny-qwen3"},
            {"adapter": {"merge_on_export": True}},
            {"adapter": {"quantization": "nf4"}},
        ):
            with self.assertRaises(ValueError):
                _check_mlx({**CONFIG, **change}, mac)
        with self.assertRaises(ValueError):
            _check_mlx(CONFIG, Device("cpu", "test"))

    @unittest.skipUnless(os.environ.get("GRAD_TEST_MLX") == "1", "requires MLX and local Qwen3.5 weights")
    def test_real_checkpoint_resume_and_peft(self):
        import torch
        from peft import PeftModel
        from peft.utils.save_and_load import get_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoModelForImageTextToText

        from grad_trainer.bundles import bundle_run
        from grad_trainer.models import resolve_model
        from grad_trainer.recipes.mlx_sft import MLXSFTRunner

        checkpoint = self.tmpdir() / "step1"

        def save(step, score, directory, metadata):
            if step == 1:
                shutil.copytree(directory, checkpoint)

        records = [
            {
                "id": str(i),
                "messages": [{"role": "user", "content": f"2+{i}?"}, {"role": "assistant", "content": str(2 + i)}],
            }
            for i in range(2)
        ]

        def run(resume=None):
            return MLXSFTRunner().run(
                CONFIG,
                records,
                budget=Budget(None, 0),
                workdir=self.tmpdir(),
                callbacks=RunCallbacks(on_checkpoint=save),
                resume=resume,
            )

        full = run()
        replay = run(ResumeState(1, checkpoint))
        self.assertEqual(full.manifest["backend"], "mlx")
        bundle_run(full, self.tmpdir() / "artifact.grad.tar.gz", "run_test")
        original = load_file(full.artifact_dir / "adapter_model.safetensors")
        resumed = load_file(replay.artifact_dir / "adapter_model.safetensors")
        base = AutoModelForImageTextToText.from_pretrained(
            resolve_model(CONFIG["model"]).path, dtype="auto", local_files_only=True
        )
        model = PeftModel.from_pretrained(base, full.artifact_dir)
        loaded = get_peft_model_state_dict(model)
        self.assertEqual(original.keys(), loaded.keys())
        self.assertEqual(original.keys(), resumed.keys())
        for name, value in original.items():
            torch.testing.assert_close(value, loaded[name], rtol=0, atol=0)
            torch.testing.assert_close(value, resumed[name], rtol=1e-5, atol=1e-6)
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            logits = model(input_ids=ids).logits
            with model.disable_adapter():
                baseline = model(input_ids=ids).logits
        self.assertTrue(torch.isfinite(logits).all())
        self.assertFalse(torch.equal(logits, baseline))

    @unittest.skipUnless(os.environ.get("GRAD_TEST_MLX") == "1", "requires MLX")
    def test_chunked_projection_preserves_gradients_and_counts(self):
        import mlx.core as mx
        from grad_trainer.recipes.mlx_sft import supervised_loss

        state = mx.random.normal((17, 9))
        projection = mx.random.normal((9, 41))
        labels = mx.arange(17)

        def run(chunk):
            def loss(x):
                return supervised_loss(lambda h: h @ projection, x, labels, chunk)

            return mx.value_and_grad(loss)(state)

        (full, hits), grad = run(32)
        (split, partial_hits), grad_split = run(4)
        self.assertAlmostEqual(full.item(), split.item(), places=5)
        self.assertEqual(hits.item(), partial_hits.item())
        self.assertTrue(mx.allclose(grad, grad_split, atol=1e-6).item())
