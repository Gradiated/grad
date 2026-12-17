"""Opt-in smoke suite on the requested device, using the same real training cases as CI."""
import os
import unittest

from grad_trainer.devices import select
from fixtures.tiny_models import torch_available


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None) -> unittest.TestSuite:
    if not torch_available():
        raise RuntimeError("Install torch, transformers and peft for the selected device first")
    # Require explicit placement so an unavailable accelerator cannot silently pass on CPU.
    device = os.environ.get("GRAD_TRAINER_DEVICE")
    if not device or device == "auto":
        raise ValueError("Set GRAD_TRAINER_DEVICE to the device under test")
    select(device)
    return loader.loadTestsFromNames([
        "test_torch_sft.SFTTests.test_trains_and_exports_a_loadable_peft_adapter",
        "test_torch_dpo.DPOTrainingTests.test_trains_toward_chosen_and_exports_adapter",
        "test_torch_router.RouterTrainingTests.test_trains_router_with_documented_report",
        "test_torch_decision.DecisionTests.test_trains_heads_reports_metrics_and_writes_bundle_v3",
        "test_torch_cartridge_embedding.CartridgeTests.test_exports_cartridge_format_with_model_shapes",
        "test_torch_cartridge_embedding.EmbeddingTests.test_full_finetune_with_recall_report_and_loadable_encoder",
        "test_torch_distill_reward.OnPolicyDistillTests.test_trains_lora_against_teacher_and_meters_teacher_tokens",
        "test_torch_distill_reward.RewardModelTests.test_pairwise_bundle_scores_chosen_above_rejected",
        "test_torch_grpo.GRPOTorchTests.test_end_to_end_grpo_metrics_kl_and_artifact",
        "test_accelerators.AcceleratorTests.test_selected_backend_trains_samples_and_resumes_a_real_adapter",
    ])
