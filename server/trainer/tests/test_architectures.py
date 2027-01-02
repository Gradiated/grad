"""Qwen3.5+ and Gemma 4 on tiny random models (CPU): what the trainer must get right for each
architecture, from the shrunk configs in fixtures/tiny_configs (the real configs with small
dimensions; no download).

- Packed examples never see each other: grad's loss for a batch equals each example run alone
  through the model's own forward (sliding windows, logit soft-capping and linear attention
  included). Linear-attention models are not packable and train on padded rows.
- LoRA adapts only the language model of a multimodal checkpoint, and the exported adapter loads.
- SFT and DPO run end to end with each family's chat template.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

from helpers import QWEN_ID, Recorder, TorchCase, run_recipe

CONFIGS = Path(__file__).parent / "fixtures" / "tiny_configs"
# config file -> (catalog-style id, template revision)
ARCHS = {
    "qwen3_5": ("test/tiny-qwen3.5", "qwen3.5@1"),
    "qwen3_5_moe": ("test/tiny-qwen3.6-moe", "qwen3.6@1"),
    "gemma4_e": ("test/tiny-gemma4-e", "gemma4-e@1"),
    "gemma4": ("test/tiny-gemma4", "gemma4@1"),
    "gemma4_moe": ("test/tiny-gemma4-moe", "gemma4@1"),
    "gemma4_unified": ("test/tiny-gemma4-unified", "gemma4@1"),
}
_built: dict[str, Path] = {}


def build(name: str) -> Path:
    """The tiny model of ``name`` (random weights, the dev Qwen3 tokenizer), built once."""
    if name not in _built or not _built[name].is_dir():
        _built[name] = _build(name)
    # TorchCase re-registers the dev models in GRAD_MODEL_PATHS per class: add these each time.
    paths = json.loads(os.environ.get("GRAD_MODEL_PATHS", "{}"))
    paths.update({ARCHS[n][0]: str(p) for n, p in _built.items() if p.is_dir()})
    os.environ["GRAD_MODEL_PATHS"] = json.dumps(paths)
    return _built[name]


def _build(name: str) -> Path:
    import torch
    import transformers
    from transformers import AutoTokenizer

    from fixtures.tiny_models import ensure_tiny_models

    tokenizer_dir = ensure_tiny_models()[QWEN_ID]
    vocab = len(AutoTokenizer.from_pretrained(str(tokenizer_dir)))
    raw = json.loads((CONFIGS / f"{name}.json").read_text())
    text = raw["text_config"]
    text["vocab_size"] = max(vocab, 512)
    if "vocab_size_per_layer_input" in text:
        text["vocab_size_per_layer_input"] = text["vocab_size"]
    config = transformers.AutoConfig.for_model(raw.pop("model_type"), **raw)
    torch.manual_seed(0)
    model = getattr(transformers, raw["architectures"][0])(config)
    root = Path(tempfile.mkdtemp(prefix=f"grad-tiny-{name}-"))
    atexit.register(shutil.rmtree, root, True)
    model.save_pretrained(str(root))
    for item in tokenizer_dir.iterdir():
        if item.name.startswith(("tokenizer", "special_tokens", "chat_template")):
            shutil.copy(item, root / item.name)
    return root


def resolved(name: str):
    from grad_trainer.models import resolve_model

    build(name)
    return resolve_model(ARCHS[name][0])


class PackingTests(TorchCase):
    def test_gemma_text_packing_checks_the_selected_gpu_even_with_emulated_bf16(self):
        import torch
        from transformers import Gemma4ForConditionalGeneration

        from grad_trainer.backends import torch_common as tc

        gemma = resolved("gemma4")
        device = torch.device("cuda:1")
        with (
            mock.patch.dict(os.environ, GRAD_TRAINER_VARLEN="1"),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)) as capability,
            mock.patch.object(Gemma4ForConditionalGeneration, "from_pretrained") as load,
        ):
            tc.load_causal_lm(gemma, device, packed=True)
            self.assertEqual(load.call_args.kwargs["dtype"], torch.bfloat16)
            self.assertEqual(load.call_args.kwargs["attn_implementation"], {"text_config": "sdpa"})
            capability.assert_called_once_with(device)

            capability.return_value = (8, 0)
            tc.load_causal_lm(gemma, device, packed=True)
            self.assertEqual(load.call_args.kwargs["attn_implementation"], {"text_config": tc.VARLEN_ATTENTION})

    def test_fp32_packed_attention_uses_sliding_sdpa_even_on_cuda(self):
        import torch
        from grad_trainer.backends import torch_common as tc

        q = torch.randn(1, 2, 7, 8, requires_grad=True)
        bounds = torch.tensor([0, 3, 7])
        # Exercise the CUDA dispatch guard on CPU with FP32 projection outputs.
        with mock.patch.object(torch.Tensor, "is_cuda", True):
            out, _ = tc.varlen_attention(None, q, q, q, None, cu_seq_lens_q=bounds, sliding_window=2)
        for start, end in ((0, 3), (3, 7)):
            for i in range(start, end):
                window = q[:, :, max(start, i - 1):i + 1]
                expected = torch.nn.functional.scaled_dot_product_attention(q[:, :, i:i + 1], window, window)
                torch.testing.assert_close(out[:, i], expected[:, :, 0])
        out.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())


    def test_trained_qwen_scores_with_the_same_precision_as_training(self):
        import numpy as np
        import torch
        from peft.tuners.lora.layer import Linear

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import AdamW, LoraEngine, OpAborted
        from grad_trainer.losses import CrossEntropy, Datum, PPO
        from grad_trainer.multimodal import MediaItem

        device = tc.pick_device()
        model_id, template = ARCHS["qwen3_5"]
        build("qwen3_5")
        with mock.patch.dict(os.environ, GRAD_SAMPLER="hf"):
            engine = LoraEngine.load(
                model_id, {"kind": "lora", "rank": 4, "alpha": 8}, device=device, seed=3, template_revision=template,
            )
        self.addCleanup(engine.close)
        adapter = next(layer for layer in engine.model.modules() if isinstance(layer, Linear))
        rows = [Datum(tokens=np.arange(1, 33), weights=np.repeat([0., 1.], 16).astype(np.float32))]
        # Exercise the same dispatch on CPU CI, using CPU autocast for projections.
        if device.type == "cpu":
            from grad_trainer.backends.runtime import AdapterPrecision

            engine.precision = AdapterPrecision(device, bf16=True)
            cast = mock.patch.object(tc, "autocast", side_effect=lambda _: torch.autocast("cpu", dtype=torch.bfloat16))
            cast.start()
            self.addCleanup(cast.stop)
        elif not engine.precision.bf16:
            self.skipTest("requires bf16 CUDA or CPU")
        engine.forward_backward(rows, CrossEntropy())
        engine.optim_step(AdamW(lr=0.01))
        with self.assertRaises(OpAborted):
            engine.forward_backward(rows, CrossEntropy(), abort=lambda: True)
        self.assertTrue(adapter.cast_input_dtype_enabled)
        _, metrics = engine.forward(rows)
        self.assertTrue(adapter.cast_input_dtype_enabled)
        assert metrics is not None
        for backward in (False, True):
            training = engine.forward_backward(rows, CrossEntropy(), backward=backward)
            self.assertAlmostEqual(metrics["loss"], training["loss"], places=5)
        self.assertTrue(adapter.cast_input_dtype_enabled)

        # A filtered media row must still select the same precision as scoring.
        dropped = Datum(
            tokens=rows[0].tokens, weights=np.zeros(32, np.float32), media=(MediaItem("image", "image/png", b""),)
        )
        filtered = engine.forward_backward([*rows, dropped], CrossEntropy(), backward=False)
        self.assertAlmostEqual(metrics["loss"], filtered["loss"], places=5)

        prompt = rows[0].tokens[:12].tolist()
        generate = tc.generate

        def check_precision(*args, **kwargs):
            self.assertFalse(adapter.cast_input_dtype_enabled)
            self.assertTrue(torch.is_autocast_enabled(device.type))
            return generate(*args, **kwargs)

        with mock.patch.object(tc, "generate", side_effect=check_precision) as generate_call:
            sample = engine.sample([prompt], num_samples=1, max_tokens=1, temperature=1., top_p=1., seed=7)[0][0]
            generate_call.assert_called_once()
        self.assertTrue(adapter.cast_input_dtype_enabled)
        tokens = np.array(prompt + sample["tokens"])
        weights = np.zeros(len(tokens), np.float32)
        weights[-1] = 1.
        rollout = Datum(
            tokens=tokens, weights=weights, advantages=weights, sampling_logprobs=weights * sample["logprobs"][0]
        )
        policy = engine.forward_backward([rollout], PPO())
        self.assertAlmostEqual(policy["ratio_mean"], 1., delta=0.02)

    def test_local_training_skips_hub_kernels_and_decoder_cache(self) -> None:
        import torch
        import transformers

        from grad_trainer.backends import torch_common as tc

        model = resolved("qwen3_5")
        cpu = torch.device("cpu")
        cls = transformers.Qwen3_5ForConditionalGeneration
        with mock.patch.object(cls, "from_pretrained", wraps=cls.from_pretrained) as load:
            lm = tc.load_causal_lm(model, cpu).train()
            tc.load_text_prefix(model, cpu, layers=1)
        self.assertEqual([call.kwargs.get("use_kernels") for call in load.call_args_list], [False, False])

        lm.config.get_text_config().use_cache = True
        batch = tc.collate_packed([[0]], [([1, 2, 3], [False, True, True])], 0, cpu)
        caches = []
        with lm.model.register_forward_hook(lambda _, args, out: caches.append(out.cache)):
            tc.packed_token_losses(lm, batch)
        self.assertEqual(caches, [None])

    def test_inkling_context_limit(self):
        from grad_trainer.backends.torch_common import text_max_len

        config = mock.Mock(model_type="inkling2_loop")
        config.get_text_config.return_value.max_position_embeddings = 1048576
        self.assertEqual(text_max_len(config), 4096)
        self.assertEqual(text_max_len(config, 16384, cap=8192), 4096)
        self.assertEqual(text_max_len(config, 2048), 2048)
        self.assertEqual(text_max_len(config, cap=512), 512)

    def test_inkling_separates_sequences_even_with_softmax_attention(self):
        from grad_trainer.backends.torch_common import packable

        config = mock.Mock(model_type="inkling2_loop")
        config.get_text_config.return_value.layer_types = ["full_attention"]
        self.assertFalse(packable(config))

    def _alone_and_batched(self, name: str, varlen: bool) -> tuple[list[float], list[float], bool]:
        import torch

        from grad_trainer.backends import torch_common as tc

        with mock.patch.object(tc, "use_varlen", return_value=varlen):
            lm = tc.load_causal_lm(resolved(name), torch.device("cpu"), packed=True).eval()
        # The reference: the model's own SDPA forward, one example at a time.
        ref = tc.load_causal_lm(resolved(name), torch.device("cpu")).eval()
        with torch.no_grad():
            for model in (lm, ref):
                model.lm_head.weight.mul_(40)  # logits past the soft cap, so a missing cap shows
        torch.manual_seed(1)
        lengths = [37, 20, 50]  # longer than the tiny sliding window (8)
        seqs = [torch.randint(3, 400, (n,)) for n in lengths]
        examples = [(s.numpy(), torch.ones(n, dtype=torch.bool).numpy()) for s, n in zip(seqs, lengths)]
        with torch.no_grad():
            alone = torch.cat(
                [torch.nn.functional.cross_entropy(ref(input_ids=s[None]).logits[0, :-1].float(), s[1:], reduction="none") for s in seqs]
            )
            uses = tc.uses_varlen(lm)
            batch = tc.collate_packed(tc.batch_rows(lengths, 4096, uses), examples, 0, torch.device("cpu"), varlen=uses)
            losses, seg, _ = tc.packed_token_losses(lm, batch)
        order = torch.argsort(seg, stable=True)
        return alone.tolist(), losses[order].tolist(), uses

    def test_no_example_sees_another(self) -> None:
        for name in ARCHS:
            for varlen in (True, False):
                with self.subTest(name, varlen=varlen):
                    alone, batched, uses = self._alone_and_batched(name, varlen)
                    # Linear attention (Qwen3.5+) never packs: it would carry state across examples.
                    self.assertEqual(uses, varlen and not name.startswith("qwen3_5"))
                    self.assertEqual(len(alone), len(batched))
                    self.assertLess(max(abs(a - b) for a, b in zip(alone, batched)), 1e-3)

    def test_softcap_and_sliding_windows_are_what_the_model_computes(self) -> None:
        from grad_trainer.backends import torch_common as tc

        lm_config = json.loads((CONFIGS / "gemma4.json").read_text())["text_config"]
        self.assertEqual((lm_config["final_logit_softcapping"], lm_config["sliding_window"]), (30.0, 8))
        with mock.patch.object(tc, "logit_softcap", return_value=None):
            alone, batched, _ = self._alone_and_batched("gemma4", True)
        self.assertGreater(max(abs(a - b) for a, b in zip(alone, batched)), 0.1)


class LoraTests(TorchCase):
    def test_reentrant_replay_is_limited_to_dense_cuda_text_lora(self) -> None:
        from grad_trainer.backends import torch_common as tc

        for family, cuda, quantization, projector, expected in (
            ("qwen3_5", True, None, False, True),
            ("qwen3_5", False, None, False, False),
            ("qwen3_5", True, "nf4", False, False),
            ("qwen3_5", True, "other", False, False),
            ("qwen3_5", True, None, True, False),
            ("qwen3_5_moe", True, None, False, False),
        ):
            model = mock.Mock(is_quantized=quantization == "other", is_loaded_in_4bit=quantization == "nf4")
            model.config.model_type = family
            with mock.patch.object(tc, "nvidia", return_value=cuda):
                tc._enable_gradient_checkpointing(model, projector=projector)
            model.activation_checkpointing_enable.assert_called_once_with(
                activation_checkpointing_kwargs={"use_reentrant": expected}
            )
            model.enable_input_require_grads.assert_called_once()

            del model.activation_checkpointing_enable
            with mock.patch.object(tc, "nvidia", return_value=cuda):
                tc._enable_gradient_checkpointing(model, projector=projector)
            model.gradient_checkpointing_enable.assert_called_once_with(
                gradient_checkpointing_kwargs={"use_reentrant": expected}
            )

    def test_qwen_checkpoint_replay_matches_frozen_base_gradients(self) -> None:
        import torch

        from grad_trainer.backends import torch_common as tc

        res = resolved("qwen3_5")
        gradients = []
        for reentrant in (False, True):
            base = tc.load_causal_lm(res, torch.device("cpu"))
            torch.manual_seed(7)
            with mock.patch.object(tc, "nvidia", return_value=reentrant):
                model = tc.apply_lora(base, {"rank": 4, "alpha": 8}, gradient_checkpointing=True)
            ids = torch.tensor([[2, 5, 11, 3]])
            model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
            self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
            grads = {k: p.grad for k, p in tc.trainable_named(model).items()}
            self.assertTrue(grads and all(g is not None for g in grads.values()))
            self.assertTrue(any(g.count_nonzero() for g in grads.values()))
            gradients.append(grads)
        torch.testing.assert_close(*gradients)

    def test_only_the_language_model_is_adapted_and_the_adapter_reloads(self) -> None:
        import torch
        from peft import PeftModel
        from safetensors.torch import load_file

        from grad_trainer.backends import torch_common as tc

        for name in ("gemma4_e", "qwen3_5_moe", "gemma4_moe"):
            with self.subTest(name):
                res = resolved(name)
                model = tc.apply_lora(tc.load_causal_lm(res, torch.device("cpu")), {"rank": 4, "alpha": 8})
                trainable = [n for n, p in model.named_parameters() if p.requires_grad]
                self.assertTrue(trainable)
                self.assertTrue(all(".language_model." in n and "lora_" in n for n in trainable), trainable[:5])
                out = self.tmpdir()
                tc.export_peft_adapter(model, out, res)
                keys = list(load_file(str(out / "adapter_model.safetensors")))
                self.assertTrue(all(k.startswith("base_model.model.model.language_model.layers.") for k in keys), keys[:3])
                config = json.loads((out / "adapter_config.json").read_text())
                self.assertEqual(config["target_modules"], sorted(tc.DEFAULT_LORA_TARGETS))
                ids = torch.tensor([[3, 7, 11, 2]])
                with torch.no_grad():
                    want = model(input_ids=ids).logits
                    again = PeftModel.from_pretrained(tc.load_causal_lm(res, torch.device("cpu")), str(out)).eval()
                    self.assertLess(float((again(input_ids=ids).logits - want).abs().max()), 1e-4)


RECORDS = [
    {
        "id": f"r{i}",
        "session_id": f"s{i}",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": f"How do I reset my password {i}?"},
            {"role": "assistant", "content": "Open Settings and choose Reset Password."},
        ],
    }
    for i in range(12)
]
PAIRS = [
    {
        "id": f"p{i}",
        "session_id": f"s{i}",
        "prompt": f"How do I reset my password {i}?",
        "chosen": "Open Settings and choose Reset Password.",
        "rejected": "I don't know.",
    }
    for i in range(12)
]


class RecipeTests(TorchCase):
    def test_sft_and_dpo_train_each_family(self) -> None:
        for name, recipe in (("qwen3_5", "sft"), ("gemma4_e", "sft"), ("gemma4_unified", "sft"), ("qwen3_5", "dpo"), ("gemma4", "dpo")):
            with self.subTest(name, recipe=recipe):
                build(name)
                model_id, template = ARCHS[name]
                config = {
                    "model": model_id, "template_revision": template, "batch_size": 4, "epochs": 1, "lr": 5e-3,
                    "warmup": 0.0, "adapter": {"kind": "lora", "rank": 4, "alpha": 8}, "split": {"eval_fraction": 0.25, "seed": 1},
                }
                rec = Recorder(self.tmpdir())
                out = run_recipe(recipe, config, RECORDS if recipe == "sft" else PAIRS, self.tmpdir(), recorder=rec)
                self.assertEqual((out.status, out.artifact_format), ("completed", "peft_lora"))
                self.assertTrue(rec.metrics)
                manifest = json.loads((out.artifact_dir / "adapter_config.json").read_text())
                self.assertEqual(manifest["base_model_name_or_path"], resolved(name).repo)

    def test_merged_export_of_a_multimodal_base_keeps_its_class(self) -> None:
        import torch
        import transformers

        build("qwen3_5")
        model_id, template = ARCHS["qwen3_5"]
        config = {
            "model": model_id, "template_revision": template, "batch_size": 4, "epochs": 1, "lr": 5e-3, "warmup": 0.0,
            "adapter": {"kind": "lora", "rank": 4, "alpha": 8, "merge_on_export": True}, "split": {"eval_fraction": 0.25, "seed": 1},
        }
        out = run_recipe("sft", config, RECORDS, self.tmpdir(), recorder=Recorder(self.tmpdir()))
        self.assertEqual((out.status, out.artifact_format), ("completed", "merged_safetensors"))
        merged = json.loads((out.artifact_dir / "config.json").read_text())
        self.assertEqual(merged["architectures"], ["Qwen3_5ForConditionalGeneration"])
        model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(out.artifact_dir))
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model(input_ids=torch.tensor([[3, 7, 11]])).logits).all())


class SoftcapSampleTests(TorchCase):
    def test_sample_logprobs_are_the_soft_capped_logits_over_the_temperature(self) -> None:
        """Gemma 4 soft-caps its logits at 30 in its own forward: a sample's log-probs are
        log_softmax(softcap(logits) / temperature), and at temperature 1 what forward scores."""
        import numpy as np
        import torch

        from grad_trainer.engine import LoraEngine
        from grad_trainer.losses import Datum

        build("gemma4")
        eng = LoraEngine.load(ARCHS["gemma4"][0], {"kind": "lora", "rank": 4, "alpha": 8}, device=torch.device("cpu"), seed=0, template_revision=ARCHS["gemma4"][1])
        with torch.no_grad():
            eng.lm.lm_head.weight.mul_(40)  # logits past the cap, so a missing or doubled cap shows
        prompt = [5, 17, 99, 240, 31]
        for temperature in (1.0, 0.7):
            for s in eng.sample([prompt], num_samples=2, max_tokens=6, temperature=temperature, top_p=1.0, seed=3, stop=[])[0]:
                ids = torch.tensor([prompt + s["tokens"]])
                with torch.no_grad():
                    raw = eng.lm(input_ids=ids).logits[0, len(prompt) - 1 : -1].float()  # the model caps them
                self.assertLessEqual(float(raw.abs().max()), 30.0 + 1e-3)
                want = torch.log_softmax(raw / temperature, -1).gather(-1, torch.tensor(s["tokens"])[:, None]).squeeze(-1)
                np.testing.assert_allclose(s["logprobs"], want.numpy(), atol=1e-5)
                if temperature == 1.0:
                    scored = eng.forward([Datum(tokens=np.array(prompt + s["tokens"]))])[0][0][len(prompt) :]
                    np.testing.assert_allclose(scored, s["logprobs"], atol=1e-4)
