"""Image GRPO on a tiny Qwen3.5 vision model: media through every stage of the managed recipe."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from helpers import Recorder, TorchCase, run_recipe
from test_multimodal import _build_tiny_vlm_dir, _make_img_b64

from grad_trainer.engine import AdamW, LoraEngine
from grad_trainer.losses import GRPOKL, Datum
from grad_trainer.multimodal import tokenize_multimodal
from grad_trainer.recipes.grpo import GRPOTask
from grad_trainer.templates import render_chat

MODEL = "qwen/qwen3.5-2b"
COLORS = [(210, 40, 20), (20, 40, 210), (20, 200, 40)]


def _image_uri(color: tuple[int, int, int], size: int = 32) -> str:
    return f"data:image/png;base64,{_make_img_b64(width=size, height=size, color=color)}"


def _image_record(i: int, text: str | None = None, size: int = 32) -> dict[str, Any]:
    return {
        "id": f"im{i}",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_uri(COLORS[i % 3], size)}},
                    {"type": "text", "text": text or f"Describe image {i}"},
                ],
            }
        ],
        "expected_output": "red",
    }


def _text_record(i: int, text: str | None = None) -> dict[str, Any]:
    return {"id": f"tx{i}", "prompt": text or f"Describe text {i}", "expected_output": "red"}


def _config(**params: Any) -> dict[str, Any]:
    return {
        "model": MODEL,
        "batch_size": 4,
        "epochs": 1,
        "lr": 1e-2,
        "warmup": 0.0,
        "thinking": "off",
        "adapter": {"kind": "lora", "rank": 4, "alpha": 8},
        "split": {"eval_fraction": 0.0, "seed": 1},
        "recipe_params": {
            "validator": "exact_match",
            "group_size": 2,
            "max_tokens": 4,
            "temperature": 1.0,
            "kl_coef": 0.04,
            "skip_zero_var": False,
            "max_steps": 2,
            **params,
        },
    }


class _Spy:
    """Records the prompts, media and datums the recipe hands to the engine."""

    def __init__(self) -> None:
        self.samples: list[tuple[list[list[int]], list[tuple[Any, ...]], dict[str, Any]]] = []
        self.forwards: list[tuple[list[Datum], str]] = []
        self.updates: list[list[Datum]] = []
        self.outputs: list[list[list[dict[str, Any]]]] = []

    def patches(self) -> list[Any]:
        spy = self
        sample, forward, forward_backward = LoraEngine.sample, LoraEngine.forward, LoraEngine.forward_backward

        def _sample(engine: LoraEngine, prompts: Any, **kw: Any) -> Any:
            spy.samples.append(([list(p) for p in prompts], list(kw.get("media") or [() for _ in prompts]), kw))
            out = sample(engine, prompts, **kw)
            spy.outputs.append(out)
            return out

        def _forward(engine: LoraEngine, datums: Any, **kw: Any) -> Any:
            spy.forwards.append((list(datums), kw.get("weights", "current")))
            return forward(engine, datums, **kw)

        def _forward_backward(engine: LoraEngine, datums: Any, *a: Any, **kw: Any) -> Any:
            spy.updates.append(list(datums))
            return forward_backward(engine, datums, *a, **kw)

        return [
            mock.patch.object(LoraEngine, "sample", _sample),
            mock.patch.object(LoraEngine, "forward", _forward),
            mock.patch.object(LoraEngine, "forward_backward", _forward_backward),
        ]


class ImageGRPOTests(TorchCase):
    _root: Path
    _qwen_dir: Path
    _text_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._root = Path(tempfile.mkdtemp(prefix="grad-image-grpo-"))
        cls._qwen_dir = _build_tiny_vlm_dir(cls._root, "qwen3_5")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._root, ignore_errors=True)
        super().tearDownClass()

    def setUp(self) -> None:
        super().setUp()
        env = mock.patch.dict(os.environ, {"GRAD_MODEL_PATHS": json.dumps({MODEL: str(self._qwen_dir)})})
        env.start()
        self.addCleanup(env.stop)

    def _run(self, records: list[dict[str, Any]], config: dict[str, Any], spy: _Spy | None = None, **kw: Any):
        rec = Recorder(self.tmpdir())
        patches = spy.patches() if spy else []
        for p in patches:
            p.start()
        try:
            out = run_recipe("grpo", config, records, self.tmpdir(), recorder=rec, **kw)
        finally:
            for p in patches:
                p.stop()
        return out, rec

    def _tokenizer(self) -> Any:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(self._qwen_dir))

    def test_each_prompt_keeps_its_image_through_sampling_policy_reference_and_evaluation(self) -> None:
        records = [_image_record(i) for i in range(6)] + [_text_record(i) for i in range(2)]
        config = _config()
        config["split"] = {"eval_fraction": 0.25, "seed": 3}
        spy = _Spy()
        out, rec = self._run(records, config, spy)

        self.assertEqual(out.status, "completed")
        self.assertEqual(out.manifest["modalities"], ["text", "image"])
        self.assertEqual(out.manifest["packing"], "padded")
        self.assertEqual(out.eval_report["skipped_media_over_context"], 0)
        self.assertIsNotNone(out.eval_report["eval_reward"])
        self.assertTrue((out.artifact_dir / "adapter_model.safetensors").is_file())
        for m in rec.metrics:
            for key in ("loss", "reward", "kl_ref", "grad_norm", "clip_fraction"):
                self.assertTrue(math.isfinite(m[key]), f"{key}={m[key]}")
            self.assertEqual(m["context_skipped"], 0.0)

        # The image each prompt was built from, keyed by the record number written in its text.
        tok = self._tokenizer()
        image_tok = tok.convert_tokens_to_ids("<|image_pad|>")
        expected = {i: _make_img_b64(width=32, height=32, color=COLORS[i % 3]) for i in range(6)}
        seen: dict[tuple[int, ...], tuple[Any, ...]] = {}
        kinds = set()
        mixed = False
        for prompts, media, kw in spy.samples:
            kinds.add((kw["num_samples"], kw["temperature"]))
            mixed |= kw["num_samples"] > 1 and any(media) and not all(media)
            for prompt, items in zip(prompts, media):
                match = re.search(r"image (\d)", tok.decode(prompt))
                if match is None:
                    self.assertEqual(items, ())
                    self.assertNotIn(image_tok, prompt)
                else:
                    self.assertEqual(len(items), 1)
                    self.assertEqual(base64.b64encode(items[0].raw_bytes).decode(), expected[int(match.group(1))])
                    self.assertIn(image_tok, prompt)
                seen[tuple(prompt)] = items
        self.assertTrue(mixed, "some training batch mixes image and text prompts")
        self.assertIn((2, 1.0), kinds)  # training rollouts
        self.assertIn((1, 0.0), kinds)  # held-out evaluation

        # Every policy and reference datum carries the media its prompt was sampled with,
        # and the KL reconstruction keeps both the tokens and the media of the policy datums.
        self.assertTrue(spy.updates)
        refs = [d for d, w in spy.forwards if w == "initial"]
        self.assertEqual(len(refs), len(spy.updates))
        for policy, reference in zip(spy.updates, refs):
            self.assertEqual(len(policy), len(reference))
            for p, r in zip(policy, reference):
                np.testing.assert_array_equal(p.tokens, r.tokens)
                self.assertIs(p.media, r.media)
                self.assertIsNotNone(p.ref_logprobs)
                prompt = next(k for k in seen if tuple(p.tokens[: len(k)]) == k and len(k) < len(p.tokens))
                self.assertIs(p.media, seen[prompt])
                # Completion tokens carry the loss; prompt and image tokens only condition it.
                self.assertFalse(p.weights[: len(prompt)].any())
                self.assertTrue(p.weights[len(prompt) :].all())

    def test_updates_with_reward_variance_with_and_without_kl(self) -> None:
        records = [_image_record(i) for i in range(4)]
        for kl in (0.0, 0.04):
            with self.subTest(kl_coef=kl):
                calls = iter(range(10_000))
                with mock.patch.object(GRPOTask, "_reward", lambda self, item, sample: float(next(calls) % 2)):
                    out, rec = self._run(records, _config(kl_coef=kl, skip_zero_var=True))
                self.assertEqual(out.status, "completed")
                for m in rec.metrics:
                    self.assertEqual(m["zero_var_skipped"], 0.0)
                    self.assertGreater(m["grad_norm"], 0.0)
                    self.assertTrue(math.isfinite(m["loss"]))
                    self.assertEqual(m["kl_ref"] == 0.0, kl == 0.0 or m is rec.metrics[0])

    def test_long_image_prompts_are_skipped_whole_and_text_prompts_keep_the_generation_header(self) -> None:
        filler = " ".join(["red blue"] * 40)
        records = [_image_record(0), _image_record(1, text=f"Describe image 1 {filler}"), _text_record(0), _text_record(1, text=filler)]
        config = {**_config(max_steps=1), "max_seq_len": 64, "batch_size": 3}
        spy = _Spy()
        out, _ = self._run(records, config, spy)
        self.assertEqual(out.status, "completed")
        self.assertEqual(out.eval_report["skipped_media_over_context"], 1)
        self.assertEqual(out.eval_report["truncated"], 1)
        self.assertEqual(out.eval_report["train_examples"], 3)
        self.assertTrue(any("skipped whole" in w and "(1 training)" in w for w in out.eval_report["warnings"]))

        prompts = [p for batch, _, _ in spy.samples for p in batch]
        tails = {tuple(p[-6:]) for p in prompts}
        self.assertEqual(len(tails), 1, "every prompt, truncated or not, ends with the same generation header")
        self.assertTrue(all(len(p) <= 64 - 4 for p in prompts))

    def test_groups_whose_completions_generate_an_image_placeholder_are_not_trained_on(self) -> None:
        image_pad = self._tokenizer().convert_tokens_to_ids("<|image_pad|>")
        real = LoraEngine.sample
        poisoned = {"n": 0}

        def _sample(engine: LoraEngine, prompts: Any, **kw: Any) -> Any:
            out = real(engine, prompts, **kw)
            if kw.get("num_samples", 1) > 1:
                for i, group in enumerate(out):
                    if i % 2 == 0:  # every other group gets one completion with a placeholder
                        group[0] = {**group[0], "tokens": [image_pad, *group[0]["tokens"]], "logprobs": [-1.0, *group[0]["logprobs"]]}
                        poisoned["n"] += 1
            return out

        calls = iter(range(10_000))
        with mock.patch.object(LoraEngine, "sample", _sample), mock.patch.object(
            GRPOTask, "_reward", lambda self, item, sample: float(next(calls) % 2)
        ):
            out, rec = self._run([_image_record(i) for i in range(4)] + [_text_record(i) for i in range(4)], {**_config(max_steps=2), "batch_size": 4})
        self.assertEqual(out.status, "completed")
        self.assertEqual(sum(m["media_token_groups_skipped"] for m in rec.metrics), poisoned["n"])
        self.assertTrue(all(m["optimizer_step"] == 1.0 for m in rec.metrics))  # the clean groups still train
        self.assertEqual(out.eval_report["media_token_groups_skipped"], poisoned["n"])
        self.assertTrue(any("placeholder token" in w for w in out.eval_report["warnings"]))

        # When every group is dropped, nothing was scored: no reward observation, no update.
        def _all(engine: LoraEngine, prompts: Any, **kw: Any) -> Any:
            out = real(engine, prompts, **kw)
            if kw.get("num_samples", 1) > 1:
                for group in out:
                    group[0] = {**group[0], "tokens": [image_pad, *group[0]["tokens"]], "logprobs": [-1.0, *group[0]["logprobs"]]}
            return out

        with mock.patch.object(LoraEngine, "sample", _all):
            out, rec = self._run([_image_record(i) for i in range(4)], {**_config(max_steps=1), "batch_size": 4})
        m = rec.metrics[0]
        self.assertEqual(m["media_token_groups_skipped"], 4.0)
        self.assertNotIn("reward", m)
        self.assertNotIn("zero_var_skipped", m)
        self.assertEqual(m["optimizer_step"], 0.0)
        self.assertIsNone(out.eval_report["final_train_reward"])
        self.assertEqual(out.eval_report["zero_var_skip_rate"], 0.0)

    def test_when_every_image_prompt_is_too_long_the_error_says_so(self) -> None:
        from grad_trainer.errors import RecipeDataError

        filler = " ".join(["red blue"] * 40)
        records = [_image_record(i, text=f"Describe image {i} {filler}") for i in range(3)]
        with self.assertRaisesRegex(RecipeDataError, r"All 3 usable GRPO training image prompts exceed max_seq_len - max_tokens"):
            self._run(records, {**_config(max_steps=1), "max_seq_len": 64})
        # Records unusable for another reason get the general message, which still names the images.
        no_reference = [{"id": f"nr{i}", "prompt": "Describe text"} for i in range(2)]
        with self.assertRaisesRegex(RecipeDataError, r"needs prompts with a user turn.*3 training image prompts were also too long"):
            self._run(records + no_reference, {**_config(max_steps=1), "max_seq_len": 64})

    def test_manifest_modalities_describe_the_training_data(self) -> None:
        records = [_image_record(0)] + [_text_record(i) for i in range(5)]
        seen = set()
        for seed in range(8):
            out, _ = self._run(records, {**_config(max_steps=1), "batch_size": 2, "split": {"eval_fraction": 0.2, "seed": seed}})
            seen.add((tuple(out.manifest["modalities"]), out.manifest["packing"]))
            if len(seen) == 2:
                break
        # The image record lands in training for some seeds and in held-out for others; only
        # the former may report images, and held-out images do not change training packing.
        text_only, _ = self._run([_text_record(i) for i in range(4)], {**_config(max_steps=1), "batch_size": 2})
        self.assertIn((("text",), text_only.manifest["packing"]), seen)
        self.assertIn((("text", "image"), "padded"), seen)

    def test_a_smaller_sampler_context_skips_image_prompts_and_scores_them_as_failures(self) -> None:
        records = [_image_record(i, size=64) for i in range(3)] + [_text_record(i) for i in range(3)]
        config = _config(max_steps=1)
        config["split"] = {"eval_fraction": 0.5, "seed": 2}

        real = LoraEngine.sample_max_len
        shrink: dict[str, int] = {}

        def _shrunk(engine: LoraEngine, *a: Any, **kw: Any) -> int:
            full = real(engine, *a, **kw)
            return shrink.get("to", full)

        spy = _Spy()
        orig_init = GRPOTask.__init__

        def _init(task: GRPOTask, *a: Any, **kw: Any) -> None:
            orig_init(task, *a, **kw)
            longest_text = max(len(it["prompt_ids"]) for it in task.train_items + task.eval_items if not it["media"])
            shortest_image = min(len(it["prompt_ids"]) for it in task.train_items + task.eval_items if it["media"])
            self.assertLess(longest_text, shortest_image)
            shrink["to"] = shortest_image - 1 + task.settings.max_tokens

        with mock.patch.object(LoraEngine, "sample_max_len", _shrunk), mock.patch.object(GRPOTask, "__init__", _init):
            out, rec = self._run(records, config, spy)

        self.assertEqual(out.status, "completed")
        self.assertGreater(out.eval_report["rollout_media_skips"], 0)
        self.assertEqual(out.eval_report["eval_reward"], 0.0)
        self.assertTrue(any("not comparable" in w for w in out.eval_report["warnings"]), out.eval_report["warnings"])
        for _, media, _ in spy.samples:
            self.assertFalse(any(media))
        self.assertGreater(rec.metrics[0]["context_skipped"], 0.0)

    def _shrinking_sampler(self, budget_for: Any, active: dict[str, bool] | None = None) -> list[Any]:
        """Patches that shrink the active sampler context after GRPOTask.__init__ to
        ``budget_for(task) + max_tokens`` (while ``active['on']``, when given)."""
        real, orig_init = LoraEngine.sample_max_len, GRPOTask.__init__
        shrink: dict[str, int] = {}

        def _shrunk(engine: LoraEngine, *a: Any, **kw: Any) -> int:
            full = real(engine, *a, **kw)
            return shrink["to"] if "to" in shrink and (active is None or active["on"]) else full

        def _init(task: GRPOTask, *a: Any, **kw: Any) -> None:
            orig_init(task, *a, **kw)
            shrink["to"] = budget_for(task) + task.settings.max_tokens

        return [mock.patch.object(LoraEngine, "sample_max_len", _shrunk), mock.patch.object(GRPOTask, "__init__", _init)]

    def _run_patched(self, records: list[dict[str, Any]], config: dict[str, Any], patches: list[Any], spy: _Spy | None = None):
        for p in patches:
            p.start()
        try:
            return self._run(records, config, spy)
        finally:
            for p in patches:
                p.stop()

    def test_training_uses_the_truncated_prompt_that_was_actually_sampled(self) -> None:
        filler = " ".join(["red blue"] * 30)
        records = [_text_record(0, text=f"Describe text 0 {filler}"), _text_record(1), _image_record(2, size=64), _image_record(3, size=64)]
        seen: dict[str, Any] = {}

        def budget(task: GRPOTask) -> int:
            items = task.train_items
            longest = max(len(it["prompt_ids"]) for it in items if not it["media"])
            short = min(len(it["prompt_ids"]) for it in items if not it["media"])
            image = min(len(it["prompt_ids"]) for it in items if it["media"])
            self.assertLess(short, image)
            self.assertGreater(longest, image)  # the long text prompt must really be cut
            seen["budget"] = image - 1
            seen["originals"] = {tuple(it["prompt_ids"]) for it in items if not it["media"]}
            return image - 1

        for kl in (0.0, 0.04):
            with self.subTest(kl_coef=kl):
                spy = _Spy()
                calls = iter(range(10_000))
                patches = self._shrinking_sampler(budget) + [
                    mock.patch.object(GRPOTask, "_reward", lambda self, item, sample: float(next(calls) % 2))
                ]
                out, rec = self._run_patched(records, {**_config(kl_coef=kl, max_steps=1), "batch_size": 4}, patches, spy)
                self.assertEqual(out.status, "completed")
                m = rec.metrics[0]
                self.assertEqual(m["context_skipped"], 2.0)  # both image prompts no longer fit
                self.assertEqual(m["optimizer_step"], 1.0)

                (prompts, media, _), = spy.samples
                self.assertEqual(len(prompts), 2)
                self.assertEqual(media, [(), ()])
                self.assertTrue(all(len(p) <= seen["budget"] for p in prompts))
                cut = [p for p in prompts if tuple(p) not in seen["originals"]]
                self.assertEqual(len(cut), 1, "the long text prompt was sampled left-truncated")
                # Policy and reference datums start with exactly the sampled prompt tokens.
                policy = spy.updates[0]
                refs = [d for d, w in spy.forwards if w == "initial"]
                self.assertEqual(len(refs), 1 if kl else 0)
                for d in policy:
                    prompt = next(p for p in prompts if list(d.tokens[: len(p)]) == p)
                    self.assertFalse(d.weights[: len(prompt)].any())
                self.assertTrue(any(list(d.tokens[: len(cut[0])]) == cut[0] for d in policy))
                if kl:
                    for p_d, r_d in zip(policy, refs[0]):
                        np.testing.assert_array_equal(p_d.tokens, r_d.tokens)
                # Accounting uses the sampled (shortened) prompt lengths.
                expected = sum(len(p) + len(s["tokens"]) for p, group in zip(prompts, spy.outputs[0]) for s in group)
                expected += sum(len(d.tokens) for d in policy) * (2 if kl else 1)
                self.assertEqual(m["tokens"], expected)

    def test_a_batch_with_nothing_sampled_reports_a_skip_not_a_zero_reward(self) -> None:
        records = [_image_record(i, size=64) for i in range(4)]
        active = {"on": False}
        orig_step = GRPOTask.train_step

        def _step(task: GRPOTask, indices: list[int], lr: float) -> dict[str, float]:
            active["on"] = task._attempted_steps >= 1  # the second batch no longer fits
            return orig_step(task, indices, lr)

        calls = iter(range(10_000))
        spy = _Spy()
        patches = self._shrinking_sampler(lambda task: min(len(it["prompt_ids"]) for it in task.train_items) - 1, active) + [
            mock.patch.object(GRPOTask, "train_step", _step),
            mock.patch.object(GRPOTask, "_reward", lambda self, item, sample: float(next(calls) % 2)),
        ]
        out, rec = self._run_patched(records, {**_config(max_steps=2), "batch_size": 2}, patches, spy)
        self.assertEqual(out.status, "completed")
        first, second = rec.metrics
        self.assertIn("reward", first)
        self.assertEqual(first["optimizer_step"], 1.0)
        self.assertNotIn("reward", second)
        self.assertNotIn("mean_tokens", second)
        self.assertEqual(second["context_skipped"], 2.0)
        self.assertEqual(second["optimizer_step"], 0.0)
        self.assertEqual(second["grad_norm"], 0.0)
        self.assertEqual(second["tokens"], first["tokens"])  # no tokens metered for the skipped batch
        self.assertEqual(len(spy.samples), 1)  # nothing was sent to the sampler for batch two
        self.assertEqual(len(spy.updates), 1)
        report = out.eval_report
        self.assertEqual(report["final_train_reward"], first["reward"])
        self.assertEqual((report["attempted_steps"], report["optimizer_updates"]), (2, 1))
        self.assertEqual(report["context_skipped_prompts"], 2)

    def test_a_partly_skipped_batch_and_an_all_wrong_batch_report_real_rewards(self) -> None:
        records = [_image_record(0, size=64), _image_record(1, size=64), _text_record(0), _text_record(1)]
        calls = iter(range(10_000))
        patches = self._shrinking_sampler(lambda task: min(len(it["prompt_ids"]) for it in task.train_items if it["media"]) - 1) + [
            mock.patch.object(GRPOTask, "_reward", lambda self, item, sample: float(next(calls) % 2))
        ]
        _, rec = self._run_patched(records, {**_config(max_steps=1), "batch_size": 4}, patches)
        m = rec.metrics[0]
        self.assertEqual(m["context_skipped"], 2.0)
        self.assertEqual(m["reward"], 0.5)
        self.assertEqual(m["optimizer_step"], 1.0)

        with mock.patch.object(GRPOTask, "_reward", lambda self, item, sample: 0.0):
            out, rec = self._run([_image_record(i) for i in range(4)], {**_config(max_steps=1, skip_zero_var=True), "batch_size": 4})
        m = rec.metrics[0]
        self.assertEqual(m["reward"], 0.0)  # sampled and scored: a real zero
        self.assertEqual(m["context_skipped"], 0.0)
        self.assertEqual(m["zero_var_skipped"], 1.0)
        self.assertEqual(m["optimizer_step"], 0.0)
        self.assertEqual(out.eval_report["final_train_reward"], 0.0)
        self.assertEqual((out.eval_report["attempted_steps"], out.eval_report["optimizer_updates"]), (1, 0))

    def test_mixed_rollouts_keep_precision_when_image_groups_are_filtered(self) -> None:
        import torch

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.backends.runtime import AdapterPrecision
        from grad_trainer.losses import PPO

        with mock.patch.dict(os.environ, GRAD_SAMPLER="hf"):
            engine = LoraEngine.load(MODEL, {"rank": 4, "alpha": 8}, device=torch.device("cpu"), seed=5)
        self.addCleanup(engine.close)
        engine.precision = AdapterPrecision(engine.device, bf16=True)
        rendered = render_chat(
            _image_record(0)["messages"], record_id="i", thinking="off", add_generation_prompt=True,
            enable_thinking=False, template_revision=engine.template_revision,
        )
        image = tokenize_multimodal(rendered, engine.processor, engine.tokenizer)
        text = engine.prompt_tokens([{"role": "user", "content": "Describe"}], thinking="off")
        prompts, media = [text, image.input_ids.tolist()], [(), image.media]
        def check_precision(*_: Any, **kwargs: Any) -> Any:
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            return mock.DEFAULT

        with (
            mock.patch.object(tc, "autocast", side_effect=lambda _: torch.autocast("cpu", dtype=torch.bfloat16)),
            mock.patch.object(tc, "generate", wraps=tc.generate, side_effect=check_precision),
            mock.patch.object(tc, "packed_token_logprobs", wraps=tc.packed_token_logprobs, side_effect=check_precision),
        ):
            samples = engine.sample(
                prompts, media=media, num_samples=1, max_tokens=2, temperature=1., top_p=1., seed=7, prompt_logprobs=True,
            )
            rows = [_datum(p, s[0], m, advantage=1.) for p, s, m in zip(prompts, samples, media)]
            masked_image = replace(rows[1], weights=np.zeros(len(rows[1].tokens), np.float32))
            for batch in (rows, rows[:1], [rows[0], masked_image]):
                policy = engine.forward_backward(batch, PPO())
                self.assertEqual(policy["trained_tokens"], sum(np.count_nonzero(row.weights) for row in batch))
                self.assertAlmostEqual(policy["ratio_mean"], 1., delta=0.02)
                self.assertEqual(policy["clip_fraction"], 0.)

    def test_engine_invariants_image_grpo_relies_on(self) -> None:
        """Sampler and forward agree before an update, sampling sees the update, the initial
        reference does not move, and only the intended modules train, with and without the projector."""
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_uri(COLORS[0])}},
                    {"type": "text", "text": "Describe"},
                ],
            }
        ]
        for projector in (False, True):
            with self.subTest(projector=projector):
                engine = LoraEngine.load(
                    MODEL,
                    {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": projector},
                    device=torch.device("cpu"),
                    seed=5,
                )
                try:
                    trainable = [n for n, p in engine.model.named_parameters() if p.requires_grad]
                    self.assertFalse([n for n in trainable if ".visual.blocks." in n])
                    self.assertEqual(any(".visual.merger." in n for n in trainable), projector)

                    rendered = render_chat(
                        messages,
                        record_id="r0",
                        thinking="off",
                        add_generation_prompt=True,
                        enable_thinking=False,
                        template_revision=engine.template_revision,
                    )
                    tok = tokenize_multimodal(rendered, engine.processor, engine.tokenizer)
                    prompt, media = tok.input_ids.tolist(), tok.media
                    self.assertEqual(prompt, engine.prompt_tokens(messages, thinking="off"))

                    sample = engine.sample([prompt], media=[media], num_samples=1, max_tokens=4, temperature=1.0, top_p=1.0, seed=11)[0][0]
                    datum = _datum(prompt, sample, media, advantage=1.0)
                    before, _ = engine.forward([datum])
                    p = len(prompt)
                    np.testing.assert_allclose(before[0][p:], sample["logprobs"], atol=2e-4)

                    initial_before, _ = engine.forward([datum], weights="initial")
                    ref = np.where(datum.weights != 0, initial_before[0], 0.0).astype(np.float32)
                    datum = Datum(datum.tokens, datum.weights, sampling_logprobs=datum.sampling_logprobs, advantages=datum.advantages, ref_logprobs=ref, media=media)
                    engine.forward_backward([datum], GRPOKL(clip_low=0.2, clip_high=0.2, kl_coef=0.04), backward=True)
                    engine.optim_step(AdamW(lr=5e-2))

                    after, _ = engine.forward([datum])
                    initial_after, _ = engine.forward([datum], weights="initial")
                    np.testing.assert_array_equal(initial_after[0], initial_before[0])
                    self.assertGreater(np.abs(after[0][p:] - before[0][p:]).max(), 1e-4)

                    fresh = engine.sample([prompt], media=[media], num_samples=1, max_tokens=4, temperature=1.0, top_p=1.0, seed=11)[0][0]
                    scored, _ = engine.forward([_datum(prompt, fresh, media, advantage=0.0)])
                    np.testing.assert_allclose(scored[0][p:], fresh["logprobs"], atol=2e-4)

                    # The exported adapter reloads to the same image-conditioned log-probs.
                    export = Path(self.tmpdir()) / f"adapter-{projector}"
                    engine.export_peft(export)
                    reloaded = LoraEngine.load(
                        MODEL,
                        {"kind": "lora", "rank": 4, "alpha": 8, "train_multimodal_projector": projector},
                        device=torch.device("cpu"),
                        seed=5,
                        adapter_dir=export,
                    )
                    try:
                        again, _ = reloaded.forward([datum])
                        np.testing.assert_allclose(again[0], after[0], atol=1e-5)
                    finally:
                        reloaded.close()
                finally:
                    engine.close()


def _datum(prompt: list[int], sample: dict[str, Any], media: tuple[Any, ...], advantage: float) -> Datum:
    comp = list(sample["tokens"])
    total = len(prompt) + len(comp)
    weights = np.zeros(total, np.float32)
    weights[len(prompt) :] = 1.0
    slp = np.zeros(total, np.float32)
    slp[len(prompt) :] = sample["logprobs"]
    adv = np.zeros(total, np.float32)
    adv[len(prompt) :] = advantage
    return Datum(np.asarray(prompt + comp, np.int64), weights, sampling_logprobs=slp, advantages=adv, media=media)
