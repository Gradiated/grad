"""Splits (parity with grad-core), statistics, config parsing, LR schedule and model resolution."""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from helpers import TempDirCase

from grad_trainer.config import lr_multiplier, parse_train_spec
from grad_trainer.errors import ModelUnavailableError, RecipeConfigError
from grad_trainer.metrics import (
    binary_nll,
    bootstrap_ci,
    expected_calibration_error,
    fit_temperature,
    per_class_report,
    sigmoid,
    softmax,
)
from grad_trainer.models import is_offline, resolve_model
from grad_trainer.recipes.data import prepare_router_records
from grad_trainer.splits import split_records, two_folds

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class SplitParityTests(unittest.TestCase):
    def _python(self):
        cases = json.loads((FIXTURES / "split_parity_records.json").read_text())
        out = []
        for case in cases:
            records, options = case["records"], dict(case["options"])
            if case.get("kind") == "router":  # as RouterRunner: whole prompt groups, preserving shared session_id
                records = prepare_router_records(records, options["strategy"])
            train, held = split_records(records, **options)
            ids = {r["id"] if case.get("kind") else id(r): i for i, r in enumerate(case["records"])}
            key = (lambda r: r["id"]) if case.get("kind") else id
            out.append({"train": [ids[key(r)] for r in train], "eval": [ids[key(r)] for r in held]})
        return out

    def test_matches_shared_planner_fixtures(self) -> None:
        expected = json.loads((FIXTURES / "split_parity_expected.json").read_text())
        self.assertEqual(self._python(), expected)

    def test_two_or_more_groups_always_hold_one_out(self) -> None:
        # r8: 12 reward pairs at eval_fraction 0.1 trained with no eval side ~29% of the time.
        for seed in range(200):
            train, held = split_records([{"id": f"p{i}"} for i in range(12)], strategy="by_group", eval_fraction=0.1, seed=seed)
            self.assertTrue(train and held, seed)
        grouped = [{"id": f"r{i}", "session_id": f"g{i % 2}"} for i in range(6)]
        _, held = split_records(grouped, eval_fraction=0.01, seed=3)
        self.assertEqual((len(held), len({r["session_id"] for r in held})), (3, 1))
        _, held = split_records([{"id": f"r{i}", "session_id": "only"} for i in range(6)], eval_fraction=0.01, seed=3)
        self.assertEqual(held, [])
        self.assertEqual(split_records([], eval_fraction=0.1), ([], []))

    def test_empty_session_id_falls_back_to_record_id_and_two_folds(self) -> None:
        recs = [{"id": f"r{i}", "session_id": ""} for i in range(20)]
        train, held = split_records(recs, eval_fraction=0.5, seed=3)
        by_id, by_id_held = split_records([{"id": f"r{i}"} for i in range(20)], eval_fraction=0.5, seed=3)
        self.assertEqual([r["id"] for r in train], [r["id"] for r in by_id])
        self.assertEqual([r["id"] for r in held], [r["id"] for r in by_id_held])
        self.assertTrue(train and held)  # keyed per record, so both sides are populated
        a, b = two_folds(list(range(10)), [str(i) for i in range(10)], 0)
        self.assertEqual(sorted(a + b), list(range(10)))
        a, b = two_folds([1], ["x"], 0)
        self.assertEqual((a, b), ([1], []))

    def test_prepare_router_records_preserves_shared_session_and_falls_back_on_conflicts(self) -> None:
        # Multi-turn conversations where every candidate response for a turn shares session_id.
        multi_turn = [
            {"id": f"s{s}-t{t}-m{m}", "session_id": f"conv-{s}", "group_id": f"s{s}-t{t}", "prompt": f"p{s}-{t}"}
            for s in range(20)
            for t in range(3)
            for m in range(2)
        ]
        prepared = prepare_router_records(multi_turn, "by_session")
        train, held = split_records(prepared, strategy="by_session", eval_fraction=0.3, seed=42)
        train_sessions = {r["session_id"] for r in train}
        held_sessions = {r["session_id"] for r in held}
        self.assertTrue(train_sessions and held_sessions)
        self.assertTrue(train_sessions.isdisjoint(held_sessions))
        self.assertEqual(len(train) % 6, 0)
        self.assertEqual(len(held) % 6, 0)

        # Partial session_id within one prompt group propagates the single shared session_id.
        partial = [
            {"id": "a0", "session_id": "conv-1", "group_id": "g0", "prompt": "p0"},
            {"id": "a1", "group_id": "g0", "prompt": "p0"},
        ]
        self.assertEqual([r["session_id"] for r in prepare_router_records(partial, "by_session")], ["conv-1", "conv-1"])

        # Distinct per-row session_ids inside one prompt group fall back to group_id so the group stays intact.
        conflicting = [
            {"id": "r0", "session_id": "row-0", "group_id": "g0", "prompt": "p0"},
            {"id": "r1", "session_id": "row-1", "group_id": "g0", "prompt": "p0"},
        ]
        self.assertEqual([r["session_id"] for r in prepare_router_records(conflicting, "by_session")], ["g0", "g0"])


class MetricsTests(unittest.TestCase):
    def test_ece_hand_computed(self) -> None:
        probs = [0.1, 0.4, 0.45, 0.8, 1.0, 0.0]
        labels = [0, 1, 0, 1, 1, 0]
        self.assertAlmostEqual(expected_calibration_error(probs, labels, bins=10), 1.35 / 6)
        # Right-inclusive edges: 0.2 and 0.3 belong to the bins ending at them.
        self.assertAlmostEqual(expected_calibration_error([0.2, 0.15], [1, 0], bins=10), 0.325)
        self.assertAlmostEqual(expected_calibration_error([0.3, 0.25], [1, 0], bins=10), 0.225)
        self.assertIsNone(expected_calibration_error([], []))
        self.assertAlmostEqual(expected_calibration_error([0.7] * 10, [1] * 7 + [0] * 3), 0.0)
        with self.assertRaises(ValueError):
            expected_calibration_error([0.1], [])

    def test_bootstrap_ci(self) -> None:
        self.assertEqual(bootstrap_ci([0.3] * 20), (0.3, 0.3))
        self.assertIsNone(bootstrap_ci([]))
        lo, hi = bootstrap_ci([0.0, 1.0] * 50, seed=1)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertLess(hi - lo, 0.25)
        self.assertEqual(bootstrap_ci([0.0, 1.0] * 50, seed=1), (lo, hi))
        self.assertEqual(bootstrap_ci([1.0, 2.0, 3.0], statistic=max, resamples=200)[1], 3.0)

    def test_temperature_recovers_overconfidence(self) -> None:
        rng = random.Random(0)
        true = [rng.uniform(-3, 3) for _ in range(4000)]
        labels = [1.0 if rng.random() < sigmoid(z) else 0.0 for z in true]
        logits = [3.0 * z for z in true]
        t = fit_temperature(lambda temp: binary_nll(logits, labels, temp))
        self.assertAlmostEqual(t, 3.0, delta=0.4)
        self.assertEqual(fit_temperature(lambda temp: 1.0), 1.0)

    def test_softmax_sigmoid_and_per_class(self) -> None:
        self.assertAlmostEqual(sum(softmax([1.0, 2.0, 3.0], 0.5)), 1.0)
        self.assertAlmostEqual(sigmoid(-800.0), 0.0)
        report = per_class_report(["a", "a", "b", "c"], ["a", "b", "b", "b"], ["a", "b", "c"])
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["per_option"]["a"], {"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2})
        self.assertEqual(report["per_option"]["b"]["precision"], 1 / 3)
        self.assertEqual(report["per_option"]["c"], {"precision": None, "recall": 0.0, "f1": 0.0, "support": 1})
        self.assertEqual(report["confusion_matrix"]["matrix"], [[1, 1, 0], [0, 1, 0], [0, 1, 0]])
        empty = per_class_report([], [], ["a"])
        self.assertIsNone(empty["accuracy"])
        self.assertIsNone(empty["macro_f1"])


class ConfigTests(unittest.TestCase):
    def test_training_seed_defaults_to_split_seed_but_can_vary_independently(self) -> None:
        config = {"split": {"seed": 75}}
        original = parse_train_spec("sft", config)
        seeded = parse_train_spec("sft", {**config, "seed": 0})
        self.assertEqual(original.seed, 75)
        self.assertEqual(seeded.seed, 0)
        self.assertEqual(seeded.split, original.split)

    def test_defaults_and_auto_lr(self) -> None:
        spec = parse_train_spec("dpo", {"model": "qwen/qwen3.5-9b"})
        self.assertAlmostEqual(spec.lr, 2e-5)
        self.assertEqual(spec.optimizer.betas, (0.9, 0.95))
        self.assertEqual(spec.optimizer.weight_decay, 0.0)
        self.assertEqual(spec.split.eval_fraction, 0.1)
        self.assertEqual(parse_train_spec("sft", {}).model, "qwen/qwen3.5-9b")
        self.assertEqual(parse_train_spec("distill", {}).model, "qwen/qwen3.5-4b")
        self.assertEqual(parse_train_spec("router", {}).model, "qwen/qwen3.5-2b")
        self.assertEqual(parse_train_spec("router", {}).split.eval_fraction, 0.15)
        self.assertEqual(parse_train_spec("decision", {}).model, "gradiated/linden-1")
        for kind in ("embedding", "cartridge"):
            with self.assertRaisesRegex(RecipeConfigError, "no built-in default model"):
                parse_train_spec(kind, {})
        scaled = parse_train_spec("sft", {"batch_size": 32, "lr_scale": 2.0})
        self.assertAlmostEqual(scaled.lr, 5e-4 * 0.5 * 2.0)
        self.assertEqual(parse_train_spec("sft", {"lr": 1e-3}).lr, 1e-3)
        spec = parse_train_spec("sft", {"optimizer": {"kind": "adamw", "betas": [0.8, 0.9], "weight_decay": 0.1}})
        self.assertEqual(spec.optimizer.betas, (0.8, 0.9))

    def test_invalid_configs(self) -> None:
        for kind, config in [
            ("sft", {"batch_size": 0}),
            ("sft", {"batch_size": True}),
            ("sft", {"lr": -1}),
            ("sft", {"lr": 0.0}),
            ("sft", {"lr": "fast"}),
            ("sft", {"schedule": "step"}),
            ("sft", {"split": {"strategy": "x"}}),
            ("sft", {"split": {"eval_fraction": 0.9}}),
            ("sft", {"split": "x"}),
            ("sft", {"optimizer": {"kind": "sgd"}}),
            ("sft", {"optimizer": {"betas": [0.9]}}),
            ("sft", {"optimizer": "adamw"}),
            ("sft", {"max_seq_len": 2}),
            ("sft", {"lr": float("nan")}),
            ("unknown_recipe", {}),
        ]:
            with self.subTest(kind=kind, config=config), self.assertRaises(RecipeConfigError):
                parse_train_spec(kind, config)
        with self.assertRaises(RecipeConfigError):
            parse_train_spec("sft", [])  # type: ignore[arg-type]

    def test_lr_schedule(self) -> None:
        mult = [lr_multiplier(s, 100, schedule="linear", warmup=0.03) for s in range(100)]
        self.assertEqual(mult[:3], [1 / 3, 2 / 3, 1.0])
        self.assertAlmostEqual(mult[-1], 1 / 97)
        self.assertTrue(all(a >= b for a, b in zip(mult[2:], mult[3:])))
        self.assertEqual(lr_multiplier(100, 100, schedule="linear", warmup=0.03), 0.0)
        self.assertAlmostEqual(lr_multiplier(50, 100, schedule="cosine", warmup=0.0), 0.5)
        self.assertEqual(lr_multiplier(99, 100, schedule="constant", warmup=0.0), 1.0)
        self.assertEqual(lr_multiplier(0, 5, schedule="linear", warmup=0.03), 1.0)  # no warmup step
        self.assertEqual(lr_multiplier(0, 1, schedule="linear", warmup=0.5), 1.0)


class ModelResolutionTests(TempDirCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for var in ("GRAD_MODEL_PATHS", "GRAD_MODELS_MIRROR", "HF_HUB_OFFLINE", "GRAD_OFFLINE", "TRANSFORMERS_OFFLINE", "GRAD_DEV_MODELS", "GRAD_DEV_MODELS_DIR"):
            os.environ.pop(var, None)
        cache = str(self.tmpdir())
        os.environ["HF_HUB_CACHE"] = cache
        try:
            import huggingface_hub.constants as hf_constants
        except ImportError:
            pass
        else:
            hf_cache_patcher = mock.patch.object(hf_constants, "HF_HUB_CACHE", cache)
            hf_cache_patcher.start()
            self.addCleanup(hf_cache_patcher.stop)

    def model_dir(self, model_type: str = "qwen3") -> Path:
        path = self.tmpdir()
        (path / "config.json").write_text(json.dumps({"model_type": model_type}))
        return path

    def test_model_paths_override(self) -> None:
        path = self.model_dir()
        os.environ["GRAD_MODEL_PATHS"] = json.dumps({"Qwen/Qwen3.5-9B": "unused", "qwen/qwen3.5-9b": str(path)})
        resolved = resolve_model("Qwen/Qwen3.5-9b")
        self.assertEqual((resolved.path, resolved.repo, resolved.source), (path, "Qwen/Qwen3.5-9B", "path"))
        enc = self.model_dir("bert")
        os.environ["GRAD_MODEL_PATHS"] = json.dumps({"my/encoder": str(enc)})
        self.assertEqual(resolve_model("my/encoder").family, "encoder")
        self.assertEqual(resolve_model("my/encoder").template_revision, "bge@1")
        os.environ["GRAD_MODEL_PATHS"] = json.dumps({"x/y": "/does/not/exist"})
        with self.assertRaisesRegex(ModelUnavailableError, "not a directory"):
            resolve_model("x/y")
        for bad in ("{nope", "[1]"):
            os.environ["GRAD_MODEL_PATHS"] = bad
            with self.assertRaises(ModelUnavailableError):
                resolve_model("x/y")

    def test_mirror_directory_by_id_or_repo(self) -> None:
        from grad_trainer.models import BUILTIN_MODELS

        self.assertEqual(
            list(BUILTIN_MODELS.keys()),
            [
                "qwen/qwen3.5-0.8b",
                "qwen/qwen3.5-2b",
                "qwen/qwen3.5-4b",
                "qwen/qwen3.5-9b",
                "qwen/qwen3.8-27b",
                "thinkingmachines/inkling-2-mini",
                "gradiated/linden-1",
                "baai/bge-small-en-v1.5",
                "baai/bge-base-en-v1.5",
            ],
        )
        mirror = self.tmpdir()
        (mirror / "qwen" / "qwen3.5-0.8b").mkdir(parents=True)
        (mirror / "qwen" / "qwen3.5-0.8b" / "config.json").write_text("{}")
        (mirror / "Qwen" / "Qwen3.8-27B").mkdir(parents=True)
        (mirror / "Qwen" / "Qwen3.8-27B" / "config.json").write_text("{}")
        # Retired bases stay resolvable from mirror/cache for persisted or resumed runs.
        (mirror / "Qwen" / "Qwen3-8B").mkdir(parents=True)
        (mirror / "Qwen" / "Qwen3-8B" / "config.json").write_text("{}")
        os.environ["GRAD_MODELS_MIRROR"] = str(mirror)
        os.environ["GRAD_OFFLINE"] = "1"
        self.assertEqual(resolve_model("qwen/qwen3.5-0.8b").source, "mirror")
        self.assertEqual(resolve_model("qwen/qwen3.8-27b").source, "mirror")
        legacy = resolve_model("qwen/qwen3-8b")
        self.assertEqual((legacy.source, legacy.repo, legacy.template_revision), ("mirror", "Qwen/Qwen3-8B", "qwen3@3"))
        with self.assertRaisesRegex(ModelUnavailableError, "offline"):
            resolve_model("qwen/qwen3.5-9b")
        # r8 P2-22: a model id never reaches outside the mirror.
        private = mirror.parent / f"{mirror.name}-private"
        private.mkdir()
        self.addCleanup(shutil.rmtree, private, True)
        (private / "config.json").write_text("{}")
        for model_id in (f"../{private.name}", f"x/../../{private.name}", str(private), "qwen//qwen3.5-0.8b"):
            with self.subTest(model_id=model_id), self.assertRaises(ModelUnavailableError):
                resolve_model(model_id)

    def test_dev_models_build_once_and_mark_artifacts_test_only(self) -> None:
        from grad_trainer import dev_models
        from grad_trainer.models import describe_model

        root = self.tmpdir()
        builds: list[int] = []

        def fake_build(directory: Path, seed: int) -> None:
            builds.append(seed)
            (directory / "config.json").write_text(json.dumps({"model_type": "bert" if seed == 3 else "qwen3"}))

        with mock.patch.dict(dev_models.DEV_MODELS, {k: (fake_build, s) for k, (_, s) in dev_models.DEV_MODELS.items()}):
            with self.assertRaisesRegex(ModelUnavailableError, "built-in catalog"):
                resolve_model("test/tiny-qwen3")  # off unless GRAD_DEV_MODELS=1
            os.environ.update({"GRAD_DEV_MODELS": "1", "GRAD_DEV_MODELS_DIR": str(root)})
            first = resolve_model("test/tiny-qwen3")
            self.assertEqual((first.path, first.source, first.family), (root / "test" / "tiny-qwen3", "dev", "causal_lm"))
            self.assertEqual(resolve_model("test/tiny-qwen3").path, first.path)
            self.assertEqual(resolve_model("test/tiny-bert").family, "encoder")
            self.assertEqual(builds, [1, 3], "each model is built once")
            self.assertEqual(sorted(p.name for p in (root / "test").iterdir()), ["tiny-bert", "tiny-qwen3"], "no temp dirs left")
            self.assertIs(describe_model(first)["test_only"], True)
            os.environ["GRAD_MODEL_PATHS"] = json.dumps({"test/tiny-qwen3": str(self.model_dir())})
            self.assertEqual(resolve_model("test/tiny-qwen3").source, "path", "explicit paths win")
            self.assertNotIn("test_only", describe_model(resolve_model("test/tiny-qwen3")))
        os.environ.pop("GRAD_DEV_MODELS_DIR")
        os.environ["HF_HOME"] = str(root / "hf")
        self.assertEqual(dev_models.models_dir(), root / "hf" / "grad-dev-models")

    def test_unknown_and_private_models_fail_clearly(self) -> None:
        with self.assertRaisesRegex(ModelUnavailableError, "built-in catalog"):
            resolve_model("someone/unknown")
        os.environ["HF_HUB_OFFLINE"] = "1"  # linden-1 is a gated Hub repo: offline, it must already be local
        with self.assertRaisesRegex(ModelUnavailableError, "gradiated/linden-1.*offline mode"):
            resolve_model("gradiated/linden-1")
        with self.assertRaisesRegex(ModelUnavailableError, "built-in catalog"):
            resolve_model("someone/unknown")

    def test_hub_download_and_failures(self) -> None:
        try:
            import huggingface_hub
        except ImportError:
            self.skipTest("huggingface_hub not installed")
        snap = self.tmpdir() / "snapshots" / "abc123"
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}")
        with mock.patch.object(huggingface_hub, "snapshot_download", return_value=str(snap)) as dl:
            resolved = resolve_model("qwen/qwen3.5-9b")
        self.assertEqual((resolved.repo, resolved.revision, resolved.source), ("Qwen/Qwen3.5-9B", "abc123", "hub"))
        self.assertFalse(dl.call_args.kwargs["local_files_only"])
        # Pinned: an adapter publishes to Gradiated Cloud only from the base commits it serves.
        for model, revision in {
            "qwen/qwen3.5-0.8b": "2fc06364715b967f1860aea9cf38778875588b17",
            "qwen/qwen3.5-2b": "15852e8c16360a2fea060d615a32b45270f8a8fc",
            "qwen/qwen3.5-4b": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "qwen/qwen3.5-9b": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "qwen/qwen3.8-27b": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
            "thinkingmachines/inkling-2-mini": "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
            "gradiated/linden-1": "eba925a94f6308f486334be5669399bd620f8fce",
            "qwen/qwen3-8b": None,  # retired: the repo's main branch
        }.items():
            with mock.patch.object(huggingface_hub, "snapshot_download", return_value=str(snap)) as dl:
                resolve_model(model)
            self.assertEqual(dl.call_args.kwargs["revision"], revision, model)
        with mock.patch.object(huggingface_hub, "snapshot_download", side_effect=OSError("boom")):
            with self.assertRaisesRegex(ModelUnavailableError, "download from the Hugging Face Hub failed") as ctx:
                resolve_model("qwen/qwen3.5-9b")
        # A network failure may pass: the worker hands the attempt back instead of failing the run.
        self.assertTrue(ctx.exception.transient)
        from huggingface_hub.errors import GatedRepoError

        gated = GatedRepoError("gated", response=mock.Mock(status_code=403))
        with mock.patch.object(huggingface_hub, "snapshot_download", side_effect=gated):
            with self.assertRaises(ModelUnavailableError) as ctx:
                resolve_model("qwen/qwen3.5-9b")
        self.assertFalse(ctx.exception.transient)
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.assertTrue(is_offline())
        with mock.patch.object(huggingface_hub, "snapshot_download", side_effect=OSError("missing")):
            with self.assertRaisesRegex(ModelUnavailableError, "offline mode") as ctx:
                resolve_model("qwen/qwen3.5-9b")
        self.assertFalse(ctx.exception.transient)

    def test_offline_cli_uses_only_completed_mirror_copies(self):
        from grad_trainer import models

        cache = self.tmpdir()
        os.environ.update(GRAD_MODELS_CACHE=str(cache), GRAD_MIRROR_CACHE_ONLY="1")
        args = ("qwen/qwen3.5-4b", None, "s3://bucket/models")
        os.environ["GRAD_MODELS_MIRROR"] = args[2]
        with mock.patch.object(models, "_sync_s3_prefix", side_effect=AssertionError), \
                mock.patch.object(models, "_s3_config", side_effect=AssertionError):
            self.assertIsNone(models._from_mirror(*args))
            hub = self.tmpdir()
            (hub / "config.json").write_text("{}")
            with mock.patch.object(models, "_hub_config", return_value=hub):
                self.assertEqual(models.resolve_config(args[0])[0].path, hub)
            dest = cache / args[0]
            dest.mkdir(parents=True)
            (dest / "config.json").write_text("{}")
            (dest / models.SYNCED_MARKER).touch()
            self.assertEqual(models._from_mirror(*args).path, dest)

    def test_s3_mirror(self) -> None:
        objects = {"models/qwen/qwen3.5-4b/config.json": b"{}", "models/qwen/qwen3.5-4b/model.safetensors": b"w"}

        class FakeClient:
            def get_paginator(self, _name):
                return self

            def paginate(self, Bucket, Prefix):  # noqa: N803 - boto3 signature
                yield {"Contents": [{"Key": k, "Size": len(v)} for k, v in objects.items() if k.startswith(Prefix)]}

            def download_file(self, bucket, key, target):
                Path(target).write_bytes(objects[key])

        cache = self.tmpdir()
        os.environ.update({"GRAD_MODELS_MIRROR": "s3://bucket/models", "GRAD_MODELS_CACHE": str(cache), "GRAD_OFFLINE": "1"})
        fake = types.SimpleNamespace(client=lambda _name: FakeClient())
        with mock.patch.dict(sys.modules, {"boto3": fake}):
            resolved = resolve_model("qwen/qwen3.5-4b")
            self.assertEqual(resolved.path, cache / "qwen/qwen3.5-4b")
            self.assertEqual((resolved.path / "model.safetensors").read_bytes(), b"w")
            with self.assertRaisesRegex(ModelUnavailableError, "offline"):
                resolve_model("qwen/qwen3.5-9b")
        shutil.rmtree(cache)
        with mock.patch.dict(sys.modules, {"boto3": None}):
            with self.assertRaisesRegex(ModelUnavailableError, "boto3"):
                resolve_model("qwen/qwen3.5-4b")

    def test_s3_mirror_sync_cut_short_is_finished_and_concurrent_syncs_download_once(self) -> None:
        import threading

        objects = {"models/qwen/qwen3.5-4b/config.json": b"{}", "models/qwen/qwen3.5-4b/model.safetensors": b"weights"}
        downloads: list[str] = []
        state = {"fail": True}

        class FakeClient:
            def get_paginator(self, _name):
                return self

            def paginate(self, Bucket, Prefix):  # noqa: N803 - boto3 signature
                yield {"Contents": [{"Key": k, "Size": len(v)} for k, v in objects.items() if k.startswith(Prefix)]}

            def download_file(self, bucket, key, target):
                if key.endswith(".safetensors") and state["fail"]:
                    Path(f"{target}.3fA9b2c1").write_bytes(b"wei")  # s3transfer's temp file
                    raise OSError("connection reset")  # killed mid-sync: config.json is already there
                downloads.append(key)
                Path(target).write_bytes(objects[key])

        cache = self.tmpdir()
        os.environ.update({"GRAD_MODELS_MIRROR": "s3://bucket/models", "GRAD_MODELS_CACHE": str(cache), "GRAD_OFFLINE": "1"})
        with mock.patch.dict(sys.modules, {"boto3": types.SimpleNamespace(client=lambda _name: FakeClient())}):
            with self.assertRaises(OSError):
                resolve_model("qwen/qwen3.5-4b")
            self.assertTrue((cache / "qwen/qwen3.5-4b/config.json").is_file())
            state["fail"] = False
            downloads.clear()
            results: list[Path] = []
            threads = [threading.Thread(target=lambda: results.append(resolve_model("qwen/qwen3.5-4b").path)) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(results, [cache / "qwen/qwen3.5-4b"] * 4)
        self.assertEqual((cache / "qwen/qwen3.5-4b/model.safetensors").read_bytes(), b"weights")
        self.assertEqual(downloads, ["models/qwen/qwen3.5-4b/model.safetensors"])  # once, and config.json kept
        self.assertEqual(sorted(p.name for p in (cache / "qwen/qwen3.5-4b").iterdir()), [".grad_synced", "config.json", "model.safetensors"])

    def test_waiting_on_a_stuck_model_sync_hands_the_attempt_back(self) -> None:
        import fcntl

        from grad_trainer import models

        cache = self.tmpdir()
        os.environ.update({"GRAD_MODELS_MIRROR": "s3://bucket/models", "GRAD_MODELS_CACHE": str(cache), "GRAD_OFFLINE": "1"})
        (cache / "qwen").mkdir()
        with open(cache / "qwen" / ".qwen3.5-4b.lock", "a") as held:  # another worker, alive but stuck
            fcntl.flock(held, fcntl.LOCK_EX)
            with mock.patch.object(models, "SYNC_LOCK_TIMEOUT_S", 0.2), mock.patch.dict(sys.modules, {"boto3": types.SimpleNamespace(client=lambda _name: None)}):
                with self.assertRaisesRegex(ModelUnavailableError, "has been syncing") as ctx:
                    resolve_model("qwen/qwen3.5-4b")
        self.assertTrue(ctx.exception.transient)


if __name__ == "__main__":
    unittest.main()


class GPUMemoryTests(unittest.TestCase):
    """grad_trainer.gpu with a fake torch module (the real one may be CPU-only or absent)."""

    def fake_torch(self) -> types.SimpleNamespace:
        class OutOfMemoryError(RuntimeError):
            pass

        props = types.SimpleNamespace(name="FakeGPU 80GB", total_memory=80 * 1024**3)
        cuda = mock.Mock()
        cuda.is_available.return_value = True
        cuda.is_initialized.return_value = True
        cuda.current_device.return_value = 0
        cuda.get_device_properties.return_value = props
        cuda.max_memory_allocated.return_value = 78.5 * 1024**3
        return types.SimpleNamespace(OutOfMemoryError=OutOfMemoryError, cuda=cuda)

    def test_out_of_memory_classification_release_and_description(self) -> None:
        from grad_trainer import gpu

        torch = self.fake_torch()
        with mock.patch.dict(sys.modules, {"torch": torch}):
            self.assertTrue(gpu.is_out_of_memory(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate")))
            self.assertTrue(gpu.is_out_of_memory(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED")))
            self.assertFalse(gpu.is_out_of_memory(ValueError("out of memory")))
            self.assertFalse(gpu.is_out_of_memory(RuntimeError("shape mismatch")))
            self.assertEqual(gpu.describe_gpu(), "FakeGPU 80GB (80.0 GiB, peak 78.5 GiB allocated)")
            gpu.release_gpu_memory()
            torch.cuda.empty_cache.assert_called_once_with()
            torch.cuda.is_initialized.return_value = False  # never initialise CUDA just to free it
            gpu.release_gpu_memory()
            torch.cuda.empty_cache.assert_called_once_with()
            self.assertEqual(gpu.describe_gpu(), "CPU")
        with mock.patch.dict(sys.modules, {"torch": None}):
            gpu.release_gpu_memory()  # no torch loaded: only gc
            self.assertEqual(gpu.describe_gpu(), "CPU")

    def test_worker_sets_the_allocator_config_before_torch_loads(self) -> None:
        from grad_trainer import worker

        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(worker, "worker_from_env") as make:
            make.return_value.serve_forever.return_value = 0
            with self.assertRaises(SystemExit):
                worker.main()
            self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
