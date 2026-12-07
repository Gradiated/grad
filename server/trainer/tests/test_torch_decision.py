"""Decision model: per-question residual heads on a frozen backbone (the tiny Qwen3 in CI)."""

from __future__ import annotations

import hashlib
import json
import math
import unittest

from helpers import QWEN_ID, Recorder, TempDirCase, TorchCase, run_recipe

from grad_trainer.errors import RecipeConfigError, RecipeDataError
from grad_trainer.runner_types import ResumeState

QUESTIONS = {
    "category": {"type": "choice", "criteria": {"billing": "Charges", "technical": "Broken", "other": "Else"}},
    "urgent": {"type": "noul", "instructions": "Immediate?"},
    "effort": {"type": "score", "criteria": ["Can wait", "Today", "Now"]},
}
TICKETS = ["I was charged twice on my card", "The app is broken and crashes", "Hello there friend"]


def records(n: int = 48) -> list[dict]:
    return [
        {
            "id": f"t{i}",
            "state": {"ticket": f"{TICKETS[i % 3]} {i}"},
            "questions": QUESTIONS,
            "expected_output": {"category": ["billing", "technical", "other"][i % 3], "urgent": i % 3 == 1, "effort": i % 3},
        }
        for i in range(n)
    ]


CONFIG = {"model": QWEN_ID, "adapter": {"kind": "frozen_head"}, "split": {"eval_fraction": 0.4, "seed": 2}}


class DecisionTests(TorchCase):
    def test_trains_heads_reports_metrics_and_writes_bundle_v3(self) -> None:
        from safetensors.torch import load_file

        recorder = Recorder(self.tmpdir())
        out = run_recipe("decision", CONFIG, records(), self.tmpdir(), recorder=recorder)
        self.assertEqual((out.status, out.artifact_format), ("completed", "decision_bundle"))
        self.assertEqual([m["step"] for m in recorder.metrics], [1])  # one step: the head fits
        report = out.eval_report
        self.assertGreater(report["eval_examples"], 0)
        self.assertGreater(report["selection_examples"], 0)
        category = report["heads"]["category"]
        self.assertEqual(set(category["per_option"]), {"billing", "technical", "other"})
        self.assertEqual(sum(map(sum, category["confusion_matrix"]["matrix"])), category["examples"])
        self.assertIn(category["init"], ("residual", "cold"))
        self.assertEqual(category["zero_shot"]["type"], "choice")
        self.assertIn("auroc", report["heads"]["urgent"])
        self.assertIn("brier", report["heads"]["urgent"]["zero_shot"])
        self.assertIn("qwk", report["heads"]["effort"])
        self.assertIn("mae", report["heads"]["effort"])
        self.assertIsNotNone(report["ece"])
        self.assertTrue(any("placeholder" in w for w in report["warnings"]))  # the tiny tokenizer's labels
        # Run report contract v1 (docs/RUN_REPORTS.md): what was trained, curves, labels, calibration.
        section = report["decision"]
        self.assertEqual((section["version"], section["backbone"]["model"], section["backbone"]["frozen"]), (1, QWEN_ID, True))
        self.assertEqual(section["head"], {"kind": "residual_mlp", "hidden": 256})
        self.assertEqual(section["data"], {"records": 48, "skipped": {"unanswered": 0, "too_long": 0}})
        self.assertEqual(list(section["questions"]), ["category", "urgent", "effort"])
        cat = section["questions"]["category"]
        self.assertEqual((cat["type"], cat["options"]), ("choice", ["billing", "technical", "other"]))
        self.assertEqual(cat["option_text"], {"billing": "Charges", "technical": "Broken", "other": "Else"})
        self.assertEqual(cat["examples"]["train"] + cat["examples"]["selection"] + cat["examples"]["report"], 48)
        self.assertEqual(sum(cat["labels"]["report"].values()), cat["examples"]["report"])
        self.assertEqual(section["questions"]["urgent"]["text"], "Immediate?")
        self.assertEqual(set(section["questions"]["urgent"]["labels"]["train"]), {"true", "false"})
        self.assertEqual(section["questions"]["effort"]["options"], ["Can wait", "Today", "Now"])
        training = cat["training"]
        self.assertEqual(len(training["curves"]), 4)  # residual and cold, two LRs each
        kept = next(c for c in training["curves"] if (c["init"], c["lr"]) == (training["init"], training["lr"]))
        self.assertEqual(kept["epochs"][0]["epoch"], 0)
        self.assertEqual(len(kept["epochs"]), training["epochs_run"] + 1)
        self.assertIn(training["best_epoch"], [p["epoch"] for p in kept["epochs"]])
        best = next(p for p in kept["epochs"] if p["epoch"] == training["best_epoch"])
        self.assertAlmostEqual(best["selection_loss"], training["selection_loss"], places=3)
        self.assertEqual(sum(b["count"] for b in cat["calibration"]), cat["examples"]["report"])
        self.assertLessEqual(len(json.dumps(section)), 64 * 1024)
        # Held-out examples: the report fold first, each answered question's label and answer.
        examples = out.examples
        self.assertGreater(len(examples), 0)
        self.assertEqual(examples[0]["fold"], "report")
        self.assertEqual(sum(e["fold"] == "report" for e in examples), report["eval_examples"])
        first = examples[0]
        self.assertTrue(first["messages"][0]["content"].startswith('{"ticket": '))
        self.assertEqual(set(first["decision"]["answers"]), {"category", "urgent", "effort"})
        urgent = first["decision"]["answers"]["urgent"]
        self.assertIsInstance(urgent["gold"], bool)
        self.assertAlmostEqual(urgent["probabilities"]["true"] + urgent["probabilities"]["false"], 1.0, places=3)
        effort = first["decision"]["answers"]["effort"]
        self.assertIn(effort["gold"], ["Can wait", "Today", "Now"])
        self.assertIn("expected", effort)
        self.assertEqual(effort["correct"], effort["gold"] == effort["predicted"])
        # Gradiated Cloud's publish reads only manifest.json: the backbone, revisions and questions.
        self.assertEqual(out.manifest["questions"]["urgent"], {"type": "noul", "options": ["true", "false"], "instructions": "Immediate?", "criteria": None})
        self.assertEqual(out.manifest["state_shape"], {"ticket": "string"})
        self.assertEqual(out.manifest["adapter"], {"kind": "frozen_head"})
        self.assertIsNone(out.manifest["serving_revision"])  # a dev model is never served
        self.assertIs(out.manifest["calibrated"], True)
        self.assertIs(recorder.checkpoints[0][3]["manifest"]["calibrated"], False)  # publish refuses checkpoints

        heads = load_file(str(out.artifact_dir / "decision_head.safetensors"))
        self.assertEqual(tuple(heads["category.fc1.weight"].shape), (256, 32))
        self.assertEqual(tuple(heads["category.fc2.weight"].shape), (3, 256))
        self.assertEqual(tuple(heads["urgent.fc2.bias"].shape), (1,))
        self.assertEqual(tuple(heads["effort.norm.weight"].shape), (32,))
        self.assertEqual(tuple(heads["effort.alpha"].shape), (1,))
        self.assertEqual(len(heads), 21)
        config = json.loads((out.artifact_dir / "decision_config.json").read_text())
        self.assertEqual((config["format_version"], config["pooling"], config["prompt_format"]), (3, "answer_token", "linden@1"))
        self.assertEqual(config["prompt_sha256"], "f8e71d4fa9d0d25476e4b93b3046f8e4e313ec71917cfa3ca4227139f5ef7e47")
        self.assertEqual(config["adapter"], {"kind": "frozen_head"})
        self.assertEqual({k: v["loss"] for k, v in config["heads"].items()}, {"category": "cross_entropy", "urgent": "bce_with_logits", "effort": "ce_emd"})
        self.assertEqual(config["questions"]["effort"]["options"], ["0", "1", "2"])
        self.assertEqual(config["questions"]["urgent"]["instructions"], "Immediate?")
        self.assertTrue(config["calibrated"])
        self.assertIsNone(config["serving_revision"])
        self.assertEqual(sorted(p.name for p in out.artifact_dir.iterdir()), ["decision_config.json", "decision_head.safetensors"])
        # A checkpoint before calibration exports the same layout, uncalibrated.
        checkpoint = json.loads((recorder.checkpoints[0][2] / "decision_config.json").read_text())
        self.assertEqual((checkpoint["calibrated"], checkpoint["heads"]["category"]["temperature"]), (False, 1.0))

        # Resuming from the final checkpoint keeps the fitted heads and their inits.
        step, _, directory, _ = recorder.checkpoints[-1]
        again = run_recipe("decision", CONFIG, records(), self.tmpdir(), resume=ResumeState(step, directory))
        resumed = load_file(str(again.artifact_dir / "decision_head.safetensors"))
        for name, tensor in heads.items():
            self.assertTrue(tensor.equal(resumed[name]), name)
        self.assertEqual(
            {k: v["init"] for k, v in json.loads((again.artifact_dir / "decision_config.json").read_text())["heads"].items()},
            {k: v["init"] for k, v in config["heads"].items()},
        )

    def test_question_names_that_are_module_attributes(self) -> None:
        from safetensors.torch import load_file

        named = {"type": {"type": "noul"}, "to": {"type": "choice", "criteria": ["a", "b"]}, "train": {"type": "noul"}}
        recs = [
            {"id": f"n{i}", "state": TICKETS[i % 3], "questions": named,
             "expected_output": {"type": i % 2 == 0, "to": "ab"[i % 2], "train": i % 3 == 0}}
            for i in range(24)
        ]
        out = run_recipe("decision", CONFIG, recs, self.tmpdir())
        heads = load_file(str(out.artifact_dir / "decision_head.safetensors"))
        self.assertEqual({k.split(".")[0] for k in heads}, {"type", "to", "train"})
        self.assertEqual(tuple(heads["to.fc2.weight"].shape), (2, 256))

    def test_choice_criteria_keep_the_trained_order(self) -> None:
        reordered = [{**r, "questions": {**QUESTIONS, "category": {"type": "choice", "criteria": {"other": "Else", "billing": "Charges", "technical": "Broken"}}}} for r in records(12)]
        out = run_recipe("decision", CONFIG, records(36) + reordered, self.tmpdir())
        text = (out.artifact_dir / "decision_config.json").read_text()
        self.assertEqual(list(json.loads(text)["questions"]["category"]["criteria"]), ["billing", "technical", "other"])
        self.assertFalse(any("worded differently" in w for w in out.eval_report["warnings"]))  # order isn't wording
        reworded = [{**r, "questions": {**QUESTIONS, "urgent": {"type": "noul", "instructions": "Now?"}}} for r in records(12)]
        out = run_recipe("decision", CONFIG, records(36) + reworded, self.tmpdir())
        self.assertTrue(any("'urgent' is worded differently" in w for w in out.eval_report["warnings"]))

    def test_recipe_questions_train_records_without_their_own(self) -> None:
        # DecisionModelRecipe(schema=...): the questions travel in recipe_params, records carry answers only.
        bare = [{k: v for k, v in r.items() if k != "questions"} for r in records(24)]
        config = {**CONFIG, "recipe_params": {"questions": QUESTIONS}}
        out = run_recipe("decision", config, bare, self.tmpdir())
        self.assertEqual(out.status, "completed")
        trained = json.loads((out.artifact_dir / "decision_config.json").read_text())["questions"]
        self.assertEqual(list(trained), list(QUESTIONS))
        self.assertEqual(trained["urgent"]["instructions"], "Immediate?")

        # Review blocker: a described int scale (levels [1, 2, 3]) trains labels by value and
        # keeps the levels in the bundle, so the contract can carry them.
        described = {"effort": {"type": "score", "criteria": ["Can wait", "Today", "Now"], "levels": [1, 2, 3]}}
        rated = [{**r, "expected_output": {"effort": r["expected_output"]["effort"] + 1}} for r in bare]
        out = run_recipe("decision", {**CONFIG, "recipe_params": {"questions": described}}, rated, self.tmpdir())
        self.assertEqual(out.status, "completed")
        config = json.loads((out.artifact_dir / "decision_config.json").read_text())
        self.assertEqual(config["questions"]["effort"]["levels"], [1, 2, 3])
        self.assertEqual(out.manifest["questions"]["effort"]["levels"], [1, 2, 3])
        # The run report carries them too: the run page's typed snippet gives the field this scale.
        report = out.eval_report["decision"]["questions"]["effort"]
        self.assertEqual((report["levels"], report["options"]), ([1, 2, 3], ["Can wait", "Today", "Now"]))

    def test_without_held_out_data_heads_are_uncalibrated(self) -> None:
        out = run_recipe("decision", {**CONFIG, "split": {"eval_fraction": 0.0}}, records(12), self.tmpdir())
        self.assertEqual(out.eval_report["eval_examples"], 0)
        self.assertIsNone(out.eval_report["ece"])
        self.assertIsNone(out.eval_report["eval_loss"])
        self.assertEqual(out.eval_report["heads"], {name: None for name in QUESTIONS})
        section = out.eval_report["decision"]
        curves = section["questions"]["category"]["training"]["curves"]
        self.assertEqual([(c["init"], c["epochs"][1]["selection_loss"]) for c in curves], [("residual", None)])
        self.assertIsNone(section["questions"]["category"]["calibration"])
        self.assertEqual(out.examples, [])
        self.assertTrue(any("not early-stopped" in w for w in out.eval_report["warnings"]))
        config = json.loads((out.artifact_dir / "decision_config.json").read_text())
        self.assertFalse(config["calibrated"])
        self.assertEqual({h["init"] for h in config["heads"].values()}, {"residual"})

    def test_messages_state_skips_and_unanswered_questions(self) -> None:
        recs = [
            {
                "id": f"m{i}",
                "messages": [{"role": "user", "content": TICKETS[i % 2]}],
                "questions": {"urgent": {"type": "noul"}, "never": {"type": "choice", "criteria": ["a", "b"]}},
                "expected_output": {"urgent": float(i % 2)},
            }
            for i in range(10)
        ]
        recs += [{"id": "skip", "state": "x", "questions": {"urgent": {"type": "noul"}}, "expected_output": {}}]
        recs += [{"id": "long", "state": "word " * 3000, "questions": {"urgent": {"type": "noul"}}, "expected_output": {"urgent": True}}]
        out = run_recipe("decision", {**CONFIG, "recipe_params": {"max_seq_len": 1500}}, recs, self.tmpdir())
        warnings = out.eval_report["warnings"]
        self.assertTrue(any("no answers" in w for w in warnings), warnings)
        self.assertTrue(any("over max_seq_len (1500 tokens)" in w for w in warnings), warnings)
        self.assertTrue(any("'never' has no training answers" in w for w in warnings), warnings)
        section = out.eval_report["decision"]
        self.assertEqual(section["data"]["skipped"], {"unanswered": 1, "too_long": 1})
        self.assertIsNone(section["questions"]["never"]["training"])  # zero-shot: nothing trained
        self.assertEqual(section["questions"]["never"]["examples"], {"train": 0, "selection": 0, "report": 0})
        for example in out.examples:
            self.assertEqual(example["messages"][0]["role"], "user")  # a chat state stays a chat
            self.assertEqual(set(example["decision"]["answers"]), {"urgent"})
        config = json.loads((out.artifact_dir / "decision_config.json").read_text())
        self.assertEqual(config["max_seq_len"], 1500)
        self.assertEqual(config["questions"]["never"]["criteria"], {"a": None, "b": None})

    def test_spec_and_records_are_checked_before_training(self) -> None:
        for config, message in (
            ({**CONFIG, "model": "qwen/qwen3-8b"}, "no other base model"),
            ({**CONFIG, "adapter": {"kind": "lora", "rank": 4, "alpha": 8}}, "adapter kind 'lora'"),
        ):
            with self.subTest(message), self.assertRaisesRegex(RecipeConfigError, message):
                run_recipe("decision", config, records(6), self.tmpdir())
        leaky = [{k: v for k, v in r.items() if k != "state"} for r in records(6)]
        with self.assertRaisesRegex(RecipeDataError, "no 'state' or 'messages'"):
            run_recipe("decision", CONFIG, leaky, self.tmpdir())
        with self.assertRaisesRegex(RecipeDataError, "expected_output must map"):
            run_recipe("decision", CONFIG, [{**records(1)[0], "expected_output": "billing"}], self.tmpdir())
        with self.assertRaisesRegex(RecipeDataError, "expected_output answers"):
            run_recipe("decision", CONFIG, [{**records(1)[0], "expected_output": {}}], self.tmpdir())

    def test_local_entry_points(self) -> None:
        from grad_trainer.decision_heads import fit_head
        from grad_trainer.recipes.decision import extract_features, question_fold, train_bundle

        data = records(24)
        features = extract_features(data, QWEN_ID)
        self.assertEqual(len(features["pairs"]), 72)
        self.assertEqual(tuple(features["pairs"][0]["h"].shape), (32,))
        self.assertEqual(tuple(features["pairs"][0]["z"].shape), (3,))
        fold = question_fold(features["pairs"], "category")
        fit = fit_head("choice", 3, fold, fold, seed=0)
        self.assertLessEqual(fit.select_loss, fit.zero_shot_loss)

        path = self.tmpdir() / "records.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records(30)))
        done = train_bundle(path, self.tmpdir(), model=QWEN_ID, max_seq_len=1024)
        self.assertTrue(done["bundle"].is_file())
        self.assertEqual(json.loads((done["bundle"].parent / "eval_report.json").read_text())["metric_name"], "eval_loss")


class HeadTests(TempDirCase):
    def test_decision_example_shapes_keep_only_common_structure(self) -> None:
        from grad_trainer.recipes.decision import common_state_shape

        self.assertEqual(common_state_shape([{"text": "first"}, {"text": "second"}]), {"text": "string"})
        self.assertEqual(
            common_state_shape([{"ticket": {"subject": "private", "ids": [42, 43]}}]),
            {"ticket": {"subject": "string", "ids": ["number"]}},
        )
        self.assertEqual(common_state_shape([[{"role": "user", "content": "private"}]]), "chat")
        self.assertIsNone(common_state_shape([{"text": "one"}, {"ticket": "two"}]))
        self.assertIsNone(common_state_shape([{"not a schema key": "value"}]))

    def test_fit_head_never_loses_to_zero_shot_and_learns_hidden_classes(self) -> None:
        import torch

        from grad_trainer import decision_heads as dh

        torch.manual_seed(0)
        y = torch.arange(120) % 3
        h = torch.randn(120, 16) + 3.0 * torch.nn.functional.one_hot(y, 16).float()
        informative = 4.0 * torch.nn.functional.one_hot(y, 3).float()
        train, select = dh.Fold(h[:80], informative[:80] * 0, y[:80]), dh.Fold(h[80:], informative[80:] * 0, y[80:])
        fit = dh.fit_head("choice", 3, train, select, seed=0)
        self.assertEqual(set(fit.epochs), {"residual@0.0003", "residual@0.001", "cold@0.0003", "cold@0.001"})
        self.assertEqual([(c["init"], c["lr"]) for c in fit.curves], [("residual", 3e-4), ("residual", 1e-3), ("cold", 3e-4), ("cold", 1e-3)])
        for curve in fit.curves:
            self.assertEqual([p["epoch"] for p in curve["epochs"]], list(range(fit.epochs[f"{curve['init']}@{curve['lr']:g}"] + 1)))
        kept = next(c for c in fit.curves if (c["init"], c["lr"]) == (fit.init, fit.lr))
        self.assertEqual(min(p["selection_loss"] for p in kept["epochs"]), fit.select_loss)
        self.assertEqual(kept["epochs"][fit.best_epoch]["selection_loss"], fit.select_loss)
        self.assertEqual(fit.epochs_run, len(kept["epochs"]) - 1)
        self.assertGreater(float((dh.head_logits(fit.head, "choice", select, 3).argmax(1) == y[80:]).float().mean()), 0.9)

        # linden-1 already right: the residual start (zero-shot) is a candidate and can't lose.
        train, select = dh.Fold(h[:80] * 0, informative[:80], y[:80]), dh.Fold(h[80:] * 0, informative[80:], y[80:])
        warm = dh.fit_head("choice", 3, train, select, seed=0)
        self.assertEqual(warm.init, "residual")
        self.assertLessEqual(warm.select_loss, warm.zero_shot_loss)

        # noul (soft labels) and score (ordinal loss) train; without a selection fold, residual only.
        soft = dh.Fold(h[:40], torch.randn(40, 2), (y[:40] == 1).float() * 0.9)
        self.assertEqual(dh.fit_head("noul", 1, soft, None, seed=0, lrs=(1e-3,)).init, "residual")
        score = dh.fit_head("score", 3, train, select, seed=0)
        self.assertIsNotNone(score.select_loss)
        self.assertEqual(dh.calibrate("noul", torch.zeros(0, 1), torch.zeros(0)), 1.0)

    def test_answer_reference_matches_the_torch_head(self) -> None:
        import numpy as np
        import torch

        from grad_trainer import decision_heads as dh
        from grad_trainer import linden_prompt

        torch.manual_seed(1)
        for kind, options, criteria in (
            ("choice", ["a", "b", "c"], {"a": None, "b": "B", "c": "C"}),
            ("noul", ["true", "false"], None),
            ("score", ["0", "1", "2"], ["low", "mid", {"text": "high"}]),
        ):
            with self.subTest(kind):
                outputs = dh.outputs_for(kind, options)
                head = dh.ResidualHead(8, outputs, "residual")
                torch.nn.init.normal_(head.fc2.weight)
                head.alpha.data.fill_(0.7)
                h, z = torch.randn(1, 8), torch.randn(1, len(options))
                logits = dh.head_logits(head, kind, dh.Fold(h, z, torch.zeros(1)), outputs)
                tensors = {k: v.numpy() for k, v in dh.head_tensors("q", head).items()}
                got = dh.answer(kind, options, criteria, tensors, "q", 0.8, h[0].numpy(), z[0].numpy())
                probs = dh.probabilities(kind, logits, 0.8)
                if kind == "noul":
                    self.assertAlmostEqual(got["noul"], float(probs[0]), places=6)
                    continue
                self.assertTrue(np.allclose(list(got["probabilities"].values()), probs[0], atol=1e-6))
                self.assertEqual(list(got["probabilities"]), options)
                expected = linden_prompt.answer({"type": kind, "criteria": criteria}, options, list(np.log(probs[0])))
                if kind == "score":  # linden's own readout at T=SCORE_TEMPERATURE; compare fields, not values
                    self.assertEqual(set(got), set(expected))
                    self.assertEqual(got["legend"], linden_prompt.legend({"criteria": criteria}))
                else:
                    self.assertEqual(got["choice"], expected["choice"])
                    self.assertAlmostEqual(got["confidence"], expected["confidence"], places=6)

    def test_linden_bundles_pin_the_training_and_serving_commits(self) -> None:
        from types import SimpleNamespace

        from grad_trainer.recipes import decision

        def revisions(model_id: str, revision: str | None) -> tuple[str | None, str | None]:
            return decision.DecisionTask._revisions(SimpleNamespace(resolved=SimpleNamespace(model_id=model_id, revision=revision)))  # type: ignore[arg-type]

        pinned = (decision.LINDEN_REVISION, decision.LINDEN_SERVING_REVISION)
        self.assertEqual(revisions("gradiated/linden-1", None), pinned)
        self.assertEqual(revisions("gradiated/linden-1", decision.LINDEN_REVISION), pinned)
        self.assertEqual(revisions("test/tiny-qwen3", "abc"), ("abc", None))
        with self.assertRaisesRegex(RecipeConfigError, "not the pinned BF16 commit"):
            revisions("gradiated/linden-1", "f" * 40)
        from grad_trainer.models import BUILTIN_MODELS

        self.assertEqual(BUILTIN_MODELS["gradiated/linden-1"].revision, decision.LINDEN_REVISION)

    def test_every_record_is_rendered_with_the_full_trained_question_set(self) -> None:
        from grad_trainer import linden_prompt as lp
        from grad_trainer.recipes.decision import build_pairs, parse_questions

        class Words:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [hash(w) % 1000 for w in text.split()] or [0]

            def apply_chat_template(self, turns, **kwargs):  # type: ignore[no-untyped-def]
                return "".join(f"<|{t['role']}|>\n{t['content']}\n" for t in turns) + "<|assistant|>\n"

        renderer = lp.Renderer.__new__(lp.Renderer)
        renderer.tokenizer, renderer.labels = Words(), ["A", "B", "C"]
        long = " ".join(["detail"] * 700)
        trained = {
            "q1": {"type": "noul", "instructions": "First? " + long},
            "q2": {"type": "choice", "instructions": "Second? " + long, "criteria": {"x": "X", "y": "Y"}},
            "q3": {"type": "noul", "instructions": "Third? " + long},
        }
        state = " ".join(["word"] * 1200)
        # One question reads twice (1,900 tokens); all three cross READ_TWICE_MAX_TOKENS (3,300).
        self.assertTrue(renderer.render(state, {"q2": trained["q2"]}).twice)
        self.assertFalse(renderer.render(state, trained).twice)
        records = [
            {"id": "all", "state": state, "questions": trained, "expected_output": {"q2": "x"}},
            {"id": "one", "state": state, "questions": {"q2": {**trained["q2"], "criteria": {"y": "Y", "x": "X"}}}, "expected_output": {"q2": "y"}},
            {"id": "rev", "state": state, "questions": dict(reversed(list(trained.items()))), "expected_output": {"q2": "x"}},
        ]
        questions, _ = parse_questions(records)
        self.assertEqual(list(questions), ["q1", "q2", "q3"])
        pairs, skipped = build_pairs(records, questions, renderer, 100_000)
        self.assertEqual(([p["q"] for p in pairs], skipped["unanswered"]), (["q2", "q2", "q2"], 0))
        self.assertEqual(pairs[0]["ids"], pairs[1]["ids"])
        self.assertEqual(pairs[0]["ids"], pairs[2]["ids"])
        self.assertEqual(len(pairs[0]["ids"]), renderer.count(renderer.render(state, trained).prompts["q2"][0]))

    def test_diverged_heads_fail_the_export(self) -> None:
        from types import SimpleNamespace

        import torch

        from grad_trainer.recipes.decision import DecisionTask

        task = SimpleNamespace(names=["type"])
        named = DecisionTask._named(task, {"0.alpha": torch.ones(1)})  # type: ignore[arg-type]
        self.assertEqual(list(named), ["type.alpha"])
        for bad in (torch.tensor([float("nan")]), torch.tensor([2e4])):
            with self.assertRaisesRegex(RecipeDataError, "head of question 'type' diverged"):
                DecisionTask._named(task, {"0.fc2.bias": bad})  # type: ignore[arg-type]

    def test_metric_helpers(self) -> None:
        from grad_trainer import decision_heads as dh

        self.assertEqual(dh.auroc([0.9, 0.1, 0.5, 0.5], [1, 0, 1, 0]), 0.875)
        self.assertIsNone(dh.auroc([0.3], [1]))
        self.assertEqual(dh.quadratic_weighted_kappa([0, 1, 2], [0, 1, 2], 3), 1.0)
        self.assertIsNone(dh.quadratic_weighted_kappa([1, 1], [1, 1], 3))
        self.assertIsNone(dh.quadratic_weighted_kappa([], [], 3))

    def test_questions_answers_and_renderer_fallback(self) -> None:
        from grad_trainer.recipes.decision import encode_answer, make_renderer, parse_questions, prompt_sha256, reorder

        long = {f"q{i}": {"type": "noul", "instructions": "w" * 4000} for i in range(64)}
        self.assertEqual(len(parse_questions([{"questions": long}])[0]), 64)  # 64 x 4 KB fits 256 KiB
        with self.assertRaisesRegex(RecipeDataError, "allows 262,144"):
            parse_questions([{"questions": {**long, "q0": {"type": "noul", "instructions": "w" * 20_000}}}])
        self.assertEqual(prompt_sha256(), "f8e71d4fa9d0d25476e4b93b3046f8e4e313ec71917cfa3ca4227139f5ef7e47")
        questions, warnings = parse_questions([{"questions": {"q": {"type": "choice", "criteria": ["a", "b"]}}}])
        self.assertEqual((questions["q"]["options"], warnings), (["a", "b"], []))
        self.assertEqual(reorder({**questions["q"], "instructions": "Pick"}, ["b", "a"]), {"type": "choice", "criteria": {"b": None, "a": None}, "instructions": "Pick"})
        score = {"type": "score", "options": ["0", "1"], "criteria": ["low", {"x": 1}]}
        self.assertEqual(encode_answer(score, 1, "q"), 1)
        self.assertEqual(encode_answer(score, "low", "q"), 0)
        self.assertEqual(encode_answer(score, "1", "q"), 1)
        self.assertEqual(encode_answer({"type": "noul", "options": []}, True, "q"), 1.0)
        self.assertEqual(encode_answer({"type": "noul", "options": []}, 0.25, "q"), 0.25)
        self.assertIsNone(encode_answer({"type": "noul", "options": []}, None, "q"))
        for question, answer in (
            ({"type": "noul", "options": []}, 2.0),
            ({"type": "choice", "options": ["a"]}, "z"),
            (score, 5),
        ):
            with self.assertRaises(RecipeDataError):
                encode_answer(question, answer, "q")
        for bad in (
            [{"questions": {"q": {"type": "choice", "criteria": ["only"]}}}],
            [{"questions": {"q": {"type": "score", "criteria": {"a": 1}}}}],
            [{"questions": {"q": {"type": "noul", "criteria": ["yes"]}}}],
            [{"questions": {"q": {"type": "noul", "criteria": {"true": "Yes", "maybe": "?"}}}}],
            [{"questions": {f"q{i}": {"type": "noul"} for i in range(65)}}],
            [{"questions": {f"q{i}": {"type": "noul", "instructions": "w" * 4200} for i in range(64)}}],
            [{"questions": {"q": {"type": "essay"}}}],
            [{"questions": {"q": "noul"}}],
            [{"questions": ["q"]}],
            [{"questions": {"a.b": {"type": "noul"}}}],
            [{"questions": {"x" * 201: {"type": "noul"}}}],
            [{"questions": {"q": {"type": "noul"}}}, {"questions": {"q": {"type": "choice", "criteria": ["a", "b"]}}}],
            [{"questions": {"q": {"type": "score", "criteria": ["a", "b"]}}}, {"questions": {"q": {"type": "score", "criteria": ["a", "b", "c"]}}}],
            [{}],
        ):
            with self.subTest(bad), self.assertRaises(RecipeDataError):
                parse_questions(bad)

        # A number names the level of that name (a 1-5 rating); an index only without numeric names.
        rating = {"type": "score", "options": ["0", "1", "2", "3", "4"], "criteria": ["1", "2", "3", "4", "5"]}
        self.assertEqual((encode_answer(rating, 3, "q"), encode_answer(rating, 5, "q"), encode_answer(rating, 3.0, "q")), (2, 4, 2))
        with self.assertRaises(RecipeDataError):
            encode_answer(rating, 0, "q")

        # recipe questions (DecisionModelRecipe(schema=...)) come first and fill records without their own.
        from grad_trainer.recipes.decision import with_schema

        schema = {"urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["1", "2", "3"]}, "escalate": {"type": "noul"}}
        records = with_schema([{"state": "a", "expected_output": {"urgency": 2}}, {"state": "b", "questions": {"escalate": {"type": "noul", "instructions": "Escalate now?"}}}], schema)
        self.assertEqual(records[0]["questions"], schema)
        questions, warnings = parse_questions(records, schema)
        self.assertEqual(list(questions), ["urgency", "escalate"])
        self.assertEqual(questions["urgency"]["instructions"], "How urgent?")
        self.assertEqual(len(warnings), 1)  # the second record words 'escalate' its own way
        self.assertEqual(with_schema(records, None), records)
        for bad_schema in ({"q": {"type": "essay"}}, {f"q{i}": {"type": "noul"} for i in range(65)}):
            with self.assertRaises(RecipeDataError):
                parse_questions([{}], bad_schema)
        with self.assertRaises(RecipeDataError):
            parse_questions([{"questions": {"urgency": {"type": "noul"}}}], schema)

        class Letters:
            """A tokenizer that spells every letter: no single-token 'AA' labels."""

            def __len__(self) -> int:
                return 300

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(c) for c in text]

            def decode(self, ids: list[int]) -> str:
                return "".join(map(chr, ids))

            def apply_chat_template(self, turns, **kwargs):  # type: ignore[no-untyped-def]
                return "".join(f"<{t['role']}>{t['content']}" for t in turns) + "<assistant>"

        renderer, warning = make_renderer(Letters(), "test/letters")
        self.assertIn("placeholder", warning or "")
        self.assertEqual(len(set(renderer.label_ids)), len(renderer.label_ids))
        with self.assertRaisesRegex(RecipeConfigError, "can't be read like linden-1"):
            make_renderer(Letters(), "gradiated/linden-1")


class LindenPromptTests(TempDirCase):
    """grad's copy of linden-1's prompt.py is byte-identical, and renders as linden-1 does."""

    def test_copy_is_pinned_and_readout_helpers(self) -> None:
        from pathlib import Path

        from grad_trainer import linden_prompt as lp

        digest = hashlib.sha256(Path(lp.__file__).read_bytes()).hexdigest()
        self.assertEqual(digest, "f8e71d4fa9d0d25476e4b93b3046f8e4e313ec71917cfa3ca4227139f5ef7e47")
        self.assertEqual(lp.flatten({"a": [1, {"b": "x\ny"}], "c": "d"}), "a:\n  - 1\n  -\n    b:\n      x\n      y\nc: d")
        self.assertIsNone(lp.chat_messages({"x": 1}))
        self.assertIsNone(lp.chat_messages([{"role": "robot", "content": "x"}]))
        self.assertEqual(lp.chat_turns({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]})[0]["content"], [{"type": "text", "text": "hi"}])
        self.assertEqual(lp.options({"type": "noul"})[0], ["true", "false"])
        for bad in ({"type": "choice", "criteria": {"a": 1}}, {"type": "score", "criteria": ["a"]}, {"type": "x"}):
            with self.assertRaises(ValueError):
                lp.options(bad)
        question = {"type": "score", "criteria": ["only"]}
        self.assertTrue(lp.single_outcome(question))
        self.assertEqual(lp.certain(question)["score"], 0.0)
        self.assertEqual(lp.certain({"type": "choice", "criteria": {"k": None}})["choice"], "k")
        self.assertEqual(lp.certain_text({"type": "choice", "criteria": {"k": None}}), "Question: Answer using the options below.\nOptions:\nA. k")
        answer = lp.answer({"type": "noul"}, ["true", "false"], [0.0, math.log(3)])
        self.assertAlmostEqual(answer["noul"], 0.25)
        with self.assertRaises(ValueError):
            lp.softmax([float("-inf")], 1.0)

    def test_renders_read_twice_header_and_long_requests(self) -> None:
        from grad_trainer import linden_prompt as lp

        class Words:
            """Whitespace tokens, so token counts are easy to steer; a ChatML-like template."""

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [hash(w) % 1000 for w in text.split()] or [0]

            def apply_chat_template(self, turns, **kwargs):  # type: ignore[no-untyped-def]
                return "".join(f"<|{t['role']}|>\n{t['content'] if isinstance(t['content'], str) else ''}\n" for t in turns) + "<|assistant|>\n"

        renderer = lp.Renderer.__new__(lp.Renderer)
        renderer.tokenizer, renderer.labels = Words(), ["A", "B", "C"]
        questions = {"q": {"type": "choice", "instructions": "Which?", "criteria": {"x": "X", "y": None}}}
        short = renderer.render({"note": "hello"}, questions)
        self.assertTrue(short.twice)
        self.assertEqual(short.prompts["q"][0].count("Question: Which?"), 2)
        self.assertIn(lp.READ_AGAIN, short.prompts["q"][0])
        headed = renderer.render("word " * 4000, questions)
        self.assertFalse(headed.twice)
        self.assertIn(lp.HEADER, headed.prompts["q"][0])
        plain = renderer.render("word " * 40000, questions)
        self.assertNotIn(lp.HEADER, plain.prompts["q"][0])
        self.assertTrue(plain.prompts["q"][0].endswith(lp.ANSWER))


class ScoreLevelTests(unittest.TestCase):
    """Score answers given as numbers: a rating of score_range, else a level name, else (only when
    no level name is a number) an index. server/api/src/records.ts validateScoreNumber agrees."""

    def test_numbers_name_levels_before_indexes(self) -> None:
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.recipes.decision import encode_answer, is_numeric_name, number_name, parse_questions, score_number

        def question(**raw):  # type: ignore[no-untyped-def]
            return parse_questions([{"questions": {"q": {"type": "score", **raw}}}])[0]["q"]

        stars = question(criteria=["1", "2", "3", "4", "5"])
        self.assertEqual(stars["options"], ["0", "1", "2", "3", "4"])  # decision_bundle v3: indexes
        self.assertEqual([encode_answer(stars, a, "q") for a in (3, 3.0, "5")], [2, 2, 4])
        self.assertEqual(score_number(stars, 4, "q"), 3)
        for answer in (0, 6, 2.5, True):
            with self.subTest(answer=answer), self.assertRaises(RecipeDataError):
                encode_answer(stars, answer, "q")
        with self.assertRaisesRegex(RecipeDataError, "read as a level name, not an index"):
            encode_answer(stars, 0, "q")
        words = question(criteria=["low", "mid", "high"])
        self.assertEqual((encode_answer(words, 2, "q"), encode_answer(words, "mid", "q")), (2, 1))
        hex_levels = question(criteria=["0x1", "0x2", "0x3"])
        self.assertEqual(encode_answer(hex_levels, 1, "q"), 1)  # not numeric names: an index
        for name, numeric in (("1", True), (" 2.5 ", True), ("-3e2", True), (".5", True), ("0x1", False), ("1_0", False), ("inf", False), ("nan", False), ("", False), ("one", False)):
            self.assertEqual(is_numeric_name(name), numeric, name)
        self.assertEqual((number_name(3.0), number_name(2.5)), ("3", "2.5"))

    def test_score_range(self) -> None:
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.recipes.decision import bundle_questions, encode_answer, parse_questions

        questions, _ = parse_questions([{"questions": {"q": {"type": "score", "score_range": [1, 10]}}}])
        ten = questions["q"]
        # The levels are the ratings: linden-1 is asked them, and the bundle stays decision_bundle v3.
        self.assertEqual((ten["criteria"][0], ten["criteria"][-1], len(ten["options"]), ten["score_range"]), ("1", "10", 10, [1, 10]))
        self.assertNotIn("score_range", bundle_questions(questions)["q"])
        self.assertEqual([encode_answer(ten, a, "q") for a in (1, 7, 10.0, "7")], [0, 6, 9, 6])
        for answer in (0, 11, 7.5):
            with self.subTest(answer=answer), self.assertRaisesRegex(RecipeDataError, "score_range"):
                encode_answer(ten, answer, "q")
        named = parse_questions([{"questions": {"q": {"type": "score", "criteria": ["bad", "ok", "good"], "score_range": [0, 2]}}}])[0]["q"]
        self.assertEqual((encode_answer(named, 2, "q"), encode_answer(named, "ok", "q")), (2, 1))
        for bad in (
            {"type": "score", "criteria": ["a", "b"], "score_range": [1, 5]},
            {"type": "score", "score_range": [5, 1]},
            {"type": "score", "score_range": [1.5, 3]},
            {"type": "score", "score_range": [0, 1000]},
        ):
            with self.subTest(bad), self.assertRaises(RecipeDataError):
                parse_questions([{"questions": {"q": bad}}])
        with self.assertRaisesRegex(RecipeDataError, "defined differently"):
            parse_questions(
                [
                    {"questions": {"q": {"type": "score", "score_range": [1, 3]}}},
                    {"questions": {"q": {"type": "score", "criteria": ["1", "2", "3"]}}},
                ]
            )
