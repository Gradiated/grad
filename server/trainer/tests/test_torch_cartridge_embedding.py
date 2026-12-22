"""Cartridge (context distillation into input embeddings) and embedding recipes (torch)."""

from __future__ import annotations

import json
import math

from helpers import BERT_ID, QWEN_ID, QWEN_TEACHER_ID, Recorder, TorchCase, run_recipe

from grad_trainer.errors import RecipeConfigError, RecipeDataError

CONTEXT = "To rotate an API key open Settings then API Keys and click Regenerate. Refunds take five days."
PROMPTS = [{"id": f"c{i}", "messages": [{"role": "user", "content": f"How do I rotate my API key {i}?"}]} for i in range(10)]
PROMPTS.append({"id": "sys", "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Refunds?"}, {"role": "assistant", "content": "ignored"}]})
CARTRIDGE = {
    "model": QWEN_ID,
    "batch_size": 4,
    "epochs": 3,
    "lr": 1e-2,
    "warmup": 0.0,
    "adapter": {"kind": "prefix_kv", "num_tokens": 8},
    "split": {"eval_fraction": 0.3, "seed": 4},
    "recipe_params": {"context_text": CONTEXT, "max_new_tokens": 6},
}


class CartridgeTests(TorchCase):
    def test_exports_cartridge_format_with_model_shapes(self) -> None:
        from safetensors import safe_open
        from transformers import AutoTokenizer

        import torch

        from fixtures.tiny_models import ensure_tiny_models

        rec = Recorder(self.tmpdir())
        out = run_recipe("cartridge", CARTRIDGE, PROMPTS, self.tmpdir(), recorder=rec)
        self.assertEqual((out.status, out.artifact_format), ("completed", "cartridge"))
        path = out.artifact_dir / "cartridge.safetensors"
        with safe_open(str(path), "pt") as fh:
            meta = fh.metadata()
            self.assertEqual(sorted(fh.keys()), ["embeddings", "slot_token_ids"])
            embeddings = fh.get_tensor("embeddings")
            slots = fh.get_tensor("slot_token_ids").tolist()
        self.assertEqual(meta["format"], "gradiated.cartridge/1")
        self.assertEqual((tuple(embeddings.shape), embeddings.dtype), ((8, 32), torch.bfloat16))
        self.assertEqual((meta["placement"], meta["separator"]), ("system_prompt_start", "\n\n"))
        tok = AutoTokenizer.from_pretrained(str(ensure_tiny_models()[QWEN_ID]))
        slot_text = meta["slot_token"] * 8
        self.assertEqual(tok(slot_text, add_special_tokens=False)["input_ids"], slots)
        self.assertEqual(out.manifest["slot_token"], "<|vision_pad|>")

        # Tokens: teacher prompts + answers are metered before training starts.
        self.assertGreater(rec.metrics[0]["tokens"], 0)
        self.assertLess(rec.metrics[-1]["loss"], rec.metrics[0]["loss"])
        report = out.eval_report
        self.assertIsNotNone(report["eval_kl"])
        self.assertIsNotNone(report["no_context_kl"])
        self.assertEqual((report["num_tokens"], report["hidden_size"], report["teacher"]), (8, 32, QWEN_ID))

    def test_larger_teacher_and_budget_before_preparation(self) -> None:
        out = run_recipe(
            "cartridge", {**CARTRIDGE, "epochs": 1, "recipe_params": {**CARTRIDGE["recipe_params"], "teacher": QWEN_TEACHER_ID}},
            PROMPTS, self.tmpdir(),
        )
        self.assertEqual(out.manifest["teacher"], QWEN_TEACHER_ID)
        stopped = run_recipe("cartridge", CARTRIDGE, PROMPTS, self.tmpdir(), max_cost_usd=1e-9)
        self.assertEqual((stopped.status, stopped.tokens_processed), ("stopped_budget", 0))
        self.assertIsNone(stopped.eval_report["eval_kl"])

    def test_topk_kl_math(self) -> None:
        import torch

        from grad_trainer.recipes.cartridge import topk_kl

        student = torch.log(torch.tensor([[0.5, 0.25, 0.25]]))
        teacher_ids = torch.tensor([[0, 1]])
        teacher_logp = torch.log(torch.tensor([[0.6, 0.2]]))  # renormalized to 0.75 / 0.25
        expected = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.25)
        self.assertAlmostEqual(float(topk_kl(student, teacher_ids, teacher_logp)[0]), expected, places=6)

    def test_config_errors(self) -> None:
        params = CARTRIDGE["recipe_params"]
        cases = [
            ({"recipe_params": {}}, "non-empty context"),
            ({"recipe_params": {**params, "teacher": BERT_ID}}, "causal_lm model"),
            ({"adapter": {"kind": "prefix_kv", "num_tokens": 4096}}, "context length"),
            ({"recipe_params": {**params, "slot_token": "<nope>"}}, "slot token"),
            ({"recipe_params": {**params, "max_new_tokens": 0}}, "positive"),
        ]
        for change, message in cases:
            with self.subTest(message), self.assertRaisesRegex(RecipeConfigError, message):
                run_recipe("cartridge", {**CARTRIDGE, **change}, PROMPTS, self.tmpdir())
        with self.assertRaisesRegex(RecipeDataError, "prompts"):
            run_recipe("cartridge", CARTRIDGE, [{"messages": [{"role": "assistant", "content": "a"}]}], self.tmpdir())
        with self.assertRaisesRegex(RecipeDataError, "slot token"):
            run_recipe("cartridge", CARTRIDGE, [{"messages": [{"role": "user", "content": "<|vision_pad|>"}]}], self.tmpdir())


TRIPLETS = [
    {"id": f"e{i}", "query": f"rotate api key {i}", "positive": f"open settings api keys regenerate {i}", "negatives": [f"create api key new {i}"]}
    for i in range(30)
] + [{"id": "bad", "query": "", "positive": "x"}, {"id": "dup", "query": "rotate api key 0", "positive": "open settings api keys regenerate 0"}]
EMBEDDING = {"model": BERT_ID, "batch_size": 8, "epochs": 2, "lr": 1e-3, "warmup": 0.0, "split": {"eval_fraction": 0.3, "seed": 1}}


class EmbeddingTests(TorchCase):
    def test_chunk_recomputation_preserves_full_batch_gradients(self) -> None:
        from unittest.mock import patch

        import torch
        from grad_trainer.config import parse_train_spec
        from grad_trainer.encoder_engine import EncoderEngine

        engine = EncoderEngine(parse_train_spec("embedding", EMBEDDING), self.tmpdir())
        pairs = engine.prepare_pairs(TRIPLETS[:4])
        # Include dropout so replaying a different random mask changes the gradients.
        engine.model.embeddings.dropout.p = 0.1
        sizes = []

        def observe_chunk(model, args, kwargs):
            sizes.append(kwargs["input_ids"].numel())

        with engine.model.register_forward_pre_hook(observe_chunk, with_kwargs=True), patch(
            "grad_trainer.encoder_engine.MAX_BACKWARD_TOKENS", 16
        ):
            torch.manual_seed(42)
            with patch("grad_trainer.encoder_engine.checkpoint", side_effect=lambda fn, *args, **kw: fn(*args)):
                reference = engine.backward(pairs)
            expected = {k: p.grad.clone() for k, p in engine.params.items() if p.grad is not None}
            engine.model.zero_grad(set_to_none=True)
            chunks = len(sizes)
            sizes.clear()

            torch.manual_seed(42)
            self.assertEqual(engine.backward(pairs), reference)
            self.assertLessEqual(max(sizes), 16)
            self.assertEqual(len(sizes), 2 * chunks)
            for name, grad in expected.items():
                torch.testing.assert_close(engine.params[name].grad, grad)

    def test_single_report_query_and_encoder_continuation(self) -> None:
        from grad_trainer.config import parse_train_spec
        from grad_trainer.encoder_session import EncoderSession
        from grad_trainer.recipes.embedding import EmbeddingTask
        from grad_trainer.runner_types import BaseArtifact

        config = {**EMBEDDING, "recipe_params": {"pool": "mean", "max_seq_len": 32, "query_prefix": "rotate ", "doc_prefix": "open settings "}}
        task = EmbeddingTask(parse_train_spec("embedding", config), TRIPLETS[:8], TRIPLETS[8:9], self.tmpdir())
        self.assertIsNone(task.evaluate())
        self.assertIsNotNone(task.final_report()["mrr"])
        base = BaseArtifact("encoder", self.tmpdir())
        task.export(base.directory)
        settings = base.directory / "grad_embedding.json"
        settings.write_text(json.dumps({**json.loads(settings.read_text()), "temp": 5e-7}))
        spec = {"model": BERT_ID, "adapter": {"kind": "encoder_full", "pooling": "cls"}, "max_seq_len": 128}
        session = EncoderSession(spec, self.tmpdir(), base, None)
        engine = session.engine
        self.assertEqual(engine.temp, 0.05)
        self.assertEqual((engine.pooling, engine.max_len, engine.query_prefix), ("mean", 32, "rotate "))
        inputs = [engine.tokenize("rotate key"), engine.tokenize("open settings key")]
        engine.model.eval()
        expected = engine.encode(inputs, grad=False).tolist()
        result = session.run("forward", {"data": [{"query": "key"}, {"document": "key"}]})
        self.assertEqual(result.result["embeddings"], expected)
        self.assertEqual(result.tokens, sum(map(len, inputs)))
        old_temp = engine.temp
        with self.assertRaisesRegex(RecipeDataError, "tokenize identically"):
            session.run("forward_backward", {
                "data": [{"query": "key", "positive": "a " * 50, "negatives": ["a " * 50 + "b"]}],
                "loss": {"type": "infonce", "temp": 0.3},
            })
        self.assertEqual(engine.temp, old_temp)

    def test_full_finetune_with_recall_report_and_loadable_encoder(self) -> None:
        import torch
        from transformers import AutoModel

        from fixtures.tiny_models import ensure_tiny_models

        out = run_recipe("embedding", EMBEDDING, TRIPLETS, self.tmpdir())
        self.assertEqual((out.status, out.artifact_format), ("completed", "encoder_safetensors"))
        report = out.eval_report
        self.assertEqual(report["metric_name"], "mrr")
        self.assertEqual(report["metric_mode"], "max")
        for key in ("recall_at_1", "recall_at_5", "recall_at_10", "ndcg_at_10", "mrr"):
            self.assertTrue(0.0 <= report[key] <= 1.0, key)
            self.assertTrue(0.0 <= report["baseline"][key] <= 1.0, key)
        self.assertGreaterEqual(report["recall_at_10"], report["baseline"]["recall_at_10"])
        self.assertEqual(report["dropped_records"], 1)
        self.assertEqual(out.manifest["dimensions"], 32)
        pooling = json.loads((out.artifact_dir / "1_Pooling" / "config.json").read_text())
        self.assertTrue(pooling["pooling_mode_mean_tokens"])
        self.assertFalse(pooling["pooling_mode_lasttoken"])
        trained = AutoModel.from_pretrained(str(out.artifact_dir)).eval()
        base = AutoModel.from_pretrained(str(ensure_tiny_models()[BERT_ID])).eval()
        ids = torch.tensor([[2, 10, 11, 3]])
        with torch.no_grad():
            delta = (trained(input_ids=ids).last_hidden_state - base(input_ids=ids).last_hidden_state).abs().max()
        self.assertGreater(float(delta), 1e-4)

    def test_sentence_bert_config_do_lower_case_matches_tokenizer(self) -> None:
        from grad_trainer.config import parse_train_spec
        from grad_trainer.recipes.embedding import EmbeddingTask

        task = EmbeddingTask(parse_train_spec("embedding", EMBEDDING), TRIPLETS[:8], [], self.tmpdir())
        # Default tiny-bert uses BertNormalizer(lowercase=True), so do_lower_case must be True (not hardcoded False).
        default_dir = self.tmpdir() / "default"
        task.export(default_dir)
        default_cfg = json.loads((default_dir / "sentence_bert_config.json").read_text())
        self.assertTrue(default_cfg["do_lower_case"])

        # Explicit cased tokenizer (do_lower_case=False) writes False.
        task.tokenizer.do_lower_case = False
        cased_dir = self.tmpdir() / "cased"
        task.export(cased_dir)
        cased_cfg = json.loads((cased_dir / "sentence_bert_config.json").read_text())
        self.assertFalse(cased_cfg["do_lower_case"])

        # Explicit uncased tokenizer (do_lower_case=True) writes True.
        task.tokenizer.do_lower_case = True
        uncased_dir = self.tmpdir() / "uncased"
        task.export(uncased_dir)
        uncased_cfg = json.loads((uncased_dir / "sentence_bert_config.json").read_text())
        self.assertTrue(uncased_cfg["do_lower_case"])

    def test_prompt_fallback_prefixes_matryoshka_last_token_and_max_seq_len(self) -> None:
        prompt_records = [
            {
                "id": f"p{i}",
                "prompt": f"reset api token {i}",
                "positive": f"open settings tokens reset {i}",
                "negatives": [f"billing invoice {i}"],
            }
            for i in range(16)
        ]
        cfg = {
            **EMBEDDING,
            "batch_size": 8,
            "epochs": 1,
            "recipe_params": {
                "pool": {"kind": "last_token"},
                "matryoshka_dims": [16, 32],
                "query_prefix": "query: ",
                "doc_prefix": "passage: ",
                "max_seq_len": 64,
            },
        }
        out = run_recipe("embedding", cfg, prompt_records, self.tmpdir())
        self.assertEqual(out.status, "completed")
        self.assertEqual(out.eval_report["dropped_records"], 0)
        self.assertEqual(out.manifest["pooling"], "last_token")
        self.assertEqual(out.manifest["matryoshka_dims"], [16, 32])
        self.assertEqual(out.manifest["query_prefix"], "query: ")
        self.assertEqual(out.manifest["doc_prefix"], "passage: ")
        self.assertEqual(out.manifest["max_seq_length"], 64)
        pooling = json.loads((out.artifact_dir / "1_Pooling" / "config.json").read_text())
        self.assertTrue(pooling["pooling_mode_lasttoken"])
        self.assertFalse(pooling["pooling_mode_mean_tokens"])
        self.assertFalse(pooling["pooling_mode_cls_token"])
        emb_meta = json.loads((out.artifact_dir / "grad_embedding.json").read_text())
        self.assertEqual(emb_meta["matryoshka_dims"], [16, 32])
        self.assertEqual(emb_meta["query_prefix"], "query: ")
        self.assertEqual(emb_meta["doc_prefix"], "passage: ")
        self.assertEqual(emb_meta["max_seq_length"], 64)

        for bad_dims, msg in (
            ([64], "exceeds encoder hidden_size"),
            ([16, 16], "duplicate"),
            ([0], "positive integers"),
        ):
            with self.subTest(msg), self.assertRaisesRegex(RecipeConfigError, msg):
                run_recipe(
                    "embedding",
                    {**EMBEDDING, "recipe_params": {"matryoshka_dims": bad_dims}},
                    prompt_records,
                    self.tmpdir(),
                )

    def test_drops_tiny_contrastive_remainder_and_skips_final_optimizer_state(self) -> None:
        # 19 train items at batch_size=16 -> 3-item remainder (< 8) is dropped, giving 1 step/epoch.
        records = [
            {"id": f"r{i}", "query": f"q {i}", "positive": f"p {i}", "negatives": [f"n {i}"]}
            for i in range(19)
        ]
        rec = Recorder(self.tmpdir())
        out = run_recipe(
            "embedding",
            {**EMBEDDING, "batch_size": 16, "epochs": 2, "checkpoint_every_steps": 1, "split": {"eval_fraction": 0.0}},
            records,
            self.tmpdir(),
            recorder=rec,
        )
        self.assertEqual(out.manifest["total_steps"], 2)
        self.assertTrue(any("Dropped 3 remainder" in w for w in out.eval_report["warnings"]))
        # Step 1 (intermediate) saves full optimizer state for resume; step 2 (final) skips it to cut bloat.
        step1_dir = rec.checkpoints[0][2]
        step2_dir = rec.checkpoints[-1][2]
        self.assertTrue((step1_dir / "trainer_state" / "task" / "state.pt").is_file())
        self.assertFalse((step2_dir / "trainer_state" / "task" / "state.pt").exists())
        self.assertTrue((step2_dir / "model.safetensors").is_file())

    def test_info_nce_masks_duplicate_documents(self) -> None:
        import torch
        import torch.nn.functional as F

        from grad_trainer.encoder_engine import info_nce

        q = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=-1)
        d = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), dim=-1)
        same = torch.tensor([[True, False, True], [False, True, False]])  # doc 2 duplicates query 0's positive
        loss = info_nce(q, d, [0, 1], same, 1.0)
        self.assertAlmostEqual(float(loss[0]), math.log(1 + math.exp(-1)), places=5)
        self.assertAlmostEqual(float(loss[1]), math.log(1 + 2 * math.exp(-1)), places=5)

    def test_managed_temperature_accepts_the_minimum(self) -> None:
        out = run_recipe(
            "embedding", {**EMBEDDING, "epochs": 1, "recipe_params": {"loss": {"kind": "infonce", "temp": 1e-6}}},
            TRIPLETS, self.tmpdir(),
        )
        self.assertEqual(out.manifest["loss"]["temp"], 1e-6)

    def test_legacy_plan_uses_safe_temperature_on_start_and_resume(self) -> None:
        from grad_trainer.runner_types import ResumeState

        config = {**EMBEDDING, "recipe_params": {"loss": {"kind": "infonce", "temp": 5e-7}}}
        recorder = Recorder(self.tmpdir(), stop_after=1)
        first = run_recipe("embedding", config, TRIPLETS, self.tmpdir(), recorder=recorder)
        step, _, checkpoint, _ = recorder.checkpoints[-1]
        resumed = run_recipe("embedding", config, TRIPLETS, self.tmpdir(), resume=ResumeState(step, checkpoint))
        self.assertGreater(resumed.eval_report["final_step"], step)
        for out in (first, resumed):
            self.assertEqual(out.manifest["loss"]["temp"], 1e-6)
            self.assertEqual(out.eval_report["temp"], 1e-6)
            self.assertTrue(any("5e-07 to 1e-06" in warning for warning in out.eval_report["warnings"]))

    def test_cls_pooling_null_eval_and_errors(self) -> None:
        out = run_recipe(
            "embedding", {**EMBEDDING, "epochs": 1, "split": {"eval_fraction": 0.0}, "recipe_params": {"pool": {"kind": "cls"}, "temp": 0.03}},
            TRIPLETS, self.tmpdir(),
        )
        self.assertIsNone(out.eval_report["recall_at_10"])
        self.assertIsNone(out.eval_report["baseline"])
        self.assertEqual(out.manifest["pooling"], "cls")
        self.assertEqual(out.manifest["loss"], {"kind": "infonce", "temp": 0.03})
        for change, message in (
            ({"recipe_params": {"pool": "max"}}, "pooling"),
            ({"recipe_params": {"temp": 0}}, "temp"),
            ({"recipe_params": {"temp": float("inf")}}, "temp"),
            ({"adapter": {"kind": "lora"}}, "encoder_full"),
            ({"model": QWEN_ID}, "encoder model"),
        ):
            with self.subTest(message), self.assertRaisesRegex(RecipeConfigError, message):
                run_recipe("embedding", {**EMBEDDING, **change}, TRIPLETS, self.tmpdir())
        with self.assertRaisesRegex(RecipeDataError, "query"):
            run_recipe("embedding", EMBEDDING, [{"query": "q"}], self.tmpdir())


class InteractiveEncoderTests(TorchCase):
    def test_uncased_tokenizer_rejects_equivalent_documents_before_backward(self):
        from grad_trainer.encoder_session import EncoderSession

        spec = dict(model=BERT_ID, adapter={"kind": "encoder_full"}, max_seq_len=64)
        session = EncoderSession(spec, self.tmpdir(), None, None)
        with self.assertRaisesRegex(RecipeDataError, "tokenize identically"):
            session.run("forward_backward", {
                "data": [{"query": "key", "positive": "open settings", "negatives": [" OPEN  Settings "]}],
                "loss": {"temp": 0.05},
            })
        self.assertTrue(all(p.grad is None for p in session.engine.params.values()))

    def test_partial_backward_preserves_only_prior_gradients(self):
        import torch
        from grad_trainer.encoder_session import EncoderSession

        spec = dict(model=BERT_ID, adapter={"kind": "encoder_full"}, max_seq_len=64)
        session = EncoderSession(spec, self.tmpdir(), None, None)
        batch = {"data": TRIPLETS[:4], "loss": {"temp": 0.05}}
        params = list(session.engine.params.values())

        def fail_after_write(param):
            self.assertIsNotNone(param.grad)
            raise RuntimeError("interrupted backward")

        for pending in (False, True):
            if pending:
                session.run("forward_backward", batch)
            before = [None if p.grad is None else p.grad.clone() for p in params]
            with params[0].register_post_accumulate_grad_hook(fail_after_write):
                with self.assertRaisesRegex(RuntimeError, "interrupted backward"):
                    session.run("forward_backward", batch)
            for p, expected in zip(params, before):
                torch.testing.assert_close(p.grad, expected)

    def test_resume_with_pending_gradients_and_export(self):
        from grad_trainer.encoder_session import EncoderSession
        from grad_trainer.runner_types import ResumeState

        spec = dict(model=BERT_ID, adapter={"kind": "encoder_full"}, max_seq_len=64)
        session = EncoderSession(spec, self.tmpdir(), None, None)
        data = {"data": [{"query": "first"}, {"query": "second"}]}
        before = session.run("forward", data)
        self.assertEqual(len(before.result["embeddings"]), 2)
        self.assertGreater(before.tokens, 0)
        backward = session.run("forward_backward", {"data": TRIPLETS[:4], "loss": {"temp": 0.05}})
        self.assertGreater(backward.tokens, before.tokens)
        directory = self.tmpdir()
        session.applied_seq = 2
        session.save(directory)
        restored = EncoderSession(spec, self.tmpdir(), None, ResumeState(step=0, checkpoint_dir=directory))
        for t in (session, restored):
            t.run("optim_step", dict(lr=0.001, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0, grad_clip_norm=1))
        after = restored.run("forward", data).result
        self.assertNotEqual(before.result, after)
        self.assertEqual(session.run("forward", data).result, after)
        self.assertEqual(restored.bundle_manifest("final")["format"], "encoder_safetensors")

    def test_duplicate_batch_and_multiple_positives(self):
        import torch
        from grad_trainer.config import parse_train_spec
        from grad_trainer.recipes.embedding import EmbeddingTask

        a = {"id": "a", "query": "q", "positive": "open settings"}
        b = {"id": "b", "query": "q", "positive": "create new"}
        task = EmbeddingTask(parse_train_spec("embedding", EMBEDDING), [a, a, b], [a, b], self.tmpdir())
        self.assertEqual(task.prepare_batch([0, 1]), [0, 1, 2])
        self.assertEqual(task.prepare_batch([1, 2]), [1, 2])
        task.encode = lambda rows, grad: torch.ones(len(rows), 4)
        metrics = task.final_report()
        self.assertEqual(metrics["recall_at_1"], 0.5)
        self.assertEqual(metrics["recall_at_5"], 1.)
        self.assertEqual(task.report_examples()[0]["embedding"]["positive"], "create new")
        self.assertEqual(task.report_examples()[0]["record_id"], "b")

    def test_query_folds_share_distractors_and_group_identical_token_ids(self):
        from grad_trainer.config import parse_train_spec
        from grad_trainer.recipes.embedding import EmbeddingTask

        pairs = [
            {"query": "open settings", "positive": "settings"},
            {"query": "open  settings", "positive": "settings"},
            {"query": "create new", "positive": "new"},
        ]
        task = EmbeddingTask(parse_train_spec("embedding", EMBEDDING), TRIPLETS[:8], pairs, self.tmpdir())
        self.assertEqual(sorted([len(task.held_out), len(task.report)]), [1, 2])
        self.assertFalse({tuple(p["query"]) for p in task.report} & {tuple(p["query"]) for p in task.held_out})
        self.assertEqual(task.baseline["corpus_size"], 2)
        self.assertEqual(task.final_report()["corpus_size"], 2)
        self.assertEqual(task.evaluate().metrics["corpus_size"], 2)

    def test_retrieval_merges_token_equivalent_queries_and_documents(self):
        import torch
        from grad_trainer.config import parse_train_spec
        from grad_trainer.recipes.embedding import EmbeddingTask

        pairs = [
            {"id": "a", "query": "api key", "positive": "open settings", "negatives": ["create  new"]},
            {"id": "b", "query": "api  key", "positive": "create new", "negatives": ["open  settings"]},
        ]
        task = EmbeddingTask(parse_train_spec("embedding", EMBEDDING), TRIPLETS[:8], pairs, self.tmpdir())
        task.encode = lambda rows, grad: torch.ones(len(rows), 4)
        metrics = task.final_report()
        self.assertEqual((metrics["eval_examples"], metrics["eval_pairs"], metrics["corpus_size"]), (1, 2, 2))
        self.assertEqual((metrics["mrr"], metrics["recall_at_1"]), (1., 0.5))
        example, = task.report_examples()
        self.assertEqual(example["record_id"], "b")
        self.assertEqual(example["messages"][0]["content"], pairs[1]["query"])
        self.assertEqual(example["embedding"]["positive"], pairs[1]["positive"])
        self.assertEqual(example["embedding"]["results"], ["create new", "open settings"])

    def test_resume_discards_scores_from_the_old_retrieval_corpus(self):
        from grad_trainer.runner_types import ResumeState

        recorder = Recorder(self.tmpdir(), stop_after=1)
        run_recipe("embedding", EMBEDDING, TRIPLETS, self.tmpdir(), recorder=recorder)
        step, _, checkpoint, _ = recorder.checkpoints[-1]
        path = checkpoint / "trainer_state" / "loop.json"
        state = json.loads(path.read_text())
        state.update(selection_version=2, best_step=step, best_score=2.0)
        path.write_text(json.dumps(state))
        out = run_recipe("embedding", EMBEDDING, TRIPLETS, self.tmpdir(), resume=ResumeState(step, checkpoint))
        self.assertGreater(out.eval_report["best_step"], step)

    def test_collapsed_vectors_do_not_get_perfect_recall(self):
        import torch
        from grad_trainer.config import parse_train_spec
        from grad_trainer.recipes.embedding import EmbeddingTask

        task = EmbeddingTask(parse_train_spec("embedding", EMBEDDING), TRIPLETS[:8], TRIPLETS[8:24], self.tmpdir())
        task.encode = lambda rows, grad: torch.ones(len(rows), 4)
        self.assertLess(task.final_report()["recall_at_1"], 1)
        self.assertTrue(task.report_examples())
        self.assertFalse({p["query_text"] for p in task.report} & {p["query_text"] for p in task.held_out})
