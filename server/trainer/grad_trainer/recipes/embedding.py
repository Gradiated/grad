"""Embeddings: full fine-tune of an encoder with InfoNCE (and optional Matryoshka dims).

Each query is scored against every positive in the batch plus every explicit negative in the
batch (in-batch negatives); identical texts are not counted as negatives of each other.
``losses.InfoNCE(temp=0.05)`` is cross-entropy over cosine similarities / ``temp``. Pooling is
``mean``, ``cls``, or ``last_token``, and vectors are L2-normalized.

Held-out retrieval ranks every eval query against the corpus of all eval positives and
negatives: ``mrr`` (selection metric), ``ndcg_at_10``, and ``recall_at_1/5/10``. The report
includes the same metrics for the starting encoder. With no held-out pairs they are null.

The artifact is a standard transformers model directory (``config.json``,
``model.safetensors``, tokenizer files) plus sentence-transformers pooling files
(``modules.json``, ``sentence_bert_config.json``, ``1_Pooling/config.json``) and ``grad_embedding.json``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from ..backends import torch_common as tc
from ..config import TrainSpec
from ..encoder_engine import EncoderEngine
from ..errors import RecipeDataError
from ..runner_types import BaseArtifact
from ..splits import two_folds
from ..trainer import EvalResult
from .base import RecipeRunner

RECALL_KS = (1, 5, 10)
MIN_CONTRASTIVE_REMAINDER = 8


class EmbeddingTask(EncoderEngine):
    metric_name = "mrr"
    metric_mode = "max"
    selection_version = 3

    def __init__(
        self,
        spec: TrainSpec,
        train: list[dict[str, Any]],
        held_out: list[dict[str, Any]],
        workdir: Path,
        base: BaseArtifact | None = None,
    ) -> None:
        super().__init__(spec, workdir, base)
        self.train = self.prepare_pairs(train)
        pairs = self.prepare_pairs(held_out)
        # Both folds search the same documents. Use the tokens the encoder
        # sees after prefixing and truncation, with a stable label for ties.
        self.documents: dict[tuple[int, ...], str] = {}
        for pair in pairs:
            for ids, text in zip(
                [pair["positive"], *pair["negatives"]],
                [pair["positive_text"], *pair["negative_texts"]],
                strict=True,
            ):
                key = tuple(ids)
                self.documents[key] = min(text, self.documents.get(key, text))
        self.held_out, self.report = two_folds(pairs, [str(p["query"]) for p in pairs], spec.split.seed)
        if pairs and not self.report:
            # One query cannot support independent model selection. Report the
            # final model instead. Keep duplicate queries on the same side.
            first = pairs[0]["query"]
            self.report = [p for p in pairs if p["query"] == first]
            self.held_out = [p for p in pairs if p["query"] != first]
        if not self.train:
            raise RecipeDataError("EmbeddingRecipe needs records with non-empty 'query' and 'positive'.")

        n = len(self.train)
        bs = spec.batch_size
        rem = n % bs
        floor = min(MIN_CONTRASTIVE_REMAINDER, bs)
        if n > bs and 0 < rem < floor:
            self._effective_train_len = n - rem
            self.warnings.append(
                f"Dropped {rem} remainder training pair(s) so every contrastive batch has at least {floor} examples."
            )
        else:
            self._effective_train_len = n

        # At most two witnesses suffice to find a different tokenized document
        # for any duplicate-only batch, even when most labels are identical.
        self.witnesses: dict[tuple[int, ...], int] = {}
        for i, pair in enumerate(self.train):
            for doc in [pair["positive"], *pair["negatives"]]:
                self.witnesses.setdefault(tuple(doc), i)
                if len(self.witnesses) == 2:
                    break
            if len(self.witnesses) == 2:
                break
        if len(self.witnesses) < 2:
            raise RecipeDataError("InfoNCE needs at least two distinct tokenized documents in the training set.")

        self._step = 0
        self._total_steps = max(1, math.ceil(self._effective_train_len / bs)) * spec.epochs

        self.examples: list[dict[str, Any]] = []
        self.baseline = self._retrieval(self.report, baseline=True) if self.report else None

    def prepare_batch(self, indices: list[int]) -> list[int]:
        target = self.train[indices[0]]["positive"]
        for i in indices:
            pair = self.train[i]
            if pair["positive"] != target or any(doc != target for doc in pair["negatives"]):
                return indices
        return [*indices, next(i for doc, i in self.witnesses.items() if doc != tuple(target))]

    def num_train_items(self) -> int:
        return self._effective_train_len

    def item_tokens(self, index: int) -> int:
        p = self.train[index]
        return len(p["query"]) + len(p["positive"]) + sum(len(n) for n in p["negatives"])

    def accumulate(self, indices: list[int]) -> dict[str, float]:
        # In-batch negatives need the whole batch in one graph.
        pairs = [self.train[i] for i in indices]
        return self.backward(pairs)

    def train_step(self, indices: list[int], lr: float) -> dict[str, float]:
        stats = self.accumulate(indices)
        stats["grad_norm"] = self.optimizer_step(lr, self.spec.optimizer.grad_clip)
        self._step += 1
        return stats

    def load_state(self, directory: Path) -> None:
        super().load_state(directory)
        assert self.optimizer is not None
        self._step = max((int(s.get("step", 0)) for s in self.optimizer.state.values()), default=0)

    def snapshot(self) -> dict[str, Any]:
        """Skip copying full optimizer state once the run reaches its final planned step."""
        assert self.optimizer is not None
        final_step = self._step >= self._total_steps
        return {
            "params": {n: p.detach().to("cpu", copy=True) for n, p in self.params.items()},
            "optimizer": None if final_step else tc.to_cpu(self.optimizer.state_dict()),
            "rng": None if final_step else tc.rng_state(),
        }

    def write_snapshot(self, snapshot: dict[str, Any], directory: Path, weights_dir: Path, state_dir: Path) -> None:
        self.export(directory, params=snapshot["params"])
        if snapshot["optimizer"] is not None:
            tc.save_named(snapshot["params"], weights_dir)
            tc.save_state_dict(snapshot["optimizer"], snapshot["rng"], state_dir)

    def _retrieval(self, pairs: list[dict[str, Any]], *, baseline: bool = False) -> dict[str, Any]:
        # Sort the corpus independently of query order. Each query has one rank
        # and may have several relevant documents.
        corpus = sorted(self.documents, key=self.documents.__getitem__)
        index = {ids: i for i, ids in enumerate(corpus)}
        relevant: dict[tuple[int, ...], dict[int, dict[str, Any]]] = {}
        for pair in pairs:
            labels = relevant.setdefault(tuple(pair["query"]), {})
            labels.setdefault(index[tuple(pair["positive"])], pair)
        was_training = self.model.training
        self.model.eval()
        ranks = []
        ndcg = []
        recall = dict.fromkeys(RECALL_KS, 0.0)
        try:
            with torch.no_grad():
                docs = self.encode([list(ids) for ids in corpus], grad=False)
                # Bound score and sort buffers even for large validation sets.
                width = max(1, min(256, 1_000_000 // len(corpus)))
                queries = list(relevant)
                for start in range(0, len(queries), width):
                    chunk = queries[start:start + width]
                    q = self.encode([list(ids) for ids in chunk], grad=False)
                    order = (q @ docs.T).argsort(descending=True, stable=True)
                    # Invert the permutation in tensor space. Only copy the
                    # relevant ranks and three preview IDs per query to Python.
                    inverse = torch.empty_like(order)
                    inverse.scatter_(1, order, torch.arange(len(corpus), device=order.device).expand_as(order))
                    offsets, targets = zip(*((i, doc) for i, query in enumerate(chunk) for doc in relevant[query]))
                    hits: list[list[tuple[int, int]]] = [[] for _ in chunk]
                    for i, pos, doc in zip(offsets, inverse[list(offsets), list(targets)].tolist(), targets):
                        hits[i].append((pos + 1, doc))
                    for query, found, preview in zip(chunk, hits, order[:, :3].tolist()):
                        found.sort()
                        positions = [pos for pos, _ in found]
                        for k in RECALL_KS:
                            recall[k] += sum(pos <= k for pos in positions) / len(found)
                        rank = positions[0]
                        ranks.append(rank)
                        ndcg.append(sum(1 / math.log2(i + 1) for i in positions if i <= 10)
                                    / sum(1 / math.log2(i + 2) for i in range(min(10, len(found)))))
                        if pairs is self.report and len(ranks) <= 500:
                            labels = relevant[query]
                            results = [
                                (labels[i]["positive_text"] if i in labels else self.documents[corpus[i]])[:512]
                                for i in preview
                            ]
                            match = labels[found[0][1]]
                            positive = match["positive_text"][:512]
                            if baseline:
                                self.examples.append({
                                    "id": str(len(ranks)), "record_id": match["record_id"],
                                    "messages": [{"role": "user", "content": match["query_text"]}],
                                    "embedding": {"positive": positive, "baseline_positive": positive,
                                                  "baseline_rank": rank, "baseline_results": results},
                                })
                            else:
                                example = self.examples[len(ranks) - 1]
                                example["record_id"] = match["record_id"]
                                example["messages"][0]["content"] = match["query_text"]
                                example["embedding"].update(rank=rank, results=results, positive=positive)
        finally:
            self.model.train(was_training)
        metrics = {f"recall_at_{k}": recall[k] / len(ranks) for k in RECALL_KS}
        return {**metrics, "ndcg_at_10": sum(ndcg) / len(ndcg),
                "mrr": sum(1 / r for r in ranks) / len(ranks), "corpus_size": len(corpus)}

    def report_examples(self) -> list[dict[str, Any]]:
        return self.examples

    def evaluate(self) -> EvalResult | None:
        if not self.held_out:
            return None
        metrics = self._retrieval(self.held_out)
        return EvalResult(score=metrics.pop("mrr"), metrics=metrics)

    def final_report(self) -> dict[str, Any]:
        metrics = self._retrieval(self.report) if self.report else None
        report: dict[str, Any] = {f"recall_at_{k}": None for k in RECALL_KS}
        report.update({"ndcg_at_10": None, "mrr": None})
        if metrics:
            report.update({k: v for k, v in metrics.items() if k != "corpus_size"})
            report["corpus_size"] = metrics["corpus_size"]
        report.update(
            {
                "baseline": self.baseline,
                "temp": self.temp,
                "pooling": self.pooling,
                "train_pairs": len(self.train),
                "eval_pairs": len(self.report),
                "selection_examples": len({tuple(p["query"]) for p in self.held_out}),
                "eval_examples": len({tuple(p["query"]) for p in self.report}),
                "dropped_records": self.dropped,
                "warnings": ([] if metrics else ["No held-out pairs for independent reporting: retrieval metrics are null."])
                + ([f"{self.dropped} records had no 'query' and 'positive' and were skipped."] if self.dropped else []),
            }
        )
        return report


class EmbeddingRunner(RecipeRunner):
    kind = "embedding"
    continues_adapters = True

    def build_task(self, spec, train, held_out, workdir, base):  # type: ignore[no-untyped-def]
        return EmbeddingTask(spec, train, held_out, workdir, base)
