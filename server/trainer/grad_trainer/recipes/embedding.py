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

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..artifact_formats import FORMAT_VERSIONS
from ..backends import torch_common as tc
from ..backends.torch_task import TorchTask
from ..config import TrainSpec
from ..errors import RecipeConfigError, RecipeDataError
from ..models import describe_model
from ..runner_types import BaseArtifact
from ..splits import two_folds
from ..trainer import EvalResult
from .base import RecipeRunner

POOLING = ("mean", "cls", "last_token")
RECALL_KS = (1, 5, 10)
MIN_CONTRASTIVE_REMAINDER = 8


def pooling_name(params: dict[str, Any]) -> str:
    pool = params.get("pool", params.get("pooling", "mean"))
    if isinstance(pool, dict):
        pool = pool.get("kind", pool.get("type", "mean"))
    pool = str(pool).lower()
    if pool not in POOLING:
        raise RecipeConfigError(f"Unsupported pooling '{pool}'; use one of {list(POOLING)}.")
    return pool


def _tokenizer_do_lower_case(tokenizer: Any) -> bool:
    if hasattr(tokenizer, "do_lower_case"):
        return bool(getattr(tokenizer, "do_lower_case"))
    init_kwargs = getattr(tokenizer, "init_kwargs", None)
    if isinstance(init_kwargs, dict) and "do_lower_case" in init_kwargs:
        return bool(init_kwargs["do_lower_case"])
    normalizer = getattr(getattr(tokenizer, "backend_tokenizer", None), "normalizer", None)
    if normalizer is not None and hasattr(normalizer, "lowercase"):
        return bool(getattr(normalizer, "lowercase"))
    return False


def _parse_matryoshka_dims(raw: Any, hidden_size: int) -> tuple[int, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)) or not raw:
        raise RecipeConfigError("matryoshka_dims must be a non-empty list of positive integers.")
    dims: list[int] = []
    seen: set[int] = set()
    for val in raw:
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise RecipeConfigError(f"matryoshka_dims entries must be positive integers, got {val!r}.")
        if val > hidden_size:
            raise RecipeConfigError(
                f"matryoshka_dims entry {val} exceeds encoder hidden_size {hidden_size}."
            )
        if val in seen:
            raise RecipeConfigError(f"matryoshka_dims contains duplicate dimension {val}.")
        seen.add(val)
        dims.append(val)
    return tuple(sorted(dims))


def info_nce(query: torch.Tensor, docs: torch.Tensor, positives: list[int], same: torch.Tensor, temp: float) -> torch.Tensor:
    """Per-query InfoNCE. ``same[i, j]`` masks docs identical to query i's positive (except j == positive)."""
    logits = query @ docs.T / temp
    target = torch.tensor(positives, device=query.device)
    keep = ~same
    keep[torch.arange(len(positives)), target] = True
    logits = logits.masked_fill(~keep, float("-inf"))
    return F.cross_entropy(logits, target, reduction="none")


class EncoderEngine(TorchTask):
    kind = "embedding"
    artifact_format = "encoder_safetensors"
    metric_name = "mrr"
    metric_mode = "max"

    def __init__(
        self,
        spec: TrainSpec,
        workdir: Path,
        base: BaseArtifact | None = None,
    ) -> None:
        super().__init__(spec, workdir)
        if spec.adapter.get("kind", "encoder_full") != "encoder_full":
            raise RecipeConfigError("EmbeddingRecipe trains all encoder weights (adapter kind 'encoder_full').")
        params = spec.params
        loss = params.get("loss") if isinstance(params.get("loss"), dict) else {}
        self.temp = float(loss.get("temp", params.get("temp", 0.05)))
        if not math.isfinite(self.temp) or self.temp < 1e-6:
            raise RecipeConfigError("InfoNCE temp must be positive and at least 0.000001.")
        self.pooling = pooling_name(params)
        self.query_prefix = str(params.get("query_prefix") or "")
        self.doc_prefix = str(params.get("doc_prefix") or "")
        self.resolved = self.resolve(spec.model, "encoder")
        load_path = self.resolved.path
        if base is not None:
            has_weights = (base.directory / "model.safetensors").is_file() or (
                base.directory / "model.safetensors.index.json"
            ).is_file()
            if not (base.directory / "config.json").is_file() or not has_weights:
                raise RecipeConfigError(
                    f"Starting artifact '{base.artifact_id}' is not a valid encoder_safetensors artifact."
                )
            load_path = base.directory
        self.tokenizer = tc.load_tokenizer(self.resolved)
        from transformers import AutoModel

        # Full fine-tuning keeps fp32 master weights (bf16 weights would round away small
        # updates); CUDA forwards run under bf16 autocast.
        self.model = AutoModel.from_pretrained(
            str(load_path), dtype=torch.float32, trust_remote_code=False
        ).to(self.device)
        hidden_size = int(self.model.config.hidden_size)
        self.matryoshka_dims = _parse_matryoshka_dims(params.get("matryoshka_dims"), hidden_size)
        model_max = int(getattr(self.model.config, "max_position_embeddings", 512) or 512)
        tok_max = int(getattr(self.tokenizer, "model_max_length", 512) or 512)
        param_max = params.get("max_seq_len")
        if param_max is not None:
            if isinstance(param_max, bool) or not isinstance(param_max, int) or param_max < 8:
                raise RecipeConfigError(f"max_seq_len must be an integer >= 8, got {param_max!r}.")
            req_max = min(param_max, spec.max_seq_len) if spec.max_seq_len is not None else param_max
        else:
            req_max = spec.max_seq_len
        if req_max is not None:
            if isinstance(req_max, bool) or not isinstance(req_max, int) or req_max < 8:
                raise RecipeConfigError(f"max_seq_len must be an integer >= 8, got {req_max!r}.")
            self.max_len = min(req_max, model_max, tok_max)
        else:
            self.max_len = min(model_max, tok_max)
        self.dropped = 0
        self.model.train()
        self.init_optimizer(self.model)
        self.pad_id = int(self.tokenizer.pad_token_id)

    def _tok(self, text: str) -> list[int]:
        return list(self.tokenizer(text, truncation=True, max_length=self.max_len)["input_ids"])

    def _pairs(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for rec in records:
            query = rec.get("query")
            if query is None and isinstance(rec.get("prompt"), str):
                query = rec.get("prompt")
            positive = rec.get("positive")
            if not isinstance(query, str) or not isinstance(positive, str) or not query.strip() or not positive.strip():
                self.dropped += 1
                continue
            negatives = [n for n in rec.get("negatives") or [] if isinstance(n, str) and n.strip() and n != positive]
            out.append(
                {
                    "query_text": query,
                    "record_id": rec.get("id"),
                    "query": self._tok(f"{self.query_prefix}{query}"),
                    "positive_text": positive,
                    "positive": self._tok(f"{self.doc_prefix}{positive}"),
                    "negative_texts": negatives,
                    "negatives": [self._tok(f"{self.doc_prefix}{n}") for n in negatives],
                }
            )
        return out

    def encode(self, sequences: list[list[int]], *, grad: bool) -> torch.Tensor:
        outs = []
        for chunk in tc.chunk_by_tokens(range(len(sequences)), [len(s) for s in sequences], self.micro_batch_tokens):
            ids, mask = tc.padded_batch([sequences[i] for i in chunk], self.pad_id, self.device)
            with torch.set_grad_enabled(grad), tc.autocast(self.device):
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
                if self.pooling == "cls":
                    pooled = hidden[:, 0]
                elif self.pooling == "last_token":
                    pooled = tc.last_token_pool(hidden, mask)
                else:
                    m = mask[..., None].float()
                    pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)
                outs.append(F.normalize(pooled, dim=-1))
        return torch.cat(outs)

    def backward(self, pairs: list[dict[str, Any]], *, temp: float | None = None) -> dict[str, float]:
        temperature = self.temp if temp is None else temp
        doc_ids = [p["positive"] for p in pairs] + [n for p in pairs for n in p["negatives"]]
        if len({tuple(ids) for ids in doc_ids}) < 2:
            raise RecipeDataError("All documents tokenize identically after prefixing and truncation. Add a distinct negative or shorten the documents.")
        q = self.encode([p["query"] for p in pairs], grad=True)
        d = self.encode(doc_ids, grad=True)
        same = torch.tensor(
            [[doc == p["positive"] for doc in doc_ids] for p in pairs], dtype=torch.bool, device=self.device
        )
        positives = list(range(len(pairs)))
        if self.matryoshka_dims:
            full_dim = q.shape[-1]
            dims = list(self.matryoshka_dims)
            if full_dim not in dims:
                dims.append(full_dim)
            dim_losses = [
                info_nce(F.normalize(q[:, :dim], dim=-1), F.normalize(d[:, :dim], dim=-1), positives, same, temperature).mean()
                for dim in dims
            ]
            loss = torch.stack(dim_losses).mean()
        else:
            loss = info_nce(q, d, positives, same, temperature).mean()
        if not torch.isfinite(loss):
            raise RecipeDataError("Non-finite InfoNCE loss.")
        loss.backward()
        self.temp = temperature
        return {"loss": float(loss.detach())}

    def export(self, directory: Path, params: dict[str, Any] | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        state = None if params is None else {**self.model.state_dict(), **params}
        self.model.save_pretrained(str(directory), safe_serialization=True, **({} if state is None else {"state_dict": state}))
        self.tokenizer.save_pretrained(str(directory))
        dim = int(self.model.config.hidden_size)
        embedding_meta: dict[str, Any] = {
            "format": self.artifact_format,
            "format_version": FORMAT_VERSIONS[self.artifact_format],
            "pooling": self.pooling,
            "normalize": True,
            "dimensions": dim,
            "max_seq_length": self.max_len,
            "temp": self.temp,
            **describe_model(self.resolved),
        }
        if self.matryoshka_dims:
            embedding_meta["matryoshka_dims"] = list(self.matryoshka_dims)
        if self.query_prefix:
            embedding_meta["query_prefix"] = self.query_prefix
        if self.doc_prefix:
            embedding_meta["doc_prefix"] = self.doc_prefix
        (directory / "grad_embedding.json").write_text(json.dumps(embedding_meta, indent=2, sort_keys=True))
        do_lower_case = _tokenizer_do_lower_case(self.tokenizer)
        (directory / "sentence_bert_config.json").write_text(
            json.dumps({"max_seq_length": self.max_len, "do_lower_case": do_lower_case}, indent=2)
        )
        (directory / "modules.json").write_text(
            json.dumps(
                [
                    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                    {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
                    {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
                ],
                indent=2,
            )
        )
        (directory / "1_Pooling").mkdir(exist_ok=True)
        (directory / "1_Pooling" / "config.json").write_text(
            json.dumps(
                {
                    "word_embedding_dimension": dim,
                    "pooling_mode_cls_token": self.pooling == "cls",
                    "pooling_mode_mean_tokens": self.pooling == "mean",
                    "pooling_mode_max_tokens": False,
                    "pooling_mode_mean_sqrt_len_tokens": False,
                    "pooling_mode_lasttoken": self.pooling == "last_token",
                },
                indent=2,
            )
        )
        (directory / "2_Normalize").mkdir(exist_ok=True)
        (directory / "2_Normalize" / ".keep").write_text("")

    def manifest(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            **describe_model(self.resolved),
            "template_revision": self.resolved.template_revision,
            "adapter": {"kind": "encoder_full"},
            "pooling": self.pooling,
            "normalize": True,
            "dimensions": int(self.model.config.hidden_size),
            "max_seq_length": self.max_len,
            "loss": {"kind": "infonce", "temp": self.temp},
            "versions": tc.library_versions(),
            "deployable": True,
        }
        if self.matryoshka_dims:
            out["matryoshka_dims"] = list(self.matryoshka_dims)
        if self.query_prefix:
            out["query_prefix"] = self.query_prefix
        if self.doc_prefix:
            out["doc_prefix"] = self.doc_prefix
        return out

class EmbeddingTask(EncoderEngine):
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
        self.train = self._pairs(train)
        pairs = self._pairs(held_out)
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
        stats = super().train_step(indices, lr)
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
