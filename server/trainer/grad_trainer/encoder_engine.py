"""Encoder model operations shared by interactive training and managed recipes."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .artifact_formats import FORMAT_VERSIONS
from .backends import torch_common as tc
from .backends.torch_task import TorchEngine
from .config import TrainSpec
from .errors import RecipeConfigError, RecipeDataError
from .models import describe_model
from .runner_types import BaseArtifact

POOLING = ("mean", "cls", "last_token")
MIN_INFONCE_TEMP = 1e-6
# Bound the activation footprint of a full BGE-base backward on the smallest supported GPU.
MAX_BACKWARD_TOKENS = 1024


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


class EncoderEngine(TorchEngine):
    kind = "embedding"
    artifact_format = "encoder_safetensors"

    def __init__(
        self,
        spec: TrainSpec,
        workdir: Path,
        base: BaseArtifact | None = None,
    ) -> None:
        super().__init__(spec, workdir)
        if spec.adapter.get("kind", "encoder_full") != "encoder_full":
            raise RecipeConfigError("Encoder training updates all encoder weights (adapter kind 'encoder_full').")
        params = spec.params
        loss = params.get("loss") if isinstance(params.get("loss"), dict) else {}
        self.temp = float(loss.get("temp", params.get("temp", 0.05)))
        if not math.isfinite(self.temp) or self.temp <= 0:
            raise RecipeConfigError("InfoNCE temp must be finite and positive.")
        # Queued and resumed runs reuse their saved plan without going through admission.
        if self.temp < MIN_INFONCE_TEMP:
            self.warnings.append(
                f"Raised the saved InfoNCE temperature from {self.temp} to {MIN_INFONCE_TEMP} to avoid gradient overflow."
            )
            self.temp = MIN_INFONCE_TEMP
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

    def tokenize(self, text: str) -> list[int]:
        return list(self.tokenizer(text, truncation=True, max_length=self.max_len)["input_ids"])

    def prepare_pairs(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
                    "query": self.tokenize(f"{self.query_prefix}{query}"),
                    "positive_text": positive,
                    "positive": self.tokenize(f"{self.doc_prefix}{positive}"),
                    "negative_texts": negatives,
                    "negatives": [self.tokenize(f"{self.doc_prefix}{n}") for n in negatives],
                }
            )
        return out

    def _encode_chunk(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with tc.autocast(self.device):
            hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            if self.pooling == "cls":
                pooled = hidden[:, 0]
            elif self.pooling == "last_token":
                pooled = tc.last_token_pool(hidden, mask)
            else:
                m = mask[..., None].float()
                pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)
            return F.normalize(pooled, dim=-1)

    def encode(self, sequences: list[list[int]], *, grad: bool) -> torch.Tensor:
        budget = min(self.micro_batch_tokens, MAX_BACKWARD_TOKENS) if grad else self.micro_batch_tokens
        outs = []
        with torch.set_grad_enabled(grad):
            for chunk in tc.chunk_by_tokens(range(len(sequences)), [len(s) for s in sequences], budget):
                ids, mask = tc.padded_batch([sequences[i] for i in chunk], self.pad_id, self.device)
                # InfoNCE needs all vectors at once. Recompute each chunk with its original
                # dropout mask during backward instead of retaining every layer's activations.
                if grad:
                    outs.append(checkpoint(self._encode_chunk, ids, mask, use_reentrant=False))
                else:
                    outs.append(self._encode_chunk(ids, mask))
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
