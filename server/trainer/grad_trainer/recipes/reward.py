"""RewardModelRecipe: a scalar reward head on an LLM backbone (LoRA or frozen).

The input is the whole conversation (prompt plus the answer to score) rendered with the
pinned chat template, without a generation header; the feature is the final hidden state of
its last token, and ``reward_head.safetensors`` holds one float32 linear layer
(``weight [1, hidden_size]``, ``bias [1]``) that maps it to the raw reward ``r``. The score a
caller sees is ``sigmoid(r)``.

Objectives, from the records:

- pairwise (Bradley-Terry) on preference pairs, in the same formats as DPO: ``{"prompt",
  "chosen", "rejected"}`` (or the implicit-prompt ``trl`` form) and ``grad.trajectory/1``
  records sharing a ``group_id`` with ``role: chosen | rejected``. Loss
  ``-log sigmoid(r_chosen - r_rejected)``.
- pointwise, when ``recipe_params.rubric`` names a score: records ending in an assistant turn
  with ``scores[rubric]`` in ``[0, 1]`` train ``BCEWithLogits(r, score)``.

Both can be mixed in one run. Pairs stay on one side of the split (``by_group``). The
selection metric is held-out pair accuracy (``preference_accuracy``), or ``eval_loss`` when
there are no held-out pairs. The artifact is a ``reward_bundle``: the PEFT adapter (LoRA runs),
the head and ``reward_config.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..artifact_formats import FORMAT_VERSIONS
from ..backends.torch_common import chunk_by_tokens
from ..config import TrainSpec
from ..errors import RecipeConfigError, RecipeDataError
from ..multimodal import (
    MediaItem,
    MediaTruncationError,
    _media_special_token_ids,
    group_mm_rows,
    tokenize_multimodal,
)
from ..trainer import EvalResult
from .base import RecipeRunner
from .classifier import PooledLMTask
from .data import TRAJECTORY_SCHEMA, extract_pairs, record_id, scored_messages

def split_pointwise(records: list[dict[str, Any]], score: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(records for pairs, records scored pointwise under ``score``)."""
    if score is None:
        return records, []
    pairs, points = [], []
    for rec in records:
        is_pair = rec.get("chosen") is not None or (rec.get("schema") == TRAJECTORY_SCHEMA and rec.get("role") in ("chosen", "rejected"))
        value = (rec.get("scores") or {}).get(score)
        (points if value is not None and not is_pair else pairs).append(rec)
    return pairs, points


class RewardTask(PooledLMTask):
    kind = "reward"
    artifact_format = "reward_bundle"
    head_file = "reward_head.safetensors"

    def __init__(self, spec: TrainSpec, train: list[dict[str, Any]], held_out: list[dict[str, Any]], workdir: Path) -> None:
        super().__init__(spec, workdir)
        score = spec.params.get("rubric")
        if score is not None and (not isinstance(score, str) or not score):
            raise RecipeConfigError("RewardModelRecipe rubric must be the name of a score on your records.")
        self.score_name: str | None = score
        self.dropped = 0
        self.truncated = 0
        self.skipped_media_truncated = 0
        self.observed_modalities: set[str] = {"text"}
        self.train = self._encode(train)
        self.held_out = self._encode(held_out)
        if not self.train:
            raise RecipeDataError(
                "RewardModelRecipe needs preference pairs ({prompt, chosen, rejected} or grad.trajectory/1 groups)"
                + (f" or answers with a '{score}' score in [0, 1]." if score else "; pass rubric= to also train on scored answers.")
            )
        if self.dropped:
            self.warnings.append(f"{self.dropped} records were not usable as pairs or scored answers and were dropped.")
        has_pairs = any(it["kind"] == "pair" for it in self.held_out)
        self.metric_name = "preference_accuracy" if has_pairs else "eval_loss"
        self.metric_mode = "max" if has_pairs else "min"
        self.build_backbone(torch.nn.Linear(self.hidden_size, 1))

    # -- encoding -----------------------------------------------------------------------------
    def _encode_conversation(
        self, messages: list[dict[str, Any]], rid: str
    ) -> tuple[list[int], tuple[MediaItem, ...], bool]:
        rendered = self.render(messages, rid, train_on="all_assistant")
        if rendered.media:
            tok = tokenize_multimodal(rendered, self.processor, self.tokenizer, max_len=None)
            ids = tok.input_ids
            truncated = False
            if len(ids) > self.max_len:
                mm_ids = _media_special_token_ids(self.processor)
                if mm_ids and np.isin(ids[: -self.max_len], list(mm_ids)).any():
                    raise MediaTruncationError(
                        f"Record '{rid}' exceeds max_seq_len ({self.max_len}) and cannot be left-truncated without splitting media tokens."
                    )
                truncated = True
                ids = ids[-self.max_len :]
            return ids.tolist(), tok.media, truncated
        ids_list = self.tokenize(rendered, None).input_ids.tolist()
        truncated = False
        if len(ids_list) > self.max_len:
            truncated = True
            ids_list = ids_list[-self.max_len :]  # the pooled last token must survive
        return ids_list, (), truncated

    def _ids(self, messages: list[dict[str, Any]], rid: str) -> list[int]:
        ids, _ = self._ids_with_media(messages, rid)
        return ids

    def _ids_with_media(self, messages: list[dict[str, Any]], rid: str) -> tuple[list[int], tuple[MediaItem, ...]]:
        ids, media, truncated = self._encode_conversation(messages, rid)
        self.truncated += int(truncated)
        for m in media:
            self.observed_modalities.add(m.kind)
        return ids, media

    def _encode(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pair_records, point_records = split_pointwise(records, self.score_name)
        pairs, dropped = extract_pairs(pair_records)
        self.dropped += dropped
        items: list[dict[str, Any]] = []
        for p, c, r, rid in pairs:
            try:
                c_ids, c_media, c_trunc = self._encode_conversation(p + c, rid)
                r_ids, r_media, r_trunc = self._encode_conversation(p + r, rid)
            except MediaTruncationError:
                self.skipped_media_truncated += 1
                self.dropped += 1
                continue
            self.truncated += int(c_trunc) + int(r_trunc)
            for m in (*c_media, *r_media):
                self.observed_modalities.add(m.kind)
            items.append(
                {
                    "kind": "pair",
                    "chosen": c_ids,
                    "chosen_media": c_media,
                    "rejected": r_ids,
                    "rejected_media": r_media,
                }
            )
        for index, rec in enumerate(point_records):
            messages = scored_messages(rec)
            value = rec["scores"][self.score_name]
            if not messages or messages[-1].get("role") != "assistant":
                self.dropped += 1
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                raise RecipeDataError(f"Record '{record_id(rec, index)}': score '{self.score_name}' must be in [0, 1].")
            try:
                ids, media, trunc = self._encode_conversation(messages, record_id(rec, index))
            except MediaTruncationError:
                self.skipped_media_truncated += 1
                self.dropped += 1
                continue
            self.truncated += int(trunc)
            for m in media:
                self.observed_modalities.add(m.kind)
            items.append({"kind": "point", "ids": ids, "media": media, "score": float(value)})
        return items

    @staticmethod
    def _sequences(item: dict[str, Any]) -> list[list[int]]:
        return [item["chosen"], item["rejected"]] if item["kind"] == "pair" else [item["ids"]]

    @staticmethod
    def _item_media(item: dict[str, Any]) -> list[tuple[MediaItem, ...]]:
        return (
            [item.get("chosen_media", ()), item.get("rejected_media", ())]
            if item["kind"] == "pair"
            else [item.get("media", ())]
        )

    # -- loss -----------------------------------------------------------------------------------
    def _rewards(self, items: list[dict[str, Any]], *, grad: bool) -> torch.Tensor:
        sequences = [s for it in items for s in self._sequences(it)]
        media = [m for it in items for m in self._item_media(it)]
        return self.heads(self.pooled(sequences, grad=grad, media=media))[:, 0]

    def _losses(self, items: list[dict[str, Any]], rewards: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, float]]]:
        losses, rows, cursor = [], [], 0
        for item in items:
            if item["kind"] == "pair":
                margin = rewards[cursor] - rewards[cursor + 1]
                losses.append(-F.logsigmoid(margin))
                rows.append({"kind": 0.0, "margin": float(margin.detach())})
                cursor += 2
            else:
                r = rewards[cursor]
                target = torch.tensor(item["score"], device=r.device)
                losses.append(F.binary_cross_entropy_with_logits(r, target))
                rows.append({"kind": 1.0, "error": (float(torch.sigmoid(r.detach())) - item["score"]) ** 2})
                cursor += 1
        return torch.stack(losses), rows

    def _chunks(self, indices: list[int], items: list[dict[str, Any]]) -> list[list[int]]:
        lengths = [max(len(s) for s in self._sequences(it)) for it in items]
        budget = max(1, self.micro_batch_tokens // 2)
        if not any(any(self._item_media(items[i])) for i in indices):
            return chunk_by_tokens(indices, lengths, budget)
        media_counts = [
            (
                sum(1 for seq_m in self._item_media(it) for m in seq_m if m.kind == "image"),
                sum(1 for seq_m in self._item_media(it) for m in seq_m if m.kind == "audio"),
            )
            for it in items
        ]
        groups = group_mm_rows([[i] for i in indices], lengths, media_counts, budget)
        return [[row[0] for row in grp] for grp in groups]

    def num_train_items(self) -> int:
        return len(self.train)

    def item_tokens(self, index: int) -> int:
        return sum(len(s) for s in self._sequences(self.train[index]))

    def accumulate(self, indices: list[int]) -> dict[str, float]:
        total = 0.0
        margins: list[float] = []
        for chunk in self._chunks(indices, self.train):
            items = [self.train[i] for i in chunk]
            losses, rows = self._losses(items, self._rewards(items, grad=True))
            loss = losses.sum() / len(indices)
            loss.backward()
            total += float(loss.detach())
            margins += [r["margin"] for r in rows if r["kind"] == 0.0]
        stats = {"loss": total}
        if margins:
            stats["reward_margin"] = sum(margins) / len(margins)
            stats["reward_accuracy"] = sum(m > 0 for m in margins) / len(margins)
        return stats

    def _held_out(self) -> dict[str, Any]:
        loss = 0.0
        rows: list[dict[str, float]] = []
        with torch.no_grad():
            for chunk in self._chunks(list(range(len(self.held_out))), self.held_out):
                items = [self.held_out[i] for i in chunk]
                losses, part = self._losses(items, self._rewards(items, grad=False))
                loss += float(losses.sum())
                rows += part
        margins = [r["margin"] for r in rows if r["kind"] == 0.0]
        errors = [r["error"] for r in rows if r["kind"] == 1.0]
        return {
            "eval_loss": loss / len(rows),
            "preference_accuracy": sum(m > 0 for m in margins) / len(margins) if margins else None,
            "reward_margin": sum(margins) / len(margins) if margins else None,
            "pointwise_brier": sum(errors) / len(errors) if errors else None,
        }

    def evaluate(self) -> EvalResult | None:
        if not self.held_out:
            return None
        metrics = self._held_out()
        return EvalResult(score=metrics.pop(self.metric_name), metrics=metrics)

    # -- export -----------------------------------------------------------------------------------
    def reward_config(self) -> dict[str, Any]:
        objectives = sorted({"pairwise" if it["kind"] == "pair" else "pointwise" for it in self.train})
        return {
            "format": self.artifact_format,
            "format_version": FORMAT_VERSIONS[self.artifact_format],
            **self.backbone_manifest(),
            # The input is the whole conversation, answer included: no generation header.
            "chat_template_kwargs": {
                "add_generation_prompt": False,
                "enable_thinking": True,
                **({"reasoning_effort": self.spec.reasoning_effort} if self.spec.reasoning_effort is not None else {}),
            },
            "input_format": "chat template over the whole conversation (prompt + the answer to score)",
            "head_file": self.head_file,
            "score": "sigmoid",
            "objectives": objectives,
            "score_name": self.score_name,
            "modalities": [m for m in ("text", "image", "audio") if m in self.observed_modalities],
        }

    def export(self, directory: Path, params: dict[str, Any] | None = None) -> None:
        self.export_backbone(directory, params)
        (directory / "reward_config.json").write_text(json.dumps(self.reward_config(), indent=2, sort_keys=True))

    def manifest(self) -> dict[str, Any]:
        objectives = self.reward_config()["objectives"]
        return {
            **self.backbone_manifest(),
            "objectives": objectives,
            "score_name": self.score_name,
            "modalities": [m for m in ("text", "image", "audio") if m in self.observed_modalities],
        }

    def final_report(self) -> dict[str, Any]:
        metrics = self._held_out() if self.held_out else {}
        warnings = []
        if not self.held_out:
            warnings.append("No held-out pairs or scored answers: eval metrics are null.")
        elif metrics.get("preference_accuracy") is None:
            warnings.append("No held-out pairs: preference_accuracy is null; selected by eval_loss.")
        if self.skipped_media_truncated:
            warnings.append(
                f"{self.skipped_media_truncated} multimodal records exceeded max_seq_len {self.max_len} "
                "and could not be truncated without splitting media tokens, so they were skipped."
            )
        count = lambda kind, items: sum(it["kind"] == kind for it in items)  # noqa: E731
        return {
            "preference_accuracy": metrics.get("preference_accuracy"),
            "reward_margin": metrics.get("reward_margin"),
            "eval_loss": metrics.get("eval_loss"),
            "pointwise_brier": metrics.get("pointwise_brier"),
            "train_pairs": count("pair", self.train),
            "eval_pairs": count("pair", self.held_out),
            "train_points": count("point", self.train),
            "eval_points": count("point", self.held_out),
            "dropped_records": self.dropped,
            "skipped_media_truncated": self.skipped_media_truncated,
            "truncated": self.truncated,
            "warnings": warnings,
        }


class RewardRunner(RecipeRunner):
    kind = "reward"

    def split_strategy(self, spec: TrainSpec) -> str:
        # Keep both sides of a pair together: by_group falls back to session_id, then id.
        return "by_group" if spec.split.strategy == "by_session" else spec.split.strategy

    def build_task(self, spec, train, held_out, workdir, base):  # type: ignore[no-untyped-def]
        return RewardTask(spec, train, held_out, workdir)
