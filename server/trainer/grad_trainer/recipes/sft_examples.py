"""SFT examples, validation metrics and reports shared by training engines."""
from __future__ import annotations

from typing import Any

from ..errors import RecipeDataError
from ..multimodal import MediaItem, MediaTruncationError
from ..templates import TokenizedExample
from ..telemetry import setup_step
from ..trainer import EvalResult
from .data import record_id, record_messages
from .token_store import TokenStore


# Chats per tokenizer call: large enough to keep every core busy, small enough that the
# batch's Python token lists stay a few MB.
ENCODE_BATCH = 256


def _empty_stats() -> dict[str, int]:
    return {
        "skipped_no_messages": 0,
        "skipped_no_trained_tokens": 0,
        "skipped_truncated": 0,
        "skipped_media_truncated": 0,
        "truncated": 0,
    }


class SFTExamples:
    """Common record encoding, reduction-aware evaluation and reporting."""

    kind = "sft"
    metric_name = "eval_loss"
    metric_mode = "min"

    def prepare_examples(self, train, held_out) -> None:
        self.stats = _empty_stats()
        self.train_stats = _empty_stats()
        self.eval_stats = _empty_stats()
        self.observed_modalities: set[str] = {"text"}
        with setup_step("tokenize"):
            self.train_examples, self.train_media = self._encode(train, self.train_stats)
            if not self.train_examples:
                raise RecipeDataError(self._no_training_records_error(len(train)))
            self.eval_examples, self.eval_media = self._encode(held_out, self.eval_stats)
        for key, value in self.train_stats.items():
            self.stats[key] = value + self.eval_stats[key]
        self.artifact_format = "peft_lora"

    def _no_training_records_error(self, total: int) -> str:
        stats = self.train_stats
        missing_turns = stats["skipped_no_trained_tokens"] - stats["skipped_truncated"]
        records = "record" if total == 1 else "records"
        message = (
            "SFT needs at least one training record with a trained assistant turn. "
            f"Training split tokenization ({total} {records}, max_seq_len {self.max_len}): "
            "0 usable; "
            f"skipped {stats['skipped_no_messages']} with no prompt/answer, "
            f"{missing_turns} with no trained assistant turn (missing turns), "
            f"{stats['skipped_truncated']} with all trained tokens past the sequence limit "
            "(possible truncation), "
            f"{stats['skipped_media_truncated']} multimodal records whose media exceeded the limit; "
            f"{stats['truncated']} of {total} records were longer than {self.max_len} tokens and truncated. "
            "Recovery: include a prompt and an assistant answer (assistant turn, completion or "
            f"expected_output) in training records, check train_on='{self.spec.train_on}', and for "
            f"truncated records raise max_seq_len (recipe.max_seq_len) above {self.max_len}, up to "
            "the model's context limit, or shorten the conversations so the assistant answer fits."
        )
        if total == 0:
            message += " The training split is empty; lower split.eval_fraction or add training records."
        return message

    def close(self):
        self.train_examples.close()
        self.eval_examples.close()

    def _encode(
        self, records: list[dict[str, Any]], stats: dict[str, int]
    ) -> tuple[TokenStore, list[tuple[MediaItem, ...]]]:
        out = TokenStore()
        media_out: list[tuple[MediaItem, ...]] = []
        text_batch = []
        characters = 0

        def accept(tok: TokenizedExample, media: tuple[MediaItem, ...]) -> bool:
            stats["truncated"] += int(tok.truncated)
            if not tok.trained[1:].any():
                stats["skipped_no_trained_tokens"] += 1
                if tok.truncated and tok.trained_before_truncation > 0:
                    stats["skipped_truncated"] += 1
                return False
            out.append((tok.input_ids, tok.trained))
            media_out.append(media)
            return True

        def flush_text() -> None:
            nonlocal characters
            characters = 0
            if not text_batch:
                return
            for tok in self.tokenize_batch(text_batch, self.max_len):
                accept(tok, ())
            text_batch.clear()

        for index, rec in enumerate(records):
            messages = record_messages(rec)
            if not messages:
                stats["skipped_no_messages"] += 1
            else:
                chat = self.render(messages, record_id(rec, index), tools=rec.get("tools"))
                if chat.media:
                    flush_text()
                    try:
                        tok = self.encode_media(chat)
                    except MediaTruncationError:
                        stats["skipped_media_truncated"] += 1
                        continue
                    if accept(tok, tok.media):
                        for m in tok.media:
                            self.observed_modalities.add(m.kind)
                else:
                    text_batch.append(chat)
                    characters += sum(len(s.text) for s in chat.segments)
            if len(text_batch) == ENCODE_BATCH or characters >= 1 << 20:
                flush_text()
        flush_text()
        return out, media_out

    def num_train_items(self) -> int:
        return len(self.train_examples)

    def item_tokens(self, index: int) -> int:
        return self.train_examples.tokens(index)

    def evaluate(self) -> EvalResult | None:
        if not self.eval_examples:
            return None
        loss_sum = 0.0
        acc_weighted = 0.0
        total = 0
        # Evaluate in chunks of the training batch size; weight chunks so the result is the
        # same per-example (or per-token) mean over the whole eval set.
        chunk = self.spec.batch_size
        for start in range(0, len(self.eval_examples), chunk):
            part = self.eval_examples[start : start + chunk]
            part_media = self.eval_media[start : start + chunk]
            loss, acc, trained = self.evaluate_batch(part, part_media)
            weight = len(part) if self.spec.reduction == "per_example" else trained
            loss_sum += loss * weight
            acc_weighted += acc * trained
            total += trained
        denom = len(self.eval_examples) if self.spec.reduction == "per_example" else total
        return EvalResult(
            score=loss_sum / denom,
            metrics={"eval_token_accuracy": acc_weighted / max(total, 1)},
        )

    def final_report(self) -> dict[str, Any]:
        result = self.evaluate()
        total = sum(self.item_tokens(i) for i in range(self.num_train_items()))
        trained = sum(int(e[1][1:].sum()) for e in self.train_examples)
        report: dict[str, Any] = {
            "eval_loss": None if result is None else result.score,
            "eval_token_accuracy": None if result is None else result.metrics["eval_token_accuracy"],
            "train_examples": len(self.train_examples),
            "eval_examples": len(self.eval_examples),
            "trained_token_fraction": trained / total if total else 0.0,
            **self.stats,
            "warnings": [],
        }
        if result is None:
            report["warnings"].append("No held-out examples: eval_loss is null.")
        if self.stats["skipped_no_messages"]:
            report["warnings"].append(
                f"{self.stats['skipped_no_messages']} records had no prompt and answer to train on and were skipped."
            )
        if self.stats["skipped_no_trained_tokens"]:
            message = (
                f"{self.stats['skipped_no_trained_tokens']} records had no trained tokens left "
                f"(train_on='{self.spec.train_on}', max_seq_len {self.max_len}) and were skipped."
            )
            if self.stats["skipped_truncated"]:
                message += (
                    f" {self.stats['skipped_truncated']} of them had all trained tokens past "
                    f"max_seq_len {self.max_len} (possible truncation)."
                )
            report["warnings"].append(message)
        if self.stats["skipped_media_truncated"]:
            report["warnings"].append(
                f"{self.stats['skipped_media_truncated']} multimodal records exceeded max_seq_len {self.max_len} "
                "and could not be truncated without splitting media tokens, so they were skipped."
            )
        if self.stats["truncated"]:
            report["warnings"].append(
                f"{self.stats['truncated']} records were longer than {self.max_len} tokens and were truncated."
            )
        return report
