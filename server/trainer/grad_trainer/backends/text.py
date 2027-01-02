"""Tokenizer, chat encoding independent of the tensor engine."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..errors import RecipeDataError
from ..models import ResolvedModel
from ..templates import RenderedChat, TokenizedExample, render_chat, tokenize_rendered, tokenize_rendered_batch


def load_tokenizer(resolved: ResolvedModel) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(resolved.path), trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


class ChatEncoding:
    """Render the same conversation and supervision mask on every training backend."""

    # -- encoding ---------------------------------------------------------------------------
    def render(self, messages: Sequence[dict[str, Any]], record_id: str, **kwargs: Any) -> RenderedChat:
        options: dict[str, Any] = {
            "record_id": record_id,
            "train_on": self.spec.train_on,
            "thinking": self.spec.thinking,
            "preserve_thinking": self.spec.preserve_thinking,
            "reasoning_effort": self.spec.reasoning_effort,
            "template_revision": self._template,
        }
        options.update(kwargs)
        return render_chat(messages, **options)

    def tokenize(self, rendered: RenderedChat, max_len: int | None) -> TokenizedExample:
        return tokenize_rendered(rendered, self.tokenizer, max_len=max_len)

    def tokenize_batch(self, rendered: Sequence[RenderedChat], max_len: int | None) -> list[TokenizedExample]:
        return tokenize_rendered_batch(rendered, self.tokenizer, max_len=max_len)

    def encode_prompt(self, messages: Sequence[dict[str, Any]], record_id: str, max_len: int) -> np.ndarray:
        """Prompt tokens (int32) ending with the assistant generation header (for classifiers)."""
        if not messages:
            raise RecipeDataError(f"Record '{record_id}' has no prompt messages.")
        rendered = self.render(messages, record_id, add_generation_prompt=True, train_on="last")
        ids = self.tokenize(rendered, None).input_ids
        # Keep the end of long prompts: the generation header carries the pooled state.
        return ids[-max_len:].copy() if len(ids) > max_len else ids

    def generation_ids(self, messages: Sequence[dict[str, Any]], record_id: str) -> list[int]:
        """``messages`` and the assistant generation header, thinking as the run's ``thinking``
        (what a teacher or the student generates from)."""
        rendered = self.render(
            messages, record_id, add_generation_prompt=True, enable_thinking=self.spec.thinking != "off"
        )
        return self.tokenize(rendered, None).input_ids.tolist()
