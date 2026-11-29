"""Sampling backends for ``LoraEngine``: HF ``generate`` and colocated vLLM."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence

import torch

from .backends import torch_common as tc

if TYPE_CHECKING:
    from .engine import LoraEngine

Abort = Callable[[], bool] | None


@dataclass(frozen=True)
class SampleItem:
    prompt_tokens: list[int]
    num_samples: int
    max_tokens: int
    temperature: float
    top_p: float
    stop_ids: list[int]
    stop_strings: list[str]
    seed: int | None


class Sampler(Protocol):
    def sample_many(
        self,
        items: Sequence[SampleItem],
        *,
        weights: str,
        abort: Abort = None,
    ) -> list[list[dict[str, Any]]]: ...

    def on_train_start(self) -> None: ...

    def drop_snapshots(self, keep: set[int]) -> None: ...

    def close(self) -> None: ...


class _SampledLogprobs:
    """A logits processor that applies ``temperature`` and top-p itself (transformers' own
    warpers, so the numbers are theirs) and keeps the log-prob of each sampled token under
    that processed distribution: what ``generate`` samples from (its warpers stay off). Custom
    processors get the logits before transformers' warpers, and the token sampled from step
    t is the last of ``input_ids`` at step t + 1. It holds one step's ``[rows, vocab]``;
    ``output_logits``/``output_scores`` keep every step's for the whole call (Qwen3: 608 KB a
    generated token, four times its KV cache at 8B), so a KV-budget batch ran out of GPU
    memory. ``temperature`` 0 (greedy) applies nothing: the plain log-probs."""

    def __init__(self, temperature: float = 1.0, top_p: float = 1.0) -> None:
        from transformers import TemperatureLogitsWarper, TopPLogitsWarper

        self.warpers: list[Any] = []
        if temperature > 0 and temperature != 1.0:
            self.warpers.append(TemperatureLogitsWarper(temperature))
        if temperature > 0 and top_p < 1.0:
            self.warpers.append(TopPLogitsWarper(top_p))
        self.last: torch.Tensor | None = None
        self.steps: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.last is not None:
            self.steps.append(self.last.gather(-1, input_ids[:, -1:]).squeeze(-1))
        for warper in self.warpers:
            scores = warper(input_ids, scores)
        self.last = torch.log_softmax(scores.float(), dim=-1)
        return scores

    def finish(self, new: torch.Tensor) -> torch.Tensor:
        """``[rows, steps]`` log-probs of ``new`` (the generated tokens)."""
        if self.last is not None:
            self.steps.append(self.last.gather(-1, new[:, len(self.steps) : len(self.steps) + 1]).squeeze(-1))
            self.last = None
        return torch.stack(self.steps, dim=1) if self.steps else new.new_zeros((new.shape[0], 0), dtype=torch.float32)


class HFSampler:
    """In-process Hugging Face ``generate`` sampler using ``LoraEngine``'s live model."""

    def __init__(self, engine: LoraEngine) -> None:
        self.engine = engine

    def sample_many(
        self,
        items: Sequence[SampleItem],
        *,
        weights: str,
        abort: Abort = None,
    ) -> list[list[dict[str, Any]]]:
        from transformers import GenerationConfig, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
        from transformers.generation.stopping_criteria import StopStringCriteria

        from .engine import OpAborted

        e = self.engine
        if not items:
            with e._weights(weights):
                return []

        groups: dict[tuple[Any, ...], list[int]] = {}
        for idx, item in enumerate(items):
            key = (
                item.max_tokens,
                item.temperature,
                item.top_p,
                tuple(item.stop_ids),
                tuple(item.stop_strings),
                item.seed,
            )
            groups.setdefault(key, []).append(idx)

        results: list[list[dict[str, Any]]] = [[] for _ in items]
        any_unseeded = any(item.seed is None for item in items)
        rng = tc.rng_state() if any_unseeded else None
        try:
            with e._weights(weights):
                for (max_tokens, temperature, top_p, stop_id_tuple, stop_str_tuple, seed), indices in groups.items():
                    if max_tokens == 0:
                        if abort is not None and abort():
                            raise OpAborted()
                        for idx in indices:
                            results[idx] = [
                                {"tokens": [], "text": "", "logprobs": [], "finish_reason": "length"}
                                for _ in range(items[idx].num_samples)
                            ]
                        continue

                    stop_ids = torch.tensor(list(stop_id_tuple), dtype=torch.long, device=e.device)
                    strings = [s for s in stop_str_tuple if s]
                    stop_strings = StopStringCriteria(e.tokenizer, strings) if strings else None

                    class _Stops(StoppingCriteria):
                        """Ends a row at its first stop token or string and records where: transformers
                        sees no EOS, so it neither pads rows nor stops on the checkpoint's own EOS."""

                        def __init__(self, width: int) -> None:
                            self.width = width
                            self.ends: dict[int, int] = {}

                        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                            if abort is not None and abort():
                                raise OpAborted()
                            done = torch.isin(input_ids[:, -1], stop_ids)
                            if stop_strings is not None:
                                done = done | stop_strings(input_ids[:, self.width :], scores).to(done.device)
                            for r in done.nonzero().flatten().tolist():
                                self.ends.setdefault(r, input_ids.shape[1] - self.width)
                            return done

                    flat = [list(items[idx].prompt_tokens) for idx in indices for _ in range(items[idx].num_samples)]
                    order = sorted(range(len(flat)), key=lambda i: (-len(flat[i]), i))
                    out: list[dict[str, Any]] = [{} for _ in flat]
                    forked = torch.random.fork_rng(devices=[e.device] if e.device.type == "cuda" else [])
                    with forked if seed is not None else contextlib.nullcontext():
                        if seed is not None:
                            torch.manual_seed(seed)
                        for chunk in tc.chunk_by_tokens(order, [len(p) + max_tokens for p in flat], e.sample_batch_tokens):
                            rows = [flat[i] for i in chunk]
                            stops = _Stops(max(len(p) for p in rows))
                            scorer = _SampledLogprobs(temperature, top_p)
                            # generate's own warpers stay off (temperature 1, top_p 1): the scorer applies
                            # them, so what it records is exactly what generate samples from.
                            config = GenerationConfig(
                                max_new_tokens=max_tokens,
                                do_sample=temperature > 0,
                                temperature=1.0,
                                top_p=1.0,
                                top_k=0,
                                pad_token_id=e.pad_id,
                                use_cache=True,
                                return_dict_in_generate=True,
                            )
                            result, width = tc.generate(
                                e.model,
                                rows,
                                pad_id=e.pad_id,
                                device=e.device,
                                config=config,
                                stopping_criteria=StoppingCriteriaList([stops]),
                                logits_processor=LogitsProcessorList([scorer]),
                            )
                            new = result.sequences[:, width:]
                            logprobs = scorer.finish(new)
                            for r, i in enumerate(chunk):
                                end = stops.ends.get(r, logprobs.shape[1])
                                tokens = new[r, :end].tolist()
                                out[i] = {
                                    "tokens": tokens,
                                    "text": e.tokenizer.decode(tokens, skip_special_tokens=True),
                                    "logprobs": logprobs[r, :end].tolist(),
                                    "finish_reason": "stop" if r in stops.ends else "length",
                                }
                    cursor = 0
                    for idx in indices:
                        count = items[idx].num_samples
                        results[idx] = out[cursor : cursor + count]
                        cursor += count
        except BaseException:
            if rng is not None:
                tc.set_rng_state(rng)
            raise
        return results

    def on_train_start(self) -> None:
        return None

    def drop_snapshots(self, keep: set[int]) -> None:
        return None

    def close(self) -> None:
        return None


def make_sampler(engine: LoraEngine) -> Sampler:
    """Construct the active ``Sampler`` backend for ``engine``."""
    return HFSampler(engine)
