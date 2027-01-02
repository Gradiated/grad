"""GRPO: server-managed verifiable single-turn RL (GRPO, Dr. GRPO, DAPO Clip-Higher, RLOO).

Samples ``group_size`` completions per prompt through ``LoraEngine.sample`` (with ``top_p=1.0``
for exact token-aligned importance-sampling log-probs), scores each completion with a built-in
deterministic validator, computes group-relative advantages, optionally penalizes divergence
from the initial/base policy via Schulman k3 KL (using ``LoraEngine.forward(..., weights="initial")``
with zero second model copy), skips zero-variance groups when ``skip_zero_var=True``, and
updates the LoRA adapter with clipped PPO/GRPO policy gradients and AdamW.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..backends import torch_common as tc
from ..backends.torch_task import TorchTask
from ..config import TrainSpec
from ..engine import AdamW, LoraEngine
from ..errors import RecipeConfigError, RecipeDataError
from ..losses import FIPO, FIPOKL, GRPOKL, PPO, Datum, FIPOConfig
from ..multimodal import _media_special_token_ids, tokenize_multimodal
from ..runner_types import BaseArtifact
from ..telemetry import setup_step
from ..templates import decode_raw
from ..trainer import EvalResult
from ..validators import ANSWER_VALIDATORS, JSON_WHITESPACE, PROMPT_ONLY_VALIDATORS, answer_reference, answer_text, build_validator
from .base import RecipeRunner
from .data import own_messages, prompt_messages, record_id, split_answer

ADVANTAGE_METHODS: tuple[str, ...] = ("group_std", "dr_grpo", "rloo")
ZERO_VAR_EPS = 1e-6
FIPO_METRICS = ("fipo_future_kl_mean", "fipo_influence_weight_mean", "fipo_clip_fraction", "fipo_safety_fraction")


@dataclass(frozen=True)
class GRPOSettings:
    validator: str
    validator_pattern: str | None
    system_prompt: str | None
    group_size: int
    max_tokens: int
    temperature: float
    advantage: str
    kl_coef: float
    clip_low: float
    clip_high: float
    skip_zero_var: bool
    fipo: FIPOConfig | None = None


def _parse_fipo(raw: Any) -> FIPOConfig | None:
    if raw is None or raw is False:
        return None
    if raw is True:
        return FIPOConfig()
    if isinstance(raw, FIPOConfig):
        return raw
    if not isinstance(raw, dict):
        raise RecipeConfigError("GRPO 'fipo' must be a boolean, FIPOConfig or settings object.")
    options = raw.copy()
    enabled = options.pop("enabled", True)
    if not isinstance(enabled, bool):
        raise RecipeConfigError("GRPO 'fipo.enabled' must be a boolean.")
    config = FIPOConfig.from_dict(options)
    return config if enabled else None


def _check_finite(value: Any, name: str, *, low: float | None = None, high: float | None = None, strict_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RecipeConfigError(f"GRPO '{name}' must be a finite number, got {value!r}.")
    v = float(value)
    if low is not None and (v <= low if strict_low else v < low):
        op = ">" if strict_low else ">="
        raise RecipeConfigError(f"GRPO '{name}' must be {op} {low}, got {v!r}.")
    if high is not None and v > high:
        raise RecipeConfigError(f"GRPO '{name}' must be <= {high}, got {v!r}.")
    return v


def _check_int(value: Any, name: str, *, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
        raise RecipeConfigError(f"GRPO '{name}' must be an integer in [{low}, {high}], got {value!r}.")
    return value


def resolve_grpo_settings(params: dict[str, Any]) -> tuple[GRPOSettings, Callable[[str, str | None], float]]:
    """Parse and validate GRPO ``recipe_params`` into typed settings and a deterministic scorer."""
    pattern_raw = params.get("validator_pattern")
    if pattern_raw is not None and not isinstance(pattern_raw, str):
        raise RecipeConfigError("GRPO 'validator_pattern' must be a string.")
    validator, score_fn = build_validator(params.get("validator"), pattern_raw)

    sys_raw = params.get("system_prompt")
    system_prompt: str | None = None
    if sys_raw is not None:
        if not isinstance(sys_raw, str) or not sys_raw.strip():
            raise RecipeConfigError("GRPO 'system_prompt' must be a non-empty string.")
        system_prompt = sys_raw

    group_size = _check_int(params.get("group_size", 8), "group_size", low=2, high=64)
    max_tokens = _check_int(params.get("max_tokens", 1024), "max_tokens", low=1, high=8192)
    temperature = _check_finite(params.get("temperature", 1.0), "temperature", low=0.0, high=2.0, strict_low=True)

    advantage = str(params.get("advantage", "group_std")).strip().lower()
    if advantage not in ADVANTAGE_METHODS:
        raise RecipeConfigError(f"GRPO 'advantage' must be one of {list(ADVANTAGE_METHODS)}, got {advantage!r}.")

    kl_coef = _check_finite(params.get("kl_coef", 0.04), "kl_coef", low=0.0, high=10.0)

    loss = params.get("loss")
    fipo = _parse_fipo(params.get("fipo"))
    loss_clip_low: Any = None
    loss_clip_high: Any = None
    if isinstance(loss, dict):
        loss_kind = str(loss.get("kind", loss.get("type", "grpo"))).lower()
        if loss_kind != "grpo":
            raise RecipeConfigError(f"GRPORecipe trains with loss kind 'grpo', not '{loss_kind}'.")
        loss_clip_low = loss.get("clip_low")
        loss_clip_high = loss.get("clip_high")
        if "fipo" in loss:
            nested = _parse_fipo(loss["fipo"])
            if "fipo" in params and nested != fipo:
                raise RecipeConfigError("Conflicting GRPO 'fipo' and 'loss.fipo' settings.")
            fipo = nested

    raw_low = loss_clip_low if loss_clip_low is not None else params.get("clip_low", 0.2)
    raw_high = loss_clip_high if loss_clip_high is not None else params.get("clip_high", 0.2)
    clip_low = _check_finite(raw_low, "clip_low", low=0.0, high=1.0)
    clip_high = _check_finite(raw_high, "clip_high", low=0.0, high=1.0)

    raw_skip = params.get("skip_zero_var", True)
    if not isinstance(raw_skip, bool):
        raise RecipeConfigError(f"GRPO 'skip_zero_var' must be a boolean, got {raw_skip!r}.")

    settings = GRPOSettings(
        validator=validator,
        validator_pattern=pattern_raw if validator == "regex" else None,
        system_prompt=system_prompt,
        group_size=group_size,
        max_tokens=max_tokens,
        temperature=temperature,
        advantage=advantage,
        kl_coef=kl_coef,
        clip_low=clip_low,
        clip_high=clip_high,
        skip_zero_var=raw_skip,
        fipo=fipo,
    )
    return settings, score_fn


def compute_group_advantages(rewards: Sequence[float], method: str) -> tuple[list[float], float]:
    """Return ``(advantages, reward_std)`` for a rollout group of size >= 2."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    if method == "dr_grpo":
        return [r - mean for r in rewards], std
    if method == "rloo":
        total = sum(rewards)
        return [r - (total - r) / (n - 1) for r in rewards], std
    denom = max(std, ZERO_VAR_EPS)
    return [(r - mean) / denom for r in rewards], std


def extract_reference_text(rec: dict[str, Any]) -> str | None:
    """Verifiable reference string: ``expected_output``, ``answer``, or trailing assistant turn."""
    for key in ("expected_output", "answer"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return str(val)
        if isinstance(val, dict):
            for sub in ("content", "answer", "label"):
                sv = val.get(sub)
                if isinstance(sv, str) and sv.strip():
                    return sv
            if len(val) == 1:
                only = next(iter(val.values()))
                if isinstance(only, str) and only.strip():
                    return only
    _, answer = split_answer(own_messages(rec))
    if answer:
        content = answer[-1].get("content")
        if isinstance(content, list):  # text parts, joined as the planner does
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
        if isinstance(content, str) and content.strip():
            return content
    return None


def _apply_system_prompt(messages: list[dict[str, Any]], system_prompt: str | None) -> list[dict[str, Any]]:
    if system_prompt is None:
        return messages
    if messages and messages[0].get("role") == "system":
        existing = str(messages[0].get("content") or "")
        return [{"role": "system", "content": f"{system_prompt}\n\n{existing}"}] + messages[1:]
    return [{"role": "system", "content": system_prompt}] + messages


def _reasoning_tokens(tokenizer: Any) -> dict[int, str]:
    """Identify reasoning delimiters hidden by the sampler's decode."""
    tags = {}
    for tag in ("<think>", "</think>"):
        ids = tokenizer.encode(tag, add_special_tokens=False)
        if len(ids) == 1 and decode_raw(tokenizer, ids) == tag and not tokenizer.decode(ids, skip_special_tokens=True):
            tags[ids[0]] = tag
    return tags


class GRPOTask(TorchTask):
    kind = "grpo"
    artifact_format = "peft_lora"
    metric_name = "eval_reward"
    metric_mode = "max"

    def __init__(
        self,
        spec: TrainSpec,
        train: list[dict[str, Any]],
        held_out: list[dict[str, Any]],
        workdir: Path,
        base: BaseArtifact | None = None,
    ) -> None:
        super().__init__(spec, workdir)
        self.settings, self.score_fn = resolve_grpo_settings(spec.params)
        self.resolved = self.resolve(spec.model, "causal_lm")
        self._template = self.template_revision(self.resolved)
        self.engine = LoraEngine.load(
            spec.model,
            spec.adapter,
            device=self.device,
            seed=spec.seed,
            adapter_dir=None if base is None else base.directory,
            gradient_checkpointing=tc.use_gradient_checkpointing(spec, self.device),
            micro_batch_tokens=spec.micro_batch_tokens,
            max_seq_len=spec.max_seq_len,
            template_revision=self._template,
            resolved=self.resolved,
            work_dir=workdir / "engine",
        )
        self.tokenizer = self.engine.tokenizer
        try:
            # A completion that generates an image/audio placeholder cannot be scored: the
            # forward pass would look for media that does not exist.
            processor = getattr(self.engine, "processor", None)
            self._media_token_ids = frozenset(_media_special_token_ids(processor)) if processor is not None else frozenset()
            self._tags = _reasoning_tokens(self.tokenizer)
            self._control_cache: dict[int, bool] = {}
        except Exception:
            self.engine.close()
            raise
        self.model, self.lm, self.lora = self.engine.model, self.engine.lm, self.engine.lora
        self.params, self.optimizer = self.engine.params, self.engine.optimizer
        self.micro_batch_tokens = self.engine.micro_batch_tokens
        self.max_len, self.varlen = self.engine.sample_max_len(), self.engine.varlen

        if self.settings.max_tokens >= self.max_len:
            self.engine.close()
            raise RecipeConfigError(
                f"GRPO max_tokens ({self.settings.max_tokens}) must be less than model max_seq_len ({self.max_len})."
            )

        self.skipped_records = 0
        self.truncated = 0
        # Image prompts are never cut: one that does not fit is skipped whole and counted here.
        self.skipped_media_over_context = 0
        # Image prompts that fit at encoding but not a later, smaller sampler context.
        self.rollout_media_skips = 0
        self.observed_modalities: set[str] = {"text"}
        with setup_step("tokenize"):
            self.train_items = self._encode_items(train)
            train_media_skips, train_other_skips = self.skipped_media_over_context, self.skipped_records
            self._train_media_skips = train_media_skips
            self.observed_modalities = {"text"} | {m.kind for it in self.train_items for m in it["media"]}
            self.eval_items = self._encode_items(held_out)
        if not self.train_items:
            self.engine.close()
            if train_media_skips and not train_other_skips:
                raise RecipeDataError(
                    f"All {train_media_skips} usable GRPO training image prompts exceed "
                    f"max_seq_len - max_tokens ({self.max_len - self.settings.max_tokens} tokens) once their images "
                    "are expanded, so none can be sampled. Use a smaller max_tokens or smaller images."
                )
            also = (
                f" {train_media_skips} training image prompts were also too long for max_seq_len - max_tokens."
                if train_media_skips
                else ""
            )
            raise RecipeDataError(
                "GRPO needs prompts with a user turn (and a verifiable expected_output for reference validators)." + also
            )

        self.reference_model = (
            f"starting artifact {base.artifact_id}" if base is not None else "base model (adapter disabled)"
        )
        self.baseline_reward: float | None = None
        self.baseline_pass_at_1: float | None = None
        self._total_groups = 0
        self._skipped_groups = 0
        self._train_reward_sum = 0.0
        self._train_completions = 0
        self._train_completion_tokens = 0
        self._last_train_reward: float | None = None
        self._kl_ref_sum = 0.0
        self._kl_ref_steps = 0
        self._fipo_future_sum = 0.0
        self._fipo_weight_sum = 0.0
        self._fipo_steps = 0
        self._attempted_steps = 0
        self._optimizer_updates = 0
        self._context_skipped_prompts = 0
        self._eval_context_failures = 0
        self._media_token_groups = 0

    def _encode_items(self, records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        needs_ref = self.settings.validator not in PROMPT_ONLY_VALIDATORS
        budget = self.max_len - self.settings.max_tokens
        out: list[dict[str, Any]] = []
        for index, rec in enumerate(records):
            messages = prompt_messages(rec)
            if not any(m.get("role") == "user" for m in messages):
                self.skipped_records += 1
                continue
            ref = extract_reference_text(rec)
            if ref and self.settings.validator in ANSWER_VALIDATORS:
                ref = answer_reference(ref)
            if needs_ref and (not ref or not ref.strip()):
                self.skipped_records += 1
                continue
            rid = record_id(rec, index)
            full_msgs = _apply_system_prompt(messages, self.settings.system_prompt)
            rendered = self.render(
                full_msgs,
                rid,
                add_generation_prompt=True,
                enable_thinking=self.spec.thinking != "off",
            )
            in_reasoning = rendered.segments[-1].text.endswith("<think>\n")
            if rendered.media:
                try:
                    tok = tokenize_multimodal(rendered, self.engine.processor, self.tokenizer)
                except Exception:
                    self.engine.close()
                    raise
                prompt_ids = tok.input_ids.tolist()
                if len(prompt_ids) > budget:
                    self.skipped_media_over_context += 1
                    continue
                out.append({"prompt_ids": prompt_ids, "media": tok.media, "reference": ref, "in_reasoning": in_reasoning})
                continue
            prompt_ids = self.tokenize(rendered, None).input_ids.tolist()
            if len(prompt_ids) > budget:
                prompt_ids = prompt_ids[-budget:]
                self.truncated += 1
            out.append({"prompt_ids": prompt_ids, "media": (), "reference": ref, "in_reasoning": in_reasoning})
        return out

    def _answer(self, sample: dict[str, Any], opened: bool) -> str | None:
        """Locate hidden boundaries by token ID, then decode the answer in one pass."""
        whitespace = JSON_WHITESPACE if self.settings.validator in ("json", "json_fenced") else None
        tokens = sample["tokens"]
        if not self._tags or self._tags.keys().isdisjoint(tokens):
            return answer_text(sample["text"], in_reasoning=opened, whitespace=whitespace)

        decode = self.tokenizer.decode
        start = 0
        for i, token in enumerate(tokens):
            tag = self._tags.get(token)
            if tag is None:
                continue
            if not opened:
                prefix = decode(tokens[start:i], skip_special_tokens=True).lstrip(whitespace)
                if tag == "<think>" and answer_text(prefix, whitespace=whitespace) == "":
                    opened = True
                elif tag == "</think>" and "<think>" not in self._tags.values() and prefix.startswith("<think>"):
                    opened = True  # only the closing tag is special
                else:
                    break  # ordinary answer; any later special tags stay hidden
            if tag == "</think>":
                start = i + 1
                opened = False
        if opened and "</think>" in self._tags.values():
            return None
        text = decode(tokens[start:], skip_special_tokens=True) if start else sample["text"]
        return answer_text(text.lstrip(whitespace) if start else text, in_reasoning=opened, whitespace=whitespace)

    def _trace_text(self, tokens: list[int]) -> str:
        """Decode a literal trace in one pass so spaces after special tags survive.

        Only explicit trace targets need this path. Ask the tokenizer which
        controls it hides, including on wrappers without all_special_ids.
        """
        decode = self.tokenizer.decode
        for token in set(tokens).difference(self._tags, self._control_cache):
            self._control_cache[token] = (
                not decode([token], skip_special_tokens=True) and bool(decode([token], skip_special_tokens=False))
            )
        return decode([t for t in tokens if not self._control_cache.get(t)], skip_special_tokens=False)

    def _reward(self, item: dict[str, Any], sample: dict[str, Any]) -> float:
        opened = item["in_reasoning"]
        answer = self._answer(sample, opened)
        if answer is None:
            return 0.0

        ref = item["reference"]
        # Literal validators can explicitly target a complete trace. A closing
        # tag inside the answer (for instance in JSON) is still ordinary text.
        if self.settings.validator in ("exact_match", "contains") and ref and "</think>" in ref:
            target = ref.lstrip()
            full = target.startswith("<think>")
            partial = opened and not full and target.strip() != "</think>"
            if full or partial:
                tokens = sample["tokens"]
                trace = sample["text"]
                if self._tags and not self._tags.keys().isdisjoint(tokens):
                    trace = self._trace_text(tokens)
                if full and opened:
                    trace = ("<think>\n" if target.startswith("<think>\n") else "<think>") + trace
                if full:
                    return float(self.score_fn(trace, ref))
                if target.partition("</think>")[0] == trace.lstrip().partition("</think>")[0] and self.score_fn(trace, ref):
                    return 1.0
        return float(self.score_fn(answer, ref))

    # -- loop protocol ----------------------------------------------------------------------
    def num_train_items(self) -> int:
        return len(self.train_items)

    def item_tokens(self, index: int) -> int:
        """Upper-bound tokens per prompt for pre-step budget checks (shared with planner.ts)."""
        p = len(self.train_items[index]["prompt_ids"])
        seq = min(p + self.settings.max_tokens, self.max_len)
        passes = 3 if self.settings.kl_coef > 0.0 else 2
        return self.settings.group_size * seq * passes

    def planned_prep_tokens(self) -> int:
        # Held-out evaluation during training is not billed (matches planner.ts).
        return 0

    def prepare(self) -> int:
        if self.eval_items and self.baseline_reward is None:
            res = self.evaluate()
            if res is not None:
                self.baseline_reward = res.score
                self.baseline_pass_at_1 = float(res.metrics["eval_pass_at_1"])
        return 0

    def _build_datum(
        self,
        prompt_ids: list[int],
        comp_tokens: list[int],
        comp_logprobs: list[float],
        advantage: float,
        media: tuple[Any, ...] = (),
    ) -> Datum:
        p_len = len(prompt_ids)
        total = p_len + len(comp_tokens)
        tokens = np.asarray(prompt_ids + comp_tokens, dtype=np.int64)
        weights = np.zeros(total, dtype=np.float32)
        weights[p_len:] = 1.0
        weights[:1] = 0.0
        slp = np.zeros(total, dtype=np.float32)
        slp[p_len:] = np.asarray(comp_logprobs, dtype=np.float32)
        slp[:1] = 0.0
        adv = np.zeros(total, dtype=np.float32)
        adv[p_len:] = float(advantage)
        adv[:1] = 0.0
        return Datum(tokens=tokens, weights=weights, sampling_logprobs=slp, advantages=adv, media=media)

    def _rollout_prompts(self, items: Sequence[dict[str, Any]], *, training: bool = True) -> list[list[int] | None]:
        """Re-check the active sampler's context limit before sampling so a strict vLLM
        worker restart with a smaller profiled KV cache clips text prompts instead of raising.
        An image prompt is never clipped (that could cut its image tokens): one that no longer
        fits is returned as ``None`` (counted in ``rollout_media_skips`` for training rollouts)."""
        current_max_len = self.engine.sample_max_len()
        if current_max_len >= self.max_len:
            return [it["prompt_ids"] for it in items]
        budget = current_max_len - self.settings.max_tokens
        if budget <= 0:
            raise RecipeConfigError(
                f"GRPO max_tokens ({self.settings.max_tokens}) must be less than active sampler max_seq_len ({current_max_len})."
            )
        out: list[list[int] | None] = []
        for it in items:
            ids = it["prompt_ids"]
            if len(ids) <= budget:
                out.append(ids)
            elif it.get("media"):
                self.rollout_media_skips += int(training)
                out.append(None)
            else:
                out.append(ids[-budget:])
        return out

    def _sample(
        self, items: Sequence[dict[str, Any]], *, training: bool = True, **kwargs: Any
    ) -> list[tuple[list[int], list[dict[str, Any]]] | None]:
        """Sample each item with its own images. Returns, per item, the prompt tokens actually
        sampled from (possibly left-truncated text) with its group, or ``None`` when the item no
        longer fits. Callers score and train on exactly those tokens."""
        prompts = self._rollout_prompts(items, training=training)
        keep = [i for i, p in enumerate(prompts) if p is not None]
        out: list[tuple[list[int], list[dict[str, Any]]] | None] = [None] * len(items)
        if keep:
            groups = self.engine.sample(
                [prompts[i] for i in keep],
                media=[items[i]["media"] for i in keep],
                **kwargs,
            )
            for i, group in zip(keep, groups):
                out[i] = (prompts[i], group)
        return out

    def train_step(self, indices: list[int], lr: float) -> dict[str, float]:
        all_items = [self.train_items[i] for i in indices]
        sampled = self._sample(
            all_items,
            num_samples=self.settings.group_size,
            max_tokens=self.settings.max_tokens,
            temperature=self.settings.temperature,
            top_p=1.0,
        )
        rollouts = [(it, s[0], s[1]) for it, s in zip(all_items, sampled) if s is not None]
        context_skipped = len(all_items) - len(rollouts)
        self._attempted_steps += 1
        self._context_skipped_prompts += context_skipped
        fipo = self.settings.fipo
        fipo_stats = dict.fromkeys(FIPO_METRICS, 0.0) if fipo is not None else {}
        if not rollouts:
            # Nothing fit the active sampler: no samples, no update. Leave the reward
            # unobserved (no key) so the last real training reward stands.
            return {
                "loss": 0.0,
                "kl_ref": 0.0,
                "clip_fraction": 0.0,
                "grad_norm": 0.0,
                "context_skipped": float(context_skipped),
                "optimizer_step": 0.0,
                "metered_tokens": 0.0,
                **fipo_stats,
            }

        datums: list[Datum] = []
        all_rewards: list[float] = []
        all_lengths: list[int] = []
        skipped_groups = 0
        media_token_groups = 0
        metered_tokens = 0

        for item, prompt_ids, group in rollouts:
            metered_tokens += sum(len(prompt_ids) + len(s["tokens"]) for s in group)
            if self._media_token_ids and any(not self._media_token_ids.isdisjoint(s["tokens"]) for s in group):
                media_token_groups += 1  # sampled (and metered) but neither scored nor trained
                continue
            rewards: list[float] = []
            for sample in group:
                all_lengths.append(len(sample["tokens"]))
                r = self._reward(item, sample)
                rewards.append(r)
                all_rewards.append(r)
            advs, std = compute_group_advantages(rewards, self.settings.advantage)
            if self.settings.skip_zero_var and std < ZERO_VAR_EPS:
                skipped_groups += 1
                continue
            for sample, adv in zip(group, advs):
                comp_tokens = sample["tokens"]
                if not comp_tokens:
                    continue
                datums.append(self._build_datum(prompt_ids, comp_tokens, sample["logprobs"], adv, item["media"]))

        scored_groups = len(rollouts) - media_token_groups
        self._total_groups += scored_groups
        self._skipped_groups += skipped_groups
        self._media_token_groups += media_token_groups
        mean_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
        mean_tokens = sum(all_lengths) / len(all_lengths) if all_lengths else 0.0
        self._train_reward_sum += sum(all_rewards)
        self._train_completions += len(all_rewards)
        self._train_completion_tokens += sum(all_lengths)
        if all_rewards:
            self._last_train_reward = mean_reward

        loss_val = 0.0
        kl_ref = 0.0
        clip_fraction = 0.0
        grad_norm = 0.0

        if datums:
            if self.settings.kl_coef > 0.0:
                ref_lps, _ = self.engine.forward(datums, weights="initial", temperature=self.settings.temperature)
                metered_tokens += sum(len(d.tokens) for d in datums)
                datums = [
                    Datum(
                        tokens=d.tokens,
                        weights=d.weights,
                        sampling_logprobs=d.sampling_logprobs,
                        advantages=d.advantages,
                        ref_logprobs=np.where(d.weights != 0, rlp, 0.0).astype(np.float32),
                        media=d.media,
                    )
                    for d, rlp in zip(datums, ref_lps)
                ]
            clips = {"clip_low": self.settings.clip_low, "clip_high": self.settings.clip_high}
            coef = self.settings.kl_coef
            if fipo is not None:
                loss_obj: PPO = FIPOKL(**clips, kl_coef=coef, fipo=fipo) if coef > 0 else FIPO(**clips, fipo=fipo)
            else:
                loss_obj = GRPOKL(**clips, kl_coef=coef) if coef > 0 else PPO(**clips)

            fb = self.engine.forward_backward(datums, loss_obj, backward=True, temperature=self.settings.temperature)
            metered_tokens += sum(len(d.tokens) for d in datums)
            opt = self.spec.optimizer
            grad_norm = (
                self.engine.optim_step(
                    AdamW(
                        lr=lr,
                        beta1=opt.betas[0],
                        beta2=opt.betas[1],
                        eps=opt.eps,
                        weight_decay=opt.weight_decay,
                        grad_clip_norm=opt.grad_clip,
                    )
                )
                or 0.0
            )
            loss_val = float(fb["loss"])
            kl_ref = float(fb.get("kl_ref", 0.0))
            clip_fraction = float(fb.get("clip_fraction", 0.0))
            self._kl_ref_sum += kl_ref
            self._kl_ref_steps += 1
            self._optimizer_updates += 1
            if fipo is not None:
                fipo_stats = {key: float(fb[key]) for key in FIPO_METRICS}
                self._fipo_future_sum += fipo_stats["fipo_future_kl_mean"]
                self._fipo_weight_sum += fipo_stats["fipo_influence_weight_mean"]
                self._fipo_steps += 1

        stats = {
            "loss": loss_val,
            "kl_ref": kl_ref,
            "context_skipped": float(context_skipped),
            "media_token_groups_skipped": float(media_token_groups),
            "optimizer_step": 1.0 if datums else 0.0,
            "clip_fraction": clip_fraction,
            "grad_norm": grad_norm,
            "metered_tokens": float(metered_tokens),
            **fipo_stats,
        }
        if all_rewards:  # observations only when something was scored
            stats.update(reward=mean_reward, zero_var_skipped=skipped_groups / scored_groups, mean_tokens=mean_tokens)
        return stats

    def evaluate(self) -> EvalResult | None:
        if not self.eval_items:
            return None
        groups = self._sample(
            self.eval_items,
            training=False,
            num_samples=1,
            max_tokens=self.settings.max_tokens,
            temperature=0.0,
            top_p=1.0,
        )
        rewards: list[float] = []
        lengths: list[int] = []
        context_failures = 0
        for item, rollout in zip(self.eval_items, groups):
            if rollout is None:  # did not fit the active sampler: scored as a failure
                rewards.append(0.0)
                lengths.append(0)
                context_failures += 1
                self._eval_context_failures += 1
                continue
            sample = rollout[1][0]
            rewards.append(self._reward(item, sample))
            lengths.append(len(sample["tokens"]))
        mean_reward = sum(rewards) / len(rewards)
        pass_at_1 = sum(1 for r in rewards if r >= 1.0 - 1e-9) / len(rewards)
        return EvalResult(
            score=mean_reward,
            metrics={
                "eval_reward": mean_reward,
                "eval_pass_at_1": pass_at_1,
                "eval_mean_tokens": sum(lengths) / len(lengths),
                # Prompts that no longer fit the active sampler: in the denominator, scored 0.
                "eval_context_failures": float(context_failures),
            },
        )

    def export(self, directory: Path, params: dict[str, Any] | None = None) -> None:
        tc.export_peft_adapter(self.model, directory, self.resolved, state_dict=params)

    def close(self) -> None:
        self.engine.close()

    def snapshot(self) -> dict[str, Any]:
        state = super().snapshot()
        if self.settings.fipo is not None:
            state["fipo"] = (self._fipo_future_sum, self._fipo_weight_sum, self._fipo_steps)
        return state

    def write_snapshot(self, snapshot: dict[str, Any], directory: Path, weights_dir: Path, state_dir: Path) -> None:
        super().write_snapshot(snapshot, directory, weights_dir, state_dir)
        if "fipo" in snapshot:
            (state_dir / "fipo.json").write_text(json.dumps(snapshot["fipo"]))

    def load_state(self, directory: Path) -> None:
        super().load_state(directory)
        path = directory / "fipo.json"
        if self.settings.fipo is not None and path.is_file():
            self._fipo_future_sum, self._fipo_weight_sum, self._fipo_steps = json.loads(path.read_text())

    def manifest(self) -> dict[str, Any]:
        return {
            **self.base_manifest(self.resolved),
            **({"fipo": self.settings.fipo.to_dict()} if self.settings.fipo is not None else {}),
            "adapter": {**self.lora, "kind": "lora", "merge_on_export": False},
            "loss": {
                "kind": "grpo",
                "clip_low": self.settings.clip_low,
                "clip_high": self.settings.clip_high,
            },
            "validator": self.settings.validator,
            "advantage": self.settings.advantage,
            "group_size": self.settings.group_size,
            "max_tokens": self.settings.max_tokens,
            "temperature": self.settings.temperature,
            "kl_coef": self.settings.kl_coef,
            "skip_zero_var": self.settings.skip_zero_var,
            "reference_model": self.reference_model,
            "max_seq_len": self.max_len,
            # Batches holding images run padded (LoraEngine._plan_micro).
            "packing": "varlen" if self.varlen and self.observed_modalities == {"text"} else "padded",
            "modalities": [m for m in ("text", "image", "audio") if m in self.observed_modalities],
        }

    def final_report(self) -> dict[str, Any]:
        result = self.evaluate()
        warnings: list[str] = []
        if result is None:
            warnings.append("No held-out examples: eval_reward is null.")
        if self.skipped_records:
            warnings.append(f"{self.skipped_records} records were not usable by GRPO and were skipped.")
        if self.truncated:
            warnings.append(
                f"{self.truncated} prompts exceeded max_seq_len - max_tokens ({self.max_len - self.settings.max_tokens}) "
                "and were left-truncated."
            )
        if self.skipped_media_over_context:
            held_out = self.skipped_media_over_context - self._train_media_skips
            parts = [f"{self._train_media_skips} training"] if self._train_media_skips else []
            if held_out:
                parts.append(f"{held_out} held-out, left out of evaluation")
            warnings.append(
                f"{self.skipped_media_over_context} image prompts did not fit max_seq_len - max_tokens and were "
                f"skipped whole rather than truncated ({'; '.join(parts)})."
            )
        if self._media_token_groups:
            warnings.append(
                f"{self._media_token_groups} rollout groups were left out of training because a completion "
                "generated an image or audio placeholder token."
            )
        if self._eval_context_failures:
            warnings.append(
                f"{self._eval_context_failures} held-out evaluations scored a prompt 0 because it no longer fit the "
                "active sampler's context (eval_context_failures). Eval scores from before and after that change "
                "are not comparable, so best-checkpoint selection may favour earlier steps."
            )
        if self.rollout_media_skips:
            warnings.append(
                f"Training image prompts were skipped {self.rollout_media_skips} times because the active sampler's "
                "context shrank below their length."
            )
        report: dict[str, Any] = {
            "eval_reward": None if result is None else result.score,
            "eval_pass_at_1": None if result is None else result.metrics["eval_pass_at_1"],
            "baseline_reward": self.baseline_reward,
            "baseline_pass_at_1": self.baseline_pass_at_1,
            "final_train_reward": self._last_train_reward,
            "mean_train_reward": (
                self._train_reward_sum / self._train_completions if self._train_completions else None
            ),
            "zero_var_skip_rate": self._skipped_groups / self._total_groups if self._total_groups else 0.0,
            "mean_completion_tokens": (
                self._train_completion_tokens / self._train_completions if self._train_completions else None
            ),
            "mean_kl_ref": self._kl_ref_sum / self._kl_ref_steps if self._kl_ref_steps else 0.0,
            "validator": self.settings.validator,
            "advantage": self.settings.advantage,
            "group_size": self.settings.group_size,
            "kl_coef": self.settings.kl_coef,
            "clip_low": self.settings.clip_low,
            "clip_high": self.settings.clip_high,
            "train_examples": len(self.train_items),
            "eval_examples": len(self.eval_items),
            "skipped_records": self.skipped_records,
            "truncated": self.truncated,
            "skipped_media_over_context": self.skipped_media_over_context,
            "rollout_media_skips": self.rollout_media_skips,
            "context_skipped_prompts": self._context_skipped_prompts,
            "attempted_steps": self._attempted_steps,
            "optimizer_updates": self._optimizer_updates,
            "media_token_groups_skipped": self._media_token_groups,
            "warnings": warnings,
        }
        if self.settings.fipo is not None:
            report.update(
                fipo=self.settings.fipo.to_dict(),
                mean_fipo_future_kl=self._fipo_future_sum / max(1, self._fipo_steps),
                mean_fipo_influence_weight=self._fipo_weight_sum / max(1, self._fipo_steps),
            )
        return report


class GRPORunner(RecipeRunner):
    kind = "grpo"
    continues_adapters = True

    def build_task(self, spec, train, held_out, workdir, base):  # type: ignore[no-untyped-def]
        return GRPOTask(spec, train, held_out, workdir, base)
