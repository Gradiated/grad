"""Decision model: one residual MLP head per question on frozen ``gradiated/linden-1``.

Records carry ``state`` (text, JSON or a chat; ``messages`` also works), ``questions``
(``{name: {type: choice|noul|score, instructions?, criteria}}``, SystemOne's question shape)
and ``expected_output`` (``{name: answer}``). Only the state and the questions reach the model,
so labels can't leak.

A ``score`` question's levels are its ``criteria``; it may give ``score_range: [min, max]``
instead (its levels are then the ratings ``"min"`` to ``"max"``) or with them (one level per
rating). A numeric answer is a rating of ``score_range``; without one, the level of that name
(``3`` is level ``"3"``), else, only when no level name is a number, the level at that index.
Anything else is rejected rather than guessed (``score_number``; ``core/src/records.rs``
``validateScoreNumber`` applies the same rule). A score trained from a schema
(``DecisionModelRecipe(schema=...)``) carries ``levels`` instead, each level's native value: a
label is then the level with that value (``level_index``; ``records.ts`` ``levelIndex``). ``noul`` answers are numbers in [0, 1] or
booleans.

Each record is rendered exactly as a SystemOne request carrying that record's questions is
rendered for linden-1 (``linden_prompt.Renderer``, a byte-identical copy of linden-1's own
``prompt.py``), each question's criteria first reordered to the trained option order. Each
answered question's prompt is one frozen forward (``prepare``, metered as training tokens for
training records); its feature is the final post-norm hidden state at the last prompt token
(after ``Answer:``), and linden-1's logits for the question's option labels come from the LM
head's label rows (with Gemma's final logit soft cap) without computing the full vocabulary.
Records whose longest question prompt exceeds ``max_seq_len`` are skipped with a warning.

Training is then one step (``fixed_steps``), the head fits of ``decision_heads.fit_head`` on
the cached features: per question, a residual MLP started at zero-shot linden-1 and a cold
start, the better on the selection fold kept. The held-out split is divided into two folds by
session: the *selection* fold early-stops, picks the init and LR and fits one temperature per
question; the *report* fold, never used for a choice, gives the per-question metrics and the
zero-shot linden-1 baseline beside them. A spec naming another base model or adapter kind
fails before anything loads (``test/*`` dev models stay allowed for local trials).

The bundle is ``decision_bundle`` format_version 3 (docs/ARTIFACT_FORMATS.md): head weights
only, served by Gradiated Cloud's linden-1 runtime at ``LINDEN_SERVING_REVISION``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import re
import string
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from safetensors.torch import save_file

from .. import decision_heads as dh
from .. import decision_report as dr
from .. import linden_prompt
from ..artifact_formats import DECISION_HEAD_MAX_ABS, DECISION_MAX_QUESTIONS, FORMAT_VERSIONS
from ..backends import torch_common as tc
from ..backends.torch_task import TorchTask
from ..config import TrainSpec
from ..devices import accelerator
from ..errors import RecipeConfigError, RecipeDataError
from ..gpu import release_gpu_memory
from ..splits import two_folds
from ..trainer import EvalResult
from ..run_examples import MAX_EXAMPLES, bound_messages
from ..telemetry import note_progress
from .base import RecipeRunner
from .data import record_id

log = logging.getLogger(__name__)

#: The one backbone the decision recipe trains on (see the module docstring).
DECISION_BASE_MODEL = "gradiated/linden-1"
DECISION_ADAPTER_KIND = "frozen_head"
LINDEN_REPO = "gradiated/linden-1"
#: The BF16 Hub commit (the repo's ``bf16`` branch) features are extracted with: models.py pins it.
LINDEN_REVISION = "eba925a94f6308f486334be5669399bd620f8fce"
#: The FP8 commit Gradiated Cloud's linden-1 runtime serves (gradiated product/inference/runtimes/linden).
LINDEN_SERVING_REVISION = "ca21f84254e58d108e49747deefe08ceb3dfe939"
PROMPT_FORMAT = "linden@1"
#: SHA-256 of linden_prompt.py, linden-1's prompt.py; the runtime refuses a bundle with another.
PROMPT_SHA256 = "f8e71d4fa9d0d25476e4b93b3046f8e4e313ec71917cfa3ca4227139f5ef7e47"
#: Prompt tokens a question may take when a run doesn't set max_seq_len (longer records are skipped).
DECISION_MAX_SEQ_LEN = 8192
#: Feature extraction batches: padded tokens and rows per forward pass. linden-1's 62.5 GB of BF16
#: weights leave about 15 GB of an 80 GB GPU; 16,384 tokens peaked at 90.3 GB on a B300 (about
#: 1.7 MB of activations per token), so a batch holds 4,096 (about 7 GB). A longer prompt (up to
#: max_seq_len) runs alone.
ENCODE_BATCH_TOKENS = 4096
ENCODE_BATCH_ROWS = 16
MAX_NAME = 200
#: Questions one decision model answers (the runtime and publish enforce the same).
MAX_QUESTIONS = DECISION_MAX_QUESTIONS
#: The trained questions' wording (instructions and criteria, as compact JSON) travels in
#: manifest.json, which Gradiated Cloud's runtime reads up to 1 MiB: at most this many bytes.
MAX_WORDING_BYTES = 256 * 1024
#: Every head tensor is finite with |x| <= HEAD_MAX_ABS (artifact_formats checks bundles too).
HEAD_MAX_ABS = DECISION_HEAD_MAX_ABS
HEAD_FILE = "decision_head.safetensors"
#: Held-out records whose input the run report keeps for its examples, and the characters kept
#: per message (bounded at the split: the records themselves are released after it).
REPORT_INPUT_RECORDS = 1500
REPORT_INPUT_CHARS = 2000
CONFIG_FILE = "decision_config.json"

DECISION_BACKBONE = f"per-question heads on frozen {DECISION_BASE_MODEL} (adapter '{DECISION_ADAPTER_KIND}')"


def prompt_sha256() -> str:
    return hashlib.sha256(Path(linden_prompt.__file__).read_bytes()).hexdigest()


def check_decision_spec(model: str, adapter: Mapping[str, Any]) -> None:
    """Fail before loading anything when a spec asks for a backbone the recipe doesn't train."""
    key = model.strip().lower()
    if key != DECISION_BASE_MODEL and not key.startswith("test/"):
        raise RecipeConfigError(
            f"DecisionModelRecipe trains {DECISION_BACKBONE} and no other base model; got model '{model}'. Omit model."
        )
    kind = adapter.get("kind", DECISION_ADAPTER_KIND)
    if kind != DECISION_ADAPTER_KIND:
        raise RecipeConfigError(
            f"DecisionModelRecipe trains {DECISION_BACKBONE}; adapter kind '{kind}' is not supported. Omit adapter."
        )


# ----------------------------------------------------------------------------- questions and answers


def _question(name: str, raw: Any, where: str) -> dict[str, Any]:
    """A record's question in SystemOne's shape (choice criteria as an object), validated."""
    if not isinstance(name, str) or not 1 <= len(name) <= MAX_NAME or "." in name:
        raise RecipeDataError(f"Question name {name!r} must be 1 to {MAX_NAME} characters with no '.'.")
    if not isinstance(raw, dict):
        raise RecipeDataError(f"{where}: question '{name}' must be an object.")
    kind = str(raw.get("type", raw.get("kind", ""))).lower()
    criteria = raw.get("criteria")
    if kind == "choice":
        if isinstance(criteria, list):
            criteria = {str(key): None for key in criteria}
        if not isinstance(criteria, dict) or not 2 <= len(criteria) <= linden_prompt.MAX_OPTIONS:
            raise RecipeDataError(f"Choice question '{name}' needs 2 to {linden_prompt.MAX_OPTIONS} criteria.")
        options = [str(key) for key in criteria]
    elif kind == "score":
        scale = _score_range(raw.get("score_range"), name)
        if scale is not None:
            ratings = [str(v) for v in range(scale[0], scale[1] + 1)]
            if criteria is None:
                criteria = ratings
            elif not isinstance(criteria, list) or len(criteria) != len(ratings):
                raise RecipeDataError(
                    f"Score question '{name}' has score_range [{scale[0]}, {scale[1]}] ({len(ratings)} levels) but "
                    f"criteria {criteria!r}: give one level per rating, or omit criteria."
                )
        if not isinstance(criteria, list) or not 2 <= len(criteria) <= linden_prompt.MAX_OPTIONS:
            raise RecipeDataError(
                f"Score question '{name}' needs an ordered list of 2 to {linden_prompt.MAX_OPTIONS} levels, or score_range [min, max]."
            )
        options = [str(i) for i in range(len(criteria))]
        if scale is not None:
            if raw.get("levels") is not None:
                raise RecipeDataError(f"Score question '{name}': give levels or score_range, not both.")
            return {"type": kind, "options": options, "instructions": raw.get("instructions"), "criteria": criteria, "score_range": list(scale)}
    elif kind == "noul":
        if criteria is not None and (not isinstance(criteria, dict) or not set(criteria) <= {"true", "false"}):
            raise RecipeDataError(
                f"Noul question '{name}': criteria must be omitted or an object with only the keys 'true' and 'false'"
                f" (got {criteria!r})."
            )
        options = ["true", "false"]
    else:
        raise RecipeDataError(f"Question '{name}' has unknown type '{kind}' (choice, noul or score).")
    out = {"type": kind, "options": options, "instructions": raw.get("instructions"), "criteria": criteria}
    if raw.get("levels") is not None:
        if kind != "score":
            raise RecipeDataError(f"Question '{name}': levels apply to score questions only.")
        out["levels"] = check_levels(raw["levels"], len(options), name)
    return out


def reorder(question: dict[str, Any], options: Sequence[str]) -> dict[str, Any]:
    """``question`` as linden-1 is asked it: choice criteria in the trained option order."""
    asked = {"type": question["type"], "criteria": question["criteria"]}
    if question.get("instructions") is not None:
        asked["instructions"] = question["instructions"]
    if question["type"] == "choice":
        asked["criteria"] = {key: question["criteria"][key] for key in options}
    return asked


def with_schema(records: Sequence[dict[str, Any]], schema: dict[str, Any] | None) -> list[dict[str, Any]]:
    """``records`` with ``recipe_params.questions`` (a ``DecisionModelRecipe(schema=...)``) as the
    questions of every record that has none of its own."""
    if not schema:
        return list(records)
    return [rec if rec.get("questions") else {**rec, "questions": schema} for rec in records]


def parse_questions(
    records: Sequence[dict[str, Any]], schema: dict[str, Any] | None = None
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The trained questions (the schema's first, in its order, then the first definition of each
    other name, criteria in its option order) and warnings. A name must keep its type and option
    set (choice keys in any order, the score level count) across records; differing wording is
    allowed and the first is kept."""
    questions: dict[str, dict[str, Any]] = {}
    reworded: set[str] = set()
    if schema:
        if not isinstance(schema, dict) or len(schema) > MAX_QUESTIONS:
            raise RecipeDataError(f"recipe questions must map 1 to {MAX_QUESTIONS} names to questions.")
        for name, value in schema.items():
            questions[name] = _question(name, value, "recipe questions")
    for index, rec in enumerate(records):
        raw = rec.get("questions") or {}
        if not isinstance(raw, dict):
            raise RecipeDataError(f"Record '{record_id(rec, index)}': questions must map name -> question.")
        for name, value in raw.items():
            q = _question(name, value, f"Record '{record_id(rec, index)}'")
            first = questions.setdefault(name, q)
            if (
                first["type"] != q["type"]
                or sorted(first["options"]) != sorted(q["options"])
                or first.get("score_range") != q.get("score_range")
                or ("levels" in q and [_level_key(v) for v in first.get("levels") or []] != [_level_key(v) for v in q["levels"]])
            ):
                raise RecipeDataError(
                    f"Question '{name}' is defined differently across records: {first['type']} {first['options']} "
                    f"vs {q['type']} {q['options']}. A name keeps its type and options."
                )
            if reorder(first, first["options"]) != reorder(q, first["options"]):
                reworded.add(name)
    if not questions:
        raise RecipeDataError("DecisionModelRecipe needs records with 'questions'.")
    if len(questions) > MAX_QUESTIONS:
        raise RecipeDataError(
            f"A decision model answers at most {MAX_QUESTIONS} questions; the records define {len(questions)}."
        )
    wording = len(
        json.dumps(
            {name: {"instructions": q["instructions"], "criteria": q["criteria"]} for name, q in questions.items()},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    )
    if wording > MAX_WORDING_BYTES:
        raise RecipeDataError(
            f"The questions' instructions and criteria take {wording:,} bytes as JSON; a decision model allows "
            f"{MAX_WORDING_BYTES:,} (they travel with the model and every request). Shorten them."
        )
    warnings = [
        f"Question '{name}' is worded differently across records; each record is read as written and the bundle keeps the first wording."
        for name in sorted(reworded)
    ]
    return questions, warnings


#: A level name that reads as a number: decimal digits, an optional sign, fraction and exponent,
#: surrounded by optional whitespace. Stricter than both float() ("1_0") and JavaScript's Number()
#: ("0x1"), so the server (records.ts NUMERIC_NAME) and the trainer agree.
NUMERIC_NAME = re.compile(r"\s*[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\s*")
#: The most levels a score_range may span (as the server allows).
MAX_SCORE_RANGE_LEVELS = 101


def _score_range(raw: Any, name: str) -> tuple[int, int] | None:
    """A score question's ``score_range`` as (min, max) integers with min < max, or None."""
    if raw is None:
        return None
    ok = isinstance(raw, (list, tuple)) and len(raw) == 2
    ok = ok and all(isinstance(v, (int, float)) and not isinstance(v, bool) and float(v).is_integer() for v in raw)
    if not ok or not raw[0] < raw[1] or raw[1] - raw[0] + 1 > MAX_SCORE_RANGE_LEVELS:
        raise RecipeDataError(
            f"Score question '{name}' has score_range {raw!r}; it must be [min, max] integers with min < max "
            f"(at most {MAX_SCORE_RANGE_LEVELS} levels)."
        )
    return int(raw[0]), int(raw[1])


def number_name(value: float | int) -> str:
    """How a number reads as a level name, as JavaScript's String(): 3.0 -> "3"."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def is_numeric_name(option: str) -> bool:
    """Whether a score level is named by a number: then numeric answers name levels, never indexes."""
    return NUMERIC_NAME.fullmatch(option) is not None


def score_levels(question: dict[str, Any]) -> list[str]:
    """A score question's level names: its criteria as text (an object as sorted JSON)."""
    return [lvl if isinstance(lvl, str) else json.dumps(lvl, sort_keys=True) for lvl in question["criteria"]]


def score_number(question: dict[str, Any], answer: float | int, name: str) -> int:
    """The level index a number answers for a score question (the rule ``records.ts``
    ``validateScoreNumber`` applies too): a rating of ``score_range``; else the level of that name;
    else, only when no level name is a number, the level at that index. Anything else raises."""
    levels = score_levels(question)
    scale = question.get("score_range")
    if scale is not None:
        if math.isfinite(answer) and float(answer).is_integer() and scale[0] <= answer <= scale[1]:
            return int(answer) - scale[0]
        raise RecipeDataError(
            f"Answer {answer!r} for score question '{name}' is not an integer in its score_range [{scale[0]}, {scale[1]}]."
        )
    if math.isfinite(answer) and number_name(answer) in levels:
        return levels.index(number_name(answer))
    if any(is_numeric_name(level) for level in levels):
        raise RecipeDataError(
            f"Answer {answer!r} for score question '{name}' names no level of {levels}. Those levels are numbers, so a "
            "number is read as a level name, not an index; answer with a level, or set score_range."
        )
    if math.isfinite(answer) and float(answer).is_integer() and 0 <= answer < len(levels):
        return int(answer)
    raise RecipeDataError(
        f"Answer {answer!r} for score question '{name}' is neither a level of {levels} nor a level index "
        f"(0-{len(levels) - 1})."
    )


def _level_key(value: Any) -> tuple[str, Any] | None:
    """A level value compared by value: a number and a numeric name are equal ("3" is 3), text
    as written; NaN and infinities are no level (``None``)."""
    if isinstance(value, bool):
        return ("b", value)
    if isinstance(value, (int, float)):
        return ("n", float(value)) if math.isfinite(value) else None
    if isinstance(value, str):
        return ("n", float(value)) if is_numeric_name(value) else ("s", value)
    return None


def check_levels(levels: Any, count: int, name: str) -> list[Any]:
    """A score question's ``levels`` (``DecisionModelRecipe(schema=...)``): ``count`` distinct
    strings or finite numbers, each level's native value in level order."""
    keys = [_level_key(v) for v in levels] if isinstance(levels, list) else []
    if (
        not isinstance(levels, list)
        or len(levels) != count
        or any(isinstance(v, bool) or not isinstance(v, (str, int, float)) or k is None for v, k in zip(levels, keys))
        or len(set(keys)) != len(keys)
    ):
        raise RecipeDataError(f"Score question '{name}': levels must be {count} distinct strings or numbers, one per level.")
    return list(levels)


def level_index(question: dict[str, Any], answer: Any, name: str) -> int:
    """With ``levels``, a label is the level with that value (``3`` or ``"3"`` is the level whose
    value is 3, ``"low"`` the level ``"low"``), whatever the levels' descriptions. Nothing else is
    guessed: no indexes, no level names (``records.ts`` ``levelIndex`` applies the same rule)."""
    key = _level_key(answer)
    for index, level in enumerate(question["levels"]):
        if key is not None and _level_key(level) == key:
            return index
    raise RecipeDataError(f"Answer {answer!r} for score question '{name}' is not one of its levels {list(question['levels'])}.")


def encode_answer(question: dict[str, Any], answer: Any, name: str) -> float | int | None:
    """The training label: an option index (choice, score) or P(true) in [0, 1] (noul)."""
    if answer is None:
        return None
    kind = question["type"]
    if kind == "noul":
        if isinstance(answer, bool):
            return float(answer)
        if isinstance(answer, (int, float)) and 0.0 <= float(answer) <= 1.0:
            return float(answer)
        raise RecipeDataError(f"Answer for noul question '{name}' must be in [0, 1], got {answer!r}.")
    options = question["options"]
    number = isinstance(answer, (int, float)) and not isinstance(answer, bool)
    if kind == "score":
        if question.get("levels") is not None:
            return level_index(question, answer, name)
        if isinstance(answer, bool):
            raise RecipeDataError(f"Answer {answer!r} for score question '{name}' is not a level or a rating.")
        if number:
            return score_number(question, answer, name)
        levels = score_levels(question)
        if isinstance(answer, str) and answer in levels:
            return levels.index(answer)
    text = number_name(answer) if number and math.isfinite(answer) else str(answer)
    if text in options:
        return options.index(text)
    raise RecipeDataError(f"Answer {answer!r} for question '{name}' is not one of {options}.")


def record_state(rec: dict[str, Any], index: int) -> Any:
    """What linden-1 reads: the record's ``state``, else its ``messages`` as a chat."""
    if rec.get("state") is not None:
        return rec["state"]
    if isinstance(rec.get("messages"), list) and rec["messages"]:
        return rec["messages"]
    raise RecipeDataError(f"Record '{record_id(rec, index)}' has no 'state' or 'messages' for the decision model.")


def common_state_shape(states: Iterable[Any]) -> Any:
    """The common input shape for generated examples, with no training values."""

    def shape(state: Any) -> Any:
        remaining = 64

        def visit(value: Any, depth: int) -> Any:
            nonlocal remaining
            remaining -= 1
            if depth > 5 or remaining < 0:
                return None
            if isinstance(value, str):
                return "string"
            if isinstance(value, bool):
                return "boolean"
            if isinstance(value, (int, float)):
                return "number"
            if value is None:
                return "null"
            if isinstance(value, dict):
                if len(value) > remaining or any(
                    not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", key)
                    for key in value
                ):
                    return None
                fields = {key: visit(child, depth + 1) for key, child in value.items()}
                return fields if all(child is not None for child in fields.values()) else None
            if isinstance(value, list):
                if not value:
                    return []
                first = visit(value[0], depth + 1)
                for child in value[1:]:
                    if first is None or visit(child, depth + 1) != first:
                        return None
                return [first] if first is not None else None
            return None

        if linden_prompt.chat_messages(state) is not None:
            return {"messages": "chat"} if isinstance(state, dict) else "chat"
        return visit(state, 0) if isinstance(state, (str, dict, list)) else None

    inputs = iter(states)
    first = shape(next(inputs, None))
    return first if first is not None and all(shape(state) == first for state in inputs) else None


# ----------------------------------------------------------------------------- rendering


def _labels(count: int) -> list[str]:
    two = ("".join(pair) for pair in itertools.product(string.ascii_uppercase, repeat=2))
    return list(itertools.islice(itertools.chain(string.ascii_uppercase, two), count))


def make_renderer(tokenizer: Any, model_id: str) -> tuple[linden_prompt.Renderer, str | None]:
    """linden-1's renderer for ``tokenizer``. A ``test/*`` tokenizer without single-token labels
    A, B, ... after ``Answer:`` gets placeholder label ids (the last token of each label, else an
    unused id), with a warning: its z_base means nothing, which a random dev model's never does."""
    try:
        return linden_prompt.Renderer(tokenizer), None
    except ValueError as exc:
        if not model_id.strip().lower().startswith("test/"):
            raise RecipeConfigError(f"Model '{model_id}' can't be read like linden-1: {exc}.") from exc
        renderer = linden_prompt.Renderer.__new__(linden_prompt.Renderer)
        renderer.tokenizer = tokenizer
        renderer.labels = _labels(linden_prompt.MAX_OPTIONS)
        prefix, _, ending = linden_prompt.frame(tokenizer, "x", None, False)
        probe, _ = linden_prompt.question_block({"type": "noul"}, ["A", "B"])
        context = prefix + probe + ending + linden_prompt.ANSWER
        ids: list[int] = []
        spare = iter(range(len(tokenizer)))
        for label in renderer.labels:
            token = tokenizer.encode(context + " " + label, add_special_tokens=False)[-1]
            while token in ids:
                token = next(spare)
            ids.append(token)
        renderer.label_ids = ids
        return renderer, (
            f"Test model '{model_id}' has no single-token answer labels ({exc}); linden-1's zero-shot logits "
            "are read at placeholder tokens."
        )


def encode_ids(tokenizer: Any, text: str) -> list[int]:
    """A rendered prompt's tokens: the chat template writes the special tokens itself."""
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_pairs(
    records: Sequence[dict[str, Any]],
    questions: dict[str, dict[str, Any]],
    renderer: linden_prompt.Renderer,
    max_seq_len: int,
    *,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One item per (record, answered question): its prompt ids, label and session key.

    Every record is rendered with the full trained question set in bundle order (``questions``),
    as the runtime renders any request: the record's own definition of a question it carries,
    else the trained one, choice criteria in the trained option order. The prompt text depends
    on the whole set (read twice or not, the header's stems), so a request asking any subset in
    any order gets exactly the training prompt. Only answered questions are tokenized and kept.

    Counts records with no answer (``unanswered``) and records whose longest answered question
    prompt exceeds ``max_seq_len`` (``too_long``), which are skipped."""
    pairs: list[dict[str, Any]] = []
    skipped = {"unanswered": 0, "too_long": 0}
    for index, rec in enumerate(records):
        rid = record_id(rec, index + offset)
        expected = rec.get("expected_output") or {}
        if not isinstance(expected, dict):
            raise RecipeDataError(f"Record '{rid}': expected_output must map question -> answer.")
        own = rec.get("questions") or {}
        answers = {name: encode_answer(q, expected.get(name), name) for name, q in questions.items()}
        answers = {k: v for k, v in answers.items() if v is not None}
        if not answers:
            skipped["unanswered"] += 1
            continue
        asked = {
            name: reorder(_question(name, own[name], f"Record '{rid}'") if name in own else q, q["options"])
            for name, q in questions.items()
        }
        rendered = renderer.render(record_state(rec, index + offset), asked)
        ids = {name: encode_ids(renderer.tokenizer, rendered.prompts[name][0]) for name in answers}
        if max(len(v) for v in ids.values()) > max_seq_len:
            skipped["too_long"] += 1
            continue
        key = str(rec["session_id"]) if rec.get("session_id") is not None else rid
        for name, label in answers.items():
            pairs.append({"q": name, "ids": ids[name], "tokens": len(ids[name]), "y": label, "key": key, "record": rid})
    return pairs, skipped


# ----------------------------------------------------------------------------- features


def language_model(lm: Any) -> Any:
    """The decoder whose ``last_hidden_state`` is post final norm (a multimodal model's text model)."""
    inner = tc.base_causal_lm(lm).model
    return getattr(inner, "language_model", inner)


def label_rows(lm: Any, label_ids: Sequence[int], count: int, device: torch.device) -> torch.Tensor:
    """The LM head's rows for the first ``count`` labels, float32 ``[count, hidden]``."""
    weight = tc.base_causal_lm(lm).get_output_embeddings().weight
    return weight[torch.tensor(list(label_ids[:count]), device=weight.device)].detach().float().to(device)


def encode_batches(lengths: Sequence[int], batch_tokens: int, batch_rows: int) -> list[list[int]]:
    """Indices in length order, batched to at most ``batch_tokens`` padded tokens and ``batch_rows`` rows."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    for chunk in tc.chunk_by_tokens(order, lengths, batch_tokens):
        batches.extend(chunk[i : i + batch_rows] for i in range(0, len(chunk), batch_rows))
    return batches


@torch.no_grad()
def encode_pairs(
    lm: Any,
    pairs: Sequence[dict[str, Any]],
    rows: torch.Tensor,
    *,
    pad_id: int,
    device: torch.device,
    batch_tokens: int = ENCODE_BATCH_TOKENS,
    batch_rows: int = ENCODE_BATCH_ROWS,
) -> float | None:
    """Set each pair's ``h`` (last-token post-norm state, the model's dtype, on CPU) and ``z``
    (float32 label logits ``[len(rows)]``, soft-capped) from one forward of its ``ids``, which
    are then dropped. Right-padded, ``use_cache=False``, never the full-vocabulary LM head.

    On a GPU, each batch's activations are released before the next (batch shapes vary, so the
    allocator's cache would otherwise grow), and the peak reserved memory in GB is returned."""
    decoder = language_model(lm)
    softcap = tc.logit_softcap(lm)
    runtime = accelerator(torch, device.type)
    track_peak = runtime is not None and device.type != "mps"
    if track_peak:
        runtime.reset_peak_memory_stats(device)
    for batch in encode_batches([len(p["ids"]) for p in pairs], batch_tokens, batch_rows):
        ids, mask = tc.padded_batch([pairs[i]["ids"] for i in batch], pad_id, device)
        hidden = decoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        last = tc.last_token_pool(hidden, mask)
        z = last.float() @ rows.T
        if softcap:
            z = torch.tanh(z / softcap) * softcap
        for i, h_row, z_row in zip(batch, last.cpu(), z.cpu()):
            pairs[i]["h"] = h_row
            pairs[i]["z"] = z_row
            pairs[i].pop("ids", None)
        del ids, mask, hidden, last, z
        if runtime is not None:
            runtime.empty_cache()
        note_progress()
    return runtime.max_memory_reserved(device) / 1e9 if track_peak else None


def label_count(questions: dict[str, dict[str, Any]]) -> int:
    return max(len(q["options"]) for q in questions.values())




def question_fold(pairs: Sequence[dict[str, Any]], name: str) -> dh.Fold:
    """Question ``name``'s encoded pairs as a fold (``h`` float32, ``z`` its label logits)."""
    rows = [p for p in pairs if p["q"] == name]
    if not rows:
        return dh.Fold(torch.zeros(0, 1), torch.zeros(0, 2), torch.zeros(0))
    return dh.Fold(
        torch.stack([p["h"] for p in rows]).float(),
        torch.stack([p["z"] for p in rows]).float(),
        torch.tensor([float(p["y"]) for p in rows]),
    )


def held_out_inputs(records: Sequence[dict[str, Any]], *, offset: int) -> dict[str, tuple[list[dict[str, str]], bool]]:
    """What linden-1 read for each held-out record (the first REPORT_INPUT_RECORDS), as bounded chat
    messages for the run report's examples; records without a state are left out."""
    inputs: dict[str, tuple[list[dict[str, str]], bool]] = {}
    for index, rec in enumerate(records[:REPORT_INPUT_RECORDS]):
        try:
            state = record_state(rec, index + offset)
        except RecipeDataError:
            continue
        inputs[record_id(rec, index + offset)] = bound_messages(dr.state_messages(state), REPORT_INPUT_CHARS)
    return inputs


def bundle_questions(questions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """``decision_config.json`` questions: type, trained option order, and the SystemOne wording."""
    return {
        name: {
            "type": q["type"],
            "options": q["options"],
            "instructions": q["instructions"],
            "criteria": reorder(q, q["options"])["criteria"],
            **({"levels": q["levels"]} if q.get("levels") is not None else {}),
        }
        for name, q in questions.items()
    }


class DecisionTask(TorchTask):
    kind = "decision"
    artifact_format = "decision_bundle"
    metric_name = "eval_loss"
    metric_mode = "min"
    head_file = HEAD_FILE
    #: Training is the head fits alone (``train_step``): no optimizer steps follow them.
    fixed_steps = 1

    def __init__(self, spec: TrainSpec, train: Sequence[dict[str, Any]], held_out: Sequence[dict[str, Any]], workdir: Path) -> None:
        check_decision_spec(spec.model, spec.adapter)
        super().__init__(spec, workdir)
        schema = spec.params.get("questions")
        train, held_out = with_schema(train, schema), with_schema(held_out, schema)
        self.questions, warnings = parse_questions([*train, *held_out], schema)
        self.warnings.extend(warnings)
        self.resolved = self.resolve(spec.model, "causal_lm")
        self.tokenizer = tc.load_tokenizer(self.resolved)
        self.renderer, warning = make_renderer(self.tokenizer, self.resolved.model_id)
        if warning:
            self.warnings.append(warning)
        self.lm = self.load_lm(self.resolved).eval().requires_grad_(False)
        requested = int(spec.params.get("max_seq_len") or spec.max_seq_len or DECISION_MAX_SEQ_LEN)
        self.max_len = tc.text_max_len(self.lm.config, requested)
        self.hidden_size = int(self.lm.config.get_text_config().hidden_size)
        self.micro_batch_tokens = ENCODE_BATCH_TOKENS

        self.train, skipped = build_pairs(train, self.questions, self.renderer, self.max_len)
        held, held_skipped = build_pairs(held_out, self.questions, self.renderer, self.max_len, offset=len(train))
        if not self.train:
            raise RecipeDataError("DecisionModelRecipe needs training records with expected_output answers.")
        trained_ids = {pair["record"] for pair in self.train}
        self.state_shape = common_state_shape(
            rec["state"] if rec.get("state") is not None else rec.get("messages")
            for i, rec in enumerate(train) if record_id(rec, i) in trained_ids
        )
        self.select_fold, self.report_fold = two_folds(held, [p["key"] for p in held], spec.split.seed)
        self.record_count = len(train) + len(held_out)
        self.skipped = {k: skipped[k] + held_skipped[k] for k in skipped}
        self.example_inputs = held_out_inputs(held_out, offset=len(train))
        if skipped["unanswered"] + held_skipped["unanswered"]:
            self.warnings.append(
                f"{skipped['unanswered'] + held_skipped['unanswered']} records had no answers for any question and were skipped."
            )
        if skipped["too_long"] + held_skipped["too_long"]:
            self.warnings.append(
                f"{skipped['too_long'] + held_skipped['too_long']} records have a question prompt over max_seq_len "
                f"({self.max_len} tokens) and were skipped."
            )

        torch.manual_seed(spec.seed)
        # Keyed by position, not name: a question may be called `type`, `train` or `to`, which
        # ModuleDict refuses or shadows. The bundle names tensors by question (``_named``).
        self.names = list(self.questions)
        self.heads = torch.nn.ModuleDict(
            {
                str(i): dh.ResidualHead(self.hidden_size, dh.outputs_for(q["type"], q["options"]))
                for i, q in enumerate(self.questions.values())
            }
        ).to(self.device)
        self.init_optimizer(self.heads)  # unused by the fit; keeps checkpoints and resume uniform
        self.fits: dict[str, dict[str, Any]] = {}
        self.temperatures = {name: 1.0 for name in self.questions}
        self.calibrated = False
        self.restored = False

    # -- features -------------------------------------------------------------------------
    def num_train_items(self) -> int:
        return len(self.train)

    def item_tokens(self, index: int) -> int:
        return 0

    def planned_prep_tokens(self) -> int:
        return sum(p["tokens"] for p in self.train)

    def prepare(self) -> int:
        """One frozen forward per (record, answered question); the backbone is then released.

        Only training prompts are metered, like held-out evals elsewhere."""
        if self.lm is not None:
            rows = label_rows(self.lm, self.renderer.label_ids, label_count(self.questions), self.device)
            pairs = [*self.train, *self.select_fold, *self.report_fold]
            peak = encode_pairs(self.lm, pairs, rows, pad_id=int(self.tokenizer.pad_token_id), device=self.device)
            if peak is not None:
                log.info("decision feature extraction: peak reserved GPU memory %.1f GB", peak)
            self.close()
        return self.planned_prep_tokens()

    def close(self) -> None:
        self.lm = None
        release_gpu_memory()

    # -- training -------------------------------------------------------------------------
    def train_step(self, indices: list[int], lr: float) -> dict[str, float]:
        """Every question's head fit (``decision_heads.fit_head``); heads restored from a checkpoint are kept."""
        if not self.restored:
            for name, q in self.questions.items():
                train = question_fold(self.train, name)
                if not len(train):
                    self.warnings.append(f"Question '{name}' has no training answers: its head is zero-shot linden-1.")
                    self.fits[name] = {"init": "residual", "lr": None, "select_loss": None, "zero_shot_select_loss": None}
                    continue
                select = question_fold(self.select_fold, name)
                fit = dh.fit_head(
                    q["type"], dh.outputs_for(q["type"], q["options"]), train, select if len(select) else None,
                    seed=self.spec.seed, device=self.device,
                )
                self.head(name).load_state_dict(fit.head.state_dict())
                self.fits[name] = {
                    "init": fit.init, "lr": fit.lr, "select_loss": fit.select_loss,
                    "zero_shot_select_loss": fit.zero_shot_loss, "epochs": fit.epochs,
                    "best_epoch": fit.best_epoch, "epochs_run": fit.epochs_run,
                    "early_stopped": fit.early_stopped, "curves": fit.curves,
                }
        return {"loss": self._loss(self.train), "grad_norm": 0.0}

    def head(self, name: str) -> dh.ResidualHead:
        return self.heads[str(self.names.index(name))]  # type: ignore[return-value]

    def _named(self, params: dict[str, Any]) -> dict[str, torch.Tensor]:
        """``<index>.<tensor>`` parameters as the bundle's ``<question>.<tensor>``, float32, checked
        finite with |x| <= HEAD_MAX_ABS (a head that diverged fails the run here, not at serving)."""
        out: dict[str, torch.Tensor] = {}
        for key, value in params.items():
            index, _, suffix = key.partition(".")
            name = self.names[int(index)]
            tensor = value.detach().float().cpu().contiguous()
            if not bool(torch.isfinite(tensor).all()) or float(tensor.abs().max()) > HEAD_MAX_ABS:
                raise RecipeDataError(
                    f"The head of question '{name}' diverged ({suffix} is not finite or exceeds |{HEAD_MAX_ABS:g}|); "
                    "check its labels, or retrain with more examples."
                )
            out[f"{name}.{suffix}"] = tensor
        return out

    def _logits(self, pairs: Sequence[dict[str, Any]], name: str) -> tuple[torch.Tensor, dh.Fold]:
        q = self.questions[name]
        data = question_fold(pairs, name)
        outputs = dh.outputs_for(q["type"], q["options"])
        if not len(data):
            return torch.zeros(0, outputs), data
        return dh.head_logits(self.head(name), q["type"], data, outputs, self.device), data

    def _loss(self, pairs: Sequence[dict[str, Any]]) -> float:
        """Mean head loss over every (record, question) pair (temperature 1)."""
        total = 0.0
        for name, q in self.questions.items():
            logits, data = self._logits(pairs, name)
            if len(data):
                total += float(dh.head_loss(q["type"], logits, data.y)) * len(data)
        return total / max(1, len(pairs))

    def evaluate(self) -> EvalResult | None:
        if not self.select_fold:
            return None
        return EvalResult(score=self._loss(self.select_fold), metrics={})

    # -- checkpoints ------------------------------------------------------------------------
    def load_weights(self, directory: Path) -> None:
        super().load_weights(directory)
        self.restored = True

    def snapshot(self) -> dict[str, Any]:
        return {**super().snapshot(), "fits": json.loads(json.dumps(self.fits))}

    def write_snapshot(self, snapshot: dict[str, Any], directory: Path, weights_dir: Path, state_dir: Path) -> None:
        self.export(directory, params=snapshot["params"])
        tc.save_named(snapshot["params"], weights_dir)
        tc.save_state_dict(snapshot["optimizer"], snapshot["rng"], state_dir, {"fits": json.dumps(snapshot["fits"])})

    def save_state(self, directory: Path) -> None:
        assert self.optimizer is not None
        tc.save_optimizer_state(self.optimizer, directory, {"fits": json.dumps(self.fits)})

    def load_state(self, directory: Path) -> None:
        assert self.optimizer is not None
        extra = tc.load_optimizer_state(self.optimizer, directory)
        self.fits = json.loads(extra.get("fits") or "{}")

    # -- report -----------------------------------------------------------------------------
    def final_report(self) -> dict[str, Any]:
        warnings: list[str] = []
        if self.select_fold:
            for name, q in self.questions.items():
                logits, data = self._logits(self.select_fold, name)
                self.temperatures[name] = dh.calibrate(q["type"], logits, data.y)
            self.calibrated = True
        else:
            warnings.append("No held-out selection fold: heads were not early-stopped or calibrated (temperature 1.0).")
        heads: dict[str, Any] = {}
        if self.report_fold:
            heads = {name: self._head_report(name) for name in self.questions}
        else:
            warnings.append("The held-out report fold is empty: decision metrics are null.")
        eces = [h["ece"] for h in heads.values() if h and h.get("ece") is not None]
        decision: dict[str, Any] | None = None
        try:
            decision, note = dr.fit_section(self._decision_section())
            if note:
                warnings.append(note)
        except Exception:  # noqa: BLE001 - optional report data never fails a run that trained
            log.warning("the decision run report section failed; the run completes without it", exc_info=True)
        return {
            **({"decision": decision} if decision is not None else {}),
            "eval_examples": len({p["record"] for p in self.report_fold}),
            "selection_examples": len({p["record"] for p in self.select_fold}),
            "eval_loss": self._loss(self.report_fold) if self.report_fold else None,
            "ece": sum(eces) / len(eces) if eces else None,
            "heads": heads or {name: None for name in self.questions},
            "warnings": warnings,
        }

    def _decision_section(self) -> dict[str, Any]:
        """``eval_report.decision`` (run report contract v1, docs/RUN_REPORTS.md)."""
        revision, serving = self._revisions()
        questions: dict[str, Any] = {}
        for name, q in self.questions.items():
            options, option_text = dr.display_options(q)
            ys = {
                fold: [p["y"] for p in pairs if p["q"] == name]
                for fold, pairs in (("train", self.train), ("selection", self.select_fold), ("report", self.report_fold))
            }
            fit = self.fits.get(name) or {}
            training = None
            if fit.get("curves"):
                training = {
                    "init": fit.get("init", "residual"),
                    "lr": fit.get("lr"),
                    "best_epoch": fit.get("best_epoch"),
                    "epochs_run": int(fit.get("epochs_run") or 0),
                    "patience": dh.PATIENCE,
                    "early_stopped": bool(fit.get("early_stopped")),
                    "zero_shot_selection_loss": dr._round(fit.get("zero_shot_select_loss")),
                    "selection_loss": dr._round(fit.get("select_loss")),
                    "curves": [
                        {"init": c["init"], "lr": c["lr"], "epochs": dr.curve_points(c["epochs"])} for c in fit["curves"]
                    ],
                }
            calibration = None
            if ys["report"]:
                logits, data = self._logits(self.report_fold, name)
                probs = dh.probabilities(q["type"], logits, self.temperatures[name])
                calibration = dr.calibration_bins(q["type"], probs, data.y.tolist())
            questions[name] = {
                "type": q["type"],
                "text": dr._text(q.get("instructions"), dr.MAX_TEXT_CHARS),
                "options": options,
                **({"option_text": option_text} if option_text else {}),
                # A schema-trained score's native level values (#68): the SDK checks a schema's scale against them.
                **({"levels": list(q["levels"])} if q.get("levels") is not None else {}),
                "examples": {fold: len(v) for fold, v in ys.items()},
                "labels": {fold: dr.label_counts(q["type"], options, ys[fold]) for fold in ("train", "report")},
                "training": training,
                "calibration": calibration,
            }
        return {
            "version": 1,
            "backbone": {
                "model": self.resolved.model_id,
                "revision": revision,
                "serving_revision": serving,
                "frozen": True,
                "max_seq_len": self.max_len,
            },
            "head": {"kind": "residual_mlp", "hidden": dh.HIDDEN},
            "data": {"records": self.record_count, "skipped": dict(self.skipped)},
            "questions": questions,
        }

    def report_examples(self) -> list[dict[str, Any]]:
        """Held-out records with every answered question's label and the model's answer: the
        report fold first, then the selection fold, at most MAX_EXAMPLES records."""
        picked: list[tuple[str, str, str]] = []
        for fold, pairs in (("report", self.report_fold), ("selection", self.select_fold)):
            keys = {p["record"]: p["key"] for p in pairs}
            picked.extend((fold, rid, key) for rid, key in keys.items())
        picked = picked[:MAX_EXAMPLES]
        wanted = {rid for _, rid, _ in picked}
        answers: dict[str, dict[str, Any]] = {rid: {} for rid in wanted}
        for pairs in (self.report_fold, self.select_fold):
            for name, q in self.questions.items():
                rows = [p for p in pairs if p["q"] == name]
                if not rows or not any(p["record"] in wanted for p in rows):
                    continue
                logits, _ = self._logits(pairs, name)
                probs = dh.probabilities(q["type"], logits, self.temperatures[name])
                options, _ = dr.display_options(q)
                for p, row in zip(rows, probs):
                    if p["record"] in wanted:
                        answers[p["record"]][name] = dr.answer(q["type"], options, row, float(p["y"]))
        out = []
        for i, (fold, rid, key) in enumerate(picked):
            messages, truncated = self.example_inputs.get(rid, ([], True))
            out.append(
                {
                    "id": f"d{i}",
                    "record_id": rid,
                    "session_id": key if key != rid else None,
                    "fold": fold,
                    "messages": messages,
                    "truncated": truncated,
                    "router": None,
                    "decision": {"answers": answers[rid]},
                }
            )
        return out

    def _head_report(self, name: str) -> dict[str, Any] | None:
        q = self.questions[name]
        logits, data = self._logits(self.report_fold, name)
        if not len(data):
            return None
        t = self.temperatures[name]
        report = dh.question_metrics(q["type"], q["options"], dh.probabilities(q["type"], logits, t), data.y)
        fit = self.fits.get(name, {})
        report.update(
            {
                "temperature": t,
                "nll": dh.nll(q["type"], logits, data.y, t),
                "init": fit.get("init"),
                "lr": fit.get("lr"),
                "zero_shot": dh.zero_shot_metrics(q["type"], q["options"], data.z, data.y),
            }
        )
        return report

    # -- export -----------------------------------------------------------------------------
    def _revisions(self) -> tuple[str | None, str | None]:
        """(base_model_revision, serving_revision): linden-1's pinned commits; a dev model's own."""
        if self.resolved.model_id != DECISION_BASE_MODEL:
            return self.resolved.revision, None
        if self.resolved.revision not in (None, LINDEN_REVISION):
            raise RecipeConfigError(
                f"linden-1 resolved to revision {self.resolved.revision}, not the pinned BF16 commit {LINDEN_REVISION}: "
                "heads trained on other weights would not match what Gradiated Cloud serves."
            )
        return LINDEN_REVISION, LINDEN_SERVING_REVISION

    def decision_config(self) -> dict[str, Any]:
        revision, serving = self._revisions()
        return {
            "format": self.artifact_format,
            "format_version": FORMAT_VERSIONS[self.artifact_format],
            "base_model": self.resolved.model_id,
            "base_model_repo": LINDEN_REPO if self.resolved.model_id == DECISION_BASE_MODEL else self.resolved.repo,
            "base_model_revision": revision,
            "serving_revision": serving,
            "adapter": {"kind": DECISION_ADAPTER_KIND},
            "head": {"kind": "residual_mlp", "hidden": dh.HIDDEN, "activation": "gelu_erf", "layer_norm_eps": dh.LAYER_NORM_EPS},
            "pooling": "answer_token",
            "prompt_format": PROMPT_FORMAT,
            "prompt_sha256": prompt_sha256(),
            "hidden_size": self.hidden_size,
            "max_seq_len": self.max_len,
            "questions": bundle_questions(self.questions),
            "heads": {
                name: {
                    "init": self.fits.get(name, {}).get("init", "residual"),
                    "temperature": self.temperatures[name],
                    "outputs": dh.outputs_for(q["type"], q["options"]),
                    "loss": dh.LOSSES[q["type"]],
                }
                for name, q in self.questions.items()
            },
            "calibrated": self.calibrated,
            "head_file": self.head_file,
        }

    def export(self, directory: Path, params: dict[str, Any] | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        tensors = self._named(params if params is not None else dict(self.heads.state_dict()))
        save_file(tensors, str(directory / self.head_file), metadata={"format": self.artifact_format})
        # Not sort_keys: a choice question's criteria keep the trained option order.
        config = self.decision_config()
        (directory / CONFIG_FILE).write_text(json.dumps(dict(sorted(config.items())), indent=2))

    def manifest(self) -> dict[str, Any]:
        """What Gradiated Cloud's publish reads (it never opens the bundle): the backbone and
        its revisions, the adapter kind and every question's trained definition."""
        config = self.decision_config()
        return {
            **self.base_manifest(self.resolved),
            **{k: config[k] for k in ("base_model_repo", "base_model_revision", "serving_revision", "adapter")},
            **{k: config[k] for k in ("prompt_format", "prompt_sha256", "hidden_size", "max_seq_len", "questions")},
            **({} if self.state_shape is None else {"state_shape": self.state_shape}),
            # Checkpoints are uncalibrated (temperature 1): publish refuses them.
            "calibrated": config["calibrated"],
        }


class DecisionRunner(RecipeRunner):
    kind = "decision"

    def build_task(self, spec, train, held_out, workdir, base):  # type: ignore[no-untyped-def]
        return DecisionTask(spec, list(train), list(held_out), workdir)


# ----------------------------------------------------------------------------- local entry points


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def extract_features(
    records: Sequence[dict[str, Any]],
    model: str = DECISION_BASE_MODEL,
    *,
    max_seq_len: int = DECISION_MAX_SEQ_LEN,
    batch_tokens: int = ENCODE_BATCH_TOKENS,
    batch_rows: int = ENCODE_BATCH_ROWS,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The recipe's features for ``records`` with ``model`` (on the GPU when there is one).

    Returns ``questions`` (the trained definitions), ``pairs`` (one per record and answered
    question: ``q``, ``y``, ``record``, ``key``, ``tokens``, ``h`` and ``z``), ``label_ids``,
    ``skipped`` counts, ``warnings`` and ``peak_gpu_memory_gb`` (None on a CPU). ``question_fold(pairs, name)`` turns them into a
    ``decision_heads.Fold`` for ``decision_heads.fit_head``."""
    from ..models import resolve_model

    check_decision_spec(model, {})
    records = with_schema(records, schema)
    questions, warnings = parse_questions(records, schema)
    resolved = resolve_model(model)
    device = tc.pick_device()
    tokenizer = tc.load_tokenizer(resolved)
    renderer, warning = make_renderer(tokenizer, resolved.model_id)
    warnings += [warning] if warning else []
    lm = tc.load_causal_lm(resolved, device).eval().requires_grad_(False)
    limit = tc.text_max_len(lm.config, max_seq_len)
    pairs, skipped = build_pairs(records, questions, renderer, limit)
    rows = label_rows(lm, renderer.label_ids, label_count(questions), device)
    peak = encode_pairs(
        lm, pairs, rows, pad_id=int(tokenizer.pad_token_id), device=device, batch_tokens=batch_tokens, batch_rows=batch_rows
    )
    return {
        "questions": questions,
        "pairs": pairs,
        "label_ids": list(renderer.label_ids[: label_count(questions)]),
        "hidden_size": int(lm.config.get_text_config().hidden_size),
        "skipped": skipped,
        "warnings": warnings,
        "peak_gpu_memory_gb": peak,
    }


def train_bundle(
    records: str | Path | Sequence[dict[str, Any]],
    out_dir: str | Path,
    *,
    model: str = DECISION_BASE_MODEL,
    eval_fraction: float = 0.15,
    seed: int = 42,
    max_seq_len: int | None = None,
    questions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train the recipe on ``records`` (a JSONL path or a list) and write ``decision.grad.tar.gz``
    and ``eval_report.json`` to ``out_dir``: the worker's code path, without a server."""
    from ..bundles import bundle_directory
    from ..runner_types import Budget

    data = read_jsonl(records) if isinstance(records, (str, Path)) else list(records)
    out = Path(out_dir)
    config: dict[str, Any] = {
        "model": model,
        "adapter": {"kind": DECISION_ADAPTER_KIND},
        "split": {"eval_fraction": eval_fraction, "seed": seed},
        "recipe_params": {
            **({} if max_seq_len is None else {"max_seq_len": max_seq_len}),
            **({} if questions is None else {"questions": questions}),
        },
    }
    result = DecisionRunner().run(config, data, budget=Budget(None, 0.0), workdir=out / "work")
    bundle = out / "decision.grad.tar.gz"
    bundle_directory(
        result.artifact_dir,
        bundle,
        manifest={**result.manifest, "format": result.artifact_format, "provenance": {"source": "run", "run_id": "local"}},
        eval_report=result.eval_report,
    )
    (out / "eval_report.json").write_text(json.dumps(result.eval_report, indent=2, sort_keys=True))
    return {"bundle": bundle, "artifact_dir": result.artifact_dir, "eval_report": result.eval_report}
