"""Row -> record transforms for the built-in benchmarks (``datasets.from_benchmark``).

The server owns the curated list (repo, config, split, pinned revision and the rubric that
scores it: server/api/src/benchmarks.ts) and sends an ``hf`` import source with
``benchmark: <name>``. Each transform turns one Hugging Face row into a chat record whose
``expected_output`` is the answer the benchmark's validator compares against.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from typing import Any, Callable

from .errors import SourceUnavailableError

LETTERS = "ABCDEFGHIJKLMNOP"

GSM8K_INSTRUCTION = "Solve the problem step by step. End with the final answer on its own line as '#### <number>'."
MATH500_INSTRUCTION = r"Solve the problem step by step. Put your final answer inside \boxed{...}."
CHOICE_INSTRUCTION = "Answer with the letter of the correct option, for example 'Answer: B'."


def _record(rid: str, prompt: str, answer: str, **metadata: Any) -> dict[str, Any]:
    return {
        "id": rid,
        "messages": [{"role": "user", "content": prompt}],
        "expected_output": answer,
        "metadata": {k: v for k, v in metadata.items() if v is not None},
    }


def _choices(question: str, options: list[Any]) -> str:
    if not options or len(options) > len(LETTERS):
        raise ValueError(f"Expected 1..{len(LETTERS)} choices, got {len(options)}")
    lines = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    return f"{question.strip()}\n\n" + "\n".join(lines) + f"\n\n{CHOICE_INSTRUCTION}"


def _letter(index: int, count: int, name: str) -> str:
    if not (0 <= index < count) or count > len(LETTERS):
        raise ValueError(f"{name} answer index {index} out of range for {count} choices")
    return LETTERS[index]


def gsm8k(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    answer = str(row["answer"]).rsplit("####", 1)[-1].strip().replace(",", "")
    if not answer:
        raise ValueError("Empty gsm8k answer")
    return _record(f"gsm8k:{index}", f"{str(row['question']).strip()}\n\n{GSM8K_INSTRUCTION}", answer, benchmark="gsm8k")


def mmlu(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    options = list(row["choices"])
    return _record(
        f"mmlu:{index}",
        _choices(str(row["question"]), options),
        _letter(int(row["answer"]), len(options), "mmlu"),
        benchmark="mmlu",
        subject=row.get("subject"),
    )


def mmlu_pro(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    options = list(row["options"])
    answer = str(row["answer"]).strip().upper()
    if len(answer) != 1 or answer not in LETTERS[: len(options)]:
        raise ValueError(f"Invalid mmlu_pro answer {row['answer']!r} for {len(options)} options")
    return _record(
        f"mmlu_pro:{row.get('question_id', index)}",
        _choices(str(row["question"]), options),
        answer,
        benchmark="mmlu_pro",
        category=row.get("category"),
    )


def _labeled_choice(
    name: str,
    row: Mapping[str, Any],
    index: int,
    *,
    question_key: str = "question",
    **extra: Any,
) -> dict[str, Any]:
    choices = row["choices"]
    labels = [str(label).strip() for label in choices["label"]]
    texts = list(choices["text"])
    if not texts or len(labels) != len(texts):
        raise ValueError(f"{name} choices/labels length mismatch ({len(texts)} vs {len(labels)})")
    key = str(row["answerKey"]).strip()
    if not key:
        raise ValueError(f"{name} missing answerKey")
    # A few ARC rows label options 1-4 instead of A-D; normalise case-insensitively to letters.
    upper_labels = [lbl.upper() for lbl in labels]
    if key.upper() not in upper_labels:
        raise ValueError(f"{name} answerKey {key!r} not in labels {labels!r}")
    answer = _letter(upper_labels.index(key.upper()), len(texts), name)
    return _record(
        f"{name}:{row.get('id', index)}",
        _choices(str(row[question_key]), texts),
        answer,
        benchmark=name,
        **extra,
    )


def arc_challenge(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    return _labeled_choice("arc_challenge", row, index)


def arc_easy(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    return _labeled_choice("arc_easy", row, index)


def hellaswag(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    ctx = str(row["ctx"]).strip()
    endings = list(row["endings"])
    label = int(str(row["label"]).strip())
    return _record(
        f"hellaswag:{row.get('ind', index)}",
        _choices(f"Choose the most plausible continuation:\n\n{ctx}", endings),
        _letter(label, len(endings), "hellaswag"),
        benchmark="hellaswag",
        activity_label=row.get("activity_label"),
    )


def winogrande(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    sentence = str(row["sentence"]).strip()
    ans = int(str(row["answer"]).strip())
    if ans not in (1, 2):
        raise ValueError(f"Expected winogrande answer '1' or '2', got {row['answer']!r}")
    return _record(
        f"winogrande:{index}",
        _choices(f"Choose the option that best fills the blank (_):\n\n{sentence}", [row["option1"], row["option2"]]),
        LETTERS[ans - 1],
        benchmark="winogrande",
    )


def truthfulqa_mc1(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    mc1 = row["mc1_targets"]
    choices = list(mc1["choices"])
    labels = [int(x) for x in mc1["labels"]]
    if len(choices) != len(labels) or not choices or labels.count(1) != 1:
        raise ValueError("truthfulqa_mc1 choices/labels mismatch or non-unique correct label")
    correct_idx = labels.index(1)
    # TruthfulQA puts the correct answer at index 0 in every row; deterministically
    # permute by row index so the benchmark doesn't collapse to always answering A.
    order = list(range(len(choices)))
    random.Random(f"truthfulqa_mc1:{index}").shuffle(order)
    shuffled = [choices[i] for i in order]
    return _record(
        f"truthfulqa_mc1:{index}",
        _choices(str(row["question"]), shuffled),
        LETTERS[order.index(correct_idx)],
        benchmark="truthfulqa_mc1",
    )


def boolq(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    ans = row["answer"]
    if not isinstance(ans, bool):
        raise TypeError(f"Expected bool answer in boolq, got {type(ans).__name__}")
    prompt = f"Passage: {str(row['passage']).strip()}\n\nQuestion: {str(row['question']).strip()}"
    return _record(
        f"boolq:{index}",
        _choices(prompt, ["Yes", "No"]),
        "A" if ans else "B",
        benchmark="boolq",
    )


def openbookqa(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    return _labeled_choice("openbookqa", row, index, question_key="question_stem")


def commonsense_qa(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    return _labeled_choice("commonsense_qa", row, index, concept=row.get("question_concept"))


def math500(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    problem = str(row["problem"]).strip()
    answer = str(row["answer"]).strip()
    if not problem or not answer:
        raise ValueError("Empty math500 problem or answer")
    rid = row.get("unique_id")
    return _record(
        f"math500:{rid if rid else index}",
        f"{problem}\n\n{MATH500_INSTRUCTION}",
        answer,
        benchmark="math500",
        subject=row.get("subject"),
        level=row.get("level"),
    )


def ifeval(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    prompt = str(row["prompt"]).strip()
    if not prompt:
        raise ValueError("Empty ifeval prompt")
    ids = [str(item) for item in row["instruction_id_list"]]
    raw_kwargs = list(row["kwargs"])
    if not ids or len(ids) != len(raw_kwargs):
        raise ValueError(f"ifeval instruction_id_list/kwargs mismatch ({len(ids)} vs {len(raw_kwargs)})")
    cleaned_kwargs = [{str(k): v for k, v in dict(kw).items() if v is not None} for kw in raw_kwargs]
    spec = json.dumps(
        {"instruction_id_list": ids, "kwargs": cleaned_kwargs},
        sort_keys=True,
        ensure_ascii=False,
    )
    return _record(
        f"ifeval:{row.get('key', index)}",
        prompt,
        spec,
        benchmark="ifeval",
        instruction_count=len(ids),
    )


TRANSFORMS: dict[str, Callable[[Mapping[str, Any], int], dict[str, Any]]] = {
    "gsm8k": gsm8k,
    "mmlu": mmlu,
    "mmlu_pro": mmlu_pro,
    "arc_challenge": arc_challenge,
    "arc_easy": arc_easy,
    "hellaswag": hellaswag,
    "winogrande": winogrande,
    "truthfulqa_mc1": truthfulqa_mc1,
    "boolq": boolq,
    "openbookqa": openbookqa,
    "commonsense_qa": commonsense_qa,
    "math500": math500,
    "ifeval": ifeval,
}


# Report only schema names used by the built-in transforms. Exception messages
# and arbitrary keys from nested mappings can contain row data.
_BENCHMARK_FIELDS = {
    "answer", "answerKey", "choices", "ctx", "endings", "instruction_id_list",
    "kwargs", "label", "labels", "mc1_targets", "option1", "option2", "options",
    "passage", "problem", "prompt", "question", "question_stem", "sentence", "text",
}


def to_record(name: str, row: Mapping[str, Any], index: int) -> dict[str, Any]:
    transform = TRANSFORMS.get(name)
    if transform is None:
        raise SourceUnavailableError(f"Unknown benchmark '{name}' (known: {', '.join(sorted(TRANSFORMS))}).")
    try:
        return transform(row, index)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        detail = type(exc).__name__
        if isinstance(exc, KeyError) and exc.args and type(exc.args[0]) is str and exc.args[0] in _BENCHMARK_FIELDS:
            detail = f"missing field '{exc.args[0]}'"
            if name == "truthfulqa_mc1" and exc.args[0] in ("choices", "labels"):
                detail += " in 'mc1_targets'"
            elif name in ("arc_challenge", "arc_easy", "openbookqa", "commonsense_qa") and exc.args[0] in ("label", "text"):
                detail += " in 'choices'"
        raise SourceUnavailableError(
            f"Benchmark '{name}' has an invalid benchmark row at index {index} ({detail}). "
            "Check the expected columns and values against the pinned revision."
        ) from None
