"""Row -> record transforms for the built-in benchmarks (``datasets.from_benchmark``).

The server owns the curated list (repo, config, split, pinned revision and the rubric that
scores it: server/api/src/benchmarks.ts) and sends an ``hf`` import source with
``benchmark: <name>``. Each transform turns one Hugging Face row into a chat record whose
``expected_output`` is the answer the benchmark's validator compares against.
"""

from __future__ import annotations

import random
from typing import Any, Callable

from .errors import SourceUnavailableError

LETTERS = "ABCDEFGHIJKLMNOP"

GSM8K_INSTRUCTION = "Solve the problem step by step. End with the final answer on its own line as '#### <number>'."
CHOICE_INSTRUCTION = "Answer with the letter of the correct option, for example 'Answer: B'."


def _record(rid: str, prompt: str, answer: str, **metadata: Any) -> dict[str, Any]:
    return {
        "id": rid,
        "messages": [{"role": "user", "content": prompt}],
        "expected_output": answer,
        "metadata": {k: v for k, v in metadata.items() if v is not None},
    }


def _choices(question: str, options: list[Any]) -> str:
    lines = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    return f"{question.strip()}\n\n" + "\n".join(lines) + f"\n\n{CHOICE_INSTRUCTION}"


def gsm8k(row: dict[str, Any], index: int) -> dict[str, Any]:
    answer = str(row["answer"]).rsplit("####", 1)[-1].strip().replace(",", "")
    return _record(f"gsm8k:{index}", f"{str(row['question']).strip()}\n\n{GSM8K_INSTRUCTION}", answer, benchmark="gsm8k")


def mmlu(row: dict[str, Any], index: int) -> dict[str, Any]:
    return _record(
        f"mmlu:{index}",
        _choices(str(row["question"]), list(row["choices"])),
        LETTERS[int(row["answer"])],
        benchmark="mmlu",
        subject=row.get("subject"),
    )


def mmlu_pro(row: dict[str, Any], index: int) -> dict[str, Any]:
    return _record(
        f"mmlu_pro:{row.get('question_id', index)}",
        _choices(str(row["question"]), list(row["options"])),
        str(row["answer"]).strip(),
        benchmark="mmlu_pro",
        category=row.get("category"),
    )


def _labeled_choice(
    name: str,
    row: dict[str, Any],
    index: int,
    *,
    question_key: str = "question",
    **extra: Any,
) -> dict[str, Any]:
    choices = row["choices"]
    labels = [str(label) for label in choices["label"]]
    key = str(row["answerKey"]).strip()
    # A few ARC rows label options 1-4 instead of A-D; normalise to letters.
    answer = LETTERS[labels.index(key)] if key in labels else key
    return _record(
        f"{name}:{row.get('id', index)}",
        _choices(str(row[question_key]), list(choices["text"])),
        answer,
        benchmark=name,
        **extra,
    )


def arc_challenge(row: dict[str, Any], index: int) -> dict[str, Any]:
    return _labeled_choice("arc_challenge", row, index)


def arc_easy(row: dict[str, Any], index: int) -> dict[str, Any]:
    return _labeled_choice("arc_easy", row, index)


def hellaswag(row: dict[str, Any], index: int) -> dict[str, Any]:
    ctx = str(row["ctx"]).strip()
    endings = list(row["endings"])
    label = int(str(row["label"]).strip())
    return _record(
        f"hellaswag:{row.get('ind', index)}",
        _choices(f"Choose the most plausible continuation:\n\n{ctx}", endings),
        LETTERS[label],
        benchmark="hellaswag",
        activity_label=row.get("activity_label"),
    )


def winogrande(row: dict[str, Any], index: int) -> dict[str, Any]:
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


def truthfulqa_mc1(row: dict[str, Any], index: int) -> dict[str, Any]:
    mc1 = row["mc1_targets"]
    choices = list(mc1["choices"])
    labels = [int(x) for x in mc1["labels"]]
    if len(choices) != len(labels) or not choices:
        raise ValueError("truthfulqa_mc1 choices/labels length mismatch")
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


def boolq(row: dict[str, Any], index: int) -> dict[str, Any]:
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


def openbookqa(row: dict[str, Any], index: int) -> dict[str, Any]:
    return _labeled_choice("openbookqa", row, index, question_key="question_stem")


def commonsense_qa(row: dict[str, Any], index: int) -> dict[str, Any]:
    return _labeled_choice("commonsense_qa", row, index, concept=row.get("question_concept"))


TRANSFORMS: dict[str, Callable[[dict[str, Any], int], dict[str, Any]]] = {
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
}


def to_record(name: str, row: dict[str, Any], index: int) -> dict[str, Any]:
    transform = TRANSFORMS.get(name)
    if transform is None:
        raise SourceUnavailableError(f"Unknown benchmark '{name}' (known: {', '.join(sorted(TRANSFORMS))}).")
    try:
        return transform(row, index)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise SourceUnavailableError(
            f"Benchmark '{name}' row {index} doesn't have the expected columns ({exc!r}); "
            "the pinned revision may have changed upstream."
        ) from exc
