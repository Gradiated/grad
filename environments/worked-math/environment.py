"""Single-turn training tasks for the Grad Python SDK."""

import json

from grad import Environment, Rubric, Scorer, Task
from grad.validators import math_equivalence_matches


def load_tasks(path):
    tasks = []
    for line, raw in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(raw)
        for key in ("prompt", "answer", "rationale"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{path}:{line} needs a non-empty {key}")
        prompt = row.pop("prompt")
        answer = row.pop("answer")
        if row.get("rejected") == answer:
            raise ValueError(f"{path}:{line} has identical answers")
        tasks.append(
            Task(id=str(line), prompt=prompt, expected_output=answer, metadata=row)
        )
    return tasks


def correct(t):
    return float(math_equivalence_matches(t.text, t.expected_output))


def build(tasks):
    return Environment(
        tasks=tasks,
        system_prompt=r"Show a short calculation and end with \boxed{answer}.",
        rubric=Rubric([Scorer("math", fn=correct)]),
        max_turns=1,
        version="worked-math-v1",
    )
