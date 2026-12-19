"""Single-turn training tasks for the Grad Python SDK."""

import json

from grad import Environment, Rubric, Scorer, Task


def load_tasks(path):
    tasks = []
    for line, raw in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(raw)
        for key in ("prompt", "answer", "rejected"):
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


def exact(t):
    return float(t.text.strip() == t.expected_output.strip())


def build(tasks):
    return Environment(
        tasks=tasks,
        rubric=Rubric([Scorer("exact", fn=exact)]),
        max_turns=1,
        version="translation-pairs-v1",
    )
