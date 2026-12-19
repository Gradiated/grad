"""Stateful tasks for the Grad Python SDK."""

import json

from grad import Environment, Observation, Task


def load_tasks(path):
    tasks = []
    for line, raw in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(raw)
        for key in ("prompt", "answer"):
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


class Notebook(Environment):
    max_turns = 2
    system_prompt = (
        "First write a brief updated memory. Then answer the question in one word."
    )

    def setup(self, task, rollout_id):
        return {"task": task}

    def step(self, handle, action):
        if "note" in handle:
            return Observation(done=True)
        handle["note"] = action.text
        return Observation(
            text=action.text + "\n" + handle["task"].metadata["question"]
        )

    def evaluate(self, handle, trajectory):
        answer = handle["task"].expected_output.casefold()
        return float(
            answer in handle["note"].casefold()
            and answer == trajectory.text.strip().rstrip(".").casefold()
        )


def build(tasks):
    return Notebook(tasks=tasks, version="memory-v1")
