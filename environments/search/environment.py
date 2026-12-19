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


class Search(Environment):
    max_turns = 2
    system_prompt = "First write SEARCH followed by keywords. After reading the result, reply with the name alone."

    def setup(self, task, rollout_id):
        return {"task": task, "searched": False}

    def step(self, handle, action):
        if handle["searched"]:
            return Observation(done=True)
        handle["searched"] = True
        query = action.text.removeprefix("SEARCH").strip().lower().split()

        def score(t):
            return len(set(query) & set(t.metadata["document"].lower().split()))

        best = max(self.tasks, key=score)
        handle["hit"] = score(best) > 0 and best.id == handle["task"].id
        return Observation(
            text=best.metadata["document"] if score(best) else "No result"
        )

    def evaluate(self, handle, trajectory):
        return float(
            handle["task"].expected_output.casefold() in trajectory.text.casefold()
        )


def build(tasks):
    return Search(tasks=tasks, version="search-v1")
