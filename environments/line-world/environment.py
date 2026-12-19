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


class LineWorld(Environment):
    max_turns = 3
    system_prompt = "Reply with one move per turn, left or right."

    def setup(self, task, rollout_id):
        return {"position": 0, "goal": task.metadata["goal"]}

    def step(self, handle, action):
        move = action.text.strip().casefold()
        handle["position"] += {"left": -1, "right": 1}.get(move, 0)
        return Observation(
            text=f"Now at {handle['position']}.",
            done=handle["position"] == handle["goal"],
        )

    def evaluate(self, handle, trajectory):
        return float(handle["position"] == handle["goal"])


def build(tasks):
    return LineWorld(tasks=tasks, version="line-world-v1")
