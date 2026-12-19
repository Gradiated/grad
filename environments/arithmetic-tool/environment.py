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


class Calculator(Environment):
    max_turns = 2
    system_prompt = "First write only a calculation like 7 * 8. After the tool replies, give the number."

    def setup(self, task, rollout_id):
        return {"task": task}

    @staticmethod
    def calculate(text):
        import re

        m = re.fullmatch(r"\s*(-?\d{1,6})\s*([-+*])\s*(-?\d{1,6})\s*", text)
        if not m:
            return "Expected an expression like 2 + 3"
        a, op, b = m.groups()
        a, b = int(a), int(b)
        return str({"+": a + b, "-": a - b, "*": a * b}[op])

    def step(self, handle, action):
        if "result" in handle:
            return Observation(done=True)
        handle["result"] = self.calculate(action.text)
        return Observation(text=handle["result"])

    def evaluate(self, handle, trajectory):
        import re

        numbers = re.findall(r"-?\d+", trajectory.text)
        return float(bool(numbers) and numbers[-1] == handle["task"].expected_output)


def build(tasks):
    return Calculator(tasks=tasks, version="arithmetic-tool-v1")
