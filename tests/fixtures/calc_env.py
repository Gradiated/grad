"""Toy calculator ToolsEnvironment fixture for live CPU RL and agent-eval tests.

Used by Python live tests and by ``grad eval --env tests/fixtures/calc_env.py:env``.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from grad import Rubric, Scorer, Task, Trajectory, environments

_OPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _eval_node(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return int(_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right)))
    raise ValueError(f"unsupported expression node: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Evaluate an integer arithmetic expression such as '12 * 7'."""
    tree = ast.parse(expression, mode="eval")
    return str(_eval_node(tree.body))


def score_answer(traj: Trajectory) -> float:
    """1.0 when the final reply contains the expected integer answer, else 0.0."""
    expected = (traj.expected_output or "").strip()
    if not expected:
        return 0.0
    tokens = [tok.strip(".,!?:;()[]{}\"'") for tok in traj.text.split()]
    return 1.0 if expected in tokens else 0.0


TASKS: list[Task] = [
    Task(
        id=f"calc_{i + 1:02d}",
        prompt=f"Compute {11 + i} * {7 + (i % 9)}. Use the calculator tool and reply with the number.",
        expected_output=str((11 + i) * (7 + (i % 9))),
        metadata={"a": 11 + i, "b": 7 + (i % 9)},
    )
    for i in range(32)
]

env = environments.Tools(
    [calculator],
    rubric=Rubric([Scorer("correct", fn=score_answer)]),
    tasks=TASKS,
    max_turns=4,
    version="1",
)
