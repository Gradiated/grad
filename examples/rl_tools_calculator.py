"""Multi-turn ToolsEnvironment + Rubric + GroupScorer RL recipe (safe calculator).

Usage:
    python examples/rl_tools_calculator.py --dry-run
    GRADIATED_API_KEY=... python examples/rl_tools_calculator.py --model qwen/qwen3-8b --steps 5
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
from typing import Any

import grad
from grad import Grad, GroupScorer, Rubric, Scorer, Task, ToolsEnvironment, Trajectory, advantages, losses, optim

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return float(_BINARY_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_safe_eval(node.operand)))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression (e.g. '12 * 7 + 5')."""
    tree = ast.parse(expression, mode="eval")
    value = _safe_eval(tree.body)
    return str(int(value)) if value.is_integer() else f"{value:.6g}"


CALC_TASKS: list[Task] = [
    Task(id="c1", prompt="Compute 148 * 37 using the calculator.", expected_output="5476", metadata={"expr": "148 * 37"}),
    Task(id="c2", prompt="Compute (912 - 245) * 6 using the calculator.", expected_output="4002", metadata={"expr": "(912 - 245) * 6"}),
    Task(id="c3", prompt="Compute 256 * 19 + 44 using the calculator.", expected_output="4908", metadata={"expr": "256 * 19 + 44"}),
]


def answer_correct(traj: Trajectory) -> float:
    return 1.0 if str(traj.expected_output) in traj.text else 0.0


def used_calculator(traj: Trajectory) -> float:
    return 1.0 if any(m.get("role") == "tool" for m in traj.messages) else 0.0


def efficient_turns(trajectories: list[Trajectory]) -> list[float]:
    """GroupScorer: prefer fewer tool turns among trajectories that got the right answer."""
    best = min((t.turns for t in trajectories if answer_correct(t) == 1.0), default=0)
    return [1.0 if answer_correct(t) == 1.0 and t.turns <= best else 0.0 for t in trajectories]


def build_environment(tasks: list[Task] = CALC_TASKS) -> ToolsEnvironment:
    rubric = Rubric(
        [
            Scorer("correct", fn=answer_correct, weight=0.75),
            Scorer("tool_use", fn=used_calculator, weight=0.15),
            GroupScorer(efficient_turns, name="turn_efficiency", weight=0.10),
        ]
    )
    return ToolsEnvironment(
        [calculator],
        rubric=rubric,
        tasks=tasks,
        max_turns=4,
        system_prompt="Use the calculator tool for arithmetic, then state the final answer clearly.",
        version="calc-tools-v1",
    )


def run_dry_run() -> dict[str, float]:
    """Run one offline multi-turn tool rollout and advantage step."""
    from grad.policies import TurnRequest, TurnResult

    class _FakeToolPolicy:
        label = "dry-calc@0"

        def info(self) -> dict[str, Any]:
            return {"label": self.label, "trainer_id": "trn_dry", "snapshot_seq": 1, "step": 0}

        def turn(self, req: TurnRequest) -> TurnResult:
            prompt = [100, 101, 102] if req.tokens is None else [*req.tokens, 200, 201]
            last = req.messages[-1]
            if last["role"] == "user":
                user_text = last["content"]
                expr = next((t.metadata["expr"] for t in CALC_TASKS if t.prompt == user_text), "1 + 1")
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "calculator", "arguments": json.dumps({"expression": expr})},
                        }
                    ],
                }
                tokens = [10, 11, 12, 999]
            else:
                good = ((req.seed or 0) // 1000) % 2 == 0
                ans = last["content"] if good else "0"
                msg = {"role": "assistant", "content": f"The answer is {ans}."}
                tokens = [20, 21, 999]
            return TurnResult(
                message=msg,
                text=str(msg["content"]),
                prompt_tokens=prompt,
                tokens=tokens,
                logprobs=[-0.25] * len(tokens),
            )

    env = build_environment()
    groups = env.rollout_groups(_FakeToolPolicy(), group_size=4, max_tokens=128, seed=7)
    batch = grad.with_advantages(groups, advantages.GroupStd())
    summary = {
        "mean_reward": grad.mean_reward(groups),
        "mean_turns": batch.metrics["mean_turns"],
        "datums": float(len(batch)),
    }
    print(f"[dry-run] tools calculator RL OK: {summary}")
    return summary


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    env = build_environment()
    with client.trainers.create(model=args.model, name="rl-tools-calc", max_cost_usd=args.max_cost_usd) as trainer:
        for step in range(1, args.steps + 1):
            groups = env.rollout_groups(trainer, group_size=args.group_size, max_tokens=256, seed=step * 50)
            batch = grad.with_advantages(groups, advantages.GroupStd())
            if not batch:
                continue
            fb = trainer.forward_backward(batch, loss=losses.PPO())
            opt = trainer.optim_step(optim.AdamW(lr="auto", objective="rl"))
            fb_res, opt_res = fb.result(), opt.result()
            print(f"step={opt_res.step} reward={grad.mean_reward(groups):.3f} loss={fb_res.loss:.4f} turns={batch.metrics['mean_turns']:.2f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-turn ToolsEnvironment calculator RL recipe.")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline smoke test.")
    parser.add_argument("--model", default="qwen/qwen3-8b")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-cost-usd", type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run()
    else:
        run_live(args)


if __name__ == "__main__":
    main()
