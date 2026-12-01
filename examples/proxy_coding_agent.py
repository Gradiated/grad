"""Train on external coding agent harnesses (Claude Code, Codex, OpenCode) via ``snap.endpoint()``.

Mints a short-lived, scoped server-side OpenAI + Anthropic sampling endpoint bound to a live
:class:`grad.Snapshot`. Point ``ANTHROPIC_BASE_URL=ep.anthropic_base_url`` (Claude Code) or
``OPENAI_BASE_URL=ep.openai_base_url`` (Codex / OpenCode) with ``ep.api_key`` and a per-episode
``X-Grad-Session`` header, grade each episode's git diff / test result, and train PPO on the
captured token-aligned trajectories.

Usage:
    python examples/proxy_coding_agent.py --dry-run
    GRADIATED_API_KEY=... python examples/proxy_coding_agent.py --model qwen/qwen3-8b
"""

from __future__ import annotations

import argparse
from typing import Any

import httpx

import grad
from grad import Grad, TokenSegment, Trajectory, advantages, losses, optim


def run_agent_episode(openai_base_url: str, api_key: str, session_id: str, prompt: str) -> str:
    """Simulate an external OpenAI-SDK agent making a 2-turn request through the trainer endpoint."""
    headers = {"X-Grad-Session": session_id, "Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=180.0) as http:
        r1 = http.post(
            f"{openai_base_url}/chat/completions",
            headers=headers,
            json={"model": "student", "messages": [{"role": "user", "content": prompt}], "max_tokens": 64},
        )
        r1.raise_for_status()
        msg1 = r1.json()["choices"][0]["message"]

        r2 = http.post(
            f"{openai_base_url}/chat/completions",
            headers=headers,
            json={
                "model": "student",
                "messages": [
                    {"role": "user", "content": prompt},
                    msg1,
                    {"role": "user", "content": "Tests failed on empty input; fix the edge case."},
                ],
                "max_tokens": 64,
            },
        )
        r2.raise_for_status()
        return str(r2.json()["choices"][0]["message"]["content"])


def run_dry_run() -> dict[str, float]:
    """Exercise advantage + datum preparation on token-aligned endpoint trajectories offline."""
    trajs: list[Trajectory] = []
    for idx, reply in enumerate(["Fixed: handle empty input by returning [].", "Still broken."]):
        seg = TokenSegment()
        seg.add([1, 2, 3])
        seg.add([10, 11, 99], turn=0, logprobs=[-0.2, -0.2, -0.2])
        seg.add([50, 51])
        seg.add([20, 21, 99], turn=1, logprobs=[-0.2, -0.2, -0.2])
        trajs.append(
            Trajectory(
                session_id=f"ep-{idx + 1}",
                messages=[
                    {"role": "user", "content": "Implement dedup(xs) preserving order."},
                    {"role": "assistant", "content": "def dedup(xs): return list(dict.fromkeys(xs))"},
                    {"role": "user", "content": "Tests failed on empty input; fix the edge case."},
                    {"role": "assistant", "content": reply},
                ],
                segments=[seg],
                turns=2,
                finish_reason="stop",
                reward=1.0 if "Fixed:" in reply else 0.0,
                policy={"label": "trn_dry@0", "trainer_id": "trn_dry", "snapshot_seq": 1, "step": 0},
                sampling={"temperature": 1.0, "top_p": 1.0},
            )
        )

    batch = grad.with_advantages([trajs], advantages.GroupStd())
    summary: dict[str, float] = {
        "trajectories": float(len(trajs)),
        "mean_reward": grad.mean_reward([trajs]),
        "datums": float(len(batch)),
    }
    print(f"[dry-run] trainer endpoint coding agent RL OK: {summary}")
    return summary


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    with (
        client.trainers.create(model=args.model, name="endpoint-coding-agent", max_cost_usd=args.max_cost_usd) as trainer,
        trainer.snapshot() as snap,
        snap.endpoint(thinking="auto", preserve_thinking=False) as ep,
    ):
        print(f"Endpoint ready: OpenAI={ep.openai_base_url} Anthropic={ep.anthropic_base_url}")
        for idx in range(args.episodes):
            run_agent_episode(
                ep.openai_base_url,
                ep.api_key,
                f"ep-{idx}",
                "Write a Python function dedup(xs) preserving order.",
            )
        trajs = ep.trajectories()
        for t in trajs:
            t.reward = 1.0 if "return" in t.text else 0.0
        batch = grad.with_advantages([trajs], advantages.GroupStd())
        if batch:
            fb = trainer.forward_backward(batch, loss=losses.PPO()).result()
            opt = trainer.optim_step(optim.AdamW(lr="auto", objective="rl")).result()
            print(f"step={opt.step} trajectories={len(trajs)} loss={fb.loss:.4f}")
        ep.clear_sessions()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture external coding agent trajectories via snap.endpoint().")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline smoke test.")
    parser.add_argument("--model", default="qwen/qwen3-8b")
    parser.add_argument("--episodes", type=int, default=4)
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
