"""Train on external coding agent harnesses (Claude Code, Codex, OpenCode) via ``snap.proxy()``.

Starts a local OpenAI + Anthropic capturing proxy backed by a live :class:`grad.Snapshot`.
Point ``ANTHROPIC_BASE_URL=proxy.anthropic_url`` (Claude Code) or
``OPENAI_BASE_URL=proxy.openai_url`` (Codex / OpenCode) with a per-episode ``X-Grad-Session``
header, grade each episode's git diff / test result, and train PPO on the captured token-aligned
trajectories.

Usage:
    python examples/proxy_coding_agent.py --dry-run
    GRADIATED_API_KEY=... python examples/proxy_coding_agent.py --model qwen/qwen3-8b
"""

from __future__ import annotations

import argparse
from typing import Any

import httpx

import grad
from grad import Grad, SnapshotProxy, advantages, losses, optim


def run_agent_episode(openai_url: str, session_id: str, prompt: str) -> str:
    """Simulate an external OpenAI-SDK agent making a 2-turn request through the proxy."""
    headers = {"X-Grad-Session": session_id, "Authorization": "Bearer local-proxy"}
    with httpx.Client(timeout=180.0) as http:
        r1 = http.post(
            f"{openai_url}/chat/completions",
            headers=headers,
            json={"model": "student", "messages": [{"role": "user", "content": prompt}], "max_tokens": 64},
        )
        r1.raise_for_status()
        msg1 = r1.json()["choices"][0]["message"]

        r2 = http.post(
            f"{openai_url}/chat/completions",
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
    """Exercise SnapshotProxy end-to-end over real loopback HTTP with a fake Snapshot."""
    from grad.trainers import Sample, SampledPrompt, SampleResult

    class _Resolved:
        def __init__(self, value: Any) -> None:
            self._v = value
            self.op: dict[str, Any] = {"usage": {"cost_usd": 0.0}}

        def result(self, timeout: float | None = None) -> Any:
            return self._v

    class _FakeSnapshot:
        seq = 1
        label = "trn_dry@0"

        class _Trainer:
            id = "trn_dry"
            model = "qwen/qwen3-8b"

        trainer = _Trainer()

        def __init__(self) -> None:
            self._cont_calls = 0

        def info(self) -> dict[str, Any]:
            return {"label": self.label, "trainer_id": self.trainer.id, "snapshot_seq": self.seq, "step": 0}

        def sample(self, prompt: Any, **_kw: Any) -> _Resolved:
            if isinstance(prompt, dict) and "continue" in prompt:
                self._cont_calls += 1
                base_tokens = list(prompt["continue"]["tokens"])
                prompt_tokens = [*base_tokens, 50, 51]
                reply = "Fixed: handle empty input by returning []." if self._cont_calls % 2 == 1 else "Still broken."
                tokens = [20, 21, 99]
            else:
                prompt_tokens = [1, 2, 3]
                reply = "def dedup(xs): return list(dict.fromkeys(xs))"
                tokens = [10, 11, 99]
            return _Resolved(
                SampleResult(
                    results=[
                        SampledPrompt(
                            prompt_tokens=prompt_tokens,
                            samples=[
                                Sample(
                                    tokens=tokens,
                                    logprobs=[-0.2] * len(tokens),
                                    text=reply,
                                    finish_reason="stop",
                                    message={"role": "assistant", "content": reply},
                                )
                            ],
                        )
                    ]
                )
            )

    snap: Any = _FakeSnapshot()
    with SnapshotProxy(snap) as proxy:
        run_agent_episode(proxy.openai_url, "ep-1", "Implement dedup(xs) preserving order.")
        run_agent_episode(proxy.openai_url, "ep-2", "Implement dedup(xs) preserving order.")
        trajs = proxy.trajectories()

    for t in trajs:
        t.reward = 1.0 if "Fixed:" in t.text else 0.0

    batch = grad.with_advantages([trajs], advantages.GroupStd())
    summary = {
        "trajectories": float(len(trajs)),
        "mean_reward": grad.mean_reward([trajs]),
        "datums": float(len(batch)),
    }
    print(f"[dry-run] proxy coding agent RL OK: {summary}")
    return summary


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    with (
        client.trainers.create(model=args.model, name="proxy-coding-agent", max_cost_usd=args.max_cost_usd) as trainer,
        trainer.snapshot() as snap,
        snap.proxy(thinking="auto", preserve_thinking=False) as proxy,
    ):
        print(f"Proxy listening at OpenAI={proxy.openai_url} Anthropic={proxy.anthropic_url}")
        for idx in range(args.episodes):
            run_agent_episode(proxy.openai_url, f"ep-{idx}", "Write a Python function dedup(xs) preserving order.")
        trajs = proxy.trajectories()
        for t in trajs:
            t.reward = 1.0 if "return" in t.text else 0.0
        batch = grad.with_advantages([trajs], advantages.GroupStd())
        if batch:
            fb = trainer.forward_backward(batch, loss=losses.PPO()).result()
            opt = trainer.optim_step(optim.AdamW(lr="auto", objective="rl")).result()
            print(f"step={opt.step} trajectories={len(trajs)} loss={fb.loss:.4f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture external coding agent trajectories via snap.proxy().")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline loopback proxy smoke test.")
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
