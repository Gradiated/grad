"""Multimodal (VLM / audio) SFT and RL template using OpenAI content parts.

Shows how to construct ``Record`` and ``Task`` messages with OpenAI-standard ``image_url``
and ``input_audio`` content parts for multimodal models (such as Gemma 4 or Qwen-VL).

Usage:
    python examples/vlm_multimodal.py --dry-run
    GRADIATED_API_KEY=... python examples/vlm_multimodal.py --model google/gemma-4-12b-it
"""

from __future__ import annotations

import argparse
import base64
from typing import Any

import grad
from grad import Environment, Grad, Record, Rubric, Scorer, Task, Trajectory, advantages, losses, optim

# Tiny 1x1 transparent PNG and minimal WAV header encoded as data URIs for self-contained examples.
TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
TINY_WAV_B64 = base64.b64encode(b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00").decode("ascii")


def build_multimodal_sft_records() -> list[Record]:
    """Create SFT chat records containing both image_url and input_audio content parts."""
    image_record = Record(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Classify the UI status badge shown in this screenshot."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                ],
            },
            {"role": "assistant", "content": "status=healthy"},
        ]
    )
    audio_record = Record(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe and classify the intent of this audio clip."},
                    {"type": "input_audio", "input_audio": {"data": TINY_WAV_B64, "format": "wav"}},
                ],
            },
            {"role": "assistant", "content": "intent=silence"},
        ]
    )
    return [image_record, audio_record]


def build_multimodal_rl_tasks() -> list[Task]:
    """Create multimodal RL tasks with ``image_url`` parts in ``Task.messages``."""
    return [
        Task(
            id="vlm-1",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Report the badge state as status=<state>."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                    ],
                }
            ],
            expected_output="status=healthy",
        ),
    ]


def run_dry_run() -> dict[str, float]:
    """Validate multimodal record serialization and RL rollout pipeline offline."""
    from grad.policies import TurnRequest, TurnResult

    records = build_multimodal_sft_records()
    wire_records = [r.to_dict() for r in records]
    assert len(wire_records) == 2

    class _FakeVLMPolicy:
        label = "dry-vlm@0"

        def info(self) -> dict[str, Any]:
            return {"label": self.label, "trainer_id": "trn_dry_vlm", "snapshot_seq": 1, "step": 0}

        def turn(self, req: TurnRequest) -> TurnResult:
            good = ((req.seed or 0) // 1000) % 2 == 0
            text = "status=healthy" if good else "status=unknown"
            return TurnResult(
                message={"role": "assistant", "content": text},
                text=text,
                prompt_tokens=[1, 2, 3, 4],
                tokens=[10, 11, 99],
                logprobs=[-0.2, -0.2, -0.1],
            )

    env: Environment[None] = Environment(
        rubric=Rubric([Scorer("exact", fn=lambda t: t.text.strip() == str(t.expected_output))]),
        tasks=build_multimodal_rl_tasks(),
        max_turns=1,
    )
    groups = env.rollout_groups(_FakeVLMPolicy(), group_size=4, max_tokens=64, seed=3)
    batch = grad.with_advantages(groups, advantages.GroupStd())
    summary = {
        "sft_records": float(len(wire_records)),
        "rl_datums": float(len(batch)),
        "mean_reward": grad.mean_reward(groups),
    }
    print(f"[dry-run] multimodal SFT + RL template OK: {summary}")
    return summary


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    records = build_multimodal_sft_records()
    with client.trainers.create(model=args.model, name="vlm-multimodal", max_cost_usd=args.max_cost_usd) as trainer:
        fb = trainer.forward_backward(records, loss=losses.CrossEntropy()).result()
        opt = trainer.optim_step(optim.AdamW(lr="auto", objective="sft")).result()
        print(f"SFT warmup step={opt.step} loss={fb.loss:.4f}")

        env: Environment[None] = Environment(
            rubric=Rubric([Scorer("exact", fn=lambda t: t.text.strip() == str(t.expected_output))]),
            tasks=build_multimodal_rl_tasks(),
            max_turns=1,
        )
        groups = env.rollout_groups(trainer, group_size=4, max_tokens=64)
        batch = grad.with_advantages(groups, advantages.GroupStd())
        if batch:
            rl_fb = trainer.forward_backward(batch, loss=losses.PPO()).result()
            rl_opt = trainer.optim_step(optim.AdamW(lr="auto", objective="rl")).result()
            print(f"RL step={rl_opt.step} reward={grad.mean_reward(groups):.3f} loss={rl_fb.loss:.4f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multimodal SFT & RL template using image_url / input_audio parts.")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline smoke test.")
    parser.add_argument("--model", default="google/gemma-4-12b-it")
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
