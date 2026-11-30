"""Multimodal (VLM / audio) SFT and RL template using OpenAI content parts.

Shows how to construct ``Record`` and ``Task`` messages with OpenAI-standard ``image_url``
and ``input_audio`` content parts for multimodal models (such as Gemma 4 or Qwen-VL).

Usage:
    python examples/vlm_multimodal.py --dry-run
    GRADIATED_API_KEY=... python examples/vlm_multimodal.py --model google/gemma-4-e4b-it
"""

from __future__ import annotations

import argparse
import base64
import struct
from typing import Any

import grad
from grad import Audio, Environment, Grad, Image, Record, Rubric, Scorer, Task, Trajectory, advantages, losses, optim

# Tiny 1x1 PNG and 0.1s 16 kHz PCM16 silence WAV for self-contained examples.
TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
_SILENCE_PCM = b"\x00\x00" * 1600
TINY_WAV_BYTES = (
    struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(_SILENCE_PCM), b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data", len(_SILENCE_PCM))
    + _SILENCE_PCM
)


def build_multimodal_sft_records() -> list[Record]:
    """Create SFT chat records containing both image_url and input_audio content parts."""
    img = Image.from_bytes(TINY_PNG_BYTES)
    aud = Audio.from_bytes(TINY_WAV_BYTES)
    image_record = Record(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Classify the UI status badge shown in this screenshot."},
                    img.to_content_part(),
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
                    aud.to_content_part(),
                ],
            },
            {"role": "assistant", "content": "intent=silence"},
        ]
    )
    return [image_record, audio_record]


def build_multimodal_rl_tasks() -> list[Task]:
    """Create multimodal RL tasks with ``image_url`` parts in ``Task.messages``."""
    img = Image.from_bytes(TINY_PNG_BYTES)
    return [
        Task(
            id="vlm-1",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Report the badge state as status=<state>."},
                        img.to_content_part(),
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


def _has_audio(record: Record) -> bool:
    return any(
        isinstance(part, dict) and part.get("type") == "input_audio"
        for msg in (record.messages or [])
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
    )


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    all_records = build_multimodal_sft_records()
    with client.trainers.create(model=args.model, name="vlm-multimodal", max_cost_usd=args.max_cost_usd) as trainer:
        modalities = set(getattr(trainer, "modalities", None) or ("text", "image"))
        records = all_records if "audio" in modalities else [r for r in all_records if not _has_audio(r)]
        fb = trainer.forward_backward(records, loss=losses.CrossEntropy()).result()
        opt = trainer.optim_step(optim.AdamW(lr="auto", objective="sft")).result()
        print(f"SFT warmup step={opt.step} loss={fb.loss:.4f} (modalities={sorted(modalities)})")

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
    parser.add_argument("--model", default="google/gemma-4-e4b-it")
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
