"""One training step on the included tasks. Uses a Grad API-key profile."""

from pathlib import Path

import grad
from environment import build, load_tasks

if __name__ == "__main__":
    env = build(load_tasks(Path(__file__).with_name("tasks.jsonl")))
    with (
        grad.Grad() as client,
        client.trainers.create(
            model="qwen/qwen3.5-2b", max_cost_usd=1.0, name="math-example"
        ) as trainer,
    ):
        trainer.wait_ready()
        groups = env.sample_varied_groups(
            trainer, thinking="off", group_size=4, max_tokens=256, target_groups=2
        )
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
        if not batch:
            raise SystemExit(
                "No mixed rewards. Adjust the training questions or group size."
            )
        trainer.forward_backward(batch, loss=grad.losses.PPO()).result()
        trainer.optim_step(grad.optim.AdamW(lr="auto", objective="rl")).result()
        print(trainer.export("math-example").result().ref)
