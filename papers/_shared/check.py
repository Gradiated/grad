"""Exercise your edited train() with real SDK batches but synthetic model outputs."""

import json
import math
import sys
import unittest
from concurrent.futures import Future
from types import SimpleNamespace

import grad
import train
from grad.policies import TurnResult
from grad.trainers import (
    ForwardBackwardResult,
    ForwardResult,
    OptimStepResult,
    RenderedDatum,
    RenderResult,
    Sample,
    SampledPrompt,
    SampleResult,
)
from paper_runtime import load_environment


def resolved(value):
    future = Future()
    future.set_result(value)
    return future


class Fixture:
    """A policy for Environment.rollout_groups and a small Trainer stand-in."""

    id = "trn_check"
    label = "fixture"
    updates = 0
    step = 0

    def __init__(self, tasks):
        self.answers = {t.prompt: t.expected_output for t in tasks}

    def info(self):
        return {
            "label": self.label,
            "trainer_id": self.id,
            "snapshot_seq": 1,
            "step": 0,
        }

    def turn(self, req):
        answer = self.answers[
            req.messages[-1]["content"]
            .split(" The answer is ")[0]
            .split("\nFirst answer:")[0]
        ]
        good = ((req.seed or 0) // 1000) % 2 == 0
        reply = "\\boxed{" + (answer if good else "999999") + "}"
        tokens = [4, 5] if good else [6, 7, 8, 9]
        return TurnResult(
            message={"role": "assistant", "content": reply},
            text=reply,
            prompt_tokens=[1, 2, 3],
            tokens=tokens,
            logprobs=[-0.4] * len(tokens),
        )

    def sample(self, prompts, **kw):
        return resolved(
            SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[1, 2, 3],
                        samples=[
                            Sample(
                                tokens=[4, 5],
                                logprobs=[-0.6, -0.4],
                                text="example",
                                finish_reason="stop",
                            )
                        ],
                    )
                    for _ in prompts
                ]
            )
        )

    def forward(self, data, **kw):
        return resolved(
            ForwardResult(logprobs=[[0.0] + [-0.3] * (len(d.tokens) - 1) for d in data])
        )

    def render(self, data):
        return resolved(
            RenderResult(
                data=[
                    RenderedDatum(tokens=[1, 2, 3, 4], weights=[0.0, 0.0, 0.0, 1.0])
                    for _ in data
                ]
            )
        )

    def forward_backward(self, data, loss, **kw):
        assert data
        if isinstance(data[0], dict):
            assert all(
                d["train_on"] == "last" and d["messages"][-1]["content"] for d in data
            )
            data = self.render(data).result().data
        elif getattr(loss, "kind", None) == "cross_entropy":
            assert all(sum(d.weights) > 0 for d in data)
        else:
            assert all(
                len(d.tokens) == len(d.weights) == len(d.advantages) for d in data
            )
            assert any(any(d.advantages) for d in data), "No advantage signal"
        if isinstance(loss, grad.losses.CustomLoss):
            import torch

            lp = [
                torch.tensor(
                    d.sampling_logprobs
                    if d.sampling_logprobs is not None
                    else [0.0] + [-0.5] * (len(d.tokens) - 1),
                    requires_grad=True,
                )
                for d in data
            ]
            value = loss.compute(
                data,
                SimpleNamespace(
                    logprobs=lp,
                    ref_logprobs=[t.detach().clone() for t in lp],
                    mask=lambda i: torch.tensor(data[i].weights),
                ),
            )
            value.backward()
            assert torch.isfinite(value)
            assert all(x.grad is None or torch.isfinite(x.grad).all() for x in lp)
            assert any(x.grad is not None and x.grad.abs().sum() > 0 for x in lp)
        return resolved(
            ForwardBackwardResult(
                loss=0.1, weight_sum=sum(sum(d.weights) for d in data)
            )
        )

    def optim_step(self, optimizer):
        self.updates += 1
        return resolved(OptimStepResult(step=self.updates, grad_norm=0.2, lr=1e-5))

    def log_metrics(self, metrics, **kw):
        assert all(math.isfinite(x) for x in metrics.values())


def check(config):
    suite = unittest.defaultTestLoader.discover(".", pattern="test_*.py")
    if (
        suite.countTestCases()
        and not unittest.TextTestRunner().run(suite).wasSuccessful()
    ):
        raise SystemExit(1)
    env, tasks = load_environment(config["environment"])
    steps = getattr(train, "CHECK_STEPS", 1)
    config.update(steps=steps, max_tokens=64, seed=42)
    for variant in config["variants"]:
        trainer = Fixture(tasks)
        teacher = grad.TrainerTeacher(trainer) if config["teacher"] else None
        train.train(trainer, env, tasks, config, variant, teacher)
        assert trainer.updates == steps, f"Expected {steps} optimizer updates"
    return {"checked": config["variants"], "synthetic": True}


if __name__ == "__main__":
    print(json.dumps(check(json.load(sys.stdin)["paper"])))
