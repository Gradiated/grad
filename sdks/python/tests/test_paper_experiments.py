import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

from grad.policies import TurnResult
from grad.trainers import ForwardResult

path = Path(__file__).resolve().parents[3] / "examples" / "paper_experiments.py"
spec = importlib.util.spec_from_file_location("paper_experiments", path)
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)


class Policy:
    label = "fixture"

    def info(self):
        return {"label": self.label, "trainer_id": "test", "snapshot_seq": 1, "step": 0}

    def turn(self, req):
        good = (req.seed // 1000) % 2 == 1
        text = r"\boxed{4}" if good else r"\boxed{3}"
        n = 2 if good else 6
        return TurnResult(
            message={"role": "assistant", "content": text},
            text=text,
            prompt_tokens=[1, 2],
            tokens=[3] * n,
            logprobs=[-0.2] * n,
        )

    def forward(self, data, **kwargs):
        return SimpleNamespace(
            result=lambda: ForwardResult(
                logprobs=[[0.0] + [-0.4] * (len(d.tokens) - 1) for d in data]
            )
        )


class PaperTests(unittest.TestCase):
    def test_paired_arms(self):
        env, _ = paper.inputs(
            None, SimpleNamespace(dataset=None, data=path.with_name("paper_math.jsonl"))
        )
        policy = Policy()
        groups = env.rollout_groups(policy, group_size=2, seed=42, max_tokens=8)
        self.assertEqual([t.reward for t in groups[0]], [1, 0])
        for arms in paper.ARMS.values():
            for arm in arms:
                with self.subTest(arm=arm):
                    batch, loss, repeats = paper.objective(
                        groups, arm, 8, policy, policy
                    )
                    self.assertEqual(len(batch), 2)
                    self.assertEqual(repeats, 2 if arm in paper.ARMS["dapo"] else 1)
                    if arm == "fixed":
                        self.assertEqual(loss.scale, 1 / 16)
                        self.assertEqual(batch[1].advantages[-1], -0.5)
                    if arm == "grpo":
                        self.assertEqual(loss.scale, 0.5)
                        self.assertAlmostEqual(batch[1].weights[-1], 1 / 6)
                    if arm in paper.ARMS["dapo"]:
                        self.assertEqual(
                            loss.clip_high, 0.28 if arm == "clip-higher" else 0.2
                        )

    def test_workspace_eval_uses_existing_dataset_version(self):
        from test_env_evals import FakeEnvEvalServer, wire_env_eval_client

        server = FakeEnvEvalServer(
            datasets={
                "math": [
                    {"id": "q1", "prompt": "Two plus two?", "expected_output": "4"}
                ]
            }
        )
        client, _ = wire_env_eval_client(server)
        args = SimpleNamespace(
            dataset="math",
            dataset_version=3,
            evaluate=True,
            tokens=8,
            seed=42,
            paper="dr-grpo",
        )
        env, _ = paper.inputs(client, args)
        result = paper.evaluate_dataset(client, args, env, Policy())
        self.assertEqual(server.create_bodies[0]["dataset_version"], 3)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.summary[0].overall, 1)
        self.assertEqual(list(server.datasets), ["math"])

    def test_training_preserves_task_ids(self):
        from test_env_evals import FakeEnvEvalServer, wire_env_eval_client

        server = FakeEnvEvalServer(
            datasets={
                "math": [
                    {"id": "q1", "prompt": "Two plus two?", "expected_output": "4"}
                ]
            }
        )
        client, _ = wire_env_eval_client(server)
        env, ref = paper.inputs(
            client, SimpleNamespace(dataset="math", dataset_version=3, evaluate=False)
        )
        self.assertEqual(ref, "math@3")
        self.assertEqual(env.tasks[0].id, "q1")
