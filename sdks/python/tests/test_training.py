"""Public training helpers compose with the existing Trainer API."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import grad
from grad import training as tr


def trainer():
    fake = Mock()
    fake.forward_backward.return_value.result.return_value.loss = 0.1
    fake.optim_step.return_value.result.return_value.step = 1
    return fake


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.trainer = trainer()
        self.tasks = [
            grad.Task(
                prompt="Name a color",
                expected_output="blue",
                metadata={"rejected": "apple"},
            )
        ]
        self.env = Mock()
        self.env.rollout_groups.return_value = [
            [
                grad.Trajectory(
                    reward=1.0,
                    finish_reason="done",
                    segments=[
                        grad.TokenSegment(
                            tokens=[0, 1],
                            weights=[0.0, 1.0],
                            sampling_logprobs=[0.0, -0.1],
                        )
                    ],
                )
            ]
        ]
        self.sampling = tr.Sampling(group_size=2)

    def test_batch_and_weight_normalization(self):
        self.assertEqual(tr.task_batch(list(range(5)), 1), [4, 0, 1, 2])
        with self.assertRaises(ValueError):
            tr.task_batch([], 0)
        with self.assertRaises(ValueError):
            tr.normalized_ppo([])
        d = grad.Datum(tokens=[1, 2, 3], weights=[0, 1, 1])
        self.assertEqual(tr.normalized_ppo([d], budget=4).scale, 1)
        self.assertEqual(d.weights, [0, 0.25, 0.25])
        with self.assertRaises(ValueError):
            tr.normalized_ppo([d], budget=0)
        with self.assertRaises(ValueError):
            tr.Sampling(group_size=0)

    def test_normalize_single_pass_rollout_segments(self):
        first = grad.Datum(tokens=[1, 2], weights=[0, 1])
        second = grad.Datum(tokens=[1, 2, 3], weights=[0, 1, 1])
        loss = tr.normalized_ppo([iter([first, second])])
        self.assertEqual(loss.scale, 1.0)
        self.assertEqual(first.weights, [0.0, 1 / 3])
        self.assertEqual(second.weights, [0.0, 1 / 3, 1 / 3])
        for bad in [SimpleNamespace(), [None]]:
            with self.assertRaisesRegex(TypeError, "grad.Datum"):
                tr.normalized_ppo([bad])

    def test_normalization_accepts_weighted_wrappers_and_validates_before_mutation(
        self,
    ):
        first = SimpleNamespace(weights=[0, 1, 1])
        second = SimpleNamespace(weights=[0, 0])
        with self.assertRaises(ValueError):
            tr.normalized_ppo([first, [second]])
        self.assertEqual(first.weights, [0, 1, 1])
        with self.assertRaises(TypeError):
            tr.normalized_ppo([first, [None]], budget=4)
        self.assertEqual(first.weights, [0, 1, 1])
        second.weights = [0, 1]
        loss = tr.normalized_ppo([first, [second]], budget=4)
        self.assertEqual(first.weights, [0, 0.25, 0.25])
        self.assertEqual(second.weights, [0, 0.25])
        self.assertEqual(loss.scale, 0.5)

    def test_normalization_rejects_repeated_objects_before_mutation(self):
        shared = grad.Datum(tokens=[1, 2], weights=[0, 1])
        a = grad.Datum(tokens=[1, 2], weights=[0, 1])
        b = grad.Datum(tokens=[1, 2, 3], weights=[0, 1, 1])
        for batch in ([[shared, a], [shared, b]], [[shared, shared]], [shared, shared]):
            with self.assertRaisesRegex(ValueError, "distinct datum"):
                tr.normalized_ppo(batch)
            self.assertEqual(shared.weights, [0, 1])
            self.assertEqual(a.weights, [0, 1])
            self.assertEqual(b.weights, [0, 1, 1])

    def test_group_credit(self):
        self.assertEqual(tr.centered([1.0, 0.0]), [0.5, -0.5])
        group = [
            SimpleNamespace(failed=False, reward=1.0),
            SimpleNamespace(failed=True, reward=-1.0),
            SimpleNamespace(failed=False, reward=1.0),
        ]
        self.assertEqual(tr.group_ppo([group]), ([], None))
        self.assertEqual(tr.group_ppo([group[:2]]), ([], None))
        with self.assertRaises(ValueError):
            tr.group_ppo([group], lambda rows: [0.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            tr.group_ppo([group], lambda rows: [float("nan"), 0.0])

    def test_tied_fractional_rewards_have_exactly_zero_credit(self):
        self.assertEqual(tr.centered([0.1] * 3), [0.0] * 3)
        group = [SimpleNamespace(failed=False, reward=0.1) for _ in range(3)]
        self.assertEqual(tr.group_ppo([group]), ([], None))

    def test_zero_credit_rollouts_contribute_to_the_mean(self):
        single = self.env.rollout_groups.return_value[0][0]
        zero = grad.Trajectory(reward=0.0, finish_reason="done", segments=single.segments)
        ties = [single] * 4
        mixed = [single, zero, single, zero]
        batch, loss = tr.group_ppo([ties, ties, ties, mixed])
        self.assertEqual(len(batch), 4)
        self.assertEqual(loss.scale, 1 / 16)

        # A custom estimator can also assign zero within a mixed group.
        failed = SimpleNamespace(failed=True)
        batch, loss = tr.group_ppo([[single, failed], [single, single, zero, failed]],
                                   lambda rows: [1.0, 0.0, -1.0])
        self.assertEqual(len(batch), 2)
        self.assertEqual(loss.scale, 1 / 3)

    def test_context_reset_does_not_increase_rollout_weight(self):
        single = self.env.rollout_groups.return_value[0][0]
        split = grad.Trajectory(
            reward=0.0,
            finish_reason="done",
            segments=[
                single.segments[0],
                grad.TokenSegment(
                    tokens=[0, 1, 2],
                    weights=[0.0, 1.0, 1.0],
                    sampling_logprobs=[0.0, -0.1, -0.2],
                ),
            ],
        )
        ties = [SimpleNamespace(failed=False, reward=0.1) for _ in range(3)]
        batch, loss = tr.group_ppo([ties, [split, single]])
        self.assertEqual(loss.scale, 1 / 5)
        self.assertEqual([sum(d.weights) for d in batch], [1 / 3, 2 / 3, 1.0])
        self.assertEqual(batch[1].weights, [0.0, 1 / 3, 1 / 3])

        responses = [grad.Datum.from_trajectory(t, 1.0) for t in (split, single)]
        self.assertEqual(tr.normalized_ppo(responses, budget=4).scale, 0.5)
        self.assertEqual(
            [sum(d.weights) for row in responses for d in row], [0.25, 0.5, 0.25]
        )

    def test_supervised_and_preference_records(self):
        tr.supervise(
            self.trainer, self.tasks, 1, lambda t: [(t.prompt, t.expected_output)]
        )
        data = self.trainer.forward_backward.call_args.args[0]
        self.assertEqual(data, [tr.chat("Name a color", "blue")])
        tr.preferences(
            self.trainer,
            self.tasks,
            1,
            lambda total, mean, ratio: ratio,
            reference=True,
        )
        args = self.trainer.forward_backward.call_args
        self.assertTrue(args.kwargs["loss"].include_ref_logprobs)
        self.assertEqual(args.args[0][1], tr.chat("Name a color", "apple"))
        with self.assertRaises(ValueError):
            tr.update(self.trainer, [], grad.losses.CrossEntropy())

    def test_score_ignores_prompt(self):
        self.trainer.render.return_value.result.return_value.data = [
            grad.Datum(tokens=[0, 1, 2], weights=[0, 0, 1])
        ]
        self.trainer.forward.return_value.result.return_value.logprobs = [[0, -9, -0.5]]
        self.assertEqual(tr.answer_scores(self.trainer, [tr.chat("q", "a")]), [-0.5])

    def test_rl_uses_partial_final_batch(self):
        def objective(groups):
            return grad.Datum.from_trajectory(groups[0][0], 1.0), grad.losses.PPO()

        tr.rl(
            self.trainer,
            self.env,
            self.tasks,
            3,
            self.sampling,
            objective,
            updates_per_batch=2,
        )
        self.assertEqual(self.trainer.optim_step.call_count, 3)
        self.assertEqual(self.env.rollout_groups.call_count, 2)
        self.env.sample_varied_groups.return_value = []
        with self.assertRaisesRegex(ValueError, "No trainable groups"):
            tr.rl(
                self.trainer,
                self.env,
                self.tasks,
                1,
                self.sampling,
                objective,
                dynamic=True,
            )

    def test_self_training_excludes_truncations(self):
        tr.self_train(self.trainer, self.env, self.tasks, 1, self.sampling, lambda g: g)
        self.env.rollout_groups.return_value[0][0].finish_reason = "length"
        with self.assertRaisesRegex(ValueError, "No eligible"):
            tr.self_train(
                self.trainer, self.env, self.tasks, 1, self.sampling, lambda g: g
            )
        self.trainer.optim_step.assert_called_once()

    def test_ratio_normalization_needs_reference(self):
        with self.assertRaisesRegex(ValueError, "reference"):
            tr.PairLoss(Mock(), False, normalize_ratios=True)

    def test_synthesis_skips_incomplete_round(self):
        def build(tasks, ask):
            return [(tasks[0].prompt, ask([tasks[0].prompt], 1)[0])]

        def result(reason):
            return SimpleNamespace(
                results=[
                    SimpleNamespace(
                        samples=[SimpleNamespace(text="blue", finish_reason=reason)]
                    )
                ]
            )

        self.trainer.sample.return_value.result.side_effect = [
            result("stop"),
            result("length"),
            result("stop"),
        ]
        tr.synthesize(self.trainer, self.tasks, 3, self.sampling, build)
        self.assertEqual(self.trainer.optim_step.call_count, 2)

    def test_synthesis(self):
        sample = SimpleNamespace(text="blue", finish_reason="stop")
        self.trainer.sample.return_value.result.return_value.results = [
            SimpleNamespace(samples=[sample])
        ]

        def build(tasks, ask):
            return [(tasks[0].prompt, ask([tasks[0].prompt], 1)[0])]

        tr.synthesize(self.trainer, self.tasks, 2, self.sampling, build)
        self.assertEqual(self.trainer.sample.call_args.kwargs["seed"], 22)
        sample.finish_reason = "length"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tr.generate(self.trainer, ["q"], self.sampling, 1)
