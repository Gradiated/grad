import unittest

import grad
from train import objective


class CriticTest(unittest.TestCase):
    def test_second_rollout_uses_learned_prompt_value(self):
        def answer():
            return grad.Trajectory(
                reward=1.0,
                segments=[
                    grad.TokenSegment(
                        tokens=[1, 2], weights=[0.0, 1.0], sampling_logprobs=[0.0, -0.5]
                    )
                ],
            )

        values = {}
        first, _ = objective([[answer()]], values)
        second, _ = objective([[answer()]], values)
        self.assertAlmostEqual(first[0].advantages[-1], 0.5)
        self.assertAlmostEqual(second[0].advantages[-1], 0.0)
