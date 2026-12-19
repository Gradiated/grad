"""Each comparison changes one normalization choice at a time."""

import unittest

import grad
from experiments import variants
from train import objective


def response(length, reward):
    segment = grad.TokenSegment(
        tokens=[1] + [2] * length,
        weights=[0.0] + [1.0] * length,
        sampling_logprobs=[0.0] + [-0.5] * length,
    )
    return grad.Trajectory(segments=[segment], reward=reward)


class NormalizationTest(unittest.TestCase):
    def test_short_and_long_mistakes(self):
        for variant, settings in variants.items():
            standardized, fixed = settings["standardize"], settings["fixed_length"]
            with self.subTest(variant=variant):
                group = [response(2, 0), response(8, 0), response(2, 1)]
                batch, loss = objective([group], max_tokens=16, **settings)
                short, long, correct = list(batch)
                self.assertAlmostEqual(loss.scale, 1 / 3)
                self.assertEqual(short.weights[-1], 1 / (16 if fixed else 2))
                self.assertEqual(long.weights[-1], 1 / (16 if fixed else 8))
                self.assertEqual(short.weights[0], 0)
                self.assertEqual(short.advantages[-1], long.advantages[-1])
                self.assertGreater(correct.advantages[-1], 0)
                if standardized:
                    self.assertLess(short.advantages[-1], -1 / 3)
                else:
                    self.assertAlmostEqual(short.advantages[-1], -1 / 3)
