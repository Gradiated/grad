import unittest

from train import mezo_step


class DirectionTests(unittest.TestCase):
    def test_two_evaluations_reduce_quadratic(self):
        calls = []

        def loss(w):
            calls.append(w[0])
            return w[0] ** 2

        result = mezo_step([1.0], loss, seed=11)
        self.assertEqual(len(calls), 2)
        self.assertAlmostEqual(sum(calls), 2.0)
        self.assertLess(abs(result[0]), 1.0)
