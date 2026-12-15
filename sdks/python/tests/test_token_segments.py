"""A rejected token append leaves the training segment aligned."""

import unittest

import grad


class TokenSegmentTests(unittest.TestCase):
    def test_rejected_append_leaves_all_lists_unchanged(self) -> None:
        segment = grad.TokenSegment()
        segment.add([1, 2])

        for tokens, logprobs in (([3, 4], [-0.2]), ([3, 4], [-0.2, "bad"]), ([3, "bad"], [-0.2, -0.3])):
            with self.subTest(tokens=tokens, logprobs=logprobs):
                with self.assertRaises(ValueError):
                    segment.add(tokens, turn=0, logprobs=logprobs)
                self.assertEqual(segment.tokens, [1, 2])
                self.assertEqual(segment.weights, [0.0, 0.0])
                self.assertEqual(segment.sampling_logprobs, [0.0, 0.0])
                self.assertEqual(segment.turn_ids, [-1, -1])

        segment.add([3, 4], turn=1, logprobs=[-0.2, -0.3])
        self.assertEqual(segment.tokens, [1, 2, 3, 4])
        self.assertEqual(segment.weights, [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(segment.sampling_logprobs, [0.0, 0.0, -0.2, -0.3])
        self.assertEqual(segment.turn_ids, [-1, -1, 1, 1])
