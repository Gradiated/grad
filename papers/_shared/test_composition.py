"""Call a training function without allocating a trainer."""

import unittest

from paper_runtime import invoke, parameters
from training import Sampling


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "variants": ["small", "large"],
            "steps": 4,
            "group_size": 4,
            "max_tokens": 256,
            "seed": 11,
        }

    def test_bind_only_requested_arguments(self):
        def method(trainer, tasks, *, beta):
            return beta

        runs = {"small": {"beta": 0.1}, "large": {"beta": 0.5}}
        calls = parameters(method, self.config, runs)
        self.assertEqual(invoke(method, None, [], calls["small"], None, None), 0.1)
        self.assertEqual(invoke(method, None, [], calls["large"], None, None), 0.5)

    def test_validate_later_runs_before_starting_any(self):
        def method(trainer, tasks, *, beta):
            self.fail("Never execute a method during binding")

        with self.assertRaises(TypeError):
            parameters(
                method, self.config, {"small": {"beta": 0.1}, "large": {"btea": 0.5}}
            )
        with self.assertRaises(ValueError):
            parameters(method, self.config, {"small": {"steps": 500}, "large": {}})

    def test_independent_sampling(self):
        def method(trainer, tasks, *, env, steps, sampling):
            return env, steps, sampling.group_size

        calls = parameters(
            method,
            self.config,
            {"small": {}, "large": {"sampling": Sampling(group_size=8)}},
        )
        self.assertEqual(
            invoke(method, None, [], calls["large"], "world", None), ("world", 4, 8)
        )
        self.assertEqual(
            invoke(method, None, [], calls["small"], "world", None), ("world", 4, 4)
        )
