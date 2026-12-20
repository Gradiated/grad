import unittest
from dataclasses import replace
from unittest.mock import Mock

import grad


class BenchmarkTests(unittest.TestCase):
    def test_replace_does_not_change_original_or_start_work(self):
        client = Mock()
        test = grad.Benchmark("math", dataset="math500", dataset_version=7)
        other = replace(test, max_tokens=256)
        self.assertEqual(test.max_tokens, 1024)
        self.assertIs(
            other.run(client, ["base"], limit=1), client.evals.create.return_value
        )
        opts = client.evals.create.call_args.kwargs
        self.assertEqual(
            (opts["dataset_version"], opts["limit"], opts["max_tokens"]), (7, 1, 256)
        )

    def test_reuses_tasks_with_new_agents(self):
        client = Mock()
        tasks = [grad.Task(prompt="hi")]
        test = grad.Benchmark(
            "chat", tasks=tasks, env=grad.Environment(), solver=lambda x: x + "-agent"
        )
        tasks.clear()
        test.run(client, ["a", "b"])
        opts = client.evals.create.call_args.kwargs
        self.assertEqual(opts["models"], ["a-agent", "b-agent"])
        self.assertEqual(len(opts["tasks"]), 1)

    def test_invalid_combinations(self):
        for opts in (
            {"dataset": "a", "tasks": []},
            {"tasks": []},
            {"env": grad.Environment()},
            {"dataset": "a", "solver": str},
            {"dataset": "a", "dataset_version": 0},
            {"dataset": "a", "samples": 33},
            {"dataset": "a", "max_tokens": 32769},
            {"dataset": "a", "env": grad.Environment(), "rubric": "label"},
        ):
            with self.assertRaises(ValueError):
                grad.Benchmark("bad", **opts)
