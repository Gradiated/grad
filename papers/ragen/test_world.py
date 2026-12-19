import unittest
from types import SimpleNamespace

from paper_runtime import load_environment


class WorldTests(unittest.TestCase):
    def test_independent_episodes(self):
        env, tasks = load_environment("line-world")
        a = env.setup(tasks[0], "first")
        b = env.setup(tasks[0], "second")
        self.assertTrue(env.step(a, SimpleNamespace(text="right")).done)
        self.assertEqual(env.evaluate(a, None), 1.0)
        self.assertEqual(env.evaluate(b, None), 0.0)
