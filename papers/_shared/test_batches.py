"""Batches should cycle fairly even for a short custom task list."""

import unittest

from paper_runtime import task_batch


class BatchTest(unittest.TestCase):
    def test_partial_batch_wraps(self):
        tasks = list(range(6))
        seen = [item for i in range(3) for item in task_batch(tasks, i)]
        self.assertEqual(seen, tasks * 2)
        self.assertEqual(task_batch([1, 2, 3], 1), [2, 3, 1])
