"""The same starting record can back many independent attempts."""

import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

import _fakes  # noqa: F401
import grad
from grad.policies import TurnResult


class Writer:
    label = "writer"

    def info(self):
        return {"label": self.label}

    def turn(self, request):
        if "private" in repr(request):
            raise AssertionError("policy received grading data")
        text = "read" if request.tokens else "write"
        return TurnResult(
            message={"role": "assistant", "content": text},
            text=text,
            prompt_tokens=[*(request.tokens or []), 1],
            tokens=[2],
            logprobs=[-0.1],
        )


class Files(grad.Environment):
    max_turns = 2

    def __init__(self, root, count):
        super().__init__()
        self.root = root
        self.barrier = threading.Barrier(count, timeout=5)
        self.graded = []
        self.fail = False

    def setup(self, task, rollout_id):
        file = self.root / rollout_id / "state"
        file.parent.mkdir()
        file.write_text(task.seed["initial"]["value"])
        task.seed["initial"]["value"] = "dirty"
        return file

    def step(self, file, action):
        if action.text == "write":
            if file.read_text() != "clean":
                raise ValueError("dirty initial state")
            file.write_text(file.parent.name)
            self.barrier.wait()
            if self.fail:
                raise RuntimeError("interrupted write")
            return grad.Observation(text=file.read_text())
        return grad.Observation(done=True)

    def evaluate(self, file, trajectory):
        self.graded.append(file)
        return float(
            list(file.parent.iterdir()) == [file]
            and file.read_text() == trajectory.rollout_id
            and trajectory.messages[-2]["content"] == trajectory.rollout_id
            and trajectory.expected_output == "private reference"
            and trajectory.metadata["test"] == "private test"
        )

    def teardown(self, file):
        shutil.rmtree(file.parent)


class Episodes(unittest.TestCase):
    def test_wire_fixture_round_trip(self):
        task = grad.Task(prompt="restore", seed={"fixture": "v1"}, metadata={"test": "private"})
        row = task.to_dict()
        self.assertEqual(grad.Task.from_dict(row).to_dict(), row)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps(row))
            (restored,) = grad.load_tasks(path)
            self.assertEqual(restored.seed, task.seed)
            self.assertEqual(restored.metadata, row["metadata"])
            self.assertEqual(restored.to_dict(), row)
            row["seed"] = {"fixture": "v2"}
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "rows.jsonl:1: provide seed"):
                grad.load_tasks(path)

    def test_load_tasks_preserves_metadata_pairs_and_reports_invalid_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            row = {"prompt": "go", "metadata": [["seed", {"fixture": "v1"}]]}
            path.write_text(json.dumps(row))
            (task,) = grad.load_tasks(path)
            self.assertEqual(task.seed, {"fixture": "v1"})
            self.assertEqual(task.metadata, {"seed": task.seed})
            path.write_text("\n" + json.dumps({"prompt": "go", "metadata": ["invalid"]}))
            with self.assertRaisesRegex(ValueError, "rows.jsonl:2:"):
                grad.load_tasks(path)

    def test_seed_metadata_is_available_to_the_grader(self):
        row = {"prompt": "go", "metadata": {"seed": {"repo": "private fixture"}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps(row))
            (task,) = grad.load_tasks(path)
        self.assertEqual(task.seed, row["metadata"]["seed"])
        self.assertEqual(task.to_dict(), row)
        rubric = grad.Rubric([grad.Scorer("ok", fn=lambda t: float(t.metadata["seed"]["repo"] == "private fixture"))])
        env = grad.Environment(max_turns=1, rubric=rubric)
        [[trajectory]] = env.rollout_groups(Writer(), [task], group_size=1)
        self.assertFalse(trajectory.failed)
        self.assertEqual(trajectory.reward, 1.0)

    def test_turn_limit_must_be_a_positive_integer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            for turns in (0, -1, True, 1.25, "2", None):
                path.write_text("\n" + json.dumps({"prompt": "go", "max_turns": turns}))
                with self.assertRaisesRegex(ValueError, "rows.jsonl:2: max_turns"):
                    grad.load_tasks(path)
            path.write_text(json.dumps({"prompt": "go", "max_turns": 2}))
            self.assertEqual(grad.load_tasks(path)[0].max_turns, 2)

    def test_bad_fixture_does_not_abort_other_tasks(self):
        broken = grad.Task(prompt="broken", expected_output="reference", metadata={"lock": threading.Lock(), "row": 1})
        valid = grad.Task(prompt="valid")
        rubric = grad.Rubric([grad.Scorer("ok", fn=lambda t: 1.0)])
        groups = grad.Environment(max_turns=1, rubric=rubric).rollout_groups(
            Writer(), [broken, valid], group_size=2, max_concurrency=2
        )
        results = {group[0].task_index: group for group in groups}
        for result in results[0]:
            self.assertTrue(result.failed)
            self.assertIn("copyable", result.error)
            self.assertEqual(result.expected_output, "reference")
            self.assertEqual(result.metadata["row"], 1)
        self.assertTrue(all(not t.failed for t in results[1]))

    def test_task_rows_keep_line_numbers_and_reject_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            rows = '\ufeff  \n{"prompt":"a"}\n\n{"prompt":"b"}\n\n'
            path.write_text(rows, encoding="utf-8")
            self.assertEqual([t.id for t in grad.load_tasks(path)], ["2", "4"])
            path.write_text(rows + '{"id":"2","prompt":"c"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rows.jsonl:6: duplicate task id"):
                grad.load_tasks(path)

    def test_isolated_handles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data.jsonl"
            data.write_text(
                json.dumps(
                    dict(
                        prompt="Change your file",
                        answer="private reference",
                        metadata={"test": "private test"},
                        seed={"initial": {"value": "clean"}},
                    )
                )
            )
            tasks = grad.load_tasks(data)
            env = Files(root, 8)
            (group,) = env.rollout_groups(
                Writer(), tasks, group_size=8, max_concurrency=8
            )
            self.assertEqual([t.reward for t in group], [1] * 8)
            self.assertEqual(len(set(env.graded)), 8)
            self.assertEqual(tasks[0].seed["initial"]["value"], "clean")
            env.barrier = threading.Barrier(1)
            for env.fail in (True, False):
                [[result]] = env.rollout_groups(Writer(), tasks, group_size=1)
                self.assertEqual(result.failed, env.fail)
                self.assertEqual(list(root.iterdir()), [data])
            self.assertEqual(result.reward, 1)

    def test_setup_returning_after_timeout_is_closed(self):
        release, closed = threading.Event(), threading.Event()

        class Slow(grad.Environment):
            def setup(self, task, rollout_id):
                release.wait(5)
                return "resource"

            def teardown(self, handle):
                closed.set()

        try:
            [[result]] = Slow().rollout_groups(
                Writer(), [grad.Task(prompt="wait")], group_size=1, timeout_s=0.1
            )
            self.assertEqual(result.finish_reason, "timeout")
        finally:
            release.set()
        self.assertTrue(closed.wait(2))

    def test_private_columns_and_initial_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "q",
                        "prompt": "fix",
                        "answer": "secret",
                        "tests": ["private"],
                        "seed": {"commit": "a" * 40},
                    }
                )
            )
            (task,) = grad.load_tasks(path)
            self.assertEqual(task.id, "q")
            self.assertEqual(task.metadata, {"tests": ["private"]})
            self.assertEqual(
                task.prompt_messages(), [{"role": "user", "content": "fix"}]
            )
            self.assertEqual(task.seed, {"commit": "a" * 40})

    def test_invalid_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            for value in ("", "[]", "{}", "{"):
                path.write_text(value)
                with self.assertRaisesRegex(ValueError, "bad.jsonl"):
                    grad.load_tasks(path)
