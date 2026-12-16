"""Direct run recovery keeps an immutable checkpoint until its replacement is complete."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from grad_trainer.local_state import LocalRun


class LocalRunTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.records = self.root / "records.json"
        self.records.write_text('[{"id": 1}]')
        self.plan = {"resolved_config": {"model": "tiny"}, "device": {"id": "cpu"}}
        self.run = LocalRun.create(self.root / "original", self.plan, self.records, None)

    def save(self, run, step):
        work = self.root / "scratch"
        work.mkdir()
        (work / "state").write_text(str(step))
        run.save(step, None, work, {})

    def resume(self):
        return LocalRun.create(self.root / "next", self.plan, self.records, str(self.run.directory))

    def test_latest_checkpoint_survives_resume_and_hardware_changes(self):
        self.save(self.run, 1)
        first = self.run.latest
        self.save(self.run, 3)
        self.assertFalse(first.exists())
        self.plan["device"]["id"] = "cuda:0"
        child = self.resume()
        self.assertEqual(child.resume.step, 3)
        self.assertEqual((child.resume.checkpoint_dir / "state").read_text(), "3")
        self.save(child, 4)
        child.finish()
        self.assertFalse((child.directory / "latest").exists())
        self.assertFalse(child.latest.exists())
        self.assertTrue(child.resume.checkpoint_dir.exists())

    def test_emergency_checkpoint_at_periodic_step_publishes_new_state(self):
        self.save(self.run, 40)
        first = self.run.latest
        (first / "state").write_text("periodic")
        self.save(self.run, 40)
        self.assertFalse(first.exists())
        child = self.resume()
        self.assertEqual(child.resume.step, 40)
        self.assertEqual((child.resume.checkpoint_dir / "state").read_text(), "40")
        self.assertEqual(list(self.run.directory.glob("checkpoint-*")), [child.resume.checkpoint_dir])

    def test_failed_publication_leaves_prior_checkpoint_resumable(self):
        self.save(self.run, 40)
        with patch.object(Path, "replace", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.save(self.run, 40)
        self.assertEqual(self.resume().resume.checkpoint_dir, self.run.latest)
        self.assertEqual(list(self.run.directory.glob("checkpoint-*")), [self.run.latest])

    def test_legacy_step_only_pointer_still_resumes(self):
        self.save(self.run, 40)
        original = self.run.directory / "checkpoint-40"
        self.assertEqual(self.run.latest, original)
        self.assertEqual((self.run.directory / "latest").read_text(), "40")
        self.assertEqual(self.resume().resume.checkpoint_dir, original)

    def test_edited_inputs_and_incomplete_checkpoints_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no complete checkpoint"):
            self.resume()
        self.save(self.run, 1)
        self.records.write_text('[{"id": 2}]')
        with self.assertRaisesRegex(ValueError, "original training configuration"):
            self.resume()
        self.records.write_text('[{"id": 1}]')
        self.plan["resolved_config"]["model"] = "different"
        with self.assertRaisesRegex(ValueError, "original training configuration"):
            self.resume()
        self.assertFalse((self.root / "next").exists())
        (self.run.directory / "artifact.grad.tar.gz").touch()
        with self.assertRaisesRegex(ValueError, "already finished"):
            self.resume()
