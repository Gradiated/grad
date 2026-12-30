"""Direct run recovery keeps an immutable checkpoint until its replacement is complete."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from grad_trainer.local_state import LocalRun


class LocalRunTest(unittest.TestCase):
    def test_writer_blocks_resume_only_while_active(self):
        from grad_trainer.local_state import run_lock

        with run_lock(self.root):
            with self.assertRaisesRegex(ValueError, "still in use"), run_lock(self.root, resume=True):
                pass
        with run_lock(self.root, resume=True), run_lock(self.root, resume=True):
            with self.assertRaisesRegex(ValueError, "still in use"), run_lock(self.root):
                pass

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.records = self.root / "records.json"
        self.records.write_text('[{"id": 1}]')
        self.plan = {"resolved_config": {"model": "tiny", "name": "original-run", "lr": 0.001,
                                         "adapter": {"rank": 4}}, "device": {"id": "cpu"}}
        self.run = LocalRun.create(self.root / "original", self.plan, self.records, None)

    def save(self, run, step):
        work = self.root / "scratch"
        work.mkdir()
        (work / "state").write_text(str(step))
        run.save(step, None, work, {})

    def resume(self):
        return LocalRun.create(self.root / "next", self.plan, self.records, str(self.run.directory))

    def test_interrupted_fingerprint_write_leaves_no_receipt(self):
        outbox = self.root / "outbox"
        outbox.mkdir()
        receipt = outbox / "records.sha256"
        def interrupted(path, target):
            self.assertEqual(target, receipt)
            self.assertEqual(path, outbox / "records.sha256.tmp")
            self.assertEqual(path.read_text(), (self.run.directory / "records.sha256").read_text())
            raise OSError("disk full")

        with patch.object(Path, "replace", interrupted):
            run = LocalRun.create(self.root / "next", self.plan, self.records, None, snapshot_receipt=receipt)
        self.assertEqual(list(outbox.iterdir()), [])
        self.assertEqual((run.directory / "records.sha256").read_text(), (self.run.directory / "records.sha256").read_text())

    def test_offline_outbox_keeps_three_steps_and_replaces_same_step(self):
        import json
        self.run.backup = self.root / "backups"
        self.run.backup.mkdir()
        self.plan["resolved_config"]["rule_version"] = "rule-1"
        (self.run.directory / "plan.json").write_text(json.dumps(self.plan))
        marker = self.run.backup / "foreign.recovery"
        marker.touch()
        for generation, step in enumerate((1, 2, 3, 4, 5, 5)):
            work = self.root / "scratch"
            (work / "trainer_state").mkdir(parents=True)
            (work / "trainer_state/state").write_text(str(generation))
            self.run.save(step, None, work, {})
            self.assertFalse(self.run.backup_failed)
        self.assertTrue(marker.exists())
        self.assertEqual(sorted(p.name.split("-")[0] for p in self.run.backup.glob("*-*.recovery")), ["3", "4", "5"])

    def test_backup_survives_rotation_and_rechecks_inputs(self):
        from grad_trainer.bundles import extract_bundle

        self.run.backup = self.root / "backups"
        self.run.backup.mkdir()
        self.plan["resolved_config"]["rule_version"] = "rule-1"
        import json
        (self.run.directory / "plan.json").write_text(json.dumps(self.plan))
        for step in (1, 2):
            work = self.root / "scratch"
            (work / "trainer_state").mkdir(parents=True)
            (work / "trainer_state/state").write_text(str(step))
            (work / "private.txt").write_text("private")
            self.run.save(step, None, work, {})
        self.run.finish()
        prior = self.root / "restored"
        extract_bundle(next(self.run.backup.glob("1-*.recovery")), prior)
        self.assertNotIn("original-run", (prior / "plan.json").read_text())
        self.assertFalse(list(prior.rglob("private.txt")))
        self.assertEqual((prior / "checkpoint-1/trainer_state/state").read_text(), "1")
        resumed = LocalRun.create(self.root / "again", self.plan, self.records, str(prior))
        self.assertEqual(resumed.resume.step, 1)
        self.plan["resolved_config"]["lr"] = 0.1
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            LocalRun.create(self.root / "bad", self.plan, self.records, str(prior))

    def test_resume_rejects_different_training_engine(self):
        self.save(self.run, 1)
        self.plan["engine"] = "mlx"
        with self.assertRaisesRegex(ValueError, "original training engine"):
            self.resume()

    def test_lockless_run_without_a_checkpoint_explains_why(self):
        from grad_trainer.local_state import run_lock

        prior = self.run.directory
        (prior / ".run.lock").unlink()
        for reason in ("no complete checkpoint", "already finished"):
            with self.assertRaisesRegex(ValueError, reason), run_lock(prior, resume=True):
                self.resume()
            self.assertFalse((prior / ".run.lock").exists())
            (prior / "artifact.grad.tar.gz").touch()

    def test_legacy_resume_does_not_write_to_the_archive(self):
        from grad_trainer.local_state import run_lock

        self.save(self.run, 1)
        (self.run.directory / ".run.lock").unlink()
        with run_lock(self.run.directory, resume=True):
            self.assertEqual(self.resume().resume.step, 1)
        self.assertFalse((self.run.directory / ".run.lock").exists())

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

    def test_resume_reports_changed_settings_without_their_values(self):
        self.save(self.run, 1)
        self.plan["resolved_config"].update(name="private-project-name", lr=0.002, adapter={"rank": 8})
        with self.assertRaises(ValueError) as caught:
            self.resume()
        message = str(caught.exception)
        self.assertIn("Changed resolved settings: adapter, lr, name.", message)
        self.assertNotIn("private-project-name", message)
        self.assertNotIn("original-run", message)
        self.assertNotIn("0.002", message)
        self.assertNotIn("records changed", message)
        self.assertFalse((self.root / "next").exists())

    def test_resume_distinguishes_changed_records_and_combined_mismatches(self):
        self.save(self.run, 1)
        self.records.write_text('[{"private_record_value": "do-not-print"}]')
        for changed_settings in (False, True):
            with self.subTest(changed_settings=changed_settings):
                if changed_settings:
                    self.plan["resolved_config"]["name"] = "another-private-name"
                with self.assertRaises(ValueError) as caught:
                    self.resume()
                message = str(caught.exception)
                self.assertIn("Training records changed (content or order).", message)
                self.assertEqual("Changed resolved settings: name." in message, changed_settings)
                self.assertNotIn("do-not-print", message)
                self.assertNotIn("private_record_value", message)
                self.assertNotIn("another-private-name", message)
                self.assertFalse((self.root / "next").exists())

    def test_resume_reports_added_and_removed_settings_even_when_null(self):
        self.save(self.run, 1)
        del self.plan["resolved_config"]["name"]
        self.plan["resolved_config"]["base_artifact"] = None
        with self.assertRaisesRegex(ValueError, "Changed resolved settings: base_artifact, name\\."):
            self.resume()

    def test_matching_settings_do_not_bypass_checkpoint_validation(self):
        self.save(self.run, 1)
        for pointer in ("../outside", "0", "1-invalid", "99"):
            with self.subTest(pointer=pointer):
                (self.run.directory / "latest").write_text(pointer)
                with self.assertRaisesRegex(ValueError, "Missing or invalid local checkpoint"):
                    self.resume()
                self.assertFalse((self.root / "next").exists())

    def test_resume_without_a_readable_records_hash_is_rejected(self):
        self.save(self.run, 1)
        digest = self.run.directory / "records.sha256"
        for broken, changed_settings in (("missing", False), ("missing", True), ("directory", False)):
            with self.subTest(broken=broken, changed_settings=changed_settings):
                digest.unlink(missing_ok=True)
                if broken == "directory":
                    digest.mkdir()
                self.plan["resolved_config"]["lr"] = 0.002 if changed_settings else 0.001
                with self.assertRaises(ValueError) as caught:
                    self.resume()
                message = str(caught.exception)
                self.assertIn("no readable records hash", message)
                self.assertNotIn("Training records changed", message)
                self.assertEqual("Changed resolved settings: lr." in message, changed_settings)
                self.assertFalse((self.root / "next").exists())
                if broken == "directory":
                    digest.rmdir()
