"""Portable records and project selection without an account or a model."""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from grad._errors import GradConfigError
from grad._projects import current, prepare, snapshot
from grad.project import branch, checkpoint, destination, restore


class ProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, {"GRAD_LAUNCH_ID": "batch", "GRAD_CAPTURE_SOURCE": "1"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GRAD_PROJECT", None)
        self.client = Mock(base_url="http://localhost:9000")
        self.client.whoami.return_value = SimpleNamespace(workspace_id="test", workspace_name="Test")
        self.client.projects.list.return_value = []
        self.client.projects.create.return_value = {"id": "prj_1", "slug": "one"}

    def test_auto_link_and_capture_changed_entrypoint(self):
        folder = self.root / "one"
        folder.mkdir()
        script = folder / "train.py"
        os.environ["GRAD_LAUNCH_SCRIPT"] = str(script)
        for group in [4, 8]:
            script.write_text(f"group_size={group}")
            body = {}
            prepare(self.client, body)
            self.assertEqual(body["project_id"], "prj_1")
            self.assertEqual(body["launch"]["files"]["train.py"], f"group_size={group}")
            self.assertEqual(body["launch"]["id"], "batch")
        self.client.projects.create.assert_called_once()
        self.assertIn("one", (folder / "grad.toml").read_text())
        self.assertEqual((folder / ".grad/.gitignore").read_text(), "*\n")
        self.client.whoami.return_value.workspace_id = "other"
        with self.assertRaisesRegex(GradConfigError, "workspace"):
            current(self.client, str(folder))
        os.environ["GRAD_PROJECT"] = "override"
        self.assertEqual(current(self.client, str(folder)), "override")
        explicit = {"project_id": "selected"}
        prepare(self.client, explicit)
        self.assertEqual(explicit["project_id"], "selected")

    def test_materialized_fork_tracks_upstream_and_local_edits_separately(self):
        state = self.root / ".grad"
        state.mkdir()
        (state / "source.json").write_text(json.dumps({"revision": "c" * 40, "origin": "org/repo/train"}))
        script = self.root / "train.py"
        script.write_text("group_size = 8")
        os.environ["GRAD_LAUNCH_SCRIPT"] = str(script)
        body = {}
        prepare(self.client, body)
        self.assertEqual(body["launch"]["revision"], "c" * 40)
        self.assertNotIn("dirty", body["launch"])
        self.assertEqual(body["launch"]["files"]["train.py"], "group_size = 8")

        del os.environ["GRAD_LAUNCH_SCRIPT"]
        with patch("pathlib.Path.cwd", return_value=self.root):
            direct = {"launch": {"script": "train.py"}}
            prepare(self.client, direct)
            self.assertEqual(direct["launch"]["revision"], "c" * 40)

    def test_git_path_and_monorepo_boundaries(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "remote", "add", "origin", "git@github.com:Org/Example.git"], check=True)
        folder = self.root / "nested"
        (folder / "scripts").mkdir(parents=True)
        (folder / "grad.toml").write_text('[project]\nname="one"')
        match = {"repository": "org/example", "directory": "nested", "id": "prj_2", "slug": "renamed"}
        self.client.projects.list.return_value = [match, dict(match, id="prj_3")]
        with self.assertRaisesRegex(GradConfigError, "Multiple"):
            current(self.client, str(folder / "scripts"))
        self.client.projects.list.return_value = [match]
        self.assertEqual(current(self.client, str(folder / "scripts")), "prj_2")
        self.assertTrue((folder / ".grad/project.json").is_file())
        self.client.projects.create.assert_not_called()

    def test_snapshot_is_explicit_and_bounded(self):
        (self.root / "train.py").write_text("pass")
        (self.root / "big.py").write_text("x" * 800001)
        (self.root / "credentials.json").write_text("{}")
        (self.root / "code.py").write_text('password = "example"')
        self.assertEqual(snapshot(["train.py"], root=self.root), {"train.py": "pass"})
        for path in ["../train.py", "credentials.json", "code.py", ".grad/project.json", "big.py"]:
            with self.assertRaises(GradConfigError):
                snapshot([path], root=self.root)

    def test_checkout_and_explicit_checkpoint_are_mutually_exclusive(self):
        self.assertIsNone(branch(root=self.root))
        state = self.root / ".grad"
        state.mkdir()
        (self.root / "grad.toml").write_text('[project]\nname="one"')
        path = state / "fork.json"
        parent = dict(parent_id="parent", checkpoint_id="ckpt_a")
        path.write_text(json.dumps(parent))
        self.assertEqual(branch(root=state), parent)
        with self.assertRaisesRegex(ValueError, "already specifies"):
            branch("other@2", self.root)
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Invalid fork"):
            branch(root=self.root)
        path.unlink()
        path.symlink_to(self.root / "grad.toml")
        with self.assertRaisesRegex(ValueError, "local Grad state"):
            branch(root=self.root)

    def test_check_scope_before_linking_or_importing(self):
        parent = dict(base_url=self.client.base_url, checkpoint_id="ckpt_a", workspace_id="test")
        for change in (dict(workspace_id="other"), dict(workspace_id=None), dict(publication_id="pub_a"),
                       dict(base_url="https://another.invalid", publication_id="pub_a"), dict(resource={})):
            with self.assertRaises(ValueError):
                destination(self.client, {**parent, **change}, self.root)
        self.client.projects.create.assert_not_called()
        self.client.projects.fork.assert_not_called()
        self.assertFalse((self.root / ".grad").exists())
        self.assertEqual(destination(self.client, parent, self.root), ("test", "prj_1", "ckpt_a"))
        self.client.projects.fork.return_value = {"checkpoint_id": "ckpt_copy"}
        published = dict(base_url=self.client.base_url, publication_id="pub_a")
        self.assertEqual(destination(self.client, published, self.root), ("test", "prj_1", "ckpt_copy"))
        self.client.projects.fork.assert_called_once_with("prj_1", "pub_a")

    def test_portable_checkpoint_checks_content_before_backend_write(self):
        data = b"fixture"
        sha = hashlib.sha256(data).hexdigest()
        state = dict(id="ckpt_a", format="trainer_state", step=2, cursor=3, driver="test", sha256=sha, size_bytes=len(data),
                     archive=dict(model="tiny", step=2, sha256=sha))
        folder = self.root / "runs" / "baseline"
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(dict(version=1, id="a", model="tiny",
            metrics_sha256=hashlib.sha256(b"").hexdigest(), launch=dict(variant="demo", settings={}), checkpoints=[state])))
        (folder / "metrics.jsonl").write_bytes(b"")
        with self.assertRaises(ValueError):
            checkpoint("baseline@4", self.root)
        state["format"] = "weights"
        doc = json.loads((folder / "run.json").read_text())
        (folder / "run.json").write_text(json.dumps({**doc, "checkpoints": [state]}))
        with self.assertRaisesRegex(ValueError, "trainer state"):
            branch("baseline@2", self.root)
        (folder / "run.json").write_text(json.dumps(doc))
        parent = branch("baseline@2", self.root)
        self.assertEqual(parent["cursor"], 3)
        os.environ["GRAD_CACHE_DIR"] = str(self.root / "cache")
        os.environ["GRAD_ARTIFACT_DIR"] = str(self.root / "remote")
        remote = self.root / "remote" / "sha256"
        remote.mkdir(parents=True)
        (remote / sha).write_bytes(data)
        self.client.wire.import_checkpoint_state.return_value = {"checkpoint_id": "ckpt_copy"}
        self.assertEqual(destination(self.client, parent, self.root).checkpoint_id, "ckpt_copy")
        (self.root / "cache" / "sha256" / sha).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "verification"):
            restore(self.client, parent)
        self.client.wire.import_checkpoint_state.assert_called_once()
        (folder / "metrics.jsonl").write_text("{}")
        with self.assertRaisesRegex(ValueError, "metric"):
            checkpoint("baseline@2", self.root)

    def test_terminal_curve_keeps_sparse_parent_and_observed_child_separate(self):
        from grad._curve import Curve

        points = [{"step": i, "metrics": {"reward": i / 10}} for i in [1, 2, 4]]
        curve = Curve(points, 2, 5)
        self.assertEqual(curve.child, {2: .2})
        self.assertIn("·", "".join(curve.frame(60, 8)))
        curve.child[3] = .7
        self.assertEqual(curve.frame(48, 6)[-1], "Original —    Your fork 0.7")
        self.assertEqual(curve.parent, {1: .1, 2: .2, 4: .4})
