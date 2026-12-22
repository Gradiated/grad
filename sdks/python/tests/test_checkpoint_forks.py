"""Portable records and project selection without an account or a model."""

import concurrent.futures
import hashlib
import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from _fakes import json_reply, make_client
from grad import training
from grad._errors import GradConfigError
from grad._projects import current, prepare, project_name, snapshot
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
        os.environ.pop("GRAD_LAUNCH_SCRIPT", None)
        self.client = Mock(base_url="http://localhost:9000")
        self.client.whoami.return_value = SimpleNamespace(workspace_id="test", workspace_name="Test")
        self.client.project = None
        self.client._submission_project.return_value = None
        self.client.projects.list.return_value = []
        self.client.projects.create.return_value = {"id": "prj_1", "name": "one"}

    def test_directory_names_become_project_slugs(self):
        for folder, slug in [("Reasoning__Experiments 2", "reasoning-experiments-2"),
                             ("---", "training"), ("a" * 199 + " extra", "a" * 199)]:
            root = self.root / folder
            root.mkdir()
            self.assertEqual(project_name(root), slug)
            (root / "grad.toml").write_text('[project]\nname = "Bad Name"\n')
            with self.assertRaises(GradConfigError):
                project_name(root)

    def test_managed_and_interactive_runs_share_the_explicit_project_and_launch(self):
        os.environ["GRAD_PROJECT"] = "other"
        os.environ["GRAD_LAUNCH_SCRIPT"] = str(self.root / "train.py")
        (self.root / "train.py").write_text("group_size = 8")
        project = "prj_1"
        client, sender, _ = make_client({
            "POST /v1/trainers": {"id": "trn_1", "project_id": project},
            "POST /v1/runs": {"id": "run_1", "project_id": project, "name": "sft", "status": "queued"},
        })
        with client:
            trainer = client.trainers.create("tiny", max_cost_usd=1, project_id=project, launch={"variant": "rl"})
            managed = client.runs.create("math", name="sft", recipe={"kind": "sft"},
                                         project_id=project, launch={"variant": "sft"})
        self.assertEqual((trainer.project_id, managed.project_id), (project, project))
        for request, variant in zip(sender.sent, ["rl", "sft"], strict=True):
            self.assertEqual(request.json["project_id"], project)
            launch = request.json["launch"]
            self.assertEqual((launch["id"], launch["script"], launch["variant"]), ("batch", "train.py", variant))
            self.assertEqual(launch["files"], {"train.py": "group_size = 8"})
        self.assertFalse((self.root / ".grad").exists())

    def test_comparison_link_does_not_opt_in_to_source_or_checkpoints(self):
        payload = {"run_ids": ["trn_a", "trn_b"]}
        publication = {"id": "pub_a", **payload}
        client, sender, _ = make_client({
            "POST /v1/publications": publication,
            "GET /v1/publications": {"data": [publication]},
            "GET /v1/publications/pub_a": publication,
            "POST /v1/publications/pub_a/revoke": {"revoked": True},
        })
        with client:
            link = client.wire.create_publication(payload, idempotency_key="comparison")
            self.assertEqual(sender.sent[-1].json, payload)
            self.assertEqual(sender.sent[-1].headers["idempotency-key"], "comparison")
            self.assertEqual(client.wire.list_publications()["data"], [link])
            self.assertEqual(client.wire.get_publication(link["id"]), link)
            self.assertEqual(sender.sent[-1].query, {})
            self.assertTrue(client.wire.revoke_publication(link["id"])["revoked"])

    def test_public_fork_links_once_and_resumes_only_the_destination_copy(self):
        project = {"id": "prj_1", "name": "one"}
        client, sender, _ = make_client({
            "GET /v1/whoami": json_reply({"workspace_id": "test"}),
            "GET /v1/projects": json_reply({"projects": []}),
            "POST /v1/projects": json_reply(project),
            "POST /v1/projects/prj_1/forks": json_reply({"checkpoint_id": "ckpt_copy"}),
            "POST /v1/trainers": json_reply({"id": "trn_child", "project_id": "prj_1", "step": 2}),
            "GET /v1/projects/prj_1/runs": json_reply({"data": [{"id": "trn_child", "parent_id": "trn_a"}]}),
        })
        (self.root / "grad.toml").write_text('[project]\nname="one"')
        (self.root / "train.py").write_text("group_size = 8")
        parent = dict(base_url=client.base_url, publication_id="pub_a", checkpoint_id="ckpt_original")
        with client:
            target = destination(client, parent, self.root)
            self.assertEqual(sender.sent[-2].json, {"name": "one"})
            self.assertEqual(sender.sent[-1].json, {"publication_id": "pub_a"})
            self.assertEqual(client.projects.current(str(self.root)), target.project_id)
            files = client.projects.snapshot(["train.py"], root=self.root)
            trainer = client.trainers.resume(target.checkpoint_id, project_id=target.project_id,
                                             launch={"id": "launch", "files": files}, max_cost_usd=1)
            body = sender.sent[-1].json
            self.assertEqual(body["from_checkpoint"], "ckpt_copy")
            self.assertEqual(body["project_id"], "prj_1")
            self.assertEqual(body["launch"]["files"]["train.py"], "group_size = 8")
            [run] = client.projects.runs(target.project_id, run_id=trainer.id)
            self.assertEqual(sender.sent[-1].query, {"run_id": ["trn_child"]})
            self.assertEqual(run["parent_id"], "trn_a")

    def test_concurrent_first_launch_accepts_identical_links(self):
        folder = self.root / "prj_reserved"
        folder.mkdir()
        barrier = threading.Barrier(2, timeout=5)

        def create(slug, **kwargs):
            barrier.wait()
            return {"name": slug, "id": "prj_1"}

        self.client.projects.create.side_effect = create
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            links = list(pool.map(lambda _: current(self.client, str(folder)), range(2)))
        self.assertEqual(links, ["prj_1", "prj_1"])
        saved = json.loads((folder / ".grad/project.json").read_text())
        self.assertEqual(saved["name"], "prj-reserved")
        self.assertEqual(saved["project_id"], "prj_1")
        self.assertEqual(current(self.client, str(folder)), "prj_1")
        self.assertEqual(self.client.projects.create.call_count, 2)

    def test_first_launch_refuses_a_conflicting_link_or_repository(self):
        (self.root / "grad.toml").write_text('[project]\nname="one"')
        self.client.projects.list.return_value = [{"name": "one", "repository": "org/other"}]
        with self.assertRaisesRegex(GradConfigError, "different source"):
            current(self.client, str(self.root))
        self.client.projects.create.assert_not_called()

        def concurrent_link():
            state = self.root / ".grad"
            state.mkdir()
            (state / ".gitignore").write_text("*\n")
            (state / "project.json").write_text(json.dumps({"project_id": "prj_other"}))
            return [{"name": "one", "id": "prj_1"}]

        self.client.projects.list.side_effect = concurrent_link
        with self.assertRaisesRegex(GradConfigError, "association changed"):
            destination(self.client, None, self.root)
        link = json.loads((self.root / ".grad/project.json").read_text())
        self.assertEqual(link, {"project_id": "prj_other"})

    def test_rejects_linked_or_invalid_project_inputs(self):
        manifest = self.root / "grad.toml"
        manifest.write_text('[project]\nname="   "')
        with self.assertRaisesRegex(GradConfigError, "valid"):
            current(self.client, str(self.root))
        manifest.unlink()
        manifest.symlink_to(self.root / "outside")
        with self.assertRaisesRegex(GradConfigError, "regular"):
            current(self.client, str(self.root))
        manifest.unlink()
        (self.root / ".grad").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(GradConfigError, "local"):
            current(self.client, str(self.root))
        self.client.projects.create.assert_not_called()

    def test_fork_switches_to_the_local_revision_only_after_git_tracks_the_project(self):
        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
                cwd=self.root, text=True,
            ).strip()

        git("init", "-q")
        git("commit", "--allow-empty", "-qm", "outer repository")
        project = self.root / "fork"
        state = project / ".grad"
        state.mkdir(parents=True)
        (state / "source.json").write_text(json.dumps({"revision": "c" * 40}))
        script = project / "train.py"
        script.write_text("group_size = 4")
        os.environ["GRAD_LAUNCH_SCRIPT"] = str(script)
        body = {"project_id": "prj_1"}
        prepare(self.client, body)
        self.assertEqual(body["launch"]["revision"], "c" * 40)

        git("add", "fork/train.py")
        git("commit", "-qm", "track fork")
        script.write_text("group_size = 8")
        body = {"project_id": "prj_1"}
        prepare(self.client, body)
        self.assertEqual(body["launch"]["revision"], git("rev-parse", "HEAD"))
        self.assertTrue(body["launch"]["dirty"])
        self.assertEqual(body["launch"]["files"], {"train.py": "group_size = 8"})

    def test_explicit_link_and_capture_changed_entrypoint(self):
        folder = self.root / "one"
        folder.mkdir()
        script = folder / "train.py"
        os.environ["GRAD_LAUNCH_SCRIPT"] = str(script)
        unlinked = {}
        script.write_text("group_size=2")
        prepare(self.client, unlinked)
        self.assertNotIn("project_id", unlinked)
        self.client.projects.create.assert_not_called()
        self.assertEqual(current(self.client, str(folder)), "prj_1")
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
        self.client.project = "override"
        self.client.wire.list_projects.return_value = {"matched_name": "override", "projects": [{"id": "prj_2"}]}
        self.assertEqual(current(self.client, str(folder)), "prj_2")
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
        match = {"repository": "org/example", "directory": "nested", "id": "prj_2", "name": "renamed"}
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
        with self.assertRaisesRegex(ValueError, "Missing checkpoint ID"):
            destination(self.client, {**parent, "checkpoint_id": ""}, self.root)
        self.client.projects.fork.return_value = {"checkpoint_id": "ckpt_copy"}
        published = dict(base_url=self.client.base_url, publication_id="pub_a")
        self.assertEqual(destination(self.client, published, self.root), ("test", "prj_1", "ckpt_copy"))
        self.client.projects.fork.assert_called_once_with("prj_1", "pub_a")

    def test_checkpoint_lookup_stays_inside_the_project(self):
        for reference in ("../outside@2", "baseline", "baseline@-1"):
            with self.assertRaisesRegex(ValueError, "directory and step"):
                checkpoint(reference, self.root)
        with self.assertRaisesRegex(ValueError, "run.json"):
            checkpoint("missing@2", self.root)
        (self.root / "runs").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "regular runs"):
            checkpoint("baseline@2", self.root)

    def test_reference_requires_matching_retained_state_without_importing(self):
        resource = dict(id="ckpt_a", sha256="a" * 64, size_bytes=8)
        parent = dict(resource=resource, step=2, settings={"model": "tiny"})
        retained = dict(sha256=resource["sha256"], step=2, base_model="tiny")
        self.client.wire.get_checkpoint.return_value = retained
        self.assertEqual(restore(self.client, parent), "ckpt_a")
        for change in (dict(sha256="b" * 64), dict(step=3), dict(base_model="other")):
            self.client.wire.get_checkpoint.return_value = {**retained, **change}
            with self.assertRaisesRegex(ValueError, "differs"):
                restore(self.client, parent)
        self.client.wire.import_checkpoint_state.assert_not_called()

    def test_untrusted_or_unavailable_archives_do_not_reach_the_backend(self):
        sha = "b" * 64
        resource = dict(id="ckpt_a", sha256=sha, size_bytes=8, archive=dict(model="tiny", step=2, sha256=sha))
        parent = dict(resource=resource, step=2, settings={"model": "tiny"})
        os.environ["GRAD_CACHE_DIR"] = str(self.root / "cache")
        os.environ.pop("GRAD_ARTIFACT_DIR", None)
        for change in (dict(size_bytes=0), dict(sha256="bad"), dict(archive={**resource["archive"], "step": 3})):
            with self.assertRaises(ValueError):
                restore(self.client, {**parent, "resource": {**resource, **change}})
        with self.assertRaisesRegex(ValueError, "Missing 8 bytes"):
            restore(self.client, parent)
        with patch.dict(os.environ, {"GRAD_CACHE_DIR": "relative"}):
            with self.assertRaisesRegex(ValueError, "absolute"):
                restore(self.client, parent)
        os.environ["GRAD_ARTIFACT_DIR"] = str(self.root)
        (self.root / "sha256").mkdir()
        remote = self.root / "sha256" / sha
        remote.write_bytes(b"oversized")
        with self.assertRaisesRegex(ValueError, "oversized"):
            restore(self.client, parent)
        remote.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            restore(self.client, parent)
        self.assertFalse((self.root / "cache").exists())
        self.client.wire.import_checkpoint_state.assert_not_called()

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

    def test_curve_reverts_to_plain_output_on_resize_and_after_exit(self):
        trainer = Mock()
        stream = io.StringIO()
        points = [{"step": 2, "metrics": {"mean_reward": 0.1}}, {"step": 3, "metrics": {"loss": 1}}]
        with (
            patch("sys.stderr", stream),
            patch.object(stream, "isatty", return_value=True),
            patch.dict(os.environ, {"TERM": "xterm"}),
            patch("grad._curve.shutil.get_terminal_size", side_effect=[(80, 24), (80, 24), (35, 10)]),
        ):
            os.environ.pop("NO_COLOR", None)
            with training.branch_curve(points, step=2, total=5):
                self.assertIn("Original 0.1", stream.getvalue())
                training.log(trainer, 3, {"reward": 0.4})
                self.assertIn("Your fork 0.4", stream.getvalue())
                training.log(trainer, 4, {"reward": 0.5})
                self.assertIn("step 4  reward=0.5", stream.getvalue())
            training.log(trainer, 5, {"reward": 0.6})
            self.assertIn("step 5  reward=0.6", stream.getvalue())
        self.assertEqual(trainer.log_metrics.call_count, 3)

    def test_redirected_output_never_draws_a_terminal_frame(self):
        with patch("sys.stderr", io.StringIO()) as stream:
            with training.branch_curve([{"step": 1, "metrics": {"reward": 0.2}}], step=1, total=2):
                training.log(Mock(), 2, {"reward": 0.5})
            self.assertEqual(stream.getvalue(), "step 2  reward=0.5\n")

    def test_terminal_curve_keeps_sparse_parent_and_observed_child_separate(self):
        from grad._curve import Curve

        points = [{"step": i, "metrics": {"reward": i / 10}} for i in [1, 2, 4]]
        curve = Curve(points, 2, 5)
        self.assertEqual(curve.child, {2: .2})
        self.assertIn("·", "".join(curve.frame(60, 8)))
        curve.child[3] = .7
        self.assertEqual(curve.frame(48, 6)[-1], "Original —    Your fork 0.7")
        self.assertEqual(curve.parent, {1: .1, 2: .2, 4: .4})
