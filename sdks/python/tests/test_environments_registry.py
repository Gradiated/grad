"""Tests for ``client.environments`` and remote-env eval kwargs."""

from __future__ import annotations

import base64
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any

import httpx

from grad import EnvironmentTaskMeta, Grad, RegisteredEnvironment
from grad._helpers import MAX_ENVIRONMENT_BUNDLE_BYTES, environment_ref, pack_environment_bundle


def _sample_env_dict(
    env_id: str = "env_0123456789abcdef01234567",
    name: str = "coding-suite",
    version: str = "v1",
) -> dict[str, Any]:
    return {
        "id": env_id,
        "workspace_id": "ws_test",
        "name": name,
        "version": version,
        "format": "harbor",
        "bundle_sha256": "a" * 64,
        "bundle_bytes": 512,
        "task_count": 1,
        "tasks_meta": [
            {
                "name": "task-1",
                "instruction_summary": "Fix the bug",
                "timeout_s": 600,
                "cpus": 2,
                "memory_mb": 2048,
                "requires_compose": False,
            }
        ],
        "default_spec": {"network": "none"},
        "requires_compose": False,
        "created_at": "2026-01-01T00:00:00Z",
    }


class TestEnvironmentsRegistry(unittest.TestCase):
    def test_pack_environment_bundle_skips_ignored_dirs_and_rejects_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_dir = tmp_path / "my-env"
            (env_dir / "environment").mkdir(parents=True)
            (env_dir / ".git").mkdir()
            (env_dir / "__pycache__").mkdir()
            (env_dir / ".venv").mkdir()
            (env_dir / ".aws").mkdir()
            (env_dir / ".ssh").mkdir()
            (env_dir / "node_modules").mkdir()
            (env_dir / "task.toml").write_text("[environment]\ncpus = 2\n", encoding="utf-8")
            (env_dir / "instruction.md").write_text("Solve it.", encoding="utf-8")
            (env_dir / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
            (env_dir / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (env_dir / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
            (env_dir / ".env.example").write_text("SECRET=\n", encoding="utf-8")
            (env_dir / "private.key").write_text("PRIVATE KEY\n", encoding="utf-8")
            (env_dir / "cert.pem").write_text("CERT\n", encoding="utf-8")
            (env_dir / "id_rsa").write_text("SSH RSA\n", encoding="utf-8")
            (env_dir / "id_ed25519.pub").write_text("SSH ED25519\n", encoding="utf-8")
            (env_dir / ".aws" / "credentials").write_text("[default]\n", encoding="utf-8")
            (env_dir / ".ssh" / "config").write_text("Host *\n", encoding="utf-8")
            (env_dir / "node_modules" / "pkg.js").write_text("module.exports={}\n", encoding="utf-8")
            (env_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (env_dir / "__pycache__" / "mod.pyc").write_bytes(b"pyc")
            (env_dir / ".venv" / "cfg").write_text("venv", encoding="utf-8")
            (env_dir / "link_inst.md").symlink_to("instruction.md")

            packed = pack_environment_bundle(env_dir)
            with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as tar:
                names = sorted(tar.getnames())
            self.assertIn("task.toml", names)
            self.assertIn("environment/Dockerfile", names)
            self.assertIn("link_inst.md", names)
            self.assertIn(".env.example", names)
            for forbidden in (".env", ".env.local", "private.key", "cert.pem", "id_rsa", "id_ed25519.pub"):
                self.assertNotIn(forbidden, names)
            self.assertFalse(
                any(
                    part in n
                    for n in names
                    for part in (".git", "__pycache__", ".venv", ".aws", ".ssh", "node_modules")
                )
            )

            tgz = tmp_path / "prebuilt.tar.gz"
            tgz.write_bytes(packed)
            self.assertEqual(pack_environment_bundle(tgz), packed)

            plain = tmp_path / "plain.txt"
            plain.write_text("hi", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Expected a directory or .tar.gz"):
                pack_environment_bundle(plain)

            with self.assertRaises(FileNotFoundError):
                pack_environment_bundle(tmp_path / "missing")

            empty = tmp_path / "empty"
            empty.mkdir()
            with self.assertRaisesRegex(ValueError, "contains no files"):
                pack_environment_bundle(empty)

            outside = tmp_path / "secret.txt"
            outside.write_text("secret", encoding="utf-8")
            bad_file = tmp_path / "bad-file"
            bad_file.mkdir()
            (bad_file / "escape").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "escapes environment root"):
                pack_environment_bundle(bad_file)

            outside_dir = tmp_path / "outside-dir"
            outside_dir.mkdir()
            bad_dir = tmp_path / "bad-dir"
            bad_dir.mkdir()
            (bad_dir / "escape_dir").symlink_to(outside_dir)
            with self.assertRaisesRegex(ValueError, "escapes environment root"):
                pack_environment_bundle(bad_dir)

            huge = tmp_path / "huge.tar.gz"
            with huge.open("wb") as fh:
                fh.seek(MAX_ENVIRONMENT_BUNDLE_BYTES)
                fh.write(b"\x00")
            with self.assertRaisesRegex(ValueError, "exceeds"):
                pack_environment_bundle(huge)

    def test_environment_ref_variants(self) -> None:
        self.assertEqual(environment_ref("suite@v1"), "suite@v1")
        env = RegisteredEnvironment.from_api(_sample_env_dict(), None)
        self.assertEqual(env.ref, "coding-suite@v1")
        self.assertEqual(environment_ref(env), "coding-suite@v1")
        self.assertIsInstance(env.tasks_meta[0], EnvironmentTaskMeta)

        class _IdOnly:
            id = "env_abc"

        self.assertEqual(environment_ref(_IdOnly()), "env_abc")
        with self.assertRaises(ValueError):
            environment_ref("   ")
        with self.assertRaises(TypeError):
            environment_ref(123)

    def test_environments_client_crud_and_remote_evals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_dir = Path(tmp) / "coding-suite"
            (env_dir / "environment").mkdir(parents=True)
            (env_dir / "task.toml").write_text("[environment]\ncpus = 2\n", encoding="utf-8")
            (env_dir / "instruction.md").write_text("Fix the bug", encoding="utf-8")
            (env_dir / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")

            seen: list[tuple[str, str, dict[str, Any] | None]] = []
            uploaded_blobs: dict[str, bytes] = {}

            def handler(request: httpx.Request) -> httpx.Response:
                if request.method == "PUT" and request.url.path.startswith("/upload-blob/"):
                    upload_id = request.url.path.rsplit("/", 1)[-1]
                    uploaded_blobs[upload_id] = request.content
                    seen.append((request.method, request.url.path, None))
                    return httpx.Response(200)
                body = json.loads(request.content.decode("utf-8")) if request.content else None
                seen.append((request.method, request.url.path, body))
                if request.method == "POST" and request.url.path == "/v1/uploads":
                    assert body is not None
                    assert body["purpose"] == "environment_bundle"
                    assert body["size_bytes"] > 0
                    sha = body["sha256"]
                    return httpx.Response(
                        201,
                        json={
                            "upload_id": sha,
                            "method": "PUT",
                            "url": f"http://127.0.0.1:8787/upload-blob/{sha}",
                            "headers": {"x-amz-checksum-sha256": sha},
                            "expires_at": "2026-01-02T00:00:00Z",
                        },
                    )
                if request.method == "POST" and request.url.path == "/v1/environments":
                    assert body is not None
                    assert "bundle_tar_gz_b64" not in body
                    upload_id = body["upload_id"]
                    assert upload_id in uploaded_blobs and len(uploaded_blobs[upload_id]) > 0
                    return httpx.Response(201, json=_sample_env_dict(name=body["name"], version=body.get("version", "v1")))
                if request.method == "GET" and request.url.path == "/v1/environments":
                    return httpx.Response(200, json={"data": [_sample_env_dict()], "next_cursor": None})
                if request.method == "GET" and request.url.path.startswith("/v1/environments/"):
                    data = _sample_env_dict()
                    if request.url.params.get("include_bundle_url") == "true":
                        data["bundle_url"] = "https://storage.example/bundle.tar.gz"
                    return httpx.Response(200, json=data)
                if request.method == "DELETE" and request.url.path.startswith("/v1/environments/"):
                    return httpx.Response(200, json={"id": "env_0123456789abcdef01234567", "deleted": True})
                if request.method == "POST" and request.url.path == "/v1/evals/plan":
                    return httpx.Response(
                        200,
                        json={
                            "task_source_kind": "environment",
                            "dataset_version": 0,
                            "environment_id": "env_0123456789abcdef01234567",
                            "environment_ref": "coding-suite@v1",
                            "estimated_tasks": 1,
                            "estimated_model_calls": 1,
                            "estimated_judge_calls": 0,
                            "estimated_cost_usd": 0.01,
                            "judge_models": [],
                            "local_scorers": [],
                            "pass_threshold": 0.5,
                            "warnings": [],
                        },
                    )
                if request.method == "POST" and request.url.path == "/v1/evals":
                    return httpx.Response(
                        202,
                        json={
                            "id": "eval_0123456789abcdef01234567",
                            "workspace_id": "ws_test",
                            "name": "env-check",
                            "status": "queued",
                            "mode": "remote_env",
                            "models": ["qwen/qwen3-8b"],
                            "baseline": None,
                            "baseline_eval": None,
                            "env": None,
                            "environment_id": "env_0123456789abcdef01234567",
                            "environment_ref": "coding-suite@v1",
                            "environment_options": body.get("environment_options") if body else None,
                            "gate": None,
                            "task_source": {
                                "kind": "environment",
                                "dataset": "coding-suite@v1",
                                "version": 0,
                                "environment_id": "env_0123456789abcdef01234567",
                                "environment_ref": "coding-suite@v1",
                            },
                            "rubric": [{"name": "reward", "kind": "code", "weight": 1}],
                            "samples": 1,
                            "temperature": 0.7,
                            "max_tokens": 1024,
                            "pass_threshold": 0.5,
                            "judge_models": [],
                            "local_scorers": [],
                            "progress": {"total_outputs": 1, "generated": 0, "pending_local_scores": 0},
                            "summary": [],
                            "total_cost_usd": 0.0,
                            "scored_dataset_version": None,
                            "error": None,
                            "waiting_reason": None,
                            "last_output_at": None,
                            "created_at": "2026-01-01T00:00:00Z",
                            "updated_at": "2026-01-01T00:00:00Z",
                            "completed_at": None,
                        },
                    )
                raise AssertionError(f"Unexpected request: {request.method} {request.url}")

            client = Grad(
                api_key="grad_test",
                base_url="http://127.0.0.1:8787",
                _http_transport=httpx.MockTransport(handler),
            )
            try:
                pushed = client.environments.push(
                    env_dir,
                    name="coding-suite",
                    version="v1",
                    format="harbor",
                    default_spec={"network": "none"},
                )
                self.assertEqual(pushed.id, "env_0123456789abcdef01234567")
                self.assertEqual(pushed.ref, "coding-suite@v1")

                listed = list(client.environments.list(name="coding-suite", q="coding"))
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0].name, "coding-suite")

                fetched = client.environments.get(pushed, include_bundle_url=True)
                self.assertEqual(fetched.bundle_url, "https://storage.example/bundle.tar.gz")
                refreshed = fetched.refresh(include_bundle_url=True)
                self.assertEqual(refreshed.id, pushed.id)

                plan = client.evals.plan(
                    models=["qwen/qwen3-8b"],
                    environment=pushed,
                    environment_options={"driver": "docker", "max_turns": 10, "tools": "coding"},
                )
                self.assertEqual(plan.task_source_kind, "environment")
                self.assertEqual(plan.environment_ref, "coding-suite@v1")

                ev = client.evals.create(
                    name="env-check",
                    models=["qwen/qwen3-8b"],
                    environment="coding-suite@v1",
                    environment_options={"driver": "docker", "tools": "bash"},
                )
                self.assertEqual(ev.mode, "remote_env")
                self.assertEqual(ev.environment_ref, "coding-suite@v1")

                with self.assertRaises(ValueError):
                    client.evals.plan(models=["qwen/qwen3-8b"])
                with self.assertRaises(ValueError):
                    client.evals.plan(models=["qwen/qwen3-8b"], dataset="ds", environment="coding-suite@v1")

                self.assertTrue(client.environments.delete(pushed))
                self.assertTrue(fetched.delete())
                self.assertGreaterEqual(len(seen), 7)
            finally:
                client.close()

    def test_environments_load_harbor_and_sandbox_with_cache(self) -> None:
        import hashlib
        from unittest import mock
        from grad._helpers import pack_environment_bundle
        from grad.harbor import HarborEnvironment, init_harbor_task
        from grad.sandbox_env import SandboxEnvironment
        from grad.sandboxes.docker import DockerProvider
        from grad.sandboxes.remote import RemoteSandboxProvider

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harbor_dir = init_harbor_task(root, "load-me")
            harbor_tar = pack_environment_bundle(harbor_dir)
            harbor_sha = hashlib.sha256(harbor_tar).hexdigest()

            sbx_dir = root / "plain-sbx"
            (sbx_dir / "environment").mkdir(parents=True)
            (sbx_dir / "tests").mkdir(parents=True)
            (sbx_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\n", encoding="utf-8")
            (sbx_dir / "instruction.md").write_text("Fix sandbox issue\n", encoding="utf-8")
            (sbx_dir / "tests" / "test.sh").write_text("#!/bin/sh\necho 1.0 > /logs/verifier/reward.txt\n", encoding="utf-8")
            sbx_tar = pack_environment_bundle(sbx_dir)
            sbx_sha = hashlib.sha256(sbx_tar).hexdigest()

            def api_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path.endswith("/load-me@v1"):
                    d = _sample_env_dict(name="load-me", version="v1")
                    d["bundle_sha256"] = harbor_sha
                    d["bundle_url"] = "https://storage.example/load-me.tar.gz"
                    return httpx.Response(200, json=d)
                if request.url.path.endswith("/plain-sbx@v1"):
                    d = _sample_env_dict(name="plain-sbx", version="v1")
                    d["format"] = "sandbox"
                    d["bundle_sha256"] = sbx_sha
                    d["bundle_url"] = "https://storage.example/plain-sbx.tar.gz"
                    return httpx.Response(200, json=d)
                raise AssertionError(f"Unexpected {request.method} {request.url}")

            dl_count = 0

            def fake_httpx_get(url: str, **kwargs: Any) -> httpx.Response:
                nonlocal dl_count
                dl_count += 1
                if url.endswith("load-me.tar.gz"):
                    return httpx.Response(200, content=harbor_tar)
                if url.endswith("plain-sbx.tar.gz"):
                    return httpx.Response(200, content=sbx_tar)
                return httpx.Response(404)

            cache_dir = root / "cache"
            client = Grad(
                api_key="grad_test",
                base_url="http://127.0.0.1:8787",
                _http_transport=httpx.MockTransport(api_handler),
            )
            try:
                with mock.patch("grad._resources.httpx.get", side_effect=fake_httpx_get):
                    env_remote = client.environments.load(
                        "load-me@v1",
                        sandbox_url="http://127.0.0.1:8790",
                        sandbox_token="sbx-tok",
                        cache_dir=cache_dir,
                    )
                    self.assertIsInstance(env_remote, HarborEnvironment)
                    self.assertIsInstance(env_remote.provider, RemoteSandboxProvider)
                    self.assertEqual(dl_count, 1)

                    # Second load hits SHA-256 cache without re-downloading
                    env_local = client.environments.load("load-me@v1", local=True, cache_dir=cache_dir)
                    self.assertIsInstance(env_local, HarborEnvironment)
                    self.assertIsInstance(env_local.provider, DockerProvider)
                    self.assertEqual(dl_count, 1)

                    # Plain sandbox format loads as SandboxEnvironment
                    sbx_env = client.environments.load("plain-sbx@v1", local=True, cache_dir=cache_dir)
                    self.assertIsInstance(sbx_env, SandboxEnvironment)
                    self.assertNotIsInstance(sbx_env, HarborEnvironment)
                    self.assertEqual(sbx_env.verify_cmd, "bash /tests/test.sh")
                    self.assertEqual(dl_count, 2)
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
