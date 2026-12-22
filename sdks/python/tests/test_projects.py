from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import grad
from _fakes import FakeSender, fixture, json_reply, make_client, problem
from grad._projects import project_route

WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a94"
BASE = f"/api/v1/workspaces/{WS}"
RUN = fixture("python-run-queued.json")
PROJECT = {"id": "p", "name": "Exp A", "is_default": False}


def routes() -> dict[str, object]:
    return {
        "GET /v1/whoami": json_reply({"workspace_id": WS, "auth_kind": "api_key", "deployment_mode": "cloud"}),
        f"GET {BASE}/training-projects": json_reply({"projects": [PROJECT], "assignments": []}),
        "POST /v1/runs": json_reply(RUN, 202),
        f"PUT {BASE}/training-runs/{RUN['id']}/project": json_reply(PROJECT),
        "POST /v1/trainers": json_reply({"id": "trn_1", "model": "qwen", "status": "queued"}),
        f"PUT {BASE}/training-runs/trn_1/project": json_reply(PROJECT),
    }


class ProjectTests(unittest.TestCase):
    def test_only_exact_project_paths_are_training_routes(self) -> None:
        self.assertTrue(project_route(BASE + "/training-projects"))
        self.assertTrue(project_route(BASE + "/training-runs/run_a/project"))
        for suffix in ["/api-keys", "/training-projects/../api-keys", "/training-runs/../project", "/training-projects?url=x"]:
            self.assertFalse(project_route(BASE + suffix))

    def test_script_environment_and_explicit_override(self) -> None:
        for selected, env in [(None, "Exp A"), ("Exp A", "missing")]:
            with self.subTest(selected=selected):
                sender = FakeSender(routes())
                with grad.Grad(
                    api_key="grad_test_key", base_url="https://api.test", project=selected,
                    _env={"GRAD_PROJECT": env}, _http_transport=sender,
                ) as client:
                    run = client.runs.create("support", name="a", recipe={"kind": "sft"})
                    self.assertEqual(sender.sent[-1].path, f"{BASE}/training-runs/{run.id}/project")

    def test_training_grant_is_limited_to_project_routes_on_the_same_origin(self) -> None:
        sender = FakeSender(routes())
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"XDG_CONFIG_HOME": home}, clear=True):
            path = Path(home) / "gradiated/config.json"
            path.parent.mkdir()
            profile = {"base_url": "https://api.test", "oauth_session_id": "fixture-session"}
            path.write_text(json.dumps({"profiles": {"default": profile}}))
            with patch("grad._login.CliLogin.token", return_value="grada_fixture"), grad.Grad(
                project="Exp A", _http_transport=sender,
            ) as client:
                client.runs.create("support", name="a", recipe={"kind": "sft"})
                self.assertEqual(len(sender.sent), 4)
                for request in sender.sent:
                    self.assertEqual(request.header("authorization"), "Bearer grada_fixture")
                with self.assertRaises(grad.GradConfigError):
                    client._transport.request("GET", BASE + "/api-keys")
                other = "https://other.invalid" + BASE + "/training-projects"
                self.assertIsNone(client._transport._login_for(other, {}))

    def test_managed_and_interactive(self) -> None:
        client, sender, _ = make_client(routes(), project="Exp A")
        run = client.runs.create("support", name="a", recipe={"kind": "sft"})
        self.assertEqual(sender.sent[-1].path, f"{BASE}/training-runs/{run.id}/project")
        self.assertEqual(sender.sent[-1].json, {"project_id": "p", "initial": True})
        trainer = client.trainers.create("qwen", max_cost_usd=1)
        self.assertEqual(sender.sent[-1].path, f"{BASE}/training-runs/{trainer.id}/project")
        self.assertEqual(sender.sent[-1].json, {"project_id": "p", "initial": True})

    def test_unknown_project_stops_before_launch(self) -> None:
        client, sender, _ = make_client(routes(), project="missing")
        with self.assertRaisesRegex(grad.GradConfigError, "not found"):
            client.runs.create("support", name="a", recipe={"kind": "sft"})
        self.assertEqual([r.method for r in sender.sent], ["GET", "GET"])

    def test_assignment_outage_preserves_run_handle(self) -> None:
        replies = routes()
        replies[f"PUT {BASE}/training-runs/{RUN['id']}/project"] = problem(503, "unavailable")
        client, sender, _ = make_client(replies, project="Exp A")
        with self.assertLogs("grad._projects", level="WARNING") as warnings:
            run = client.runs.create("support", name="a", recipe={"kind": "sft"})
        self.assertIn(run.id, warnings.output[0])
        self.assertEqual(sum(r.method == "POST" for r in sender.sent), 1)
