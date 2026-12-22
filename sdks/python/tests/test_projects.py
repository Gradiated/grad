from __future__ import annotations

import unittest

import grad
from _fakes import FakeSender, fixture, json_reply, problem


class ProjectTests(unittest.TestCase):
    def test_project_is_part_of_each_submission(self) -> None:
        for selected, env, expected in [(None, {}, None), (None, {"GRAD_PROJECT":"  "}, None),
                                        (None, {"GRAD_PROJECT":" linked "}, "linked"),
                                        ("explicit-1", {"GRAD_PROJECT":"linked"}, "explicit-1")]:
            with self.subTest(selected=selected, env=env):
                sender = FakeSender({
                    "GET /v1/projects": json_reply({"projects": [{"name": expected, "id": "p"}]}),
                    "POST /v1/runs/plan": json_reply(fixture("python-plan.json")),
                    "POST /v1/runs": json_reply(fixture("python-run-queued.json"), 202),
                    "POST /v1/trainers": json_reply({"id":"trn_1","model":"qwen","status":"queued"}, 202),
                })
                with grad.Grad(
                    api_key="grad_test_key", base_url="https://api.test", project=selected,
                    _env=env, _http_transport=sender,
                ) as client:
                    client.runs.plan("support", name="a", recipe={"kind": "sft"})
                    client.runs.create("support", name="a", recipe={"kind": "sft"})
                    client.trainers.create("qwen", max_cost_usd=1)
                submissions = [request for request in sender.sent if request.method == "POST"]
                self.assertEqual(len(submissions), 3)
                for request in submissions:
                    self.assertEqual(request.json.get("project"), expected)
                    self.assertEqual("project" in request.json, expected is not None)

    def test_rejects_invalid_slugs(self) -> None:
        for name in ["  ", "Upper", "two words", "a_b", "-x", "x-", "a--b", "a" * 201]:
            with self.subTest(name=name), self.assertRaisesRegex(grad.GradConfigError, "project slug"):
                grad.Grad(project=name, _env={"GRAD_PROJECT": "linked"})

    def test_legacy_environment_selection_only_blocks_submissions(self) -> None:
        sender = FakeSender({"GET /v1/runs/run_1": json_reply(fixture("python-run-queued.json"))})
        with grad.Grad(api_key="grad_test_key", _env={"GRAD_PROJECT": "Bad Project"}, _http_transport=sender) as client:
            client.runs.get("run_1")
            with self.assertRaisesRegex(grad.GradConfigError, "project slug"):
                client.runs.plan("support", name="a", recipe={"kind": "sft"})
        self.assertEqual(sender.paths(), ["GET /v1/runs/run_1"])

    def test_only_implicit_projects_can_fall_back_on_legacy_servers(self) -> None:
        for status in (404, 501):
            sender = FakeSender({
                "GET /v1/projects": problem(status, "not_found"),
                "POST /v1/runs/plan": json_reply(fixture("python-plan.json")),
                "POST /v1/runs": json_reply(fixture("python-run-queued.json"), 202),
                "POST /v1/trainers": json_reply({"id":"trn_1","model":"qwen","status":"queued"}, 202),
            })
            env = {"GRAD_PROJECT": "linked", "GRAD_ALLOW_LEGACY_PROJECTS": "1"}
            with grad.Grad(api_key="grad_test_key", _env=env, _http_transport=sender) as client:
                with self.assertWarnsRegex(UserWarning, "Ignoring GRAD_PROJECT"):
                    client.runs.plan("support", name="a", recipe={"kind": "sft"})
                with self.assertWarnsRegex(UserWarning, "Ignoring GRAD_PROJECT"):
                    client.runs.create("support", name="a", recipe={"kind": "sft"})
                with self.assertWarnsRegex(UserWarning, "Ignoring GRAD_PROJECT"):
                    client.trainers.create("qwen", max_cost_usd=1)
            for explicit, environment in [
                ("explicit", {}), ("explicit", env),
                (None, {"GRAD_PROJECT": "linked", "GRAD_PROJECT_EXPLICIT": "1"}),
                (None, {**env, "GRAD_PROJECT_EXPLICIT": "1"}),
            ]:
                with grad.Grad(api_key="grad_test_key", project=explicit, _env=environment, _http_transport=sender) as client:
                    with self.assertRaises(grad.GradConfigError):
                        client.runs.create("support", name="a", recipe={"kind": "sft"})
            submissions = [request for request in sender.sent if request.method == "POST"]
            self.assertEqual(len(submissions), 3)
            for request in submissions:
                self.assertNotIn("project", request.json)

    def test_implicit_selection_needs_no_lookup_during_an_upgrade_or_outage(self) -> None:
        sender = FakeSender({
            "POST /v1/runs/plan": json_reply(fixture("python-plan.json")),
            "POST /v1/runs": json_reply(fixture("python-run-queued.json"), 202),
            "POST /v1/trainers": json_reply({"id":"trn_1","model":"qwen","status":"queued"}, 202),
        })
        with grad.Grad(api_key="grad_test_key", _env={"GRAD_PROJECT":"linked"}, _http_transport=sender) as client:
            client.runs.plan("support", name="a", recipe={"kind": "sft"})
            client.runs.create("support", name="a", recipe={"kind": "sft"})
            client.trainers.create("qwen", max_cost_usd=1)
        self.assertEqual([r.json["project"] for r in sender.sent], ["linked"] * 3)

    def test_write_only_credentials_keep_the_selected_project(self) -> None:
        sender = FakeSender({
            "GET /v1/projects": problem(403, "forbidden"),
            "POST /v1/runs": json_reply(fixture("python-run-queued.json"), 202),
        })
        with grad.Grad(api_key="grad_test_key", project="linked", _env={}, _http_transport=sender) as client:
            client.runs.create("support", name="a", recipe={"kind": "sft"})
        self.assertEqual(sender.sent[-1].json["project"], "linked")
