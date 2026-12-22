from __future__ import annotations

import unittest

import grad
from _fakes import FakeSender, fixture, json_reply


class ProjectTests(unittest.TestCase):
    def test_project_is_part_of_each_submission(self) -> None:
        for selected, env, expected in [(None, {}, None), (None, {"GRAD_PROJECT":"  "}, None),
                                        (None, {"GRAD_PROJECT":" linked "}, "linked"),
                                        ("explicit", {"GRAD_PROJECT":"linked"}, "explicit")]:
            with self.subTest(selected=selected, env=env):
                sender = FakeSender({
                    "POST /v1/runs": json_reply(fixture("python-run-queued.json"), 202),
                    "POST /v1/trainers": json_reply({"id":"trn_1","model":"qwen","status":"queued"}, 202),
                })
                with grad.Grad(
                    api_key="grad_test_key", base_url="https://api.test", project=selected,
                    _env=env, _http_transport=sender,
                ) as client:
                    client.runs.create("support", name="a", recipe={"kind": "sft"})
                    client.trainers.create("qwen", max_cost_usd=1)
                self.assertEqual(len(sender.sent), 2)
                for request in sender.sent:
                    self.assertEqual(request.json.get("project"), expected)
                    self.assertEqual("project" in request.json, expected is not None)
