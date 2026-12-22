"""client.decision(name, schema=...).decide(): native schemas, the contract check, trained wording,
typed answers, retries within a deadline, typed errors, default=, batching and async."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import unittest
from unittest import mock
from typing import Any, Callable

import _fakes  # noqa: F401  (puts the SDK on sys.path)
import httpx

import grad
from grad._login import CliLogin
from grad import (
    ChoiceAnswer,
    ContractMismatch,
    DeadlineExceeded,
    DecisionSchemaError,
    Grad,
    InvalidInput,
    ModelNotFound,
    RateLimited,
    ScoreAnswer,
    Unavailable,
    YesNoAnswer,
)

try:
    import pydantic
except ImportError:  # pragma: no cover - CI installs it
    pydantic = None  # type: ignore[assignment]

WS = "0193a1b2-0000-7000-8000-000000000001"
VERSION = "0193a1b2-0000-7000-8000-0000000000bb"
GENERATION = "0193a1b2-0000-7000-8000-0000000000ff"
ARTIFACT = "support-triage@2026-12-03-1"
TICKET = {"subject": "Refund", "body": "I was charged twice."}

TRIAGE: dict[str, Any] = {
    "title": "Triage",
    "type": "object",
    "properties": {
        "escalate": {"type": "boolean", "description": "Does this ticket need a human right now?"},
        "category": {"type": "string", "enum": ["billing", "technical", "account"], "description": "Which team should handle it?"},
        "urgency": {"type": "integer", "minimum": 1, "maximum": 5, "description": "How urgent is it?"},
    },
}

# What gradiated #178 stores on the version (type and options) and the manifest's trained wording.
ADAPTER_QUESTIONS = {
    "escalate": {"type": "noul", "options": ["true", "false"]},
    "category": {"type": "choice", "options": ["billing", "technical", "account"]},
    "urgency": {"type": "score", "options": ["0", "1", "2", "3", "4"]},
}
MANIFEST_QUESTIONS = {
    "escalate": {"type": "noul", "options": ["true", "false"], "instructions": "Does this ticket need a human right now?", "criteria": None},
    "category": {
        "type": "choice",
        "options": ["billing", "technical", "account"],
        "instructions": "Which team should handle it? (trained)",
        "criteria": {"billing": "Charges", "technical": None, "account": None},
    },
    "urgency": {"type": "score", "options": ["0", "1", "2", "3", "4"], "instructions": "How urgent is it?", "criteria": ["1", "2", "3", "4", "5"]},
}
ANSWERS = {
    "escalate": {"type": "noul", "noul": 0.93},
    "category": {"type": "choice", "choice": "billing", "confidence": 0.81, "probabilities": {"billing": 0.81, "technical": 0.1, "account": 0.09}},
    "urgency": {
        "type": "score",
        "score": 2.2,
        "confidence": 0.5,
        "legend": {"0": "1", "1": "2", "2": "3", "3": "4", "4": "5"},
        "probabilities": {"0": 0.05, "1": 0.15, "2": 0.4, "3": 0.3, "4": 0.1},
    },
}


class Cloud:
    def __init__(self, *, adapter: dict[str, Any] | None = None, artifact: int = 200, systemone: Callable[[httpx.Request], httpx.Response] | None = None) -> None:
        self.adapter = adapter or {"format": "decision_bundle", "source": {"kind": "grad", "artifact_id": ARTIFACT}, "questions": ADAPTER_QUESTIONS}
        self.artifact = artifact
        self.systemone = systemone
        self.production: str | None = VERSION
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        path = request.url.raw_path.decode()
        task = f"/api/v1/workspaces/{WS}/tasks/support-triage"
        if path == "/v1/whoami":
            return httpx.Response(200, json={"workspace_id": WS, "auth_kind": "api_key", "deployment_mode": "cloud", "capabilities": {}})
        if path == "/api/v1/credentials/current":
            return httpx.Response(200, json={"workspace_id": WS, "organization_slug": "acme"})
        if path == task:
            return httpx.Response(200, json={"id": "t", "name": "support-triage", "production_version_id": self.production})
        if path in (f"{task}/versions/{VERSION}", f"{task}/versions/v2"):
            name = "v2" if path.endswith("/v2") else "2026-12-03-1"
            return httpx.Response(200, json={"id": VERSION, "name": name, "base_model_id": "gradiated/linden-1", "adapter": self.adapter})
        if path == f"{task}/versions":
            return httpx.Response(200, json={"data": [{"id": VERSION, "name": "2026-12-03-1", "is_production": True, "adapter": self.adapter}]})
        if path == "/v1/artifacts/support-triage%402026-12-03-1":
            if self.artifact != 200:
                return httpx.Response(self.artifact, json={"code": "artifact_not_found", "title": "Not found", "detail": "gone"})
            return httpx.Response(200, json={"id": ARTIFACT, "name": "support-triage", "version": "2026-12-03-1", "manifest": {"questions": MANIFEST_QUESTIONS}})
        if path == "/v1/systemone":
            if self.systemone is not None:
                return self.systemone(request)
            asked = json.loads(request.content)["questions"]
            return httpx.Response(
                200,
                json={"model": "acme/support-triage/2026-12-03-1", "answers": {n: ANSWERS[n] for n in asked}, "usage": {"input_tokens": 120, "cached_input_tokens": 64, "output_tokens": 0}},
                headers={"x-gradiated-generation-id": GENERATION},
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.seen if r.url.path == "/v1/systemone"]


def client(cloud: Cloud, **kwargs: Any) -> Grad:
    g = Grad(api_key="grad_test", base_url="https://api.test", _http_transport=httpx.MockTransport(cloud), _env={}, **kwargs)
    g._transport.clock.sleep = lambda s: None  # type: ignore[method-assign]
    return g


class DecideTests(unittest.TestCase):
    def test_decisions_keep_using_a_valid_grant_during_slow_renewal(self) -> None:
        login = CliLogin("https://api.test", "work", "fixture")
        login._save(("grada_old", 300), time.monotonic() - 280)
        release, started = threading.Event(), threading.Event()

        def exchange(_: Any) -> tuple[str, int]:
            started.set()
            release.wait(5)
            return "grada_renewed", 300

        cloud = Cloud()
        with client(cloud) as sdk, mock.patch.object(
            sdk._transport, "_login_for", return_value=login
        ), mock.patch.object(login, "_exchange", side_effect=exchange) as helper:
            triage = sdk.decision("support-triage", schema=TRIAGE)
            try:
                for _ in range(2):
                    self.assertFalse(triage.decide(TICKET, timeout=0.3, default={}).fallback)
                self.assertTrue(started.wait(1))
                self.assertTrue(all(r.headers["authorization"] == "Bearer grada_old" for r in cloud.seen))
            finally:
                release.set()
            self.assertEqual(login.token(), "grada_renewed")
            helper.assert_called_once()

    def test_versions_deadline_limits_login_even_after_unauthorized(self) -> None:
        for rejected in (False, True):
            release = threading.Event()
            login = CliLogin("https://api.test", "work", "fixture")
            cloud = mock.Mock(return_value=httpx.Response(401))

            def exchange(_: Any) -> tuple[str, int]:
                release.wait(5)
                return "grada_renewed", 300

            with self.subTest(rejected=rejected), client(cloud) as sdk, mock.patch.object(
                sdk._transport, "_login_for", return_value=login
            ), mock.patch.object(login, "_exchange", side_effect=exchange) as helper:
                if rejected:
                    login._save(("grada_old", 300), time.monotonic())
                started = time.monotonic()
                try:
                    with self.assertRaises(DeadlineExceeded):
                        sdk.model("support-triage").versions(timeout=0.2)
                    self.assertLess(time.monotonic() - started, 2.0)
                    self.assertEqual(cloud.call_count, int(rejected))
                finally:
                    release.set()
                self.assertEqual(login.token(), "grada_renewed")
                helper.assert_called_once()

    def test_versions_stops_waiting_for_a_slow_body(self) -> None:
        release = threading.Event()
        closed = threading.Event()

        class SlowBody(httpx.SyncByteStream):
            def __iter__(self) -> Any:
                yield b'{"data":'
                release.wait(5)
                yield b'[]}'

            def close(self) -> None:
                closed.set()

        class SlowVersions(Cloud):
            def __call__(self, request: httpx.Request) -> httpx.Response:
                if request.url.path.endswith("/versions"):
                    return httpx.Response(200, headers={"Content-Type": "application/json"}, stream=SlowBody())
                return super().__call__(request)

        with client(SlowVersions()) as sdk:
            started = time.monotonic()
            try:
                with self.assertRaises(DeadlineExceeded):
                    sdk.model("support-triage").versions(timeout=0.2)
                self.assertLess(time.monotonic() - started, 2.0)
            finally:
                release.set()
            self.assertTrue(closed.wait(2))

    def test_versions_does_not_retry_beyond_deadline(self) -> None:
        for status, error in ((429, RateLimited), (503, Unavailable)):
            cloud = mock.Mock(return_value=httpx.Response(status, headers={"Retry-After": "5"}))
            with self.subTest(status=status), client(cloud) as sdk:
                with self.assertRaises(error) as caught:
                    sdk.model("support-triage").versions(timeout=1)
                self.assertEqual(caught.exception.status, status)
                if status == 429:
                    self.assertEqual(caught.exception.retry_after, 5)
                cloud.assert_called_once()

    def test_slow_login_during_first_contract_load_respects_decision_deadline(self) -> None:
        release = threading.Event()
        login = mock.Mock()
        login.token.side_effect = lambda *a, **kw: release.wait(5) and "grada_fixture"
        with client(Cloud()) as sdk, mock.patch.object(sdk._transport, "_login_for", return_value=login):
            triage = sdk.decision("support-triage", schema=TRIAGE)
            started = time.monotonic()
            try:
                self.assertTrue(triage.decide(TICKET, timeout=0.2, default={}).fallback)
                self.assertLess(time.monotonic() - started, 2.0)
            finally:
                release.set()
            triage.contract()
            login.token.assert_called()

    def test_login_error_is_independent_of_contract_cache(self) -> None:
        for cached in (False, True):
            cloud = Cloud()
            with self.subTest(cached=cached), client(cloud) as sdk:
                triage = sdk.decision("support-triage", schema=TRIAGE)
                if cached:
                    triage.decide(TICKET)
                cloud.seen.clear()
                login = mock.Mock()
                login.token.side_effect = grad.GradConfigError("Login unavailable")
                with mock.patch.object(sdk._transport, "_login_for", return_value=login):
                    with self.assertRaises(grad.DeployedModelError) as failed:
                        triage.decide(TICKET, default={})
                self.assertEqual(failed.exception.code, "login_unavailable")
                self.assertIs(failed.exception.__cause__, login.token.side_effect)
                self.assertFalse(cloud.seen)

    def test_boolean_threshold_does_not_change_score_or_request(self) -> None:
        def decision(_: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"answers": {"escalate": {"type": "noul", "noul": 0.229}}, "latency_ms": 32.5}, headers={"x-typesafe-request-id": "decision-request"})

        cloud = Cloud(systemone=decision)
        grad = client(cloud)
        schema = {"type": "object", "properties": {"escalate": {"type": "boolean"}}}
        baseline = grad.decision("support-triage", schema=schema).decide({"text": "Can you help?"})
        detector = grad.decision("support-triage", schema=schema, thresholds={"escalate": 0.2})
        thresholded = detector.decide({"text": "Can you help?"})
        self.assertFalse(baseline.escalate)
        self.assertTrue(thresholded.escalate)
        self.assertEqual(thresholded.answers.escalate, YesNoAnswer(value=True, probability=0.229))
        self.assertEqual(thresholded.request_id, "decision-request")
        self.assertEqual(thresholded.server_latency_ms, 32.5)
        self.assertEqual(cloud.bodies()[0], cloud.bodies()[1])
        self.assertEqual(cloud.bodies()[0]["state"], {"text": "Can you help?"})
        self.assertEqual(cloud.bodies()[0]["questions"]["escalate"]["instructions"], MANIFEST_QUESTIONS["escalate"]["instructions"])

    def test_invalid_thresholds_fail_before_network(self) -> None:
        cloud = Cloud()
        for field, value in (("category", 0.2), ("typo", 0.2), ("escalate", float("nan")), ("escalate", 1.1)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, rf"thresholds\.{field}"):
                client(cloud).decision("support-triage", schema=TRIAGE, thresholds={field: value})
        self.assertEqual(cloud.seen, [])

    def test_decide_sends_the_trained_wording_and_returns_typed_answers(self) -> None:
        cloud = Cloud()
        triage = client(cloud).decision("support-triage", schema=TRIAGE)
        with self.assertLogs("grad.models", "WARNING") as logs:
            r = triage.decide(TICKET)
        self.assertIn("category: the wording differs from training", logs.output[0])

        body = cloud.bodies()[0]
        self.assertEqual(body["model"], "acme/support-triage/2026-12-03-1")
        self.assertEqual(body["state"], TICKET)
        self.assertEqual(body["questions"]["category"], {"type": "choice", "instructions": "Which team should handle it? (trained)", "criteria": {"billing": "Charges", "technical": None, "account": None}})
        self.assertEqual(body["questions"]["escalate"], {"type": "noul", "instructions": "Does this ticket need a human right now?"})
        self.assertEqual(body["questions"]["urgency"]["criteria"], ["1", "2", "3", "4", "5"])

        self.assertEqual((r.escalate, r.category, r.urgency), (True, "billing", 3))
        self.assertEqual(r.answers.escalate, YesNoAnswer(value=True, probability=0.93))
        self.assertEqual(r.answers.category, ChoiceAnswer(value="billing", confidence=0.81, probabilities={"billing": 0.81, "technical": 0.1, "account": 0.09}))
        urgency = r.answers.urgency
        assert isinstance(urgency, ScoreAnswer)
        self.assertEqual((urgency.value, urgency.confidence), (3, 0.5))
        self.assertAlmostEqual(urgency.expected or 0, 3.25)
        self.assertEqual(urgency.probabilities, {"1": 0.05, "2": 0.15, "3": 0.4, "4": 0.3, "5": 0.1})
        self.assertEqual((r.id, r.version, r.model, r.fallback), (GENERATION, "2026-12-03-1", "support-triage", False))
        self.assertEqual((r.usage.input_tokens, r.usage.cached_input_tokens), (120, 64))
        self.assertEqual(r.data, {"escalate": True, "category": "billing", "urgency": 3})
        self.assertEqual(sorted(r.answers), ["category", "escalate", "urgency"])
        with self.assertRaises(AttributeError):
            _ = r.value
        with self.assertRaises(AttributeError):
            _ = r.missing
        with self.assertRaises(AttributeError):
            _ = r.answers.missing

    def test_the_contract_is_read_once_and_only_asks_a_subset(self) -> None:
        cloud = Cloud()
        triage = client(cloud).decision("support-triage", schema=TRIAGE)
        triage.decide("plain text")
        r = triage.decide([{"role": "user", "content": "hi"}], only=["escalate"])
        self.assertEqual(r.value, True)
        self.assertEqual(list(cloud.bodies()[1]["questions"]), ["escalate"])
        paths = [x.url.path for x in cloud.seen]
        self.assertEqual((paths.count("/v1/whoami"), paths.count("/v1/systemone")), (1, 2))
        self.assertEqual(triage.decide(TICKET, only="urgency").value, 3)
        for bad in (["nope"], [], ["escalate", "escalate"]):
            with self.assertRaises(InvalidInput):
                triage.decide(TICKET, only=bad)
        with self.assertRaises(TypeError):
            triage.decide(b"bytes")

    def test_a_pinned_version(self) -> None:
        cloud = Cloud()
        r = client(cloud).decision("support-triage@v2", schema=TRIAGE).decide(TICKET)
        self.assertEqual(cloud.bodies()[0]["model"], "acme/support-triage/v2")
        self.assertEqual(r.version, "v2")
        self.assertNotIn(f"/api/v1/workspaces/{WS}/tasks/support-triage", [x.url.path for x in cloud.seen])

    def test_structural_drift_raises_contract_mismatch(self) -> None:
        drifted = json.loads(json.dumps(TRIAGE))
        drifted["properties"]["category"]["enum"] = ["billing", "technical", "refunds"]
        drifted["properties"]["urgency"]["maximum"] = 3
        drifted["properties"]["sentiment"] = {"type": "boolean", "description": "Angry?"}
        cloud = Cloud()
        with self.assertRaises(ContractMismatch) as caught:
            client(cloud).decision("support-triage", schema=drifted).decide(TICKET)
        text = str(caught.exception)
        self.assertIn("category: 'refunds' is not an option the deployed model was trained on", text)
        self.assertIn("category: the deployed model can answer 'account', which your schema doesn't allow", text)
        self.assertIn("urgency: trained with 5 levels, your schema has 3", text)
        self.assertIn("sentiment: not a question the deployed model was trained on", text)
        self.assertEqual(cloud.bodies(), [])
        retyped = {"type": "object", "properties": {"escalate": {"type": "string", "enum": ["yes", "no"], "description": "x"}}}
        with self.assertRaisesRegex(ContractMismatch, "escalate: trained as yes_no, your schema makes it choice"):
            client(Cloud()).decision("support-triage", schema=retyped).decide(TICKET)

    def test_check_reports_harmless_differences_as_warnings(self) -> None:
        reordered = json.loads(json.dumps(TRIAGE))
        reordered["properties"]["category"]["enum"] = ["account", "billing", "technical"]
        del reordered["properties"]["urgency"]
        check = client(Cloud()).decision("support-triage", schema=reordered).check()
        self.assertTrue(check.ok)
        self.assertIn("category: options are in another order than training (harmless)", check.warnings)
        self.assertIn("urgency: trained, but not in your schema (never asked)", check.warnings)
        self.assertNotEqual(check.local_fingerprint, check.contract.fingerprint)
        self.assertIn("✓ support-triage@2026-12-03-1", check.report())
        check = grad.check(TRIAGE, "support-triage", client=client(Cloud()))
        self.assertTrue(check.ok)
        self.assertEqual(check.local_fingerprint, check.contract.fingerprint)

    def test_wording_from_the_version_wins_and_a_lost_wording_sends_yours(self) -> None:
        with_wording = {"format": "decision_bundle", "questions": {k: {**v, "instructions": "v", "criteria": None} for k, v in MANIFEST_QUESTIONS.items() if k == "escalate"}}
        cloud = Cloud(adapter=with_wording)
        client(cloud).decision("support-triage", schema={"type": "object", "properties": {"escalate": TRIAGE["properties"]["escalate"]}}).decide(TICKET)
        self.assertFalse(any("/v1/artifacts" in x.url.path for x in cloud.seen))
        self.assertEqual(cloud.bodies()[0]["questions"]["escalate"], {"type": "noul", "instructions": "v"})

        cloud = Cloud(artifact=404)
        with self.assertLogs("grad.models", "WARNING"):
            client(cloud).decision("support-triage", schema=TRIAGE).decide(TICKET)
        self.assertEqual(cloud.bodies()[0]["questions"]["category"]["instructions"], "Which team should handle it?")

    def test_transient_failures_are_retried(self) -> None:
        failures = [503, 429]

        def flaky(request: httpx.Request) -> httpx.Response:
            return httpx.Response(failures.pop(0), json={"error": {"code": "busy", "message": "busy"}})

        cloud = Cloud()
        cloud.systemone = lambda r: flaky(r) if failures else Cloud()(r)
        r = client(cloud).decision("support-triage", schema=TRIAGE).decide(TICKET, only=["escalate"])
        self.assertTrue(r.escalate)
        self.assertEqual(len(cloud.bodies()), 3)

        calls = {"n": 0}

        def drop(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("refused", request=request)
            return Cloud()(request)

        cloud = Cloud(systemone=drop)
        self.assertTrue(client(cloud).decision("support-triage", schema=TRIAGE).decide(TICKET, only=["escalate"]).escalate)

    def test_failures_raise_typed_errors(self) -> None:
        cases: list[tuple[Callable[[httpx.Request], httpx.Response], type[Exception], str]] = [
            (lambda r: httpx.Response(503, json={"error": {"code": "unavailable", "message": "no capacity"}}), Unavailable, "no capacity"),
            (lambda r: httpx.Response(429, headers={"retry-after": "1"}, json={"error": {"message": "slow down"}}), RateLimited, "slow down"),
            (lambda r: httpx.Response(422, json={"error": {"code": "invalid_question", "message": "options differ"}}), InvalidInput, "options differ"),
            (lambda r: httpx.Response(404, json={"error": {"message": "model not found"}}), ModelNotFound, "Gradiated Cloud only"),
            (lambda r: httpx.Response(200, content=b"<html>"), Unavailable, "invalid JSON"),
            (lambda r: httpx.Response(200, json={"answers": {"escalate": {"type": "noul", "noul": 2}}}), Unavailable, "escalate's probability"),
            (lambda r: httpx.Response(200, json={"answers": {"escalate": {"type": "choice"}}}), Unavailable, "answer type"),
            (lambda r: httpx.Response(200, json={}), Unavailable, "answers are missing"),
        ]
        for handler, error, text in cases:
            with self.subTest(error=error.__name__, text=text):
                cloud = Cloud(systemone=handler)
                with self.assertRaises(error) as caught:
                    client(cloud, max_retries=1).decision("support-triage", schema=TRIAGE).decide(TICKET, only=["escalate"])
                self.assertIn(text, str(caught.exception))
        bad = [
            {"type": "choice", "choice": "refunds", "confidence": 0.5, "probabilities": {"billing": 0.5}},
            {"type": "choice", "choice": "billing", "confidence": 0.5, "probabilities": {"refunds": 0.5}},
            {"type": "choice", "choice": "billing", "confidence": None, "probabilities": {"billing": 0.5}},
        ]
        for answer in bad:
            cloud = Cloud(systemone=lambda r, a=answer: httpx.Response(200, json={"answers": {"category": a}}))
            with self.assertRaises(Unavailable):
                client(cloud).decision("support-triage", schema=TRIAGE).decide(TICKET, only=["category"])

    def test_a_4xx_drops_the_cached_contract(self) -> None:
        reject = {"on": True}
        cloud = Cloud()
        cloud.systemone = lambda r: httpx.Response(422, json={"error": {"message": "stale"}}) if reject["on"] else Cloud()(r)
        triage = client(cloud).decision("support-triage", schema=TRIAGE)
        with self.assertRaises(InvalidInput):
            triage.decide(TICKET, only=["escalate"])
        reject["on"] = False
        triage.decide(TICKET, only=["escalate"])
        self.assertEqual(sum(x.url.path.endswith(f"/versions/{VERSION}") for x in cloud.seen), 2)

    def test_the_timeout_is_a_hard_deadline(self) -> None:
        release = threading.Event()

        def slow(request: httpx.Request) -> httpx.Response:
            release.wait(5)
            return Cloud()(request)

        triage = client(Cloud(systemone=slow)).decision("support-triage", schema=TRIAGE)
        triage.contract()
        started = time.monotonic()
        with self.assertRaises(DeadlineExceeded):
            triage.decide(TICKET, timeout=0.2)
        self.assertLess(time.monotonic() - started, 2.0)
        release.set()
        # A Retry-After past the deadline raises instead of sleeping.
        cloud = Cloud(systemone=lambda r: httpx.Response(503, headers={"retry-after": "30"}, json={"error": {"message": "busy"}}))
        with self.assertRaises(Unavailable):
            client(cloud).decision("support-triage", schema=TRIAGE).decide(TICKET, timeout=5)
        self.assertEqual(len(cloud.bodies()), 1)

    def test_default_answers_when_the_call_fails(self) -> None:
        cloud = Cloud(systemone=lambda r: httpx.Response(503, json={"error": {"message": "down"}}))
        triage = client(cloud, max_retries=0).decision("support-triage", schema=TRIAGE)
        with self.assertLogs("grad.models", "WARNING"):
            r = triage.decide(TICKET, default={"escalate": False, "category": "account", "urgency": 1})
        self.assertTrue(r.fallback)
        self.assertEqual((r.escalate, r.category, r.urgency, r.id, len(r.answers)), (False, "account", 1, None, 0))

    def test_decide_many_and_async_keep_input_order(self) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            state = json.loads(request.content)["state"]
            p = 0.9 if state == "yes" else 0.1
            return httpx.Response(200, json={"answers": {"escalate": {"type": "noul", "noul": p}}})

        triage = client(Cloud(systemone=answer)).decision("support-triage", schema=TRIAGE)
        tickets = ["yes", "no", "yes", "no", "no"]
        self.assertEqual([r.escalate for r in triage.decide_many(tickets, only=["escalate"], concurrency=2)], [True, False, True, False, False])
        self.assertEqual(triage.decide_many([]), [])
        with self.assertRaises(ValueError):
            triage.decide_many(tickets, concurrency=0)
        r = asyncio.run(triage.adecide("yes", only=["escalate"]))
        self.assertTrue(r.escalate)
        many = asyncio.run(triage.adecide_many(["no", "yes"], only=["escalate"]))
        self.assertEqual([x.escalate for x in many], [False, True])

    def test_metadata_errors_are_typed(self) -> None:
        self_hosted = Cloud()
        base = self_hosted.__call__

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/whoami":
                return httpx.Response(200, json={"workspace_id": WS, "deployment_mode": "self-hosted"})
            return base(request)

        with self.assertRaises(ModelNotFound) as caught:
            Grad(api_key="k", base_url="https://api.test", _http_transport=httpx.MockTransport(handler), _env={}).decision("support-triage", schema=TRIAGE).decide(TICKET)
        self.assertEqual(caught.exception.code, "cloud_only")

        router = Cloud(adapter={"format": "router_bundle", "candidates": ["a", "b"], "fallback_model": "a"})
        with self.assertRaises(ModelNotFound) as caught:
            client(router).decision("support-triage", schema=TRIAGE).decide(TICKET)
        self.assertEqual(caught.exception.code, "not_a_decision")

        unpromoted = Cloud()
        unpromoted.production = None
        with self.assertRaises(ModelNotFound) as caught:
            client(unpromoted).decision("support-triage", schema=TRIAGE).decide(TICKET)
        self.assertEqual(caught.exception.code, "no_production_version")

        with self.assertRaises(ModelNotFound):
            client(Cloud()).decision("other/support-triage", schema=TRIAGE).decide(TICKET)

    def test_names(self) -> None:
        g = client(Cloud())
        for name in ("", "a/b/c/d", "a//b", "x@"):
            with self.assertRaises(ValueError):
                g.decision(name, schema=TRIAGE)
        self.assertEqual(g.decision("acme/support-triage/v2", schema=TRIAGE).version, "v2")
        self.assertIsNone(g.decision("support-triage@live", schema=TRIAGE).version)
        self.assertEqual(repr(g.decision("support-triage@v2", schema=TRIAGE)), "DecisionModel('support-triage@v2')")
        with self.assertRaises(DecisionSchemaError):
            g.decision("support-triage", schema={"type": "object", "properties": {"note": {"type": "string", "description": "x"}}})
        with self.assertRaises(TypeError):
            g.decision("support-triage", schema=int)


class DiscoveryTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_fresh_client_after_fork_uses_its_own_metadata_workers(self) -> None:
        import subprocess
        import sys

        from pathlib import Path

        # A child must not use either an inherited executor or its locked mutex.
        code = """
import os, signal
from test_decisions import Cloud, client
from grad import deployed

parent = deployed.executor()
versions = deployed.executor(versions=True)
with deployed._EXECUTOR_LOCK:
    pid = os.fork()
    if pid == 0:
        signal.alarm(5)
        with client(Cloud()) as sdk:
            model = sdk.model("support-triage")
            assert model.versions(timeout=1)
            assert model.contract(timeout=1).kind == "decision"
            assert deployed.executor() is not parent
            assert deployed.executor(versions=True) is not versions
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
assert deployed.executor() is parent
assert deployed.executor(versions=True) is versions
"""
        tests = Path(__file__).resolve().parent
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(tests.parent), str(tests)))}
        subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=10)

    def test_slow_version_reads_cannot_starve_other_contracts(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from grad import deployed

        started, release = threading.Event(), threading.Event()

        def slow_versions(deadline: float) -> list[Any]:
            started.set()
            release.wait(5)
            return []

        # A single worker makes one slow read enough to saturate a shared pool.
        with (
            client(Cloud()) as sdk,
            ThreadPoolExecutor(1) as contracts,
            ThreadPoolExecutor(1) as callers,
            mock.patch.object(deployed, "_EXECUTOR", contracts),
        ):
            model = sdk.model("slow")
            with mock.patch.object(model, "_load_versions", side_effect=slow_versions):
                pending = callers.submit(model.versions)
                try:
                    self.assertTrue(started.wait(2))
                    self.assertEqual(sdk.model("support-triage").contract(timeout=1).kind, "decision")
                finally:
                    release.set()
                self.assertEqual(pending.result(2), [])

    def test_versions_deadline_includes_decoding(self) -> None:
        from grad.deploy import ModelVersion

        release = threading.Event()
        decode = ModelVersion.from_api

        def slow_decode(row: Any) -> ModelVersion:
            release.wait(5)
            return decode(row)

        with client(Cloud()) as sdk, mock.patch.object(ModelVersion, "from_api", side_effect=slow_decode) as convert:
            started = time.monotonic()
            try:
                with self.assertRaises(DeadlineExceeded):
                    sdk.model("support-triage").versions(timeout=0.25)
                self.assertLess(time.monotonic() - started, 2)
                convert.assert_called_once()
            finally:
                release.set()

    def test_truncated_optional_manifest_keeps_the_http_status(self) -> None:
        class Truncated(httpx.SyncByteStream):
            def __iter__(self) -> Any:
                yield b'{"detail":'
                raise httpx.RemoteProtocolError("incomplete body")

        class MissingManifest(Cloud):
            def __call__(self, request: httpx.Request) -> httpx.Response:
                if request.url.path.startswith("/v1/artifacts/"):
                    return httpx.Response(404, stream=Truncated())
                return super().__call__(request)

        with client(MissingManifest(), max_retries=0) as sdk:
            self.assertEqual(sdk.model("support-triage").contract().kind, "decision")

    def test_metadata_retries_keep_the_same_request_id(self) -> None:
        ids = []

        class Busy(Cloud):
            def __call__(self, request: httpx.Request) -> httpx.Response:
                if request.url.path.endswith("/versions"):
                    ids.append(request.headers["x-request-id"])
                    if len(ids) == 1:
                        return httpx.Response(503)
                return super().__call__(request)

        with client(Busy()) as sdk:
            self.assertTrue(sdk.model("support-triage").versions())
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids[0], ids[1])

    def test_metadata_can_load_while_inference_is_saturated(self) -> None:
        from grad.deployed import Slots

        with client(Cloud()) as sdk:
            model = sdk.model("support-triage")
            model._slots = Slots(1)
            model._slots.acquire()
            try:
                self.assertTrue(model.versions(timeout=1))
                self.assertEqual(model.contract(timeout=1).kind, "decision")
            finally:
                model._slots.release()

    def test_metadata_deadline_includes_waiting_for_a_slot(self) -> None:
        from grad.deployed import Slots

        cloud = Cloud()
        with client(cloud) as sdk:
            model = sdk.model("support-triage")
            model._metadata_slots = Slots(1)
            model._metadata_slots.acquire()
            try:
                with self.assertRaises(DeadlineExceeded):
                    model.versions(timeout=0.02)
                self.assertEqual(cloud.seen, [])
            finally:
                model._metadata_slots.release()
            self.assertTrue(model.versions())

    def test_versions_closes_a_connection_with_incomplete_headers(self) -> None:
        import socket

        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        self.addCleanup(srv.close)
        stopped = threading.Event()

        def trickle() -> None:
            conn, _ = srv.accept()
            with conn:
                conn.recv(65536)
                conn.sendall(b"HTTP/1.1 200 OK\r\nX-Incomplete: ")
                try:
                    for _ in range(80):
                        time.sleep(0.05)
                        conn.sendall(b"x")
                except OSError:
                    stopped.set()

        threading.Thread(target=trickle, daemon=True).start()
        with Grad(base_url=f"http://127.0.0.1:{srv.getsockname()[1]}", api_key="", _env={}) as sdk:
            model = sdk.model("support-triage")
            with mock.patch("grad.deployed.DRAIN_GRACE", 0.1), self.assertRaises(DeadlineExceeded):
                model.versions(timeout=0.25)
            self.assertTrue(stopped.wait(1.5), "the metadata connection kept reading past its grace period")

    def test_model_kind_contract_versions_and_typed(self) -> None:
        g = client(Cloud())
        m = g.model("support-triage")
        self.assertEqual(m.kind, "decision")
        contract = m.contract()
        self.assertEqual(contract.to_json()["decision"]["questions"]["urgency"]["options"], ["0", "1", "2", "3", "4"])
        self.assertEqual(contract.served_as, "acme/support-triage/2026-12-03-1")
        self.assertEqual([v.name for v in m.versions()], ["2026-12-03-1"])
        handle = m.typed(TRIAGE)
        self.assertIsInstance(handle, grad.DecisionModel)
        with self.assertRaises(TypeError):
            m.typed()
        r = client(Cloud(adapter={"format": "router_bundle", "candidates": ["a", "b"], "fallback_model": "a"})).model("support-triage")
        self.assertIsInstance(r.typed(["a"]), grad.Router)
        chat = client(Cloud(adapter={"format": "peft_lora"})).model("support-triage")
        self.assertEqual(chat.kind, "chat")
        with self.assertRaises(TypeError):
            chat.typed()
        with self.assertRaises(TypeError):
            grad.check(TRIAGE, "support-triage", client=client(Cloud(adapter={"format": "peft_lora"})))


@unittest.skipIf(pydantic is None and not os.environ.get("CI"), "pydantic is not installed")
class PydanticTests(unittest.TestCase):
    def test_a_pydantic_model_is_the_schema_and_the_result(self) -> None:
        import enum
        from typing import Annotated, Literal

        from pydantic import BaseModel, Field

        class Team(str, enum.Enum):
            billing = "billing"
            technical = "technical"
            account = "account"

        class Triage(BaseModel):
            escalate: bool = Field(description="Does this ticket need a human right now?")
            category: Annotated[Team, grad.options(billing="Charges")] = Field(description="Which team should handle it? (trained)")
            urgency: int = Field(ge=1, le=5, description="How urgent is it?")

        cloud = Cloud()
        r = client(cloud).decision("support-triage", schema=Triage).decide(Triage(escalate=False, category=Team.account, urgency=2))
        self.assertIsInstance(r.data, Triage)
        self.assertEqual((r.data.escalate, r.category, r.urgency), (True, "billing", 3))
        self.assertEqual(cloud.bodies()[0]["state"], {"escalate": False, "category": "account", "urgency": 2})

        class Mood(BaseModel):
            mood: Annotated[Literal["calm", "annoyed", "furious"], grad.ordinal] = Field(description="Mood?")

        q = grad.schemas.decision_questions(Mood)[0]
        self.assertEqual((q.type, q.criteria, q.values), ("score", ["calm", "annoyed", "furious"], ("calm", "annoyed", "furious")))

        class Bad(BaseModel):
            note: str = Field(description="Notes")

        with self.assertRaisesRegex(DecisionSchemaError, "Field 'note'"):
            client(cloud).decision("support-triage", schema=Bad)
        with self.assertRaises(TypeError):
            grad.options(a=3)  # type: ignore[arg-type]


class ReviewRegressionTests(unittest.TestCase):
    """Regressions from the #67 review (each test names its finding)."""

    def test_2_a_renumbered_score_scale_is_an_error_not_wording(self) -> None:
        renumbered = json.loads(json.dumps(TRIAGE))
        renumbered["properties"]["urgency"].update({"minimum": 0, "maximum": 4})
        check = client(Cloud()).decision("support-triage", schema=renumbered).check()
        self.assertFalse(check.ok)
        self.assertIn("urgency: trained on levels ['1', '2', '3', '4', '5'], your schema's are [0, 1, 2, 3, 4]", check.errors[0])
        # With levels on the version (a schema-trained model), they're compared in order.
        adapter = json.loads(json.dumps(Cloud().adapter))
        adapter["questions"]["urgency"] = {**MANIFEST_QUESTIONS["urgency"], "criteria": ["calm", "mild", "a", "b", "urgent"], "levels": [5, 4, 3, 2, 1]}
        reversed_check = client(Cloud(adapter=adapter)).decision("support-triage", schema=TRIAGE).check()
        self.assertTrue(any("urgency: trained on levels [5, 4, 3, 2, 1]" in e for e in reversed_check.errors))
        same = {**adapter, "questions": {**adapter["questions"], "urgency": {**adapter["questions"]["urgency"], "levels": [1, 2, 3, 4, 5]}}}
        self.assertTrue(client(Cloud(adapter=same)).decision("support-triage", schema=TRIAGE).check().ok)

    def test_3_default_never_hides_a_contract_mismatch(self) -> None:
        drifted = json.loads(json.dumps(TRIAGE))
        drifted["properties"]["category"]["enum"] = ["billing", "refunds"]
        with self.assertRaises(ContractMismatch):
            client(Cloud()).decision("support-triage", schema=drifted).decide(TICKET, default={"category": "billing"})
        with self.assertRaises(InvalidInput):
            client(Cloud()).decision("support-triage", schema=TRIAGE).decide(TICKET, only=["nope"], default={})

    def test_4_identity_failures_are_typed_and_default_applies(self) -> None:
        cloud = Cloud()
        base = cloud.__call__

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/whoami":
                return httpx.Response(503, json={"error": {"message": "down"}})
            return base(request)

        g = Grad(api_key="k", base_url="https://api.test", _http_transport=httpx.MockTransport(handler), _env={}, max_retries=0)
        triage = g.decision("support-triage", schema=TRIAGE)
        with self.assertRaises(Unavailable):
            triage.decide(TICKET)
        with self.assertLogs("grad.models", "WARNING"):
            self.assertTrue(triage.decide(TICKET, default={"escalate": False, "category": "account", "urgency": 1}).fallback)

    def test_5_concurrent_calls_dont_queue_against_their_deadline(self) -> None:
        def slow(request: httpx.Request) -> httpx.Response:
            time.sleep(0.5)
            return httpx.Response(200, json={"answers": {"escalate": {"type": "noul", "noul": 0.9}}})

        triage = client(Cloud(systemone=slow)).decision("support-triage", schema=TRIAGE)
        triage.contract()
        started = time.monotonic()
        results = triage.decide_many(["x"] * 64, only=["escalate"], concurrency=64, timeout=0.8)
        self.assertEqual(len(results), 64)
        self.assertLess(time.monotonic() - started, 0.8)

    def test_6_metadata_names_are_reserved(self) -> None:
        for name in ("model", "id", "version", "usage", "fallback", "answers", "value", "data", "values"):
            with self.subTest(name=name), self.assertRaises(DecisionSchemaError) as caught:
                grad.schemas.decision_questions({"type": "object", "properties": {name: {"type": "boolean", "description": "x"}}})
            self.assertEqual(caught.exception.field, name)

    def test_8_unbounded_ints_are_rejected_before_building_levels(self) -> None:
        started = time.monotonic()
        with self.assertRaisesRegex(DecisionSchemaError, "a score needs 2 to 255 levels, got 1000000001"):
            grad.schemas.decision_questions({"type": "object", "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 10**9, "description": "N"}}})
        self.assertLess(time.monotonic() - started, 0.5)

    def test_10_a_contract_without_wording_reads_the_manifest(self) -> None:
        cloud = Cloud()
        base = cloud.__call__

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith(f"/versions/{VERSION}"):
                questions = {k: {"type": v["type"], "options": v["options"]} for k, v in ADAPTER_QUESTIONS.items()}
                contract = {"kind": "decision", "version": "2026-12-03-1", "version_id": VERSION, "decision": {"questions": questions}}
                return httpx.Response(200, json={"id": VERSION, "name": "2026-12-03-1", "adapter": cloud.adapter, "contract": contract})
            return base(request)

        g = Grad(api_key="k", base_url="https://api.test", _http_transport=httpx.MockTransport(handler), _env={})
        with self.assertLogs("grad.models", "WARNING"):
            g.decision("support-triage", schema=TRIAGE).decide(TICKET)
        self.assertEqual(cloud.bodies()[0]["questions"]["category"]["instructions"], "Which team should handle it? (trained)")

    def test_levels_map_answers_to_native_values(self) -> None:
        adapter = json.loads(json.dumps(Cloud().adapter))
        adapter["questions"]["urgency"] = {"type": "score", "options": ["0", "1", "2", "3", "4"], "instructions": "How urgent is it?", "criteria": ["calm", "b", "c", "d", "urgent"], "levels": [1, 2, 3, 4, 5]}
        contract = client(Cloud(adapter=adapter)).model("support-triage").contract()
        self.assertEqual(contract.questions["urgency"].levels, (1, 2, 3, 4, 5))
        self.assertEqual(contract.to_json()["decision"]["questions"]["urgency"]["levels"], [1, 2, 3, 4, 5])
        r = client(Cloud(adapter=adapter)).decision("support-triage", schema=TRIAGE).decide(TICKET, only=["urgency"])
        self.assertEqual(r.urgency, 3)



def _trickle_server(*, stall_headers: bool = False) -> tuple[Any, int, list[int]]:
    """A local HTTP server that sends one body byte every 50 ms (or never sends headers)."""
    import socket

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(64)
    peak = [0, 0]  # open connections now, at most

    def serve(conn: Any) -> None:
        peak[0] += 1
        peak[1] = max(peak)
        try:
            conn.recv(65536)
            if stall_headers:
                time.sleep(3)
                return
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100000\r\n\r\n")
            for _ in range(60):
                conn.sendall(b" ")
                time.sleep(0.05)
        except OSError:
            pass
        finally:
            peak[0] -= 1
            conn.close()

    def accept() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=serve, args=(conn,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return srv, srv.getsockname()[1], peak


def _call_threads() -> int:
    return sum(t.name == "grad-call" for t in threading.enumerate())


def _keepalive_server(delay: Callable[[int, int, bytes], float]) -> tuple[Any, str, list[int]]:
    """A local HTTP/1.1 keep-alive server; ``delay(connection, request, body)`` (both counted
    from 0) is how long it waits before answering, or (negative) that it closes the connection
    instead of answering. Returns the socket, its URL and [connections opened]."""
    import socket

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(64)
    opened = [0]

    def serve(conn: Any, index: int) -> None:
        reader = conn.makefile("rb")
        try:
            for request in range(1_000):
                length = 0
                line = reader.readline()
                if not line:
                    return
                while line not in (b"\r\n", b"\n", b""):
                    name, _, value = line.decode("latin-1").partition(":")
                    if name.strip().lower() == "content-length":
                        length = int(value)
                    line = reader.readline()
                body = reader.read(length)
                wait = delay(index, request, body)
                if wait < 0:
                    return
                time.sleep(wait)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}")
        except OSError:
            pass
        finally:
            reader.close()
            conn.close()

    def accept() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            opened[0] += 1
            threading.Thread(target=serve, args=(conn, opened[0] - 1), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.getsockname()[1]}/", opened


class WarmPoolTests(unittest.TestCase):
    """A call past its deadline must not cost the next call a new connection (prod 2026-12-04: a
    client ~93 ms from the routers timed out on every select after one slow one, because each
    timeout closed the connection and a new TLS handshake doesn't fit in 300 ms)."""

    def _settle(self, slots: Any) -> None:
        until = time.monotonic() + 3
        while slots.in_use and time.monotonic() < until:
            time.sleep(0.01)
        self.assertEqual(slots.in_use, 0)

    def _call(self, http: httpx.Client, url: str, slots: Any, timeout: float) -> int:
        from grad.deployed import timed_request

        return timed_request(http, "POST", url, headers={}, content=b"{}", deadline=time.monotonic() + timeout, slots=slots)[0].status_code

    def test_a_slow_call_keeps_its_connection_for_the_next(self) -> None:
        from grad.deployed import Slots

        # The second request (the first after warming up) is slow; the rest are fast.
        srv, url, opened = _keepalive_server(lambda conn, req, body: 0.4 if (conn, req) == (0, 1) else 0.0)
        self.addCleanup(srv.close)
        http = httpx.Client()
        self.addCleanup(http.close)
        slots = Slots()
        self.assertEqual(self._call(http, url, slots, 0.2), 200)
        with self.assertRaises(TimeoutError):
            self._call(http, url, slots, 0.2)
        self._settle(slots)
        for _ in range(3):
            self.assertEqual(self._call(http, url, slots, 0.2), 200)
        self.assertEqual(opened[0], 1)

    def test_a_cold_call_past_the_deadline_warms_the_pool(self) -> None:
        from grad.deployed import Slots

        # A new connection's first answer costs 0.4 s (a far-away TLS handshake), longer than the
        # 0.2 s deadline; answers on a warm connection are fast.
        srv, url, opened = _keepalive_server(lambda conn, req, body: 0.4 if req == 0 else 0.0)
        self.addCleanup(srv.close)
        http = httpx.Client()
        self.addCleanup(http.close)
        slots = Slots()
        with self.assertRaises(TimeoutError):
            self._call(http, url, slots, 0.2)
        self._settle(slots)
        for _ in range(3):
            self.assertEqual(self._call(http, url, slots, 0.2), 200)
        self.assertEqual(opened[0], 1)

    def test_a_reused_connection_the_server_closed_is_retried_once_on_a_new_one(self) -> None:
        from grad.deployed import Slots

        # The server closes the first connection on its second request instead of answering.
        srv, url, opened = _keepalive_server(lambda conn, req, body: -1 if (conn, req) == (0, 1) else 0.0)
        self.addCleanup(srv.close)
        http = httpx.Client()
        self.addCleanup(http.close)
        slots = Slots()
        self.assertEqual(self._call(http, url, slots, 1.0), 200)
        self.assertEqual(self._call(http, url, slots, 1.0), 200)
        self.assertEqual(opened[0], 2)

    def test_a_new_connection_that_fails_is_not_retried(self) -> None:
        from grad.deployed import Slots

        srv, url, opened = _keepalive_server(lambda conn, req, body: -1)
        self.addCleanup(srv.close)
        http = httpx.Client()
        self.addCleanup(http.close)
        with self.assertRaises(httpx.RemoteProtocolError):
            self._call(http, url, Slots(), 1.0)
        self.assertEqual(opened[0], 1)

    def test_calls_in_flight_dont_use_up_the_drain_places(self) -> None:
        from grad.deployed import Slots, timed_request

        # 12 calls answered in time are in flight when 4 slow ones start: the slow ones must
        # still drain (places are taken at the deadline, not when a request starts).
        srv, url, opened = _keepalive_server(lambda conn, req, body: {b"busy": 0.15, b"slow": 0.5}.get(body, 0.0))
        self.addCleanup(srv.close)
        http = httpx.Client()
        self.addCleanup(http.close)
        slots = Slots()
        results: list[Any] = []

        def call(content: bytes, timeout: float) -> None:
            try:
                results.append(timed_request(http, "POST", url, headers={}, content=content, deadline=time.monotonic() + timeout, slots=slots)[0].status_code)
            except TimeoutError:
                results.append("timeout")

        busy = [threading.Thread(target=call, args=(b"busy", 0.3)) for _ in range(12)]
        slow = [threading.Thread(target=call, args=(b"slow", 0.3)) for _ in range(4)]
        for t in busy:
            t.start()
        time.sleep(0.05)
        for t in slow:
            t.start()
        for t in busy + slow:
            t.join(5)
        self.assertEqual(sorted(results, key=str), [200] * 12 + ["timeout"] * 4)
        self._settle(slots)
        before = opened[0]
        results.clear()
        burst = [threading.Thread(target=call, args=(b"busy", 1.0)) for _ in range(16)]  # Overlapping: 16 connections.
        for t in burst:
            t.start()
        for t in burst:
            t.join(5)
        self.assertEqual(results, [200] * 16)
        self.assertEqual(opened[0], before, "every connection stayed warm")

    def test_a_draining_request_stops_at_its_grace_even_on_a_trickling_body(self) -> None:
        import socket as socket_module

        from grad.deployed import Slots, timed_request

        srv = socket_module.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(8)
        self.addCleanup(srv.close)

        def serve() -> None:
            conn, _ = srv.accept()
            try:
                conn.recv(65536)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")
                time.sleep(0.4)
                conn.sendall(b" ")  # One byte, then nothing: each read could wait its whole timeout.
                time.sleep(3)
            except OSError:
                pass
            finally:
                conn.close()

        threading.Thread(target=serve, daemon=True).start()
        http = httpx.Client()
        self.addCleanup(http.close)
        slots = Slots()
        started = time.monotonic()
        with mock.patch("grad.deployed.DRAIN_GRACE", 0.3), self.assertRaises(TimeoutError):
            timed_request(http, "POST", f"http://127.0.0.1:{srv.getsockname()[1]}/", headers={}, content=b"{}", deadline=started + 0.2, slots=slots)
        while slots.in_use and time.monotonic() < started + 3:
            time.sleep(0.01)
        self.assertLess(time.monotonic() - started, 0.75, "stopped at deadline + grace (0.5 s), not a read timeout later")

    def test_only_a_few_requests_per_handle_run_past_the_deadline(self) -> None:
        from grad.deployed import MAX_DRAINING, Slots, timed_request

        srv, url, opened = _keepalive_server(lambda conn, req, body: 1.0)
        self.addCleanup(srv.close)
        http = httpx.Client(limits=httpx.Limits(max_connections=None))
        self.addCleanup(http.close)
        slots = Slots()
        callers = [
            threading.Thread(target=lambda: self.assertRaises(TimeoutError, timed_request, http, "POST", url, headers={}, content=b"{}", deadline=time.monotonic() + 0.2, slots=slots))
            for _ in range(MAX_DRAINING + 4)
        ]
        for t in callers:
            t.start()
        for t in callers:
            t.join(5)
        # The four without a place stopped at the deadline; the rest finish in the background.
        until = time.monotonic() + 0.3
        while slots.in_use > MAX_DRAINING and time.monotonic() < until:
            time.sleep(0.01)
        self.assertEqual(slots.in_use, MAX_DRAINING)
        self._settle(slots)


class RecheckRegressionTests(unittest.TestCase):
    """Regressions from the #67 re-check (each test names its item)."""

    def _ordinal(self, values: list[str], described: dict[str, str] | None = None) -> dict[str, Any]:
        mood: dict[str, Any] = {"type": "string", "enum": values, "x-grad-ordinal": True, "description": "How upset?"}
        if described:
            mood["x-grad-options"] = described
        return {"type": "object", "properties": {"mood": mood}}

    def _mood_cloud(self, criteria: list[Any], levels: list[Any] | None = None) -> Cloud:
        question: dict[str, Any] = {"type": "score", "options": [str(i) for i in range(len(criteria))], "instructions": "How upset?", "criteria": criteria}
        if levels is not None:
            question["levels"] = levels
        return Cloud(adapter={"format": "decision_bundle", "source": {"kind": "grad", "artifact_id": ARTIFACT}, "questions": {"mood": question}})

    def test_1_a_reversed_text_scale_is_an_error(self) -> None:
        reversed_check = client(self._mood_cloud(["high", "mid", "low"])).decision("support-triage", schema=self._ordinal(["low", "mid", "high"])).check()
        self.assertFalse(reversed_check.ok)
        self.assertIn("mood: trained on levels ['high', 'mid', 'low'], your schema's are ['low', 'mid', 'high']", reversed_check.errors[0])
        # Undescribed ordinal: its values are the level names, so other names are another scale.
        other = client(self._mood_cloud(["calm", "annoyed", "furious"])).decision("support-triage", schema=self._ordinal(["low", "mid", "high"])).check()
        self.assertFalse(other.ok)
        # The same names in the same order pass; so does identical described wording.
        self.assertTrue(client(self._mood_cloud(["low", "mid", "high"])).decision("support-triage", schema=self._ordinal(["low", "mid", "high"])).check().ok)
        described = {"low": "Calm", "mid": "Annoyed", "high": "Furious"}
        self.assertTrue(client(self._mood_cloud(["Calm", "Annoyed", "Furious"])).decision("support-triage", schema=self._ordinal(["low", "mid", "high"], described)).check().ok)
        # Described levels in another order are reordered.
        self.assertFalse(client(self._mood_cloud(["Furious", "Annoyed", "Calm"])).decision("support-triage", schema=self._ordinal(["low", "mid", "high"], described)).check().ok)

    def test_1_a_partly_described_numeric_scale_is_checked(self) -> None:
        schema = {"type": "object", "properties": {"mood": {"type": "integer", "minimum": 0, "maximum": 2, "description": "How upset?"}}}
        shifted = client(self._mood_cloud(["1 - calm", "2", "3"])).decision("support-triage", schema=schema).check()
        self.assertFalse(shifted.ok)
        self.assertIn("mood: trained on levels ['1 - calm', '2', '3'], your schema's are [0, 1, 2]", shifted.errors[0])
        one_based = {"type": "object", "properties": {"mood": {"type": "integer", "minimum": 1, "maximum": 3, "description": "How upset?"}}}
        self.assertTrue(client(self._mood_cloud(["1 - calm", "2", "3: furious"])).decision("support-triage", schema=one_based).check().ok)
        # Descriptions that merely start with a number aren't numbered levels.
        self.assertTrue(client(self._mood_cloud(["0 issues", "1-2 issues", "3+ issues"])).decision("support-triage", schema=schema).check().ok)
        self.assertTrue(client(self._mood_cloud([0, 1, 2])).decision("support-triage", schema=schema).check().ok)

    def test_4_malformed_levels_raise_instead_of_being_dropped(self) -> None:
        for levels in ([1, 2], "123", [1, 2, 3, 4]):
            with self.subTest(levels=levels), self.assertRaisesRegex(grad.GradError, "malformed levels"):
                client(self._mood_cloud(["a", "b", "c"], levels)).model("support-triage").contract()  # type: ignore[arg-type]

    def test_2_threads_return_to_baseline_after_deadlines_on_a_trickling_server(self) -> None:
        from grad.deployed import Slots, timed_request

        for stall in (False, True):
            with self.subTest(stall_headers=stall):
                srv, port, _ = _trickle_server(stall_headers=stall)
                self.addCleanup(srv.close)
                http = httpx.Client()
                self.addCleanup(http.close)
                slots = Slots()
                baseline = _call_threads()
                # Calls past the deadline may finish in the background for DRAIN_GRACE (short here).
                with mock.patch("grad.deployed.DRAIN_GRACE", 0.1):
                    for _ in range(10):
                        with self.assertRaises((TimeoutError, httpx.TimeoutException)):
                            timed_request(http, "POST", f"http://127.0.0.1:{port}/", headers={}, content=b"{}", deadline=time.monotonic() + 0.2, slots=slots)
                until = time.monotonic() + 1.5
                while _call_threads() > baseline and time.monotonic() < until:
                    time.sleep(0.02)
                self.assertEqual(_call_threads(), baseline)
                self.assertEqual(slots.in_use, 0)

    def test_2_slots_bound_threads_and_queue_time_doesnt_count(self) -> None:
        import socket

        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(64)
        self.addCleanup(srv.close)
        open_now = [0, 0]
        lock = threading.Lock()

        def serve(conn: Any) -> None:
            with lock:
                open_now[0] += 1
                open_now[1] = max(open_now)
            try:
                conn.recv(65536)
                time.sleep(0.3)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
            finally:
                with lock:
                    open_now[0] -= 1
                conn.close()

        def accept() -> None:
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    return
                threading.Thread(target=serve, args=(conn,), daemon=True).start()

        threading.Thread(target=accept, daemon=True).start()
        from grad.deployed import Slots, timed_request

        http = httpx.Client(limits=httpx.Limits(max_connections=None, max_keepalive_connections=0))
        self.addCleanup(http.close)
        slots = Slots(2)
        url = f"http://127.0.0.1:{srv.getsockname()[1]}/"
        results: list[Any] = []

        def one() -> None:
            # 0.5 s each; six calls through two slots take ~0.9 s, which only fits if waiting doesn't count.
            results.append(timed_request(http, "POST", url, headers={}, content=b"{}", deadline=time.monotonic() + 0.5, slots=slots)[0].status_code)

        callers = [threading.Thread(target=one) for _ in range(6)]
        for t in callers:
            t.start()
        for t in callers:
            t.join(5)
        self.assertEqual(results, [200] * 6)
        self.assertLessEqual(open_now[1], 2)

    def test_2_a_real_gzip_response_is_decoded(self) -> None:
        import gzip
        import http.server

        body = gzip.compress(b'{"ok": true}')

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        from grad.deployed import Slots, timed_request

        with httpx.Client() as http:
            resp, _ = timed_request(http, "POST", f"http://127.0.0.1:{server.server_port}/", headers={}, content=b"{}", deadline=time.monotonic() + 5, slots=Slots())
        self.assertEqual(resp.json(), {"ok": True})

    def test_3_adecide_is_a_hard_deadline_from_entry(self) -> None:
        def slow(request: httpx.Request) -> httpx.Response:
            time.sleep(1.0)
            return httpx.Response(200, json={"answers": {"escalate": {"type": "noul", "noul": 0.9}}})

        triage = client(Cloud(systemone=slow)).decision("support-triage", schema=TRIAGE)
        triage.contract()

        async def run() -> tuple[float, Any]:
            started = time.monotonic()
            with self.assertRaises(DeadlineExceeded):
                await triage.adecide(TICKET, only=["escalate"], timeout=0.2)
            elapsed = time.monotonic() - started
            fallback = await triage.adecide(TICKET, only=["escalate"], timeout=0.2, default={"escalate": True, "category": "billing", "urgency": 1})
            return elapsed, fallback

        with self.assertLogs("grad.models", "WARNING"):
            elapsed, fallback = asyncio.run(run())
        self.assertLess(elapsed, 0.5)
        self.assertTrue(fallback.fallback)


if __name__ == "__main__":
    unittest.main()
