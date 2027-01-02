"""client.router(...).select(): SystemOne request shape, fail-open fallback, strict mode and info()."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any, Callable

import _fakes  # noqa: F401  (puts the SDK on sys.path)
import httpx

from grad import Grad, RouterError, RouterInfo, RouterSelection
from grad.deployed import Slots, Usage

MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "I was charged twice."}]
WS = "0193a1b2-0000-7000-8000-000000000001"
VERSION = "0193a1b2-0000-7000-8000-0000000000aa"
GENERATION = "0193a1b2-0000-7000-8000-0000000000ff"


def answer(choice: str = "openai/gpt-5-mini", probs: dict[str, float] | None = None) -> httpx.Response:
    probs = probs or {"openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97}
    body = {
        "model": "acme/support-router/2026-12-03-1",
        "answers": {"model": {"type": "choice", "choice": choice, "confidence": probs[choice], "probabilities": probs}},
        "usage": {"input_tokens": 31, "cached_input_tokens": 0, "output_tokens": 0},
    }
    return httpx.Response(200, json=body, headers={"x-gradiated-generation-id": GENERATION, "x-typesafe-request-id": "router-request", "server-timing": "systemone;dur=12.5"})


def client(handler: Callable[[httpx.Request], httpx.Response], *, systemone_only: bool = False) -> tuple[Grad, list[httpx.Request]]:
    """``seen``: every request, or (``systemone_only``) only the router calls, since a handle with
    candidates also reads the router's contract in the background to check them."""
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if not systemone_only or request.url.path == "/v1/systemone":
            seen.append(request)
        return handler(request)

    return Grad(api_key="grad_test", base_url="https://api.test", _http_transport=httpx.MockTransport(handle), _env={}), seen


def cloud(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/v1/whoami":
        return httpx.Response(200, json={"workspace_id": WS, "auth_kind": "api_key", "deployment_mode": "cloud", "capabilities": {}})
    if path == "/api/v1/credentials/current":
        return httpx.Response(200, json={"workspace_id": WS, "organization_slug": "acme"})
    if path == f"/api/v1/workspaces/{WS}/models/support-router":
        return httpx.Response(200, json={"id": "t", "name": "support-router", "base_model_id": "gradiated/router-heads", "comparison_model_id": None, "production_version_id": VERSION})
    if path == f"/api/v1/workspaces/{WS}/models/support-router/versions/{VERSION}":
        return httpx.Response(200, json={"id": VERSION, "name": "2026-12-03-1", "adapter": {"format": "router_bundle", "candidates": ["openai/gpt-5-mini", "openai/gpt-5.5"], "fallback_model": "openai/gpt-5.5"}})
    if path == "/v1/systemone":
        return answer()
    return httpx.Response(404, json={"error": {"message": "not found"}})


class SelectTests(unittest.TestCase):
    def test_select_sends_a_systemone_choice_and_returns_the_decision(self) -> None:
        grad, seen = client(cloud, systemone_only=True)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"])
        pick = router.select(MESSAGES)

        self.assertEqual(
            pick,
            RouterSelection(
                model="openai/gpt-5-mini",
                confidence=0.91,
                probabilities={"openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97},
                decision_id=GENERATION,
                router_version="acme/support-router/2026-12-03-1",
                fallback=False,
                request_id="router-request",
                usage=Usage(input_tokens=31),
                server_latency_ms=12.5,
            ),
        )
        self.assertEqual(len(seen), 1)
        request = seen[0]
        self.assertEqual((request.method, request.url.path), ("POST", "/v1/systemone"))
        self.assertEqual(request.headers["authorization"], "Bearer grad_test")
        self.assertEqual(
            json.loads(request.content),
            {
                "model": "acme/support-router",
                "state": MESSAGES,
                "questions": {"model": {"type": "choice", "criteria": ["openai/gpt-5-mini", "openai/gpt-5.5"]}},
            },
        )

    def test_messages_are_sent_unmodified(self) -> None:
        grad, seen = client(cloud, systemone_only=True)
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": [{"type": "text", "text": "hi"}], "name": "ann"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "and now?"},
        ]
        grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"]).select(messages)
        self.assertEqual(json.loads(seen[0].content)["state"], messages)

    def test_provider_requests_produce_the_same_routing_state(self) -> None:
        fixture = json.loads((Path(__file__).resolve().parents[3] / "spec/fixtures/router_inputs.json").read_text())
        grad, seen = client(cloud, systemone_only=True)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"])
        for provider in ("openai_chat", "openai_responses", "anthropic", "gemini"):
            with self.subTest(provider=provider):
                pick = router.select(fixture[provider], candidates=["openai/gpt-5-mini"], strict=True)
                self.assertFalse(pick.fallback)
                body = json.loads(seen[-1].content)
                self.assertEqual(body["state"], fixture["state"])
                self.assertEqual(body["questions"]["model"]["criteria"], ["openai/gpt-5-mini"])

    def test_responses_string_input_and_separate_instructions(self) -> None:
        grad, seen = client(cloud, systemone_only=True)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"])
        router.select(input="Find books", instructions="Be concise.", strict=True)
        self.assertEqual(json.loads(seen[-1].content)["state"], [
            {"role": "system", "content": "Be concise."}, {"role": "user", "content": "Find books"},
        ])

    def test_invalid_provider_history_does_not_fall_back_or_send_inference(self) -> None:
        grad, seen = client(cloud)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"])
        cases = [
            ({"input": [{"type": "item_reference", "id": "opaque"}]}, "unsupported Responses input item"),
            ({"input": [{"type": "function_call_output", "call_id": "missing", "output": "result"}]}, "unresolved tool call"),
            ({"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}], "system": "route"}, "unsupported anthropic block"),
            ({"contents": [{"role": "user", "parts": [{"inlineData": {"data": "hidden"}}]}]}, "unsupported gemini block"),
        ]
        for request, message in cases:
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, message):
                router.select(request)
        self.assertEqual(seen, [])

    def test_per_call_candidates_restrict_the_choice(self) -> None:
        grad, seen = client(lambda r: answer("openai/gpt-5.5", {"openai/gpt-5.5": 0.97}), systemone_only=True)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"])
        self.assertEqual(router.select(MESSAGES, candidates=["openai/gpt-5.5"]).model, "openai/gpt-5.5")
        self.assertEqual(json.loads(seen[0].content)["questions"]["model"]["criteria"], ["openai/gpt-5.5"])

    def test_default_candidates_come_from_info_once(self) -> None:
        grad, seen = client(cloud)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5")
        router.select(MESSAGES)
        router.select(MESSAGES)
        paths = [r.url.path for r in seen]
        self.assertEqual(paths.count("/v1/whoami"), 1)
        self.assertEqual(paths.count("/v1/systemone"), 2)
        self.assertEqual(json.loads(seen[-1].content)["questions"]["model"]["criteria"], ["openai/gpt-5-mini", "openai/gpt-5.5"])

    def test_info_reads_the_production_version_while_inference_is_saturated(self) -> None:
        grad, _ = client(cloud)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5")
        router._slots = Slots(1)
        router._slots.acquire()
        try:
            info = router.info(timeout=1)
        finally:
            router._slots.release()
        self.assertEqual(
            info,
            RouterInfo(
                name="acme/support-router",
                version_id=VERSION,
                version_name="2026-12-03-1",
                candidates=("openai/gpt-5-mini", "openai/gpt-5.5"),
                fallback_model="openai/gpt-5.5",
                fingerprint=info.fingerprint,
            ),
        )
        self.assertEqual(len(info.fingerprint), 64)

    def test_info_warns_when_the_trained_fallback_differs(self) -> None:
        grad, _ = client(cloud)
        with self.assertLogs("grad.router", "WARNING") as logs:
            grad.router("acme/support-router", fallback="openai/gpt-5-mini").info()
        self.assertIn("trained with fallback openai/gpt-5.5", logs.output[0])


class MetadataRefreshTests(unittest.TestCase):
    def test_a_rejected_request_and_age_refresh_the_candidates(self) -> None:
        import grad.routing as routing

        versions = iter([["openai/gpt-5-mini", "openai/gpt-5.5"], ["openai/gpt-5.5", "anthropic/claude-sonnet-5-5"], ["openai/gpt-5.5", "anthropic/claude-sonnet-5-5"]])
        current: dict[str, list[str]] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith(f"/versions/{VERSION}"):
                current["candidates"] = next(versions)
                return httpx.Response(200, json={"id": VERSION, "name": "v", "adapter": {"format": "router_bundle", "candidates": current["candidates"], "fallback_model": "openai/gpt-5.5"}})
            if request.url.path == "/v1/systemone":
                sent = json.loads(request.content)["questions"]["model"]["criteria"]
                if sent != current["candidates"]:
                    return httpx.Response(400, json={"error": {"message": "unknown candidate"}})
                return answer("openai/gpt-5.5", {m: 0.9 for m in sent})
            return cloud(request)

        grad, seen = client(handler)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5")
        self.assertFalse(router.select(MESSAGES).fallback)
        # A promotion changes the candidates: the next call is rejected and drops the cache ...
        current["candidates"] = ["openai/gpt-5.5", "anthropic/claude-sonnet-5-5"]
        with self.assertLogs("grad.router", "WARNING"):
            self.assertTrue(router.select(MESSAGES).fallback)
        # ... and the one after reads the new version's candidates.
        self.assertFalse(router.select(MESSAGES).fallback)
        self.assertEqual(json.loads(seen[-1].content)["questions"]["model"]["criteria"], ["openai/gpt-5.5", "anthropic/claude-sonnet-5-5"])
        # Metadata older than INFO_TTL is read again.
        router._info_at -= routing.INFO_TTL + 1
        reads = sum(r.url.path.endswith(f"/versions/{VERSION}") for r in seen)
        self.assertFalse(router.select(MESSAGES, strict=True).fallback)  # Served stale while it refreshes.
        import time

        deadline = time.monotonic() + 2
        while sum(r.url.path.endswith(f"/versions/{VERSION}") for r in seen) < reads + 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(sum(r.url.path.endswith(f"/versions/{VERSION}") for r in seen), reads + 1)


class FailOpenTests(unittest.TestCase):
    def check_falls_back(self, handler: Callable[[httpx.Request], httpx.Response], reason: str, **kwargs: Any) -> None:
        grad, _ = client(handler)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", **kwargs)
        with self.assertLogs("grad.router", "WARNING") as logs:
            pick = router.select(MESSAGES)
        self.assertEqual(pick.model, "openai/gpt-5.5")
        self.assertTrue(pick.fallback)
        self.assertIn(reason, pick.fallback_reason or "")
        self.assertIn(reason, logs.output[0])
        with self.assertRaisesRegex(RouterError, reason):
            router.select(MESSAGES, strict=True)

    def test_server_errors_busy_and_unknown_candidates_fall_back(self) -> None:
        cands = {"candidates": ["openai/gpt-5-mini", "openai/gpt-5.5"]}
        self.check_falls_back(lambda r: httpx.Response(503, json={"error": {"message": "no capacity"}}), "HTTP 503", **cands)
        self.check_falls_back(lambda r: httpx.Response(429, json={"error": {"message": "busy"}}), "HTTP 429", **cands)
        self.check_falls_back(lambda r: httpx.Response(400, json={"error": {"message": "unknown candidate x"}}), "unknown candidate x", **cands)

    def test_timeouts_and_connection_errors_fall_back(self) -> None:
        def slow(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        def down(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        cands = {"candidates": ["openai/gpt-5-mini", "openai/gpt-5.5"]}
        self.check_falls_back(slow, "timed out", **cands)
        self.check_falls_back(down, "ConnectError", **cands)

    def test_invalid_answers_fall_back(self) -> None:
        cands = {"candidates": ["openai/gpt-5-mini", "openai/gpt-5.5"]}
        self.check_falls_back(lambda r: answer("openai/gpt-9", {"openai/gpt-9": 0.5}), "not offered", **cands)
        self.check_falls_back(lambda r: httpx.Response(200, text="<html>"), "invalid JSON", **cands)
        self.check_falls_back(lambda r: httpx.Response(200, json={"answers": {}}), "missing", **cands)

    def test_self_hosted_and_missing_router_fall_back(self) -> None:
        self.check_falls_back(
            lambda r: httpx.Response(200, json={"workspace_id": WS, "deployment_mode": "self-hosted"}),
            "Gradiated Cloud only",
        )
        self.check_falls_back(
            lambda r: httpx.Response(404, json={"error": {"message": "not found"}}),
            "Gradiated Cloud only",
            candidates=["openai/gpt-5-mini", "openai/gpt-5.5"],
        )

    def test_metadata_failure_falls_back(self) -> None:
        self.check_falls_back(lambda r: httpx.Response(500, json={"error": {"message": "boom"}}), "HTTP 500")

    def test_select_never_retries(self) -> None:
        grad, seen = client(lambda r: httpx.Response(503), systemone_only=True)
        grad.router("acme/support-router", fallback="m", candidates=["m", "n"]).select(MESSAGES)
        self.assertEqual(len(seen), 1)

    def test_invalid_arguments_raise(self) -> None:
        grad, _ = client(cloud)
        with self.assertRaises(ValueError):
            grad.router("acme/support-router", fallback="")
        router = grad.router("acme/support-router", fallback="m")
        with self.assertRaises(ValueError):
            router.select([])
        with self.assertRaises(ValueError):
            router.select(MESSAGES, candidates=["a", "a"])
        with self.assertRaises(ValueError):
            router.select(MESSAGES, timeout=0)


class CallFallbackTests(unittest.TestCase):
    def test_a_failure_falls_back_to_a_model_the_call_allows(self) -> None:
        grad, _ = client(lambda r: httpx.Response(503, json={"error": {"message": "down"}}))
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5", "anthropic/claude"])
        with self.assertLogs("grad.router", "WARNING"):
            # OpenAI is down: the call excludes the router's fallback, so it falls back inside its own candidates.
            self.assertEqual(router.select(MESSAGES, candidates=["anthropic/claude"]).model, "anthropic/claude")
            self.assertEqual(router.select(MESSAGES, candidates=["openai/gpt-5-mini", "anthropic/claude"], fallback="anthropic/claude").model, "anthropic/claude")
            self.assertEqual(router.select(MESSAGES, candidates=["openai/gpt-5.5", "anthropic/claude"]).model, "openai/gpt-5.5")
            self.assertEqual(router.select(MESSAGES, fallback="anthropic/claude").model, "anthropic/claude")
        with self.assertRaises(ValueError):
            router.select(MESSAGES, candidates=["anthropic/claude"], fallback="openai/gpt-5.5")


class DeadlineTests(unittest.TestCase):
    """Metadata loads under its own budget; select's timeout is a hard deadline."""

    def slow(self, metadata: float = 0.0, systemone: float = 0.0) -> Callable[[httpx.Request], httpx.Response]:
        import time

        def handler(request: httpx.Request) -> httpx.Response:
            time.sleep(systemone if request.url.path == "/v1/systemone" else metadata)
            return cloud(request)

        return handler

    def test_slow_metadata_does_not_make_every_call_fall_back(self) -> None:
        grad, _ = client(self.slow(metadata=0.11))
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", timeout=0.3)
        with self.assertLogs("grad.router", "WARNING"):
            picks = [router.select(MESSAGES) for _ in range(4)]
        # Three sequential metadata reads (0.33 s) outlast the first call only; the load goes on.
        self.assertTrue(picks[0].fallback)
        self.assertFalse(picks[-1].fallback, [p.fallback for p in picks])

    def test_the_timeout_is_a_hard_deadline(self) -> None:
        import time

        grad, _ = client(self.slow(systemone=1.0))
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"])
        started = time.monotonic()
        with self.assertLogs("grad.router", "WARNING") as logs:
            self.assertTrue(router.select(MESSAGES, timeout=0.3).fallback)
        self.assertLess(time.monotonic() - started, 0.45)
        self.assertIn("timed out", logs.output[0])

    def test_concurrent_callers_wait_only_until_their_own_deadline(self) -> None:
        import threading
        import time

        grad, seen = client(self.slow(metadata=2.0))
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5")
        elapsed: list[float] = []

        def call() -> None:
            started = time.monotonic()
            router.select(MESSAGES, timeout=0.3)
            elapsed.append(time.monotonic() - started)

        with self.assertLogs("grad.router", "WARNING"):
            threads = [threading.Thread(target=call) for _ in range(4)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertLess(max(elapsed), 0.45)
        self.assertEqual(sum(r.url.path == "/v1/whoami" for r in seen), 1, "one metadata load in flight")

    def test_requests_pin_the_version_whose_candidates_are_offered(self) -> None:
        grad, seen = client(cloud)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5")
        pick = router.select(MESSAGES)
        self.assertEqual(json.loads(seen[-1].content)["model"], "acme/support-router/2026-12-03-1")
        self.assertEqual(pick.router_version, "acme/support-router/2026-12-03-1")
        # With candidates on the handle there is no metadata read: one round trip, the name as given.
        grad, seen = client(cloud, systemone_only=True)
        grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"]).select(MESSAGES)
        self.assertEqual([r.url.path for r in seen], ["/v1/systemone"])
        self.assertEqual(json.loads(seen[0].content)["model"], "acme/support-router")

    def test_stale_metadata_serves_while_a_background_refresh_runs(self) -> None:
        import time

        import grad.routing as routing

        grad, seen = client(cloud)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5")
        router.select(MESSAGES)
        router._info_at -= routing.INFO_TTL + 1
        self.assertFalse(router.select(MESSAGES).fallback)
        versions = lambda: sum(r.url.path.endswith(f"/versions/{VERSION}") for r in seen)  # noqa: E731
        deadline = time.monotonic() + 2
        while versions() < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(versions(), 2)
        # The workspace and organization are read once per client.
        self.assertEqual(sum(r.url.path == "/v1/whoami" for r in seen), 1)


class TypedRouterTests(unittest.TestCase):
    def wait_for_contract(self, router: Any) -> None:
        import time

        deadline = time.monotonic() + 2
        while router._info is None and time.monotonic() < deadline:
            time.sleep(0.01)

    def test_literal_and_enum_candidates_type_the_pick(self) -> None:
        import enum
        from typing import Literal

        Models = Literal["openai/gpt-5-mini", "openai/gpt-5.5"]
        grad, seen = client(cloud, systemone_only=True)
        pick = grad.router("acme/support-router", candidates=Models).select(MESSAGES)
        self.assertEqual((pick.model, pick.id, pick.version), ("openai/gpt-5-mini", GENERATION, "2026-12-03-1"))
        self.assertEqual(json.loads(seen[0].content)["questions"]["model"]["criteria"], ["openai/gpt-5-mini", "openai/gpt-5.5"])

        class Model(str, enum.Enum):
            MINI = "openai/gpt-5-mini"
            FULL = "openai/gpt-5.5"

        grad, _ = client(cloud, systemone_only=True)
        router = grad.router("acme/support-router", candidates=Model, fallback=Model.FULL)
        self.assertIs(router.select(MESSAGES).model, Model.MINI)
        self.assertIs(router.select(MESSAGES, candidates=[Model.MINI]).model, Model.MINI)
        with self.assertRaises(ValueError):
            router.select(MESSAGES, candidates=["anthropic/claude"])
        with self.assertRaises(ValueError):
            grad.router("acme/support-router", candidates=Model, fallback="anthropic/claude")
        with self.assertRaises(ValueError):
            grad.router("acme/support-router", candidates="openai/gpt-5.5")
        with self.assertRaises(ValueError):
            grad.router("acme/support-router", candidates=3)
        grad, _ = client(lambda r: httpx.Response(503, json={"error": {"message": "down"}}), systemone_only=True)
        with self.assertLogs("grad.router", "WARNING"):
            self.assertIs(grad.router("acme/support-router", candidates=Model, fallback=Model.FULL).select(MESSAGES).fallback and Model.FULL, Model.FULL)

    def test_a_bare_name_resolves_the_organization(self) -> None:
        grad, seen = client(cloud)
        pick = grad.router("support-router").select(MESSAGES, timeout=2)
        self.assertFalse(pick.fallback)
        self.assertEqual(json.loads(seen[-1].content)["model"], "acme/support-router/2026-12-03-1")
        grad, seen = client(cloud)
        grad.router("support-router@v9", candidates=["openai/gpt-5.5"]).select(MESSAGES, timeout=2)
        self.assertIn(f"/api/v1/workspaces/{WS}/models/support-router/versions/v9", [r.url.path for r in seen])
        grad, seen = client(cloud, systemone_only=True)
        grad.router("acme/support-router@v9", candidates=["openai/gpt-5.5"]).select(MESSAGES)
        self.assertEqual(json.loads(seen[0].content)["model"], "acme/support-router/v9")

    def test_drift_fails_open_and_strict_raises(self) -> None:
        from grad import ContractMismatch

        grad, seen = client(cloud, systemone_only=True)
        router = grad.router("acme/support-router", candidates=["openai/gpt-5.5", "anthropic/claude"], fallback="openai/gpt-5.5")
        router.select(MESSAGES)  # starts the background contract load
        self.wait_for_contract(router)
        with self.assertLogs("grad.router", "WARNING") as logs:
            pick = router.select(MESSAGES)
        self.assertTrue(pick.fallback)
        self.assertIn("'anthropic/claude' is not a candidate the deployed router was trained on", logs.output[0])
        with self.assertRaises(ContractMismatch):
            router.select(MESSAGES, strict=True)
        check = router.check()
        self.assertFalse(check.ok)
        self.assertIn("'openai/gpt-5-mini' is a trained candidate your candidates leave out (never offered)", check.warnings)

    def test_without_a_fallback_the_trained_one_is_used(self) -> None:
        def down(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": {"message": "down"}}) if request.url.path == "/v1/systemone" else cloud(request)

        grad, _ = client(down)
        router = grad.router("acme/support-router")
        with self.assertLogs("grad.router", "WARNING"):
            self.assertEqual(router.select(MESSAGES, timeout=2).model, "openai/gpt-5.5")
        grad, _ = client(lambda r: httpx.Response(500, json={"error": {"message": "boom"}}))
        with self.assertRaisesRegex(RouterError, "pass fallback="):
            grad.router("acme/support-router").select(MESSAGES)
        grad, _ = client(lambda r: httpx.Response(500, json={"error": {"message": "boom"}}), systemone_only=True)
        with self.assertLogs("grad.router", "WARNING"):
            self.assertEqual(grad.router("acme/support-router", candidates=["openai/gpt-5.5", "b"]).select(MESSAGES).model, "openai/gpt-5.5")

    def test_grad_check_compares_candidates(self) -> None:
        import grad as g
        from typing import Literal

        sdk, _ = client(cloud)
        self.assertTrue(g.check(Literal["openai/gpt-5-mini", "openai/gpt-5.5"], "support-router", client=sdk).ok)
        self.assertFalse(g.check(["x"], "support-router", client=sdk).ok)


class NoFallbackYetTests(unittest.TestCase):
    """Review finding 7: without a known fallback, the first metadata load gets its own budget."""

    def test_a_cold_start_waits_for_metadata_instead_of_raising(self) -> None:
        import time

        def slow_metadata(request: httpx.Request) -> httpx.Response:
            if request.url.path != "/v1/systemone":
                time.sleep(0.12)
            return cloud(request)

        grad, _ = client(slow_metadata)
        pick = grad.router("support-router").select(MESSAGES, timeout=0.3)  # metadata takes ~0.6 s in all
        self.assertFalse(pick.fallback)

    def test_typed_candidates_fall_back_to_the_trained_fallback(self) -> None:
        def down(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": {"message": "down"}}) if request.url.path == "/v1/systemone" else cloud(request)

        grad, _ = client(down)
        router = grad.router("acme/support-router", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"])
        with self.assertLogs("grad.router", "WARNING"):
            self.assertEqual(router.select(MESSAGES).model, "openai/gpt-5.5")



class MetadataBackoffTests(unittest.TestCase):
    """Re-check item 5: a failed metadata load isn't retried by every call for INFO_FAILURE_BACKOFF."""

    def test_a_failed_load_falls_back_at_once_until_the_backoff_passes(self) -> None:
        import time
        from unittest import mock

        from grad import routing

        down = [True]

        def metadata_down(request: httpx.Request) -> httpx.Response:
            if down[0] and request.url.path != "/v1/systemone":
                time.sleep(0.05)
                return httpx.Response(503, json={"error": {"message": "down"}})
            return cloud(request)

        grad, seen = client(metadata_down)
        router = grad.router("support-router", fallback="openai/gpt-5.5")
        with self.assertLogs("grad.router", "WARNING"):
            self.assertTrue(router.select(MESSAGES, timeout=1).fallback)
        loads = sum(r.url.path != "/v1/systemone" for r in seen)
        started = time.monotonic()
        with self.assertLogs("grad.router", "WARNING"):
            for _ in range(5):
                self.assertTrue(router.select(MESSAGES, timeout=1).fallback)
        self.assertLess(time.monotonic() - started, 0.05)  # No waiting on another load.
        self.assertEqual(sum(r.url.path != "/v1/systemone" for r in seen), loads)
        # No fallback known: a cold handle doesn't wait 5 s per call either.
        cold = grad.router("support-router")
        with self.assertRaises(routing.RouterError):
            cold.select(MESSAGES)
        started = time.monotonic()
        with self.assertRaises(routing.RouterError):
            cold.select(MESSAGES)
        self.assertLess(time.monotonic() - started, 0.05)
        # After the backoff the next call loads again, and success clears it.
        down[0] = False
        with mock.patch.object(routing, "INFO_FAILURE_BACKOFF", 0.0):
            self.assertFalse(router.select(MESSAGES, timeout=1).fallback)
        self.assertIsNone(router._failed)


class WarmConnectionTests(unittest.TestCase):
    """Prod 2026-12-04: from ~93 ms away, one select past the 300 ms deadline made every later one
    time out, because the timeout closed the connection and a new TLS handshake doesn't fit."""

    def test_one_slow_select_does_not_make_the_next_ones_time_out(self) -> None:
        import http.server
        import threading
        import time

        state = {"connections": 0, "selects": 0}

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                self.first = True

            def _answer(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                request = httpx.Request(self.command, f"https://api.test{self.path}", content=body)
                delay = 0.4 if self.first else 0.0  # A new connection costs a far-away handshake.
                self.first = False
                if request.url.path == "/v1/systemone":
                    state["selects"] += 1
                    if state["selects"] == 2:
                        delay = 0.4  # One slow answer on a warm connection.
                time.sleep(delay)
                resp = cloud(request)
                resp.read()
                self.send_response(resp.status_code)
                for name in ("content-type", "x-gradiated-generation-id"):
                    if name in resp.headers:
                        self.send_header(name, resp.headers[name])
                self.send_header("Content-Length", str(len(resp.content)))
                self.end_headers()
                self.wfile.write(resp.content)

            do_GET = do_POST = _answer

            def log_message(self, *args: Any) -> None:
                pass

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True

            def process_request(self, request: Any, client_address: Any) -> None:
                state["connections"] += 1
                super().process_request(request, client_address)

        server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        grad = Grad(api_key="grad_test", base_url=f"http://127.0.0.1:{server.server_port}", _env={})
        self.addCleanup(grad.close)
        router = grad.router("acme/support-router", fallback="openai/gpt-5.5")
        router.info()  # Opens the connection (the slow first request) and caches the candidates.
        results = []
        for _ in range(5):
            try:
                results.append(router.select(MESSAGES, strict=True, timeout=0.3).model)
            except RouterError:
                results.append("timeout")
            time.sleep(0.2)  # Long enough for the slow call to finish in the background.
        self.assertEqual(results, ["openai/gpt-5-mini", "timeout", "openai/gpt-5-mini", "openai/gpt-5-mini", "openai/gpt-5-mini"])
        self.assertEqual(state["connections"], 1)


class DefaultsTests(unittest.TestCase):
    def test_the_default_timeout_is_3_seconds(self) -> None:
        grad, _ = client(cloud)
        self.assertEqual(grad.router("acme/support-router").timeout, 3.0)

    def test_idle_connections_to_cloud_stay_pooled_longer(self) -> None:
        from grad._transport import idle_keepalive

        self.assertEqual(idle_keepalive("https://api.gradiated.com"), 235.0)
        self.assertEqual(idle_keepalive("https://grad.example.com"), 4.0)
        self.assertEqual(idle_keepalive("http://127.0.0.1:8787"), 4.0)


if __name__ == "__main__":
    unittest.main()
