"""OAuth 2.1 profile resolution, transparent refresh, atomic 0600 write-back, and 401 retry-once."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import threading
import time
import unittest
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

import _fakes  # noqa: F401
import grad
from grad._config import format_rfc3339, oauth_needs_refresh, parse_rfc3339, resolve_config
from grad._transport import Clock


class _ScriptedOAuthTransport(httpx.BaseTransport):
    """Thread-safe httpx transport that handles API + OAuth token endpoint calls."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self._lock = threading.Lock()
        self.requests: list[tuple[str, str, dict[str, str], bytes]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        headers = {k.lower(): v for k, v in request.headers.items()}
        with self._lock:
            self.requests.append((request.method, str(request.url), headers, body))
        return self._handler(request, headers, body)


class OAuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg_path = self.root / "xdg" / "gradiated" / "config.json"
        self.cfg_path.parent.mkdir(parents=True)
        self.env = {"XDG_CONFIG_HOME": str(self.root / "xdg"), "HOME": str(self.root)}

    def write_cfg(self, data: dict[str, Any]) -> None:
        self.cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if os.name == "posix":
            os.chmod(self.cfg_path, 0o600)

    def _oauth_profile(
        self,
        *,
        access_token: str | None = "at_initial",
        refresh_token: str | None = "rt_initial",
        expires_at: str | None = "2099-01-01T00:00:00Z",
        base_url: str = "https://api.test",
        token_endpoint: str = "https://auth.test/oauth/token",
        client_id: str = "grad-cli",
        resource: str | None = "https://api.test",
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "base_url": base_url,
            "token_endpoint": token_endpoint,
            "revocation_endpoint": "https://auth.test/oauth/revoke",
            "oauth_client_id": client_id,
            "oauth_scope": "training offline_access",
            "trainer_key": "keep_me",
        }
        if access_token is not None:
            entry["access_token"] = access_token
        if refresh_token is not None:
            entry["refresh_token"] = refresh_token
        if expires_at is not None:
            entry["expires_at"] = expires_at
        if resource is not None:
            entry["oauth_resource"] = resource
        return entry

    def test_oauth_precedence_and_base_url_binding(self) -> None:
        self.write_cfg(
            {
                "version": 1,
                "profiles": {
                    "cloud": self._oauth_profile(access_token="eyJ_secret_access", refresh_token="rt_secret_refresh"),
                },
            }
        )
        cfg = resolve_config(profile="cloud", env=self.env)
        self.assertEqual(cfg.api_key, "eyJ_secret_access")
        self.assertIsNotNone(cfg.oauth)
        assert cfg.oauth is not None
        self.assertNotIn("eyJ_secret_access", repr(cfg.oauth))
        self.assertNotIn("rt_secret_refresh", repr(cfg.oauth))

        # Bound to profile base_url: never sent to another host.
        with self.assertRaises(grad.GradConfigError) as ctx:
            resolve_config(profile="cloud", base_url="https://other.example", env=self.env)
        self.assertIn("belongs to https://api.test", str(ctx.exception))

        # GRAD_API_KEY beats OAuth profile token even with explicit profile.
        cfg_alt = resolve_config(profile="cloud", env={**self.env, "GRAD_API_KEY": "grad_alt_env"})
        self.assertEqual(cfg_alt.api_key, "grad_alt_env")
        self.assertEqual(cfg_alt.sources["api_key"], "env:GRAD_API_KEY")
        self.assertIsNone(cfg_alt.oauth)

        # GRADIATED_API_KEY beats GRAD_API_KEY and OAuth.
        cfg_pri = resolve_config(
            profile="cloud",
            env={**self.env, "GRAD_API_KEY": "grad_alt_env", "GRADIATED_API_KEY": "grad_primary_env"},
        )
        self.assertEqual(cfg_pri.api_key, "grad_primary_env")
        self.assertEqual(cfg_pri.sources["api_key"], "env:GRADIATED_API_KEY")
        self.assertIsNone(cfg_pri.oauth)

        # Explicit api_key beats everything.
        cfg_arg = resolve_config(
            profile="cloud",
            api_key="grad_explicit",
            env={**self.env, "GRADIATED_API_KEY": "grad_primary_env"},
        )
        self.assertEqual(cfg_arg.api_key, "grad_explicit")
        self.assertEqual(cfg_arg.sources["api_key"], "argument")
        self.assertIsNone(cfg_arg.oauth)

    def test_oauth_initial_bearer_auth_without_refresh(self) -> None:
        now = 1_700_000_000.0
        self.write_cfg({"profiles": {"default": self._oauth_profile(expires_at=format_rfc3339(now + 3600))}})

        def handler(req: httpx.Request, headers: dict[str, str], _body: bytes) -> httpx.Response:
            self.assertEqual(str(req.url), "https://api.test/v1/base-models")
            self.assertEqual(headers.get("authorization"), "Bearer at_initial")
            return httpx.Response(200, json={"data": []})

        transport = _ScriptedOAuthTransport(handler)
        client = grad.Grad(
            _env=self.env,
            _http_transport=transport,
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        self.assertEqual(client.models.list(), [])
        self.assertEqual(len(transport.requests), 1)
        client.close()

    def test_pre_expiry_refresh_persists_rotated_token_atomically_0600(self) -> None:
        now = 1_700_000_000.0
        # Expires in 30s (within 60s leeway -> must refresh before API call).
        self.write_cfg(
            {
                "version": 1,
                "profiles": {
                    "default": self._oauth_profile(expires_at=format_rfc3339(now + 30)),
                    "other": {"base_url": "https://other.test", "api_key": "grad_keep_other"},
                },
            }
        )
        seen_form: dict[str, list[str]] = {}

        def handler(req: httpx.Request, headers: dict[str, str], body: bytes) -> httpx.Response:
            if str(req.url) == "https://auth.test/oauth/token":
                self.assertIsNone(headers.get("authorization"))
                seen_form.update(urllib.parse.parse_qs(body.decode("utf-8")))
                return httpx.Response(
                    200,
                    json={
                        "access_token": "at_refreshed",
                        "refresh_token": "rt_rotated",
                        "expires_in": 3600,
                        "scope": "training offline_access read",
                    },
                )
            self.assertEqual(headers.get("authorization"), "Bearer at_refreshed")
            return httpx.Response(200, json={"data": []})

        transport = _ScriptedOAuthTransport(handler)
        client = grad.Grad(
            _env=self.env,
            _http_transport=transport,
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        self.assertEqual(client.models.list(), [])
        client.close()

        self.assertEqual(seen_form["grant_type"], ["refresh_token"])
        self.assertEqual(seen_form["refresh_token"], ["rt_initial"])
        self.assertEqual(seen_form["client_id"], ["grad-cli"])
        self.assertEqual(seen_form["resource"], ["https://api.test"])

        # Verify atomic persistence with 0600 mode and unrelated fields preserved.
        if os.name == "posix":
            mode = stat.S_IMODE(self.cfg_path.stat().st_mode)
            self.assertEqual(mode, 0o600)
        saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["version"], 1)
        self.assertEqual(saved["profiles"]["other"]["api_key"], "grad_keep_other")
        prof = saved["profiles"]["default"]
        self.assertEqual(prof["trainer_key"], "keep_me")
        self.assertEqual(prof["access_token"], "at_refreshed")
        self.assertEqual(prof["refresh_token"], "rt_rotated")
        self.assertEqual(prof["oauth_scope"], "training offline_access read")
        self.assertEqual(prof["expires_at"], format_rfc3339(now + 3600))

    def test_401_retries_once_after_refresh_and_stops_on_second_401(self) -> None:
        now = 1_700_000_000.0
        self.write_cfg({"profiles": {"default": self._oauth_profile(expires_at=format_rfc3339(now + 3600))}})
        api_calls = 0
        refresh_calls = 0

        def handler(req: httpx.Request, headers: dict[str, str], _body: bytes) -> httpx.Response:
            nonlocal api_calls, refresh_calls
            if str(req.url) == "https://auth.test/oauth/token":
                refresh_calls += 1
                return httpx.Response(200, json={"access_token": f"at_v{refresh_calls + 1}", "expires_in": 3600})
            api_calls += 1
            if headers.get("authorization") == "Bearer at_initial":
                return httpx.Response(401, json={"code": "unauthorized", "detail": "token expired"})
            self.assertEqual(headers.get("authorization"), "Bearer at_v2")
            return httpx.Response(200, json={"data": []})

        transport = _ScriptedOAuthTransport(handler)
        client = grad.Grad(
            _env=self.env,
            _http_transport=transport,
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        self.assertEqual(client.models.list(), [])
        self.assertEqual((api_calls, refresh_calls), (2, 1))
        client.close()

        # When the retried request ALSO returns 401, do NOT refresh a second time.
        self.write_cfg({"profiles": {"default": self._oauth_profile(expires_at=format_rfc3339(now + 3600))}})
        refresh_calls_2 = 0
        api_calls_2 = 0

        def always_401(req: httpx.Request, _headers: dict[str, str], _body: bytes) -> httpx.Response:
            nonlocal api_calls_2, refresh_calls_2
            if str(req.url) == "https://auth.test/oauth/token":
                refresh_calls_2 += 1
                return httpx.Response(200, json={"access_token": "at_still_bad", "expires_in": 3600})
            api_calls_2 += 1
            return httpx.Response(401, json={"code": "unauthorized", "detail": "revoked"})

        client2 = grad.Grad(
            _env=self.env,
            _http_transport=_ScriptedOAuthTransport(always_401),
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        with self.assertRaises(grad.AuthenticationError):
            client2.models.list()
        self.assertEqual((api_calls_2, refresh_calls_2), (2, 1))
        client2.close()

    def test_concurrent_refresh_is_deduplicated(self) -> None:
        now = 1_700_000_000.0
        self.write_cfg({"profiles": {"default": self._oauth_profile(expires_at=format_rfc3339(now - 10))}})
        refresh_count = 0
        refresh_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def handler(req: httpx.Request, headers: dict[str, str], _body: bytes) -> httpx.Response:
            nonlocal refresh_count
            if str(req.url) == "https://auth.test/oauth/token":
                with refresh_lock:
                    refresh_count += 1
                time.sleep(0.05)
                return httpx.Response(200, json={"access_token": "at_single_flight", "refresh_token": "rt_single", "expires_in": 3600})
            self.assertEqual(headers.get("authorization"), "Bearer at_single_flight")
            return httpx.Response(200, json={"data": []})

        client = grad.Grad(
            _env=self.env,
            _http_transport=_ScriptedOAuthTransport(handler),
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                barrier.wait(timeout=5)
                self.assertEqual(client.models.list(), [])
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        client.close()
        self.assertEqual(errors, [])
        self.assertEqual(refresh_count, 1)

    def test_oauth_refresh_rejection_raises_authentication_error(self) -> None:
        now = 1_700_000_000.0
        self.write_cfg({"profiles": {"default": self._oauth_profile(expires_at=format_rfc3339(now - 5))}})

        def handler(req: httpx.Request, _headers: dict[str, str], _body: bytes) -> httpx.Response:
            self.assertEqual(str(req.url), "https://auth.test/oauth/token")
            return httpx.Response(400, json={"error": "invalid_grant", "error_description": "refresh token revoked"})

        client = grad.Grad(
            _env=self.env,
            _http_transport=_ScriptedOAuthTransport(handler),
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        with self.assertRaises(grad.AuthenticationError) as ctx:
            client.models.list()
        self.assertEqual(ctx.exception.code, "invalid_grant")
        self.assertIn("grad login", str(ctx.exception))
        client.close()

        # Invalid JSON from token endpoint -> InvalidResponseError.
        client_bad_json = grad.Grad(
            _env=self.env,
            _http_transport=_ScriptedOAuthTransport(lambda _r, _h, _b: httpx.Response(200, content=b"{bad")),
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        with self.assertRaises(grad.InvalidResponseError):
            client_bad_json.models.list()
        client_bad_json.close()

        # Empty access_token from token endpoint -> AuthenticationError.
        client_empty = grad.Grad(
            _env=self.env,
            _http_transport=_ScriptedOAuthTransport(lambda _r, _h, _b: httpx.Response(200, json={"access_token": "   "})),
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        with self.assertRaises(grad.AuthenticationError):
            client_empty.models.list()
        client_empty.close()

        # Transport error contacting token endpoint -> APIConnectionError.
        def raise_conn(_r: httpx.Request, _h: dict[str, str], _b: bytes) -> httpx.Response:
            raise httpx.ConnectError("refused")

        client_conn = grad.Grad(
            _env=self.env,
            _http_transport=_ScriptedOAuthTransport(raise_conn),
            _clock=Clock(monotonic=lambda: now, sleep=lambda _: None, random=lambda: 0.5, wall_time=lambda: now),
        )
        with self.assertRaises(grad.APIConnectionError):
            client_conn.models.list()
        client_conn.close()

    def test_timestamp_helpers(self) -> None:
        self.assertIsNone(parse_rfc3339(None))
        self.assertIsNone(parse_rfc3339("not-a-date"))
        self.assertIsNone(parse_rfc3339("2026-01-01T00:00:00"))
        self.assertTrue(oauth_needs_refresh(None, "2099-01-01T00:00:00Z", now=1_700_000_000.0))
        self.assertTrue(oauth_needs_refresh("tok", None, now=1_700_000_000.0))
        self.assertTrue(oauth_needs_refresh("tok", format_rfc3339(1_700_000_060.0), now=1_700_000_000.0))
        self.assertFalse(oauth_needs_refresh("tok", format_rfc3339(1_700_000_061.0), now=1_700_000_000.0))


if __name__ == "__main__":
    unittest.main()
