"""Exercise the same CLI credential protocol as the Go, Node and Rust clients."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

import grad


@unittest.skipUnless(os.name == "posix", "uses the shared shell fixture")
class CliLoginTests(unittest.TestCase):
    def test_expiry_retry_cache_and_key_precedence(self):
        fake_cli = Path(__file__).resolve().parents[3] / "spec/fixtures/auth/cli"
        url = "https://training.example"
        seen = []

        def send(req):
            auth = req.headers.get("authorization")
            seen.append(auth)
            return httpx.Response(
                401 if auth == "Bearer grada_rejected" else 200, json={"data": []}
            )

        with (
            tempfile.TemporaryDirectory() as home,
            patch.dict(
                os.environ,
                {
                    "PATH": f"{fake_cli}:{os.defpath}",
                    "TEST_GRAD_URL": url,
                    "XDG_CONFIG_HOME": home,
                },
                clear=True,
            ),
        ):
            path = Path(home) / "gradiated/config.json"
            path.parent.mkdir()
            profile = {"base_url": url, "oauth_session_id": "fixture-session"}
            path.write_text(
                json.dumps({"default_profile": "work", "profiles": {"work": profile}})
            )
            transport = httpx.MockTransport(send)
            with grad.Grad(_http_transport=transport, max_retries=0) as client:
                for _ in range(3):
                    self.assertEqual(client.models.list(), [])
            # The helper now exits with an error. Never send an anonymous request.
            with grad.Grad(_http_transport=transport) as client:
                with self.assertRaisesRegex(grad.GradConfigError, "GRADIATED_API_KEY"):
                    client.models.list()
            with grad.Grad(api_key="grad_key", _http_transport=transport) as client:
                client.models.list()
            with self.assertRaises(grad.GradConfigError):
                grad.Grad(base_url="https://another.example")
            self.assertEqual(
                seen,
                [
                    "Bearer grada_short",
                    "Bearer grada_rejected",
                    "Bearer grada_current",
                    "Bearer grada_current",
                    "Bearer grad_key",
                ],
            )
