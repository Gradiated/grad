"""Configuration precedence: explicit args > environment > grad login config file > defaults."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import _fakes  # noqa: F401  (puts the SDK on sys.path)

import grad
from _fakes import FakeClock, FakeSender, problem
from grad._config import DEFAULT_BASE_URL, default_config_path, is_loopback, missing_key_message, normalize_base_url, resolve_config

# What `grad login` saves for the CLI: an OAuth session, no API key.
OAUTH_ONLY = {
    "access_token": "eyJ_secret_access_token",
    "refresh_token": "rt_secret_refresh_token",
    "expires_at": "2099-01-01T00:00:00Z",
    "token_endpoint": "https://auth.example/oauth/token",
    "oauth_client_id": "grad-cli",
    "oauth_scope": "training offline_access",
}


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.cfg = self.home / "xdg" / "gradiated" / "config.json"
        self.cfg.parent.mkdir(parents=True)
        self.env = {"XDG_CONFIG_HOME": str(self.home / "xdg"), "HOME": str(self.home)}

    def write(self, data: object) -> None:
        self.cfg.write_text(json.dumps(data))
        os.chmod(self.cfg, 0o600)

    def test_default_path(self) -> None:
        self.assertEqual(default_config_path(self.env), self.cfg)
        self.assertEqual(default_config_path({"HOME": "/h"}), Path("/h/.config/gradiated/config.json"))
        # Relative XDG_CONFIG_HOME is ignored per XDG spec
        self.assertEqual(default_config_path({"XDG_CONFIG_HOME": "rel/path", "HOME": "/h"}), Path("/h/.config/gradiated/config.json"))

    def test_defaults_require_a_key_for_cloud(self) -> None:
        with self.assertRaises(grad.GradConfigError) as ctx:
            resolve_config(env=self.env)
        text = str(ctx.exception)
        self.assertIn("GRADIATED_API_KEY", text)
        self.assertIn("api_key=", text)
        self.assertIn("grad login", text)
        self.assertIn(DEFAULT_BASE_URL, text)

    def test_loopback_and_explicit_empty_key_need_no_key(self) -> None:
        self.assertIsNone(resolve_config(base_url="http://localhost:18787", env=self.env).api_key)
        self.assertIsNone(resolve_config(base_url="http://127.0.0.1:18787", env=self.env).api_key)
        self.assertIsNone(resolve_config(base_url="http://[::1]:18787", env=self.env).api_key)
        self.assertIsNone(resolve_config(api_key="", env=self.env).api_key)
        self.assertTrue(is_loopback("http://app.localhost"))
        self.assertFalse(is_loopback("http://grad.internal"))

    def test_env_vars(self) -> None:
        env = {**self.env, "GRADIATED_API_KEY": "grad_env", "GRADIATED_BASE_URL": "https://grad.internal/"}
        cfg = resolve_config(env=env)
        self.assertEqual((cfg.base_url, cfg.api_key), ("https://grad.internal", "grad_env"))
        self.assertEqual(cfg.sources, {"base_url": "env:GRADIATED_BASE_URL", "api_key": "env:GRADIATED_API_KEY"})

    def test_explicit_beats_env_beats_file(self) -> None:
        self.write({"profiles": {"default": {"base_url": "https://file.example", "api_key": "grad_file"}}})
        cfg = resolve_config(env=self.env)
        self.assertEqual((cfg.base_url, cfg.api_key), ("https://file.example", "grad_file"))
        self.assertTrue(cfg.sources["api_key"].startswith("config:"))
        env = {**self.env, "GRADIATED_API_KEY": "grad_env"}
        cfg = resolve_config(env=env)
        self.assertEqual((cfg.base_url, cfg.api_key), ("https://file.example", "grad_env"))
        cfg = resolve_config(api_key="grad_arg", base_url="http://localhost:9", env=env)
        self.assertEqual((cfg.base_url, cfg.api_key), ("http://localhost:9", "grad_arg"))

    def test_profiles(self) -> None:
        self.write({"profiles": {"default": {"api_key": "a"}, "staging": {"base_url": "https://staging.example", "api_key": "b"}}})
        cfg = resolve_config(profile="staging", env=self.env)
        self.assertEqual((cfg.base_url, cfg.api_key, cfg.profile), ("https://staging.example", "b", "staging"))
        with self.assertRaises(grad.GradConfigError) as ctx:
            resolve_config(profile="prod", env=self.env)
        self.assertIn("default, staging", str(ctx.exception))
        os.remove(self.cfg)
        with self.assertRaises(grad.GradConfigError):
            resolve_config(profile="staging", env=self.env)

    def test_gradiated_profile_env_selects_a_profile(self) -> None:
        self.write({"profiles": {"default": {"api_key": "a"}, "local": {"base_url": "http://127.0.0.1:18787", "api_key": "grad_local"}}})
        env = {**self.env, "GRADIATED_PROFILE": "local", "GRADIATED_API_KEY": "grad_env", "GRADIATED_BASE_URL": "https://env.example"}
        cfg = resolve_config(env=env)
        # A profile selected by name wins over the environment variables.
        self.assertEqual((cfg.base_url, cfg.api_key, cfg.profile), ("http://127.0.0.1:18787", "grad_local", "local"))
        # Arguments still win over the selected profile.
        self.assertEqual(resolve_config(api_key="grad_arg", env=env).api_key, "grad_arg")
        with self.assertRaises(grad.GradConfigError) as ctx:
            resolve_config(env={**self.env, "GRADIATED_PROFILE": "nope"})
        self.assertIn("nope", str(ctx.exception))

    def test_profile_key_only_goes_to_its_server(self) -> None:
        self.write({"profiles": {"default": {"base_url": "https://cloud.example", "api_key": "grad_saved"}}})
        cfg = resolve_config(env={**self.env, "GRADIATED_BASE_URL": "http://localhost:9"})
        self.assertIsNone(cfg.api_key)
        with self.assertRaises(grad.GradConfigError) as ctx:
            resolve_config(env={**self.env, "GRADIATED_BASE_URL": "https://other.example"})
        self.assertIn("belongs to https://cloud.example", str(ctx.exception))

    def test_missing_key_message_is_shared(self) -> None:
        with self.assertRaises(grad.GradConfigError) as ctx:
            resolve_config(env=self.env)
        self.assertEqual(
            str(ctx.exception),
            "No API key for https://api.gradiated.com: run grad login, pass api_key=, set GRADIATED_API_KEY, "
            "or export GRADIATED_PROFILE=local after starting the workspace with `grad --profile local ui --no-open`.",
        )

    def test_a_login_token_passed_as_an_api_key_is_refused(self) -> None:
        for token in ("grada_eyJhbGciOi.x.y", "gradr_0123456789abcdef"):
            for kwargs, env in (({"api_key": token}, self.env), ({}, {**self.env, "GRADIATED_API_KEY": token})):
                with self.subTest(token=token[:6], env="GRADIATED_API_KEY" in env), self.assertRaises(grad.GradConfigError) as ctx:
                    resolve_config(env=env, base_url="https://cloud.example", **kwargs)
                self.assertIn("not an API key", str(ctx.exception))
                self.assertNotIn(token[6:], str(ctx.exception))

    def test_oauth_only_profile_has_no_key(self) -> None:
        self.write({"profiles": {"default": {"base_url": "https://cloud.example", **OAUTH_ONLY}, "cloud": {"base_url": "https://cloud.example", **OAUTH_ONLY}}})
        for kwargs in ({}, {"profile": "cloud"}):
            with self.subTest(**kwargs), self.assertRaises(grad.GradConfigError) as ctx:
                resolve_config(env=self.env, **kwargs)
            self.assertEqual(str(ctx.exception), missing_key_message("https://cloud.example"))
            self.assertNotIn("secret", str(ctx.exception))
        # The client fails before sending anything.
        sender = FakeSender({})
        with self.assertRaises(grad.GradConfigError):
            grad.Grad(_env=self.env, _http_transport=sender, _clock=FakeClock())
        self.assertEqual(sender.sent, [])
        # No profile-ownership note either: there is no saved key to withhold.
        with self.assertRaises(grad.GradConfigError) as ctx:
            resolve_config(env={**self.env, "GRADIATED_BASE_URL": "https://other.example"})
        self.assertNotIn("belongs to", str(ctx.exception))

    def test_oauth_only_profile_never_sends_its_token(self) -> None:
        self.write({"profiles": {"local": {"base_url": "http://127.0.0.1:18787", **OAUTH_ONLY}}})
        env = {**self.env, "GRADIATED_PROFILE": "local"}
        cfg = resolve_config(env=env)
        self.assertIsNone(cfg.api_key)
        self.assertNotIn("api_key", cfg.sources)
        self.assertNotIn("secret", repr(cfg))
        sender = FakeSender({"GET /v1/base-models": {"data": []}})
        with grad.Grad(_env=env, _http_transport=sender, _clock=FakeClock()) as client:
            self.assertEqual(client.models.list(), [])
        self.assertEqual(len(sender.sent), 1)
        self.assertIsNone(sender.sent[0].header("authorization"))
        self.assertFalse(any("secret" in v for s in sender.sent for v in s.headers.values()))

    def test_api_keys_work_next_to_an_oauth_profile(self) -> None:
        self.write({"profiles": {"default": {"base_url": "https://cloud.example", **OAUTH_ONLY}}})
        cfg = resolve_config(api_key="grad_arg", env=self.env)
        self.assertEqual((cfg.base_url, cfg.api_key, cfg.sources["api_key"]), ("https://cloud.example", "grad_arg", "argument"))
        env = {**self.env, "GRADIATED_API_KEY": "grad_env"}
        cfg = resolve_config(env=env)
        self.assertEqual((cfg.base_url, cfg.api_key, cfg.sources["api_key"]), ("https://cloud.example", "grad_env", "env:GRADIATED_API_KEY"))
        cfg = resolve_config(profile="default", env={**self.env, "GRAD_API_KEY": "grad_alt"})
        self.assertEqual((cfg.api_key, cfg.sources["api_key"]), ("grad_alt", "env:GRAD_API_KEY"))
        # A profile with both an API key and an OAuth session uses the API key.
        self.write({"profiles": {"default": {"base_url": "https://cloud.example", "api_key": "grad_saved", **OAUTH_ONLY}}})
        self.assertEqual(resolve_config(env=self.env).api_key, "grad_saved")

        # The key is what goes on the wire, and a 401 is final: no refresh, no retry.
        sender = FakeSender({"GET /v1/base-models": [{"data": []}, problem(401, "unauthorized")]})
        with grad.Grad(_env=env, _http_transport=sender, _clock=FakeClock()) as client:
            self.assertEqual(client.models.list(), [])
            with self.assertRaises(grad.AuthenticationError):
                client.models.list()
        self.assertEqual([s.url for s in sender.sent], ["https://cloud.example/v1/base-models"] * 2)
        self.assertEqual({s.header("authorization") for s in sender.sent}, {"Bearer grad_env"})

    def test_trailing_v1_is_dropped(self) -> None:
        with self.assertWarns(UserWarning):
            cfg = resolve_config(base_url="http://localhost:18787/v1/", env=self.env)
        self.assertEqual(cfg.base_url, "http://localhost:18787")

    def test_malformed_files(self) -> None:
        self.cfg.write_text("{nope")
        with self.assertRaises(grad.GradConfigError):
            resolve_config(env=self.env)
        self.write([1, 2])
        with self.assertRaises(grad.GradConfigError):
            resolve_config(env=self.env)
        self.write({"profiles": {"default": "x"}})
        with self.assertRaises(grad.GradConfigError):
            resolve_config(env=self.env)
        # A broken file is not read when arguments/env cover everything.
        self.cfg.write_text("{nope")
        self.assertEqual(resolve_config(api_key="k", base_url="https://x.example", env=self.env).api_key, "k")
        directory_path = self.home / "dir.json"
        directory_path.mkdir()
        with self.assertRaises(grad.GradConfigError):
            resolve_config(config_path=directory_path, env=self.env)

    def test_config_path_override(self) -> None:
        other = self.home / "other.json"
        other.write_text(json.dumps({"profiles": {"default": {"api_key": "grad_other", "base_url": "http://localhost:1"}}}))
        os.chmod(other, 0o600)
        self.assertEqual(resolve_config(config_path=other, env=self.env).api_key, "grad_other")

    def test_empty_config_and_lax_permissions_warning(self) -> None:
        self.cfg.write_text("   \n")
        os.chmod(self.cfg, 0o600)
        cfg = resolve_config(base_url="http://localhost:18787", env=self.env)
        self.assertIsNone(cfg.api_key)
        with self.assertRaises(grad.GradConfigError):
            resolve_config(profile="missing", env=self.env)

        self.cfg.write_text(json.dumps({"profiles": {"default": {"base_url": "https://x.example", "api_key": "grad_secret_perm"}}}))
        os.chmod(self.cfg, 0o644)
        with self.assertWarns(UserWarning) as cm:
            cfg2 = resolve_config(env=self.env)
        self.assertEqual(cfg2.api_key, "grad_secret_perm")
        self.assertIn("chmod 600", str(cm.warning))

    def test_base_url_validation(self) -> None:
        self.assertEqual(normalize_base_url(" https://a.example/prefix/ "), "https://a.example/prefix")
        for bad in ("api.gradiated.com", "ftp://x", "https://u:p@x.example", "https://x.example?a=1", "https://x.example:99999", "http://"):
            with self.subTest(bad=bad), self.assertRaises(grad.GradConfigError):
                normalize_base_url(bad)

    def test_key_with_whitespace(self) -> None:
        with self.assertRaises(grad.GradConfigError):
            resolve_config(api_key="grad abc", env=self.env)
        self.assertEqual(resolve_config(api_key=" grad_x\n", env=self.env).api_key, "grad_x")

    def test_repr_masks_the_key(self) -> None:
        cfg = resolve_config(api_key="grad_supersecretvalue", env=self.env)
        self.assertNotIn("supersecret", repr(cfg))
        client = grad.Grad(api_key="grad_supersecretvalue", _env=self.env)
        self.assertNotIn("supersecret", repr(client))
        self.assertEqual(client.base_url, DEFAULT_BASE_URL)
        self.assertEqual(client.config.api_key, "grad_supersecretvalue")
        client.close()
        short = resolve_config(api_key="k", env=self.env)
        self.assertIn("…", repr(short))

    def test_clients_use_process_environment(self) -> None:
        old = dict(os.environ)
        try:
            os.environ["GRADIATED_API_KEY"] = "grad_from_env"
            os.environ["GRADIATED_BASE_URL"] = "http://localhost:18787"
            with grad.Grad() as client:
                self.assertEqual(client.config.api_key, "grad_from_env")
                self.assertEqual(client.base_url, "http://localhost:18787")
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_default_profile_from_config_file(self) -> None:
        self.write(
            {
                "default_profile": "local",
                "profiles": {
                    "local": {"base_url": "http://127.0.0.1:18787", "api_key": "grad_local_key"},
                },
            }
        )
        resolved = resolve_config(env=self.env)
        self.assertEqual(resolved.base_url, "http://127.0.0.1:18787")
        self.assertEqual(resolved.api_key, "grad_local_key")
        self.assertTrue(resolved.sources["api_key"].endswith("#local"))


if __name__ == "__main__":
    unittest.main()
