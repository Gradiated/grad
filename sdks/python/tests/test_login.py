"""Exercise the same CLI credential protocol as the Go, Node and Rust clients."""

import contextlib
import errno
import json
import ntpath
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch

import httpx

import grad
from grad._config import resolve_config
from grad import _login_cli
from grad._login import CliLogin, _Renewal
from grad._login_cli import _read_output, _windows_cli


_CONFIRM = (
    "import sys; assert sys.stdin.buffer.read(1) == b'?'; "
    "print('+', end='', flush=True); assert sys.stdin.buffer.read(1) == b'!'; "
)


def _renew_and_wait(login):
    """Observe the completed renewal, even when token() can return the old grant."""
    pending = _Renewal()
    with patch("grad._login._Renewal", return_value=pending):
        login.token()
        pending.result(timeout=3)
    return login._wait(pending, None)


class HelperTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "Unix PATH")
    def test_home_and_root_allow_installed_cli_but_never_cwd_or_checkout(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home).resolve()
            install = root / ".cargo/bin"
            install.mkdir(parents=True)
            for directory in (root, install):
                (directory / "grad").touch(mode=0o700)
            with patch.dict(os.environ, HOME=home, PATH=f".:{root}:{install}"):
                for cwd in (root, Path("/")):
                    with contextlib.chdir(cwd), self.subTest(cwd=cwd):
                        if cwd == Path("/"):
                            os.environ["PATH"] = str(install)
                        self.assertEqual(_login_cli._find_cli(), str(install / "grad"))
                with contextlib.chdir(root):
                    (root / ".git").touch()
                    with self.assertRaises(FileNotFoundError):
                        _login_cli._find_cli()

    def test_windows_lookup_excludes_working_directory(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home).resolve()
            checkout = root / "checkout"
            nested = checkout / "tools"
            nested.mkdir(parents=True)
            (checkout / "grad.exe").touch()
            (nested / "grad.exe").touch()
            binary = root / "bin" / "grad.exe"
            binary.parent.mkdir()
            binary.touch()
            previous = os.getcwd()
            try:
                os.chdir(checkout)
                self.assertEqual(Path(_windows_cli(f".;{checkout};{nested};{binary.parent}")), binary.resolve())
                self.assertEqual(Path(_windows_cli(str(checkout / ".." / "bin"))), binary.resolve())
                self.assertEqual(Path(_windows_cli(f'  "{binary.parent}"  ')), binary)
                self.assertEqual(Path(_windows_cli(f".; {binary.parent} ")), binary)
                spaced = root / "bin\u00a0" / "grad.exe"
                spaced.parent.mkdir()
                spaced.touch()
                self.assertEqual(Path(_windows_cli(str(spaced.parent))), spaced)
                self.assertEqual(Path(_windows_cli(f'" {binary.parent} "')), binary)
                with self.assertRaises(FileNotFoundError):
                    _windows_cli(f".;{checkout};{nested}")
                if os.name == "nt":
                    with self.assertRaises(FileNotFoundError):
                        _windows_cli(str(binary.parent).removeprefix(binary.drive))
            finally:
                os.chdir(previous)

    def test_windows_lookup_checks_directory_and_executable_links(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home).resolve()
            checkout, external = root / "checkout", root / "external"
            nested = checkout / "tools"
            nested.mkdir(parents=True)
            external.mkdir()
            (external / "grad.exe").touch()
            alias = root / "alias"
            shim = root / "shim"
            shim.mkdir()
            (nested / "helper.exe").touch()
            try:
                alias.symlink_to(nested, target_is_directory=True)
                (nested / "grad.exe").symlink_to(external / "grad.exe")
                (shim / "grad.exe").symlink_to(nested / "helper.exe")
                (checkout / "alias").symlink_to(external, target_is_directory=True)
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Windows symlink privileges required")
                raise
            with contextlib.chdir(checkout):
                for entry in (alias, shim, checkout / "alias"):
                    with self.subTest(entry=entry), self.assertRaises(FileNotFoundError):
                        _windows_cli(str(entry))

    @staticmethod
    def windows_lookup(entry, installations, cwd=r"C:\work", *, inaccessible=()):
        def samefile(directory, _):
            path = PureWindowsPath(directory)
            if path in inaccessible:
                raise PermissionError
            return path == PureWindowsPath(cwd)

        def realpath(path, *, strict):
            if path == ".":
                return cwd
            # ntpath.realpath normalizes away a trailing separator before
            # Win32 interprets a non-verbatim final component.
            normalized = ntpath.normpath(path)
            if not normalized.startswith("\\\\?\\") and normalized.endswith(" "):
                raise FileNotFoundError
            return normalized

        paths = SimpleNamespace(
            join=ntpath.join, isfile=installations.__contains__, samefile=samefile,
            realpath=realpath, dirname=ntpath.dirname, normpath=ntpath.normpath,
        )
        with (
            patch("grad._login_cli.Path", PureWindowsPath),
            patch("grad._login_cli.os", SimpleNamespace(path=paths, curdir=".")),
        ):
            return _windows_cli(entry)

    def test_windows_lookup_distinguishes_padding_from_literal_spaces(self):
        ordinary = r"C:\Tools\Grad"
        extended = r"\\?\C:\Tools\Grad"
        installations = {ntpath.join(ordinary, "grad.exe"), ntpath.join(extended, "grad.exe")}
        for entry in (ordinary + "\t", ordinary + " ", f'"{ordinary}  "'):
            with self.subTest(entry=entry):
                self.assertEqual(self.windows_lookup(entry, installations), ntpath.join(ordinary, "grad.exe"))

        # Extended paths have no padding fallback.
        with self.assertRaises(FileNotFoundError):
            self.windows_lookup(f'"{extended} "', installations)

        # When both installations exist, the literal directory wins.
        for base in (ordinary, extended):
            directory = base + " "
            binary = ntpath.join(directory, "grad.exe")
            installations.add(binary)
            for entry in (f'  "{directory}"  ', directory, "  " + directory):
                with self.subTest(entry=entry):
                    self.assertEqual(self.windows_lookup(entry, installations), binary)

        # A literal match in the working directory is never eligible.
        self.assertEqual(
            self.windows_lookup(ordinary + " ", installations, cwd=ordinary + " "),
            ntpath.join(ordinary, "grad.exe"),
        )
        with self.assertRaises(FileNotFoundError):
            self.windows_lookup(extended + " ", installations, cwd=extended + " ")

    @unittest.skipUnless(os.name == "nt", "requires native Win32 path resolution")
    def test_windows_literal_space_directory(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home).resolve()
            if len(root.drive) != 2:
                self.skipTest("requires a local drive")
            literal = Path("\\\\?\\" + str(root / "bin "))
            literal.mkdir()
            binary = literal / "grad.exe"
            try:
                binary.touch()
                (root / "checkout").mkdir()
                with contextlib.chdir(root / "checkout"):
                    self.assertTrue(os.path.samefile(_windows_cli(str(root / "bin ")), binary))
            finally:
                binary.unlink(missing_ok=True)
                literal.rmdir()

    def test_windows_lookup_restricted_parent_requires_verified_local_paths(self):
        binary = r"C:\installed\bin\grad.exe"
        denied = {PureWindowsPath(r"C:\installed")}
        self.assertEqual(self.windows_lookup(r"C:\work\..\installed\bin", {binary}, inaccessible=denied), binary)
        for directory in (r"C:\work\private\bin", r"\\server\tools\private\bin", r"D:\private\bin"):
            installed = ntpath.join(directory, "grad.exe")
            with self.subTest(directory=directory), self.assertRaises(FileNotFoundError):
                self.windows_lookup(directory, {installed}, inaccessible={PureWindowsPath(directory).parent})

    def test_windows_lookup_joins_bare_unc_share_roots(self):
        for root in (r"\\server\tools", r"\\?\UNC\server\tools"):
            binary = root + r"\grad.exe"
            with self.subTest(root=root):
                self.assertEqual(self.windows_lookup(root, {binary}), binary)

    def test_windows_lookup_skips_unverifiable_share_and_working_directory(self):
        share = r"\\server\tools"
        denied = {PureWindowsPath(share)}
        local = r"C:\Tools\grad.exe"
        installed = {share + r"\grad.exe", r"C:\work\grad.exe", local}
        path = share + r";C:\work"
        with self.assertRaises(FileNotFoundError):
            self.windows_lookup(path, installed, inaccessible=denied)
        self.assertEqual(self.windows_lookup(path + r";C:\Tools", installed, inaccessible=denied), local)

    def test_login_requires_the_profile_used_by_the_cli_process(self):
        with (
            tempfile.TemporaryDirectory() as home,
            tempfile.TemporaryDirectory() as other,
            patch.dict(os.environ, {"XDG_CONFIG_HOME": home}, clear=True),
        ):
            for root in (home, other):
                path = Path(root) / "gradiated/config.json"
                path.parent.mkdir()
                path.write_text(json.dumps({"profiles": {"default": {"oauth_session_id": " fixture-session "}}}))
            self.assertEqual(resolve_config().login_session, "fixture-session")
            custom = resolve_config(env={"XDG_CONFIG_HOME": other}, require_key=False)
            self.assertIsNone(custom.login_session)

    @unittest.skipUnless(os.name == "posix", "requires symlinks")
    def test_login_accepts_an_alias_of_the_cli_config(self):
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"XDG_CONFIG_HOME": home}, clear=True):
            path = Path(home) / "gradiated/config.json"
            path.parent.mkdir()
            path.write_text(json.dumps({"profiles": {"default": {"oauth_session_id": "fixture-session"}}}))
            alias = Path(home) / "alias.json"
            alias.symlink_to(path)
            with patch.object(Path, "samefile", return_value=False):
                self.assertEqual(resolve_config(config_path=alias).login_session, "fixture-session")
            hardlink = Path(home) / "hardlink.json"
            os.link(path, hardlink)
            self.assertIsNone(resolve_config(config_path=hardlink, require_key=False).login_session)
            variant = path.with_suffix(".JSON")
            if variant.exists():
                self.assertEqual(resolve_config(config_path=variant).login_session, "fixture-session")
            else:
                os.link(path, variant)
                self.assertIsNone(resolve_config(config_path=variant, require_key=False).login_session)
                # Simulate both spellings resolving to a single directory entry on macOS.
                with patch.object(Path, "iterdir", return_value=iter([path])):
                    self.assertEqual(resolve_config(config_path=variant).login_session, "fixture-session")

    def test_passwd_home_is_only_a_fallback_for_saved_keys(self):
        with (
            tempfile.TemporaryDirectory() as home,
            patch.dict(os.environ, {"XDG_CONFIG_HOME": "relative"}, clear=True),
            patch.object(Path, "home", return_value=Path(home)),
        ):
            path = Path(home) / ".config/gradiated/config.json"
            path.parent.mkdir(parents=True)
            profile = {"oauth_session_id": "fixture-session"}
            path.write_text(json.dumps({"profiles": {"default": profile}}))
            self.assertIsNone(resolve_config(require_key=False).login_session)
            with self.assertRaises(grad.GradConfigError):
                resolve_config()
            path.chmod(0o600)
            profile["api_key"] = "grad_saved"
            path.write_text(json.dumps({"profiles": {"default": profile}}))
            self.assertEqual(resolve_config().api_key, "grad_saved")

    def test_session_hint_does_not_override_other_credentials(self):
        with (
            tempfile.TemporaryDirectory() as home,
            patch.dict(os.environ, {"GRAD_SDK_SESSION": "other", "XDG_CONFIG_HOME": home}, clear=True),
        ):
            self.assertEqual(resolve_config(api_key="grad_key").api_key, "grad_key")
            self.assertIsNone(resolve_config(base_url="http://localhost:8000").api_key)
            os.environ["GRADIATED_API_KEY"] = "grad_env"
            self.assertEqual(resolve_config().api_key, "grad_env")

    def test_renewal_does_not_restore_rejected_grants(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_old", 300), time.monotonic())

        def reissue(_pending):
            login.reject("grada_older")
            return "grada_old", 300

        with patch.object(login, "_exchange", side_effect=reissue) as helper:
            with self.assertRaises(grad.GradConfigError):
                login.token(rejected="grada_old")
            self.assertIsNone(helper.call_args.args[0].result(timeout=0))
            with self.assertRaises(grad.GradConfigError):
                login.token()
        with patch.object(login, "_exchange", return_value=("grada_replacement", 300)):
            self.assertEqual(login.token(), "grada_replacement")

    def test_exchange_cannot_publish_an_already_expired_grant(self):
        login = CliLogin("https://training.example", "work", "fixture-session")

        def slow(pending):
            pending.started -= 2
            return "grada_expired", 1

        with patch.object(login, "_exchange", side_effect=slow) as helper:
            with self.assertRaises(grad.GradConfigError):
                login.token()
            self.assertIsNone(helper.call_args.args[0].result(timeout=0))

    def test_unusable_renewal_preserves_only_an_eligible_previous_grant(self):
        for rejected in (False, True):
            for age in (280, 296):
                with self.subTest(rejected=rejected, age=age):
                    login = CliLogin("https://training.example", "work", "fixture-session")
                    login._save(("grada_old", 300), time.monotonic() - age)
                    if rejected:
                        login.reject("grada_bad")

                    def renew(pending):
                        pending.started -= 2
                        return "grada_bad", 60 if rejected else 1

                    with patch.object(login, "_exchange", side_effect=renew):
                        if age == 280:
                            self.assertEqual(_renew_and_wait(login), "grada_old")
                        else:
                            with self.assertRaises(grad.GradConfigError):
                                _renew_and_wait(login)

    def test_interrupted_unusable_save_can_be_published_immediately(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login.reject("grada_bad")
        with patch.object(login, "_exchange", return_value=("grada_bad", 60)), patch.object(
            login, "_finish", side_effect=KeyboardInterrupt
        ), self.assertRaises(KeyboardInterrupt):
            login.token()
        pending = login._pending
        self.assertIsNone(login._in_flight())
        self.assertIsNone(pending.result(timeout=0))

    def test_published_grant_does_not_need_a_second_lock_acquisition(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch.object(login, "_exchange", return_value=("grada_new", 60)) as exchange:
            self.assertEqual(login.token(), "grada_new")
        with patch("grad._login._locked", side_effect=TimeoutError):
            self.assertEqual(login._wait(exchange.call_args.args[0], time.monotonic() + 0.01), "grada_new")

    def test_waiter_joins_one_replacement_under_its_original_deadline(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch.object(login, "_exchange", return_value=("grada_first", 60)) as exchange:
            login.token()
            first = exchange.call_args.args[0]
            login.reject("grada_first")
            replacement = login._pending = _Renewal()

            def complete(timeout):
                self.assertLessEqual(timeout, 0.1)
                login._save(("grada_second", 60), time.monotonic())
                login._finish(replacement)
                return "grada_second"

            with patch.object(replacement, "result", side_effect=complete):
                self.assertEqual(login._wait(first, time.monotonic() + 0.1), "grada_second")
            exchange.assert_called_once()

    def test_delayed_waiter_rechecks_success_after_rejection_or_expiry(self):
        for rejected in (True, False):
            login = CliLogin("https://training.example", "work", "fixture-session")
            with self.subTest(rejected=rejected), patch.object(login, "_exchange", return_value=("grada_short", 1)) as helper:
                self.assertEqual(login.token(), "grada_short")
                pending = helper.call_args.args[0]
                if rejected:
                    login.reject("grada_short")
                now = pending.started + (0.5 if rejected else 1)
                with patch("grad._login.time.monotonic", return_value=now), self.assertRaises(grad.GradConfigError):
                    login._wait(pending, None)

    def test_failed_proactive_renewal_preserves_only_a_usable_grant(self):
        for age, rejected in ((280, None), (296, None), (280, "grada_old")):
            login = CliLogin("https://training.example", "work", "fixture-session")
            login._save(("grada_old", 300), time.monotonic() - age)
            with self.subTest(age=age, rejected=rejected), patch.object(login, "_exchange", side_effect=OSError):
                if age == 280 and rejected is None:
                    self.assertEqual(login.token(), "grada_old")
                    try:
                        self.assertEqual(login.token(deadline=time.monotonic() + 1), "grada_old")
                    finally:
                        pending = login._pending
                        if pending is not None:
                            pending.result(timeout=2)
                else:
                    with self.assertRaises(grad.GradConfigError):
                        login.token(rejected)

    def test_proactive_failure_cools_down_only_while_the_grant_is_usable(self):
        for ttl, elapsed, rejected in ((20, 5, None), (7, 2, None), (20, 1, "grada_old")):
            login = CliLogin("https://training.example", "work", "fixture-session")
            start = time.monotonic()
            login._save(("grada_old", ttl), start)
            with self.subTest(ttl=ttl, rejected=rejected), patch(
                "grad._login.time.monotonic", return_value=start
            ) as now, patch.object(login, "_exchange", side_effect=[ConnectionError, ("grada_new", 300)]) as helper:
                self.assertEqual(_renew_and_wait(login), "grada_old")
                now.return_value = start + elapsed - 0.1
                for _ in range(10):
                    self.assertEqual(login.token(deadline=start + 10), "grada_old")
                helper.assert_called_once()
                self.assertIsNone(login._pending)
                now.return_value = start + elapsed
                if rejected:
                    login.reject(rejected)
                self.assertEqual(_renew_and_wait(login), "grada_new")
                self.assertEqual(helper.call_count, 2)

    def test_delayed_waiter_uses_replacement_after_transient_failure(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_old", 300), time.monotonic() - 280)
        with patch.object(login, "_exchange", side_effect=[OSError(), ("grada_new", 300)]) as helper:
            self.assertEqual(_renew_and_wait(login), "grada_old")
            pending = helper.call_args.args[0]
            with patch("grad._login.time.monotonic", return_value=time.monotonic() + 6):
                self.assertEqual(_renew_and_wait(login), "grada_new")
            self.assertEqual(login._wait(pending, None), "grada_new")
            login.reject("grada_new")
            with self.assertRaises(grad.GradConfigError):
                login._wait(pending, None)

    def test_delayed_waiter_cannot_reuse_grant_after_interrupted_refusal(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_old", 300), time.monotonic() - 280)
        with patch.object(login, "_exchange", side_effect=OSError) as helper:
            self.assertEqual(_renew_and_wait(login), "grada_old")
            waiter = helper.call_args.args[0]

        # A later refusal completed, but Ctrl-C interrupted detaching the future.
        refused = _Renewal()
        refused.previous, login._grant = login._grant, None
        login._pending = refused
        refused.set_result(None)
        with self.assertRaises(grad.GradConfigError):
            login._wait(waiter, None)

    def test_worker_shortage_keeps_only_usable_grants(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_old", 300), time.monotonic() - 280)
        with patch("grad._login.threading.Thread.start", side_effect=RuntimeError):
            for _ in range(2):
                self.assertEqual(login.token(deadline=time.monotonic() + 1), "grada_old")
            login.reject("grada_old")
            with self.assertRaises(grad.GradConfigError):
                login.token(deadline=time.monotonic() + 1)

    def helper_env(self, **settings):
        with (
            patch.dict(os.environ, settings, clear=True),
            patch("grad._login_cli._find_cli", return_value=sys.executable),
            patch("grad._login_cli.subprocess.Popen", side_effect=OSError) as popen,
            self.assertRaises(OSError),
        ):
            _login_cli.exchange([], "fixture-session", time.monotonic() + 10, time.monotonic)
        return popen.call_args.kwargs["env"]

    def test_login_helper_does_not_inherit_loader_settings(self):
        env = self.helper_env(LD_LIBRARY_PATH=".", LD_PRELOAD="fixture", DYLD_INSERT_LIBRARIES="fixture")
        self.assertEqual(env["GRAD_SDK_PENDING_SESSION"], "fixture-session")
        self.assertFalse(any(k.startswith(("LD_", "DYLD_")) for k in env))

    @unittest.skipUnless(os.name == "posix", "Unix library paths")
    def test_login_helper_preserves_only_external_library_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cwd, lib, other = root / "checkout", root / "lib", root / "other"
            nested = cwd / "lib"
            nested.mkdir(parents=True)
            lib.mkdir()
            other.mkdir()
            (root / "alias").symlink_to(lib)
            (root / "in").symlink_to(nested)
            (cwd / "out").symlink_to(other)
            (root / "file").touch()
            entries = ["", ".", "../lib", cwd, nested, root / "in", cwd / "out", root / "file", root / "missing"]
            for index, char in enumerate(":;$"):
                target = root / f"bad{char}path"
                target.mkdir()
                alias = root / f"link{index}"
                alias.symlink_to(target)
                entries.append(alias)
            (root / "$ORIGIN").symlink_to(other)
            entries.extend([root / "$ORIGIN", root / "alias", other, lib, ""])
            expected = f"{lib}:{other}"
            settings = dict(
                HOME=str(cwd),
                LD_LIBRARY_PATH=";".join(map(str, entries)),
                LD_PRELOAD="fixture",
                DYLD_LIBRARY_PATH=":".join(map(str, entries)),
                DYLD_FALLBACK_LIBRARY_PATH=f"{nested}:{lib}",
                DYLD_INSERT_LIBRARIES="fixture",
            )
            for platform, allowed in (
                ("linux", {"LD_LIBRARY_PATH": expected}),
                ("darwin", {"DYLD_LIBRARY_PATH": expected, "DYLD_FALLBACK_LIBRARY_PATH": str(lib)}),
                ("win32", {}),
            ):
                with self.subTest(platform=platform), patch.object(sys, "platform", platform):
                    with contextlib.chdir(cwd):
                        env = self.helper_env(**settings)
                        self.assertEqual({k: v for k, v in env.items() if k.startswith(("LD_", "DYLD_"))}, allowed)
                    with contextlib.chdir("/"):
                        env = self.helper_env(**settings)
                        self.assertFalse(any(k.startswith(("LD_", "DYLD_")) for k in env))

    @unittest.skipUnless(os.name == "posix", "Unix library paths")
    def test_login_helper_skips_unverifiable_library_ancestors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            lib, other, cwd = root / "restricted/lib", root / "other", root / "checkout"
            lib.mkdir(parents=True)
            other.mkdir()
            cwd.mkdir()
            samefile = os.path.samefile

            def restricted(directory, cwd):
                if Path(directory) == lib.parent:
                    raise PermissionError
                return samefile(directory, cwd)

            with contextlib.chdir(cwd), patch.object(sys, "platform", "linux"), patch.object(os.path, "samefile", restricted):
                env = self.helper_env(LD_LIBRARY_PATH=f"{lib}:{other}")
                self.assertEqual(env["LD_LIBRARY_PATH"], str(other))

    def test_cli_unavailable_status_permits_bounded_fallback(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with (
            patch("grad._login_cli._find_cli", return_value=sys.executable),
            patch("grad._login_cli._wait_for_ready"),
            patch("grad._login_cli.subprocess.Popen") as popen,
            patch("grad._login_cli._read_output", return_value=b""),
        ):
            popen.return_value.returncode = 6
            login._save(("grada_short", 25), time.monotonic() - 2)
            self.assertEqual(_renew_and_wait(login), "grada_short")
            popen.assert_called_once()
            with patch("grad._login.time.monotonic", return_value=time.monotonic() + 6), patch(
                "grad._login_cli._read_output", return_value=b"partial"
            ):
                popen.return_value.returncode = 74
                self.assertEqual(_renew_and_wait(login), "grada_short")
            popen.return_value.returncode = 6
            login._save(("grada_old", 300), time.monotonic() - 280)
            self.assertEqual(_renew_and_wait(login), "grada_old")
            login._save(("grada_old", 300), time.monotonic() - 298)
            with self.assertRaises(grad.GradConfigError):
                _renew_and_wait(login)

    def test_delayed_waiter_rechecks_fallback_after_rejection_or_expiry(self):
        for rejected in (True, False):
            login = CliLogin("https://training.example", "work", "fixture-session")
            start = time.monotonic()
            login._save(("grada_old", 300), start - 280)
            with self.subTest(rejected=rejected), patch.object(login, "_exchange", side_effect=OSError) as helper:
                self.assertEqual(_renew_and_wait(login), "grada_old")
                pending = helper.call_args.args[0]
                if rejected:
                    login.reject("grada_old")
                with patch("grad._login.time.monotonic", return_value=start if rejected else start + 16):
                    with self.assertRaises(grad.GradConfigError):
                        login._wait(pending, None)

    def test_interrupt_invalidating_login_closes_unauthorized_stream(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_old", 300), time.monotonic())
        response = httpx.Response(401, stream=httpx.ByteStream(b""))
        transport = httpx.MockTransport(lambda request: response)
        with patch.object(login, "reject", side_effect=KeyboardInterrupt):
            with grad.Grad(api_key="grad_test", _http_transport=transport) as sdk, patch.object(
                sdk._transport, "_login_for", return_value=login
            ):
                with self.assertRaises(KeyboardInterrupt):
                    sdk.models.list()
                self.assertTrue(response.is_closed)

    def test_failed_renewal_cannot_restore_a_concurrently_rejected_grant(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_old", 300), time.monotonic() - 280)
        release = threading.Event()

        def fail(_pending):
            release.wait(5)
            raise OSError

        with patch.object(login, "_exchange", side_effect=fail):
            try:
                self.assertEqual(login.token(deadline=time.monotonic() + 1), "grada_old")
                pending = login._pending
                login.reject("grada_old")
            finally:
                release.set()
            self.assertIsNone(pending.result(timeout=2))

        with patch.object(login, "_exchange", return_value=("grada_new", 300)):
            self.assertEqual(login.token(), "grada_new")
            login.reject("grada_old")
            self.assertEqual(login.token(), "grada_new")

    def test_training_requests_use_valid_grant_during_one_slow_renewal(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_old", 20), time.monotonic())
        release = threading.Event()
        seen = []

        def refresh(_pending):
            release.wait(2)
            return "grada_new", 300

        def send(request):
            seen.append(request.headers["Authorization"])
            return httpx.Response(200, json={"data": []})

        with (
            grad.Grad(api_key="grad_test", _http_transport=httpx.MockTransport(send)) as sdk,
            patch.object(sdk._transport, "_login_for", return_value=login),
            patch.object(login, "_exchange", side_effect=refresh) as helper,
        ):
            try:
                sdk.models.list()
                sdk.models.list()
                self.assertEqual(seen, ["Bearer grada_old"] * 2)
                pending = login._pending
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=2), "grada_new")
            sdk.models.list()
            self.assertEqual(seen[-1], "Bearer grada_new")
            helper.assert_called_once()

    def test_rejection_stops_reuse_during_background_renewal(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_old", 300), time.monotonic() - 280)
        release = threading.Event()

        def refresh(_pending):
            release.wait(5)
            return "grada_new", 300

        with patch.object(login, "_exchange", side_effect=refresh) as helper:
            try:
                self.assertEqual(login.token(deadline=time.monotonic() + 0.3), "grada_old")
                for rejected in ("grada_old", None):
                    with self.assertRaises(TimeoutError):
                        login.token(rejected, deadline=time.monotonic() + 0.05)
            finally:
                release.set()
            self.assertEqual(login.token(), "grada_new")
            helper.assert_called_once()

    def test_timed_calls_wait_for_renewal_near_expiry_or_after_rejection(self):
        for age, rejected in ((296, None), (301, None), (280, "grada_old")):
            login = CliLogin("https://training.example", "work", "fixture-session")
            login._save(("grada_old", 300), time.monotonic() - age)
            release = threading.Event()

            def refresh(_pending):
                release.wait(5)
                return "grada_new", 300

            with self.subTest(age=age), patch.object(login, "_exchange", side_effect=refresh):
                try:
                    with self.assertRaises(TimeoutError):
                        login.token(rejected, deadline=time.monotonic() + 0.05)
                finally:
                    release.set()
                self.assertEqual(login.token(), "grada_new")

    def test_training_login_does_not_require_a_background_thread(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        grant = """'{"access_token":"grada_fixture","expires_in":60}'"""
        login._args = ["-c", _CONFIRM + f"print({grant} + ' ' * 60000)"]
        popen = subprocess.Popen
        with patch("grad._login_cli._find_cli", return_value=sys.executable), patch(
            "grad._login_cli.subprocess.Popen", side_effect=lambda argv, **kw: popen([sys.executable, *argv[1:]], **kw)
        ), patch(
            "grad._login.threading.Thread", side_effect=AssertionError("threads unavailable")
        ):
            self.assertEqual(login.token(), "grada_fixture")
            for output in (f"{grant} + ' ' * 70000", "'[' * 2000 + ']' * 2000"):
                login._args = ["-c", _CONFIRM + f"print({output})"]
                with self.assertRaises(grad.GradConfigError):
                    login.token(rejected="grada_fixture")

    def test_exit_before_confirmation_preserves_only_usable_grants(self):
        for status in (1, 2):
            login = CliLogin("https://training.example", "work", "fixture-session")
            login._args = ["-c", f"raise SystemExit({status})"]
            login._save(("grada_old", 25), time.monotonic())
            with self.subTest(status=status), patch("grad._login_cli._find_cli", return_value=sys.executable):
                self.assertEqual(_renew_and_wait(login), "grada_old")
                with self.assertRaisesRegex(grad.GradConfigError, "grad --version"):
                    login.token(rejected="grada_old")

    def test_older_cli_failure_explains_how_to_upgrade(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        popen = subprocess.Popen

        def older_cli(argv, **kwargs):
            self.assertIn("--confirm", argv)
            return popen([sys.executable, "-c", "raise SystemExit(2)"], **kwargs)

        with patch("grad._login_cli._find_cli", return_value=sys.executable), patch(
            "grad._login_cli.subprocess.Popen", side_effect=older_cli
        ) as exchange:
            with self.assertRaisesRegex(grad.GradConfigError, "grad --version.*upgrade the Grad CLI"):
                login.token()
            exchange.assert_called_once()

    def test_windows_closed_probe_pipe_preserves_usage_error(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with (
            patch("grad._login_cli.sys", SimpleNamespace(platform="win32")),
            patch("grad._login_cli._find_cli", return_value=sys.executable),
            patch("grad._login_cli.subprocess.Popen") as popen,
            patch("grad._login_cli._read_pipe", return_value=b"") as read,
        ):
            child = popen.return_value
            child.stdin.write.side_effect = OSError(errno.EINVAL, "pipe closed")
            child.returncode = child.wait.return_value = 2
            with self.assertRaisesRegex(grad.GradConfigError, "grad --version"):
                login.token()
            child.stdin.write.assert_called_once_with(b"?")
            read.assert_called_once()

    @patch("grad._login_cli._wait_for_ready", new=lambda child, until: None)
    def test_failed_exchange_does_not_suggest_upgrading(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch("grad._login_cli._find_cli", return_value=sys.executable), patch(
            "grad._login_cli.subprocess.Popen"
        ) as popen, patch("grad._login_cli._read_output", return_value=b""):
            for status in (1, 2):
                popen.return_value.returncode = status
                login._save(("grada_old", 300), time.monotonic() - 280)
                with self.subTest(status=status), self.assertRaises(grad.GradConfigError) as failed:
                    _renew_and_wait(login)
                self.assertNotIn("upgrade", str(failed.exception))
                self.assertIn("grad login", str(failed.exception))

    def test_concurrent_callers_share_even_failed_or_short_lived_renewals(self):
        for outcome in (grad.GradConfigError("offline"), KeyboardInterrupt(), ("grada_short", 10)):
            login = CliLogin("https://training.example", "work", "fixture-session")
            started, release = threading.Event(), threading.Event()
            joined = threading.Barrier(8, action=release.set, timeout=5)

            def renew(_pending):
                started.set()
                release.wait(6)
                if isinstance(outcome, BaseException):
                    raise outcome
                return outcome

            with self.subTest(outcome=type(outcome)), patch.object(
                login, "_exchange", side_effect=renew
            ) as exchange, ThreadPoolExecutor(8) as pool:
                leader = pool.submit(login.token)
                self.assertTrue(started.wait(2))
                pending = login._pending
                self.assertIsNotNone(pending)
                result = pending.result

                def wait_for_renewal(timeout=None):
                    # The barrier sets release before any waiter can poll again.
                    if not release.is_set():
                        joined.wait()
                    return result(timeout)

                with patch.object(pending, "result", side_effect=wait_for_renewal):
                    followers = [
                        pool.submit(login.token, deadline=time.monotonic() + 8 if i % 2 else None)
                        for i in range(7)
                    ]
                    joined.wait()
                    if isinstance(outcome, BaseException):
                        with self.assertRaises(type(outcome)):
                            leader.result(2)
                        for waiter in followers:
                            with self.assertRaises(grad.GradConfigError):
                                waiter.result(2)
                    else:
                        for caller in [leader, *followers]:
                            self.assertEqual(caller.result(2), outcome[0])
                exchange.assert_called_once()
                self.assertIsNone(login._pending)
                exchange.side_effect = None
                exchange.return_value = ("grada_next", 60)
                self.assertEqual(_renew_and_wait(login), "grada_next")

    def test_interrupt_after_publication_cannot_strand_a_waiter(self):
        for deadline in (None, float("inf")):
            login = CliLogin("https://training.example", "work", "fixture-session")
            pending = login._pending = _Renewal()
            waiting = threading.Event()
            condition = pending._condition
            wait = condition.wait

            def entered(timeout=None):
                waiting.set()
                return wait(timeout)

            with self.subTest(deadline=deadline), ThreadPoolExecutor(1) as pool:
                try:
                    with patch.object(condition, "wait", side_effect=entered):
                        follower = pool.submit(login.token, deadline=deadline)
                        self.assertTrue(waiting.wait(2))
                    with login._lock:
                        login._save(("grada_fixture", 60), time.monotonic())
                        # Interrupt after marking the result complete, before waking waiters.
                        with patch.object(condition, "notify_all", side_effect=KeyboardInterrupt):
                            with self.assertRaises(KeyboardInterrupt):
                                pending.set_result("grada_fixture")
                    self.assertEqual(follower.result(timeout=2), "grada_fixture")
                finally:
                    # Even a regression must let the test executor shut down.
                    with condition:
                        condition.notify_all()

    def test_interrupted_training_login_leaves_no_waiters_or_cached_grant(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch.object(login, "_refresh", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            login.token()
        self.assertIsNone(login._pending)
        with patch.object(login, "_exchange", return_value=("grada_fixture", 60)):
            with patch.object(login, "_save", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                login.token()
            self.assertIsNone(login._pending)
            self.assertEqual(login.token(deadline=time.monotonic() + 2), "grada_fixture")

    def test_unexpected_helper_error_is_private_and_retryable(self):
        for timed in (False, True):
            login = CliLogin("https://training.example", "work", "fixture-session")
            worker = []

            def broken(_pending):
                worker.append(threading.current_thread())
                raise AttributeError("private helper details")

            with self.subTest(timed=timed), patch.object(login, "_exchange", side_effect=broken), patch(
                "threading.excepthook"
            ) as hook:
                with self.assertRaises(grad.GradConfigError) as error:
                    login.token(deadline=time.monotonic() + 2 if timed else None)
                if timed:
                    worker[0].join(timeout=2)
                    self.assertFalse(worker[0].is_alive())
                hook.assert_not_called()
                self.assertNotIn("private helper details", str(error.exception))
                self.assertIsNone(error.exception.__context__)
                self.assertIsNone(login._pending)
            with patch.object(login, "_exchange", return_value=("grada_next", 60)):
                self.assertEqual(login.token(), "grada_next")

    def test_interrupted_owner_publishes_already_saved_grant(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        save = login._save
        pending = []

        def interrupt_after_save(grant, started):
            pending.append(login._pending)
            save(grant, started)
            raise KeyboardInterrupt

        with patch.object(login, "_exchange", return_value=("grada_next", 60)) as exchange, patch.object(
            login, "_save", side_effect=interrupt_after_save
        ):
            with self.assertRaises(KeyboardInterrupt):
                login.token()
            self.assertEqual(pending[0].result(timeout=1), "grada_next")
            self.assertIsNone(login._pending)
            self.assertEqual(login.token(), "grada_next")
            exchange.assert_called_once()

    def test_interrupt_after_result_cannot_replay_a_rejected_grant(self):
        for timed in (False, True):
            login = CliLogin("https://training.example", "work", "fixture-session")

            def interrupted_finish(pending):
                pending.set_result("grada_old")
                raise KeyboardInterrupt

            with self.subTest(timed=timed), patch.object(
                login, "_exchange", side_effect=[("grada_old", 60), ("grada_new", 60)]
            ):
                with patch.object(login, "_finish", side_effect=interrupted_finish), self.assertRaises(KeyboardInterrupt):
                    login.token()
                deadline = time.monotonic() + 2 if timed else None
                self.assertEqual(login.token(rejected="grada_old", deadline=deadline), "grada_new")

    def test_callers_recover_when_both_publication_attempts_are_interrupted(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch.object(login, "_exchange", return_value=("grada_new", 60)) as exchange, patch.object(
            login, "_finish", side_effect=KeyboardInterrupt
        ) as finish:
            with self.assertRaises(KeyboardInterrupt):
                login.token()
            self.assertEqual(finish.call_count, 2)
            pending = login._pending
            self.assertFalse(pending.done())
            self.assertEqual(login.token(deadline=time.monotonic() + 1), "grada_new")
            self.assertEqual(pending.result(timeout=0), "grada_new")
            self.assertIsNone(login._pending)
            self.assertEqual(login.token(), "grada_new")
            exchange.assert_called_once()

    def test_existing_waiter_can_publish_and_abandoned_renewals_expire(self):
        for saved in (True, False):
            login = CliLogin("https://training.example", "work", "fixture-session")
            pending = login._pending = _Renewal()
            pending.until = time.monotonic() + 2
            joined = threading.Event()
            wait = pending.result

            def waiting(timeout=None):
                joined.set()
                return wait(timeout)

            with self.subTest(saved=saved), patch.object(
                pending, "result", side_effect=waiting
            ), ThreadPoolExecutor(1) as pool:
                follower = pool.submit(login.token)
                self.assertTrue(joined.wait(1))
                with login._lock:
                    if saved:
                        login._save(("grada_new", 60), time.monotonic())
                    else:
                        pending.until = time.monotonic()
                if saved:
                    self.assertEqual(follower.result(1), "grada_new")
                else:
                    with self.assertRaises(grad.LoginUnavailable):
                        follower.result(1)
                self.assertIsNone(login._pending)
                with patch.object(login, "_exchange", return_value=("grada_next", 60)):
                    self.assertEqual(login.token(rejected="grada_new"), "grada_next")

    def test_interrupt_at_lock_entry_does_not_depend_on_traceback_collection(self):
        login = CliLogin("https://training.example", "work", "fixture-session")

        def interrupt(frame, event, arg):
            if frame.f_code.co_name == "select" and event == "line" and login._lock._is_owned():
                raise KeyboardInterrupt
            return interrupt

        for deadline in (None, time.monotonic() + 2):
            trace = sys.gettrace()
            try:
                sys.settrace(interrupt)
                login.token(deadline=deadline)
            except KeyboardInterrupt as exc:
                self.assertIsNotNone(exc.__traceback__)
                self.assertFalse(login._lock._is_owned())
            else:
                self.fail("did not interrupt lock entry")
            finally:
                sys.settrace(trace)

    def test_interrupt_leaving_cached_grant_allows_another_thread_to_log_in(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_cached", 60), time.monotonic())

        def interrupt(frame, event, arg):
            if frame.f_code.co_name == "select" and event == "return" and login._lock._is_owned():
                raise KeyboardInterrupt
            return interrupt

        with ThreadPoolExecutor(1) as pool:
            for deadline in (None, time.monotonic() + 2):
                trace = sys.gettrace()
                try:
                    sys.settrace(interrupt)
                    login.token(deadline=deadline)
                except KeyboardInterrupt as exc:
                    sys.settrace(trace)
                    retry = pool.submit(login.token, deadline=time.monotonic() + 1)
                    self.assertEqual(retry.result(timeout=2), "grada_cached")
                    self.assertIsNotNone(exc.__traceback__)
                else:
                    self.fail("did not interrupt lock cleanup")
                finally:
                    sys.settrace(trace)

    @unittest.skipUnless(sys.implementation.name == "cpython", "native lock profiling")
    def test_interrupt_on_native_acquisition_allows_cross_thread_retry(self):
        # Interrupt after the native acquire, before the next Python statement.
        for target in range(1, 5):
            login = CliLogin("https://training.example", "work", "fixture-session")
            count = 0

            def interrupt(frame, event, arg):
                nonlocal count
                if event == "c_return" and getattr(arg, "__self__", None) is login._lock and arg.__name__ in (
                    "acquire", "__enter__"
                ):
                    count += 1
                    if count == target:
                        raise KeyboardInterrupt

            with self.subTest(target=target), patch.object(
                login, "_exchange", return_value=("grada_fixture", 60)
            ), ThreadPoolExecutor(1) as pool:
                previous = sys.getprofile()
                try:
                    with self.assertRaises(KeyboardInterrupt):
                        sys.setprofile(interrupt)
                        login.token()
                finally:
                    sys.setprofile(previous)
                retry = pool.submit(login.token, deadline=time.monotonic() + 1)
                self.assertEqual(retry.result(timeout=2), "grada_fixture")

    def test_reentrant_login_cannot_release_an_outer_lock(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with login._lock:
            with self.assertRaises(grad.GradConfigError):
                login.token()
            self.assertTrue(login._lock._is_owned())

    def test_timed_release_can_be_interrupted_before_unlock(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        login._save(("grada_cached", 60), time.monotonic())
        lock = login._lock

        def release():
            if interrupted.call_count == 1:
                raise KeyboardInterrupt
            lock.release()

        with patch.object(login, "_lock", SimpleNamespace(acquire=lock.acquire)), patch.object(
            login._lock, "release", create=True, side_effect=release
        ) as interrupted:
            with self.assertRaises(KeyboardInterrupt):
                login.token(deadline=time.monotonic() + 1)
            self.assertFalse(lock._is_owned())

    def test_interrupt_before_acquire_returns_does_not_strand_lock(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        lock = login._lock

        def interrupt(**kwargs):
            self.assertTrue(lock.acquire(**kwargs))
            raise KeyboardInterrupt

        with patch.object(login, "_lock", SimpleNamespace(acquire=interrupt, release=lock.release)):
            with self.assertRaises(KeyboardInterrupt):
                login.token(deadline=time.monotonic() + 1)
            self.assertFalse(lock._is_owned())

    def test_recovery_skips_pending_work_when_lock_wait_consumes_deadline(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        pending = login._pending = _Renewal()
        lock = login._lock
        now = time.monotonic()
        deadline = now + 1

        def acquire(*, timeout):
            nonlocal now
            if attempt.call_count == 2:
                now = deadline
            return lock.acquire(timeout=timeout)

        with (
            patch("grad._login.time", SimpleNamespace(monotonic=lambda: now)),
            patch.object(login, "_lock", SimpleNamespace(release=lock.release)),
            patch.object(login._lock, "acquire", create=True, side_effect=acquire) as attempt,
            patch.object(pending, "result", side_effect=TimeoutError),
            patch.object(login, "_in_flight", wraps=login._in_flight) as recover,
        ):
            with self.assertRaises(TimeoutError):
                login.token(deadline=deadline)
            self.assertEqual(attempt.call_count, 2)
            recover.assert_called_once()  # initial selection only
            self.assertFalse(lock._is_owned())

    def test_waiter_allows_publication_at_renewal_limit(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        pending = login._pending = _Renewal()
        lock = login._lock
        acquisitions = []

        def acquire(*, timeout):
            acquisitions.append(timeout)
            if len(acquisitions) == 2:
                self.assertGreater(timeout, 0)
                self.assertLessEqual(timeout, 0.01)
                login._save(("grada_new", 60), time.monotonic())
            return lock.acquire(timeout=timeout)

        wait = pending.result

        def at_limit(timeout=None):
            pending.until = time.monotonic()
            return wait(timeout=0)

        with patch.object(login, "_lock", SimpleNamespace(acquire=acquire, release=lock.release)), patch.object(
            pending, "result", side_effect=at_limit
        ):
            self.assertEqual(login.token(deadline=time.monotonic() + 1), "grada_new")
        self.assertTrue(pending.done())
        self.assertIsNone(login._pending)

    def test_abandoned_handoff_is_retired_at_hard_limit(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        stale = login._pending = _Renewal()
        stale.until = time.monotonic() - 1
        with stale.helper_lock, patch.object(login, "_exchange", return_value=("grada_new", 60)):
            self.assertEqual(login.token(), "grada_new")
            self.assertIsNone(stale.result(timeout=0))
        self.assertIsNone(login._pending)

    def test_slow_launch_cannot_start_an_exchange_after_startup_deadline(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        now = time.monotonic()

        clock = SimpleNamespace(monotonic=lambda: now)

        def slow_launch(*args, **kwargs):
            nonlocal now
            now += 120
            return popen.return_value

        with (
            patch("grad._login_cli._find_cli", return_value=sys.executable),
            patch("grad._login_cli.subprocess.Popen", side_effect=slow_launch) as popen,
            patch("grad._login_cli._read_output") as read,
            patch("grad._login.time", clock),
            patch("grad._login_cli.time", clock),
        ):
            with self.assertRaises(grad.GradConfigError):
                login.token()
            popen.assert_called_once()
            popen.return_value.stdin.write.assert_not_called()
            popen.return_value.stdin.close.assert_called_once()
            read.assert_not_called()
            self.assertIsNone(login._pending)

    def test_already_waiting_caller_rechecks_deadline_after_confirmation(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        pending = login._pending = _Renewal()
        now = pending.until - 0.1

        def poll(timeout):
            nonlocal now
            self.assertGreater(timeout, 0)
            if result.call_count == 1:
                # Confirmation extended the deadline during the first poll.
                pending.until += _login_cli.HELPER_TIMEOUT
                now += timeout + 0.01
                raise TimeoutError
            login._save(("grada_new", 60), now)
            return "grada_new"

        with (
            patch("grad._login.time", SimpleNamespace(monotonic=lambda: now)),
            patch.object(pending, "result", side_effect=poll) as result,
        ):
            self.assertEqual(login.token(), "grada_new")
            self.assertEqual(result.call_count, 2)

    def test_late_confirmation_keeps_followers_waiting_for_the_same_grant(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        closing, release = threading.Event(), threading.Event()
        offset = 0
        clock = SimpleNamespace(monotonic=lambda: time.monotonic() + offset)

        def ready(child, until):
            nonlocal offset
            offset = 60

        def read(child, until):
            child.returncode = 0
            return b'{"access_token":"grada_new","expires_in":120}'

        def close(child):
            nonlocal offset
            # The helper returned on time, but cleanup crosses its read deadline.
            offset += _login_cli.HELPER_TIMEOUT + 1
            closing.set()
            release.wait(3)

        with (
            patch("grad._login_cli._close_helper", side_effect=close),
            patch("grad._login.time", clock),
            patch("grad._login_cli.time", clock),
            patch("grad._login_cli._find_cli", return_value=sys.executable),
            patch("grad._login_cli.subprocess.Popen") as popen,
            patch("grad._login_cli._wait_for_ready", side_effect=ready),
            patch("grad._login_cli._read_output", side_effect=read),
            ThreadPoolExecutor(1) as pool,
        ):
            owner = pool.submit(login.token)
            try:
                self.assertTrue(closing.wait(1))
                with self.assertRaises(TimeoutError):
                    login.token(deadline=clock.monotonic() + 0.02)
                pending = login._pending
                wait = pending.result

                def finish(timeout):
                    self.assertGreater(timeout, 0)
                    release.set()
                    return wait(timeout=timeout)

                with patch.object(pending, "result", side_effect=finish):
                    self.assertEqual(login.token(), "grada_new")
            finally:
                release.set()
            self.assertEqual(owner.result(1), "grada_new")
            # Time spent starting the CLI predates grant issuance.
            self.assertEqual(login.token(), "grada_new")
            popen.assert_called_once()

    def test_late_ready_reply_cannot_authorize_an_expired_launch(self):
        login = CliLogin("https://training.example", "work", "fixture-session")

        def slow_probe(child, until, limit):
            self.assertEqual(limit, 1)
            login._pending.until = time.monotonic() - 1
            return b"+"

        with patch("grad._login_cli._find_cli", return_value=sys.executable), patch(
            "grad._login_cli.subprocess.Popen"
        ) as popen, patch("grad._login_cli._read_pipe", side_effect=slow_probe):
            with self.assertRaises(grad.GradConfigError):
                login.token()
            popen.return_value.stdin.write.assert_called_once_with(b"?")
            self.assertIsNone(login._pending)

    def test_stalled_spawn_can_be_retried_without_authorizing_the_late_helper(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        started, release = threading.Event(), threading.Event()
        popen = subprocess.Popen
        children = []

        def launch(argv, **kwargs):
            late = not started.is_set()
            if late:
                started.set()
                if not release.wait(5):
                    raise TimeoutError
            name = "late" if late else "current"
            grant = json.dumps({"access_token": "grada_" + name, "expires_in": 120})
            script = _CONFIRM + f"print({grant!r})"
            child = popen([sys.executable, "-c", script], **kwargs)
            children.append(child)
            return child

        with patch("grad._login_cli._find_cli", return_value=sys.executable), patch(
            "grad._login_cli.subprocess.Popen", side_effect=launch
        ) as exchange, ThreadPoolExecutor(1) as pool:
            owner = pool.submit(login.token)
            try:
                self.assertTrue(started.wait(1))
                pending = login._pending
                pending.until = time.monotonic() - 1
                self.assertEqual(login.token(deadline=time.monotonic() + 2), "grada_current")
            finally:
                release.set()
            with self.assertRaises(grad.LoginUnavailable):
                owner.result(2)
            self.assertEqual(login.token(), "grada_current")
            self.assertEqual(exchange.call_count, 2)
            self.assertEqual(len(children), 2)
            self.assertEqual(children[0].returncode, 0)
            for child in children:
                self.assertIsNotNone(child.returncode)
                self.assertTrue(child.stdin.closed)
                self.assertTrue(child.stdout.closed)

    @patch("grad._login_cli._wait_for_ready", new=lambda child, until: None)
    def test_expired_waiter_cannot_retire_a_running_helper(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        started, release = threading.Event(), threading.Event()

        def slow_read(child, until):
            started.set()
            release.wait(3)
            child.returncode = 0
            return b'{"access_token":"grada_new","expires_in":60}'

        with patch("grad._login_cli._find_cli", return_value=sys.executable), patch(
            "grad._login_cli.subprocess.Popen"
        ) as exchange, patch("grad._login_cli._read_output", side_effect=slow_read), ThreadPoolExecutor(1) as pool:
            owner = pool.submit(login.token)
            try:
                self.assertTrue(started.wait(1))
                pending = login._pending
                pending.until = time.monotonic() - 1
                for deadline in (None, time.monotonic() + 2):
                    with self.assertRaises(grad.GradConfigError):
                        login.token(deadline=deadline)
                    self.assertIs(login._pending, pending)
                    self.assertFalse(pending.done())
            finally:
                release.set()
            self.assertEqual(owner.result(1), "grada_new")
            self.assertEqual(login.token(), "grada_new")
            exchange.assert_called_once()

    def test_interrupted_worker_start_cannot_launch_an_untracked_helper(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        workers = []
        start = threading.Thread.start

        def interrupted_start(worker):
            workers.append(worker)
            start(worker)
            raise KeyboardInterrupt

        with patch.object(login, "_exchange", return_value=("grada_new", 60)) as exchange:
            with patch.object(threading.Thread, "start", interrupted_start), self.assertRaises(KeyboardInterrupt):
                login.token(deadline=time.monotonic() + 2)
            workers[0].join(timeout=2)
            self.assertFalse(workers[0].is_alive())
            exchange.assert_not_called()
            self.assertEqual(login.token(), "grada_new")
            exchange.assert_called_once()

    def test_worker_start_failure_is_a_retryable_login_error(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch("grad._login.threading.Thread.start", side_effect=RuntimeError), self.assertRaises(grad.LoginUnavailable) as ctx:
            login.token(deadline=time.monotonic() + 1)
        self.assertEqual(ctx.exception.code, "login_unavailable")
        with patch.object(login, "_exchange", return_value=("grada_fixture", 60)):
            self.assertEqual(login.token(), "grada_fixture")

    def test_slow_rotation_outlives_request_deadline_and_is_reused(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        finish = threading.Event()
        started = threading.Event()

        def renew(_pending):
            started.set()
            finish.wait(3)
            return "grada_fixture", 60

        with patch.object(login, "_exchange", side_effect=renew) as exchange:
            try:
                with self.assertRaises(TimeoutError):
                    login.token(deadline=time.monotonic() + 0.2)
                self.assertTrue(started.wait(1))
            finally:
                finish.set()
            self.assertEqual(login.token(), "grada_fixture")
            exchange.assert_called_once()

    def test_expired_waiter_never_starts_an_exchange(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch("grad._login_cli.subprocess.Popen") as exchange, ThreadPoolExecutor(1) as pool:
            with login._lock:
                request = pool.submit(login.token, deadline=time.monotonic() + 0.05)
                self.assertIsInstance(request.exception(timeout=1), TimeoutError)
                self.assertTrue(login._lock._is_owned())
            with self.assertRaises(TimeoutError):
                login.token(deadline=time.monotonic() - 1)
            exchange.assert_not_called()


@unittest.skipUnless(os.name == "posix", "uses the shared shell fixture")
class CliLoginTests(unittest.TestCase):
    def setUp(self):
        # Install the fixture outside the checkout, including when CI runs at the repo root.
        self.bin = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        shutil.copy(Path(__file__).resolve().parents[3] / "spec/fixtures/auth/cli/grad", self.bin)
        self.enterContext(patch.dict(os.environ, {"PATH": f"{self.bin}:{os.defpath}"}))

    def test_only_external_absolute_executables_can_supply_login(self):
        checkout = self.bin / "checkout"
        nested = checkout / "tools"
        nested.mkdir(parents=True)
        alias = self.bin / "alias"
        alias.mkdir()
        for directory in (checkout, nested):
            shutil.copy(self.bin / "grad", directory)
        (alias / "grad").symlink_to(nested / "grad")
        with contextlib.chdir(checkout):
            os.environ["PATH"] = f":.:tools:{checkout}:{nested}:{alias}"
            with self.assertRaises(FileNotFoundError):
                _login_cli._find_cli()
            os.environ["PATH"] += f":{self.bin}"
            self.assertEqual(_login_cli._find_cli(), str(self.bin / "grad"))

    def test_fork_resets_inherited_login_locks(self):
        # Fork a single-threaded interpreter even when the suite runs in parallel.
        code = """
import os, signal, time
from grad._login import CliLogin, _Renewal
login = CliLogin("https://training.example", "work", "fixture-session")
pending = login._pending = _Renewal()
login._save(("grada_cached", 60), time.monotonic())
with login._lock, pending.helper_lock:
    pid = os.fork()
    if pid == 0:
        signal.alarm(3)
        assert not login._lock._is_owned() and login._pending is None
        assert login.token() == "grada_cached"
        assert login._usable(login._grant, 61) is None
        login.reject("grada_cached")
        assert login._grant is None
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
    assert login._pending is pending
"""
        subprocess.run([sys.executable, "-Werror", "-c", code], check=True, timeout=10)

    def test_pipe_read_without_poll(self):
        with subprocess.Popen([sys.executable, "-c", "print('ok')"], stdout=subprocess.PIPE) as child:
            with patch.dict(sys.modules, {"select": SimpleNamespace()}):
                self.assertEqual(_read_output(child, time.monotonic() + 3), b"ok\n")

    def test_exit_immediately_after_spawn_closes_the_helper(self):
        login = CliLogin("https://training.example", "work", "fixture-session")

        def interrupt(frame, event, arg):
            if frame.f_code is _login_cli.exchange.__code__ and event == "line" and frame.f_locals.get("child") is not None:
                raise SystemExit(143)
            return interrupt

        with patch("grad._login_cli.subprocess.Popen") as popen, patch(
            "grad._login_cli._read_output", side_effect=subprocess.TimeoutExpired("grad", 65)
        ):
            child = popen.return_value
            child.returncode = None
            trace = sys.gettrace()
            try:
                sys.settrace(interrupt)
                with self.assertRaises(SystemExit) as caught:
                    login.token()
            finally:
                sys.settrace(trace)
            self.assertEqual(caught.exception.code, 143)
            child.kill.assert_called_once()
            child.wait.assert_called_once_with(timeout=1)
            child.stdout.close.assert_called_once()

    def test_second_interrupt_lets_helper_finish_saving_and_reaps_it(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        popen = subprocess.Popen
        children = []
        with tempfile.TemporaryDirectory() as home:
            marker = Path(home) / "saved"

            def start(argv, **kwargs):
                child = popen(
                    [sys.executable, "-c", _CONFIRM + "from pathlib import Path; Path(sys.argv[1]).touch()", str(marker)],
                    **kwargs,
                )
                children.append(child)
                return child

            def interrupt_twice(child, until):
                if read.call_count <= 2:
                    raise KeyboardInterrupt
                return _read_output(child, until)

            with patch("grad._login_cli.subprocess.Popen", side_effect=start), patch(
                "grad._login_cli._read_output", side_effect=interrupt_twice
            ) as read, self.assertRaises(KeyboardInterrupt):
                login.token()
            self.assertTrue(marker.exists())
            self.assertEqual(children[0].returncode, 0)
            self.assertEqual(len({call.args[1] for call in read.call_args_list}), 1)

    @patch("grad._login_cli._wait_for_ready", new=lambda child, until: None)
    def test_exit_after_authorization_before_write_does_not_drain(self):
        login = CliLogin("https://training.example", "work", "fixture-session")

        def interrupt(frame, event, arg):
            if frame.f_code.co_name == "authorize" and event == "return":
                raise SystemExit(143)
            return interrupt

        with patch("grad._login_cli.subprocess.Popen") as popen, patch("grad._login_cli._read_output") as read:
            child = popen.return_value
            child.returncode = None
            trace = sys.gettrace()
            try:
                sys.settrace(interrupt)
                with self.assertRaises(SystemExit) as caught:
                    login.token()
            finally:
                sys.settrace(trace)
            self.assertEqual(caught.exception.code, 143)
            child.stdin.write.assert_not_called()
            read.assert_not_called()
            child.kill.assert_called_once()

    @patch("grad._login_cli._wait_for_ready", new=lambda child, until: None)
    def test_system_exit_allows_a_pending_save(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch("grad._login_cli.subprocess.Popen") as popen:
            child = popen.return_value
            child.returncode = None
            child.stdin.close.side_effect = OSError("pipe unavailable")

            def terminate_then_save(process, until):
                if read.call_count == 1:
                    raise SystemExit(143)
                process.returncode = 0

            with patch("grad._login_cli._read_output", side_effect=terminate_then_save) as read:
                with self.assertRaises(SystemExit) as caught:
                    login.token()
            self.assertEqual(caught.exception.code, 143)
            self.assertEqual(read.call_count, 2)
            self.assertEqual(read.call_args_list[0].args[1], read.call_args_list[1].args[1])
            child.kill.assert_not_called()
            child.stdout.close.assert_called_once()
            self.assertIsNone(login._pending)

    @patch("grad._login_cli._wait_for_ready", new=lambda child, until: None)
    def test_forced_stop_and_system_exit_during_drain(self):
        for signals in ([KeyboardInterrupt] * 3, [KeyboardInterrupt, SystemExit(143)], [SystemExit(143)] * 2):
            login = CliLogin("https://training.example", "work", "fixture-session")
            with self.subTest(count=len(signals)), patch("grad._login_cli.subprocess.Popen") as popen, patch(
                "grad._login_cli._read_output", side_effect=signals
            ) as read:
                child = popen.return_value
                child.returncode = None
                if isinstance(signals[-1], SystemExit):
                    with self.assertRaises(SystemExit) as caught:
                        login.token()
                    self.assertEqual(caught.exception.code, 143)
                else:
                    with self.assertRaises(KeyboardInterrupt):
                        login.token()
                self.assertEqual(read.call_count, len(signals))
                child.kill.assert_called_once()
                child.wait.assert_called_once_with(timeout=1)
                popen.return_value.__exit__.assert_not_called()
                self.assertIsNone(login._pending)

    @patch("grad._login_cli._wait_for_ready", new=lambda child, until: None)
    def test_drain_failure_does_not_replace_the_original_interrupt(self):
        login = CliLogin("https://training.example", "work", "fixture-session")
        with patch("grad._login_cli.subprocess.Popen") as popen, patch(
            "grad._login_cli._read_output", side_effect=[KeyboardInterrupt, subprocess.TimeoutExpired("grad", 65)]
        ):
            child = popen.return_value
            child.returncode = None
            child.wait.side_effect = OSError
            with self.assertRaises(KeyboardInterrupt):
                login.token()
            child.kill.assert_called_once()
            child.wait.assert_called_once()
            self.assertIsNone(login._pending)

    def test_notebook_interrupt_allows_the_helper_to_finish_before_retry(self):
        url = "https://training.example"
        login = CliLogin(url, "work", "fixture-session")
        with tempfile.TemporaryDirectory() as home, patch.dict(
            os.environ,
            {"PATH": f"{self.bin}:{os.defpath}", "TEST_GRAD_URL": url, "XDG_CONFIG_HOME": home},
            clear=True,
        ):
            def interrupt_once(child, until):
                read.side_effect = _read_output
                raise KeyboardInterrupt

            with patch("grad._login_cli._read_output", side_effect=interrupt_once) as read, self.assertRaises(KeyboardInterrupt):
                login.token()
            self.assertEqual((Path(home) / "exchange").read_text().strip(), "short")
            self.assertEqual(login.token(), "grada_rejected")

    def test_expiry_retry_cache_and_key_precedence(self):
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
                    "PATH": f"{self.bin}:{os.defpath}",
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
            # A stale helper variable in the shell must not override the
            # selected profile. The fixture checks the session passed to it.
            env = {"GRAD_SDK_SESSION": "other", "GRADIATED_API_KEY": "ignored", "GRAD_API_KEY": "ignored"}
            with patch.dict(os.environ, env), grad.Grad(_env={"XDG_CONFIG_HOME": home}, _http_transport=transport) as client:
                for route in ("/v1/systemone", "/api/v1/credentials/current"):
                    with self.assertRaisesRegex(grad.GradConfigError, "GRADIATED_API_KEY"):
                        client._transport.request("POST", route)
                with self.assertRaisesRegex(grad.DeployedModelError, "GRADIATED_API_KEY"):
                    client.model("acme/model").versions()
                with self.assertRaisesRegex(grad.DeployError, "GRADIATED_API_KEY"):
                    client.deploy("fixture")
                self.assertFalse(seen)
                self.assertFalse((Path(home) / "exchange").exists())
                # Exercise a 401 replay during training within the expiry guard.
                (Path(home) / "exchange").write_text("guard")
                client.models.list()
                client.models.list()
                self.assertIsNone(client._transport._login_for("https://other.invalid/v1", {}))
                self.assertIsNone(client._transport._login_for(url + "/v1", {"authorization": "Bearer override"}))
            self.assertEqual(seen, ["Bearer grada_short", "Bearer grada_rejected", "Bearer grada_current"])
            seen.clear()
            (Path(home) / "exchange").unlink()
            with grad.Grad(_http_transport=transport, max_retries=0) as client:
                self.assertEqual(client.models.list(), [])
                # Wait for the fixture's second grant before testing 401 replay.
                self.assertEqual(_renew_and_wait(client._transport._login), "grada_rejected")
                self.assertEqual(client.models.list(), [])
                self.assertEqual(client.models.list(), [])
            # The helper now exits with an error. Never send an anonymous request.
            with grad.Grad(_http_transport=transport) as client:
                with self.assertRaisesRegex(grad.GradConfigError, "grad login"):
                    client.models.list()
                with self.assertRaises(grad.DeployedModelError) as failed:
                    client.model("acme/model")._post("/v1/example", {}, time.monotonic() + 5)
                self.assertEqual(failed.exception.code, "api_key_required")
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
