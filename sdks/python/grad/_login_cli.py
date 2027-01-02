"""One bounded exchange with the Grad CLI. Only the CLI reads the saved login."""

from collections.abc import Callable
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import time

USAGE_ERROR = (
    "Grad CLI rejected the login arguments. Check the profile, server URL and grad --version. "
    "If the CLI is out of date, upgrade the Grad CLI on PATH."
)
if os.name == "nt":
    USAGE_ERROR += " Use a trusted absolute PATH entry outside the working directory on Windows."
HELPER_TIMEOUT = 65
MAX_GRANT_SECONDS = 300


class UsageError(Exception):
    """The CLI rejected the invocation before contacting the server."""


def _allows_nested_install() -> bool:
    cwd = Path.cwd()
    if cwd.parent != cwd or cwd.drive.startswith("\\\\"):
        home = os.environ.get("USERPROFILE" if os.name == "nt" else "HOME")
        if not home or not os.path.isabs(home) or not os.path.samefile(home, cwd):
            return False
    for marker in (".git", "grad.toml"):
        try:
            (cwd / marker).lstat()
        except FileNotFoundError:
            continue
        return False
    return True


def _outside_checkout(directory: str, resolved: str, *, library: bool = False) -> bool:
    base = Path(directory)
    for parent in (base, *base.parents):
        try:
            if os.path.samefile(os.path.join(str(parent), ""), os.curdir):
                return not library and parent != base and _allows_nested_install()
        except PermissionError:
            # Only a verified, same-drive local path can disambiguate a
            # restricted ancestor. Never guess across junctions or shares.
            if library or parent == base:
                return False
            cwd = Path(os.path.realpath(os.curdir, strict=True).removeprefix("\\\\?\\"))
            install = Path(resolved.removeprefix("\\\\?\\"))
            return (
                len(cwd.drive) == 2
                and cwd.drive.lower() == install.drive.lower()
                and Path(directory.removeprefix("\\\\?\\")) == install
                and not install.is_relative_to(cwd)
            )
    return True


def _outside_checkout_tree(directory: str, resolved: str, parent: str) -> bool:
    # Check the PATH entry, resolved directory and executable link target.
    return (
        _outside_checkout(directory, resolved)
        and (directory == resolved or _outside_checkout(resolved, resolved))
        and (parent == resolved or _outside_checkout(parent, parent))
    )


def _library_paths() -> dict[str, str]:
    if sys.platform == "linux":
        keys = ("LD_LIBRARY_PATH",)
    elif sys.platform == "darwin":
        keys = ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH")
    else:
        return {}

    safe = {}
    for key in keys:
        paths = os.environ.get(key, "")
        if key == "LD_LIBRARY_PATH":
            paths = paths.replace(";", ":")
        directories: dict[str, None] = {}
        for entry in paths.split(":"):
            if not entry.startswith("/") or "$" in entry:
                continue
            try:
                resolved = os.path.realpath(entry, strict=True)
                # Resolving a link can introduce a separator or loader substitution.
                if any(char in resolved for char in ":;$") or not os.path.isdir(resolved):
                    continue
                if entry != resolved and not _outside_checkout(entry, resolved, library=True):
                    continue
                if _outside_checkout(resolved, resolved, library=True):
                    directories[resolved] = None
            except OSError:
                continue
        if directories:
            safe[key] = ":".join(directories)
    return safe


def _find_cli() -> str:
    if os.name == "nt":
        return _windows_cli(os.environ.get("PATH", ""))
    for directory in os.get_exec_path():
        if not os.path.isabs(directory):
            continue
        try:
            target = os.path.realpath(os.path.join(directory, "grad"), strict=True)
            if not os.path.isfile(target) or not os.access(target, os.X_OK):
                continue
            resolved = os.path.realpath(directory, strict=True)
            parent = os.path.dirname(target)
            if _outside_checkout_tree(directory, resolved, parent):
                return target
        except OSError:
            continue
    raise FileNotFoundError("Grad CLI unavailable")


def _windows_cli(path: str) -> str:
    # Windows searches the working directory before PATH for bare executables.
    for entry in path.split(";"):
        padded = entry.strip(" \t")
        literal = padded[1:-1] if padded.startswith('"') and padded.endswith('"') else entry
        literal = literal.lstrip(" \t")
        directories = [literal]
        trimmed = literal.rstrip(" \t")
        if trimmed != literal and not literal.startswith("\\\\?\\"):
            directories.append(trimmed)

        for directory in directories:
            if not Path(directory).is_absolute():
                continue
            ordinary = not directory.startswith(("\\\\?\\", "\\\\.\\"))
            if ordinary:
                directory = os.path.normpath(directory)
            candidate = os.path.join(directory, "grad.exe")
            try:
                if not os.path.isfile(candidate):
                    continue
                # Check both sides of directory junctions and executable links.
                # realpath removes the final separator. Use verbatim syntax
                # so Win32 cannot trim a literal space from the directory.
                prefix = directory
                if ordinary and directory.endswith(" ") and Path(directory).drive:
                    prefix = "\\\\?\\UNC\\" + directory[2:] if directory.startswith("\\\\") else "\\\\?\\" + directory
                resolved = os.path.realpath(prefix, strict=True)
                target = os.path.realpath(candidate, strict=True)
                if not target.lower().endswith(".exe"):
                    continue
                parent = os.path.dirname(target)
                if _outside_checkout_tree(directory, resolved, parent):
                    return target
            except OSError:
                # An inaccessible ancestor may conceal a checkout alias.
                continue
    raise FileNotFoundError("Grad CLI unavailable")


def _read_pipe(child: subprocess.Popen[bytes], until: float, limit: int) -> bytearray:
    """Drain the pipe as the CLI writes, without daemon threads or disk files."""
    assert child.stdout is not None
    fd = child.stdout.fileno()
    data = bytearray()
    if sys.platform == "win32":
        import _winapi
        import msvcrt

        handle = msvcrt.get_osfhandle(fd)
    else:
        import select

        poller = select.poll() if hasattr(select, "poll") else None
        if poller is not None:
            poller.register(fd, select.POLLIN)
        else:
            # select() cannot handle high-numbered file descriptors.
            os.set_blocking(fd, False)

    while len(data) < limit:
        remaining = until - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired("grad", HELPER_TIMEOUT)
        size = limit - len(data)
        try:
            if sys.platform == "win32":
                # Windows pipes cannot be selected, and Python 3.11 cannot
                # put them into nonblocking mode. Only read available bytes.
                size = min(size, int(_winapi.PeekNamedPipe(handle)[0]))
                if size == 0:
                    time.sleep(min(0.01, remaining))
                    continue
            elif poller is not None and not poller.poll(remaining * 1000):
                raise subprocess.TimeoutExpired("grad", HELPER_TIMEOUT)
            chunk = os.read(fd, size)
        except BlockingIOError:
            time.sleep(min(0.01, remaining))
            continue
        except BrokenPipeError:
            break
        if not chunk:
            break
        data.extend(chunk)

    return data


def _read_output(child: subprocess.Popen[bytes], until: float) -> bytearray:
    data = _read_pipe(child, until, 65537)
    if len(data) > 65536:
        raise ValueError
    child.wait(timeout=max(0.0, until - time.monotonic()))
    return data


def _wait_for_ready(child: subprocess.Popen[bytes], until: float) -> None:
    # The CLI starts its budget before acknowledging the probe. It still
    # needs a separate confirmation before it can touch the saved login.
    if time.monotonic() >= until:
        raise TimeoutError("timed out")
    assert child.stdin is not None
    try:
        child.stdin.write(b"?")
    except OSError as exc:
        # Windows can report EINVAL when an older CLI rejects --confirm.
        if not isinstance(exc, BrokenPipeError) and not (sys.platform == "win32" and exc.errno == errno.EINVAL):
            raise
    reply = _read_pipe(child, until, 1)
    if reply == b"+":
        return
    if not reply and child.wait(timeout=max(0.0, until - time.monotonic())) in (1, 2):
        raise UsageError
    # The helper cannot inspect the session before confirmation.
    raise ConnectionError


def _drain_after_interrupt(child: subprocess.Popen[bytes], until: float, *, exiting: bool) -> None:
    # Rotation may already have consumed the old credential. Give the CLI
    # one chance to finish on exit, and tolerate one extra Ctrl-C otherwise.
    for _ in range(1 if exiting else 2):
        if child.returncode is not None or time.monotonic() >= until:
            return
        try:
            _read_output(child, until)
            return
        except KeyboardInterrupt:
            continue
        except Exception:
            return


def _close_input(child: subprocess.Popen[bytes]) -> None:
    if child.stdin is not None:
        try:
            child.stdin.close()
        except OSError:
            pass


def _close_helper(child: subprocess.Popen[bytes]) -> None:
    # Popen.__exit__ can wait indefinitely, including during SystemExit.
    _close_input(child)
    if child.returncode is None:
        try:
            child.kill()
        except OSError:
            pass
        try:
            child.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass  # Leave deferred reaping to subprocess.
    if child.stdout is not None:
        try:
            child.stdout.close()
        except OSError:
            pass


def exchange(args: list[str], session: str, startup_deadline: float, authorize: Callable[[], float]) -> tuple[str, int]:
    """Probe first, then let the coordinator confirm this is still the active launch."""
    executable = _find_cli()
    libraries = _library_paths()
    if time.monotonic() >= startup_deadline:
        raise TimeoutError("timed out")
    child = None
    confirming = False
    until = startup_deadline + HELPER_TIMEOUT
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LD_", "DYLD_"))}
    env.update(libraries)
    env["GRAD_SDK_PENDING_SESSION"] = session
    for key in ("GRAD_SDK_SESSION", "GRADIATED_API_KEY", "GRAD_API_KEY"):
        env.pop(key, None)
    try:
        child = subprocess.Popen(
            [executable, *args],
            env=env,
            stdin=subprocess.PIPE,
            bufsize=0,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        _wait_for_ready(child, startup_deadline)
        until = authorize()
        assert child.stdin is not None
        # An interrupt inside the unbuffered write can arrive after the
        # bytes reached the CLI. Only then can a save need draining.
        confirming = True
        child.stdin.write(b"!")
        _close_input(child)
        output = _read_output(child, until)
        if child.returncode:
            # EXIT_UNAVAILABLE follows a second check of the saved session.
            # EX_IOERR may leave a partial grant. Never decode that output.
            if child.returncode == 74 or (child.returncode == 6 and not output):
                raise ConnectionError
            # Only a pre-confirmation argument error indicates an older CLI.
            raise ValueError
    except (KeyboardInterrupt, SystemExit) as exc:
        if child is not None and confirming:
            _close_input(child)
            _drain_after_interrupt(
                child, min(time.monotonic() + HELPER_TIMEOUT, until), exiting=isinstance(exc, SystemExit)
            )
        raise
    finally:
        if child is not None:
            _close_helper(child)
    grant = json.loads(output)
    token, ttl = grant["access_token"], grant["expires_in"]
    if (
        not isinstance(token, str)
        or not token.startswith("grada_")
        or any(c.isspace() for c in token)
        or type(ttl) is not int
        or not 0 < ttl <= MAX_GRANT_SECONDS
    ):
        raise ValueError
    return token, ttl
