"""Client configuration: arguments > selected profile > environment > default profile > Cloud.

* ``GRADIATED_API_KEY``, ``GRADIATED_BASE_URL`` and ``GRADIATED_PROFILE`` are read from the
  environment; a profile selected by ``GRADIATED_PROFILE`` wins over the other two.
* ``grad login`` writes ``$XDG_CONFIG_HOME/gradiated/config.json`` (default
  ``~/.config/gradiated/config.json``) as ``{"profiles": {"default": {"base_url", "api_key"}}}``;
  it is used for whatever the arguments and the environment leave unset.
* The default base URL is Gradiated Cloud, ``https://api.gradiated.com``.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import secrets
import stat
import time
import urllib.parse
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None  # type: ignore[assignment]

from ._errors import GradConfigError

DEFAULT_BASE_URL = "https://api.gradiated.com"
ENV_API_KEY = "GRADIATED_API_KEY"
ENV_API_KEY_ALT = "GRAD_API_KEY"
ENV_BASE_URL = "GRADIATED_BASE_URL"
ENV_PROFILE = "GRADIATED_PROFILE"
DEFAULT_PROFILE = "default"
DEFAULT_OAUTH_CLIENT_ID = "grad-cli"
OAUTH_REFRESH_LEEWAY_S = 60.0


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    """Location of the ``grad login`` config file for this environment."""
    env = os.environ if env is None else env
    xdg = env.get("XDG_CONFIG_HOME")
    if xdg and Path(xdg).is_absolute():
        base = xdg
    else:
        home = env.get("HOME") or env.get("USERPROFILE")
        base = str(Path(home) / ".config") if home else str(Path.home() / ".config")
    return Path(base) / "gradiated" / "config.json"


def normalize_base_url(raw: str) -> str:
    """Validate a base URL (``http(s)://host[:port][/prefix]``) and strip the trailing slash."""
    text = raw.strip()
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise GradConfigError(
            f"Invalid base_url {raw!r}: expected http(s)://host[:port], e.g. https://api.gradiated.com "
            "or http://localhost:18787."
        )
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise GradConfigError(f"Invalid base_url {raw!r}: it must not contain credentials, a query or a fragment.")
    try:
        parsed.port  # noqa: B018 - validates the port number
    except ValueError as exc:
        raise GradConfigError(f"Invalid base_url {raw!r}: {exc}.") from None
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))


def is_loopback(base_url: str) -> bool:
    """True when ``base_url`` points at this machine (local stacks often run without auth)."""
    host = urllib.parse.urlsplit(base_url).hostname or ""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class OAuthConfig:
    """OAuth 2.1 session fields resolved from a config profile."""

    access_token: str | None = None
    refresh_token: str | None = None
    expires_at: str | None = None
    token_endpoint: str | None = None
    revocation_endpoint: str | None = None
    oauth_client_id: str | None = None
    oauth_resource: str | None = None
    oauth_scope: str | None = None
    profile: str = DEFAULT_PROFILE
    config_path: Path | None = None

    def __repr__(self) -> str:
        at = "'[REDACTED]'" if self.access_token else "None"
        rt = "'[REDACTED]'" if self.refresh_token else "None"
        return (
            f"OAuthConfig(access_token={at}, refresh_token={rt}, expires_at={self.expires_at!r}, "
            f"token_endpoint={self.token_endpoint!r}, profile={self.profile!r})"
        )


@dataclass(frozen=True)
class ResolvedConfig:
    """The configuration a client ended up with, and where each value came from."""

    base_url: str
    api_key: str | None
    profile: str
    sources: dict[str, str] = field(default_factory=dict)
    oauth: OAuthConfig | None = None

    def __repr__(self) -> str:
        key = "None" if self.api_key is None else f"'{_mask(self.api_key)}'"
        return f"ResolvedConfig(base_url={self.base_url!r}, api_key={key}, profile={self.profile!r})"


def _mask(secret: str) -> str:
    return "" if not secret else f"{secret[:6]}…" if len(secret) > 10 else "…"


def _opt_str(mapping: Mapping[str, Any], key: str) -> str | None:
    value = mapping.get(key)
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def parse_rfc3339(raw: str | None) -> float | None:
    """Parse an RFC 3339 / ISO 8601 timestamp into UTC epoch seconds."""
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.timestamp()


def format_rfc3339(epoch: float) -> str:
    """Format UTC epoch seconds as an RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`)."""
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def oauth_needs_refresh(
    access_token: str | None,
    expires_at: str | None,
    *,
    now: float | None = None,
    leeway: float = OAUTH_REFRESH_LEEWAY_S,
) -> bool:
    """True when an OAuth access token is missing, has an unparseable expiry, or expires within `leeway` seconds."""
    if not access_token or not access_token.strip():
        return True
    exp = parse_rfc3339(expires_at)
    if exp is None:
        return True
    current = time.time() if now is None else now
    return exp <= current + leeway


def oauth_lock_path(path: Path) -> Path:
    """Sibling OS lockfile path for cross-process OAuth refresh coordination."""
    return Path(f"{path}.lock")


@contextlib.contextmanager
def oauth_config_lock(path: Path | None) -> Iterator[None]:
    """Acquire an exclusive cross-process OS file lock on ``<path>.lock``.

    The lockfile is intentionally never unlinked so concurrent processes always
    synchronize on the same inode.
    """
    if path is None:
        yield
        return
    parent = path.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            os.chmod(parent, 0o700)
    lock_path = oauth_lock_path(path)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    try:
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            locked = True
        elif _msvcrt is not None:  # pragma: no cover - Windows
            os.lseek(fd, 0, os.SEEK_SET)
            while True:
                try:
                    _msvcrt.locking(fd, _msvcrt.LK_LOCK, 1)
                    locked = True
                    break
                except OSError:
                    time.sleep(0.05)
        yield
    finally:
        if locked:
            try:
                if _fcntl is not None:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
                elif _msvcrt is not None:  # pragma: no cover - Windows
                    os.lseek(fd, 0, os.SEEK_SET)
                    _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        os.close(fd)


def load_oauth_tokens(path: Path, profile: str) -> tuple[str | None, str | None, str | None]:
    """Read ``(access_token, refresh_token, expires_at)`` for ``profile`` from disk."""
    try:
        raw = path.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return (None, None, None)
    if not raw.strip():
        return (None, None, None)
    try:
        data = json.loads(raw)
    except ValueError:
        return (None, None, None)
    if not isinstance(data, dict):
        return (None, None, None)
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        return (None, None, None)
    entry = profiles.get(profile)
    if not isinstance(entry, dict):
        return (None, None, None)
    return (
        _opt_str(entry, "access_token"),
        _opt_str(entry, "refresh_token"),
        _opt_str(entry, "expires_at"),
    )


def save_oauth_tokens(
    path: Path,
    profile: str,
    *,
    access_token: str,
    refresh_token: str | None = None,
    expires_at: str | None = None,
    oauth_scope: str | None = None,
) -> None:
    """Atomically persist refreshed OAuth tokens to `path` with mode 0600, preserving unrelated data."""
    data: dict[str, Any] = {}
    try:
        raw = path.read_text(encoding="utf-8")
        if raw.strip():
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                data = loaded
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError) as exc:
        raise GradConfigError(f"Cannot reload grad config file {path} before saving refreshed OAuth token: {exc}") from None

    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        profiles = {}
        data["profiles"] = profiles

    entry = profiles.get(profile)
    if not isinstance(entry, dict):
        entry = {}
        profiles[profile] = entry

    entry["access_token"] = access_token
    if refresh_token:
        entry["refresh_token"] = refresh_token
    if expires_at is not None:
        entry["expires_at"] = expires_at
    else:
        entry.pop("expires_at", None)
    if oauth_scope:
        entry["oauth_scope"] = oauth_scope

    parent = path.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            os.chmod(parent, 0o700)

    payload = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    tmp = parent / f".config.json.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(tmp, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        os.replace(tmp, path)
        if os.name == "posix":
            os.chmod(path, 0o600)
    except OSError as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise GradConfigError(f"Cannot write grad config file {path}: {exc}") from None


def _load_profile(path: Path, profile: str, *, required: bool) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if required:
            raise GradConfigError(f"Profile '{profile}' was requested but {path} does not exist; run `grad login`.") from None
        return {}
    except OSError as exc:
        raise GradConfigError(f"Cannot read grad config file {path}: {exc}") from None
    if not text.strip():
        if required:
            raise GradConfigError(f"Profile '{profile}' is not in {path} (profiles: none).")
        return {}
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise GradConfigError(f"Malformed grad config file {path}: {exc}. Fix it or run `grad login` again.") from None
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, dict):
        raise GradConfigError(f'Malformed grad config file {path}: expected {{"profiles": {{"{profile}": {{...}}}}}}.')
    entry = profiles.get(profile)
    if entry is None:
        if required:
            known = ", ".join(sorted(str(k) for k in profiles)) or "none"
            raise GradConfigError(f"Profile '{profile}' is not in {path} (profiles: {known}).")
        return {}
    if not isinstance(entry, dict):
        raise GradConfigError(f"Malformed profile '{profile}' in {path}: expected an object.")
    has_secret = bool(entry.get("api_key") or entry.get("access_token") or entry.get("refresh_token"))
    if has_secret and os.name == "posix":
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
        except OSError:
            mode = 0
        if mode & 0o077:
            warnings.warn(
                f"grad config file {path} has permissions {oct(mode)}; run `chmod 600 {path}` to protect saved API keys.",
                UserWarning,
                stacklevel=3,
            )
    return entry


def missing_key_message(base_url: str) -> str:
    """The error every SDK and the CLI give when no API key is configured for a remote server."""
    return (
        f"No API key for {base_url}: run `grad login`, set {ENV_API_KEY}, "
        f"or export {ENV_PROFILE}=local to use a `grad local up` stack."
    )


def strip_api_suffix(base_url: str) -> str:
    """Drop a trailing ``/v1`` (the SDK adds it), warning once so the config gets fixed."""
    if base_url.endswith("/v1"):
        warnings.warn(
            f"base_url {base_url!r} ends in /v1; the SDK adds /v1 itself, so it was dropped.",
            stacklevel=4,
        )
        return base_url[: -len("/v1")]
    return base_url


def resolve_config(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    profile: str | None = None,
    config_path: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    require_key: bool = True,
) -> ResolvedConfig:
    """Resolve ``base_url`` and ``api_key``; every SDK and the CLI use this precedence.

    1. explicit arguments (``api_key=``, ``base_url=``);
    2. an explicitly selected profile (``profile=`` or ``GRADIATED_PROFILE``);
    3. ``GRADIATED_API_KEY`` / ``GRADIATED_BASE_URL``;
    4. the ``default`` profile of the ``grad login`` config file;
    5. ``https://api.gradiated.com``.

    A key saved in a profile is only sent to that profile's own base URL. A selected
    profile that does not exist is an error. ``api_key=""`` explicitly disables
    authentication (for auth-less servers). When no key is found and the server is not
    on loopback, this raises :class:`GradConfigError` before any request is sent.
    """
    env = os.environ if env is None else env
    sources: dict[str, str] = {}

    explicit = profile or env.get(ENV_PROFILE) or None
    name = explicit or DEFAULT_PROFILE
    path = Path(config_path) if config_path is not None else default_config_path(env)
    env_key_primary = env.get(ENV_API_KEY)
    env_key_alt = env.get(ENV_API_KEY_ALT)
    env_key = env_key_primary or env_key_alt or None
    env_key_name = ENV_API_KEY if env_key_primary else ENV_API_KEY_ALT
    covered = (base_url is not None or bool(env.get(ENV_BASE_URL))) and (api_key is not None or bool(env_key))
    entry = {} if covered and explicit is None else _load_profile(path, name, required=explicit is not None)
    file_url = _opt_str(entry, "base_url")
    file_key = _opt_str(entry, "api_key")
    file_access_token = _opt_str(entry, "access_token")
    file_refresh_token = _opt_str(entry, "refresh_token")
    file_token_endpoint = _opt_str(entry, "token_endpoint")
    has_file_oauth = bool(file_access_token or file_refresh_token)
    file_src = f"config:{path}#{name}"

    resolved_url: str | None = None
    if base_url is not None:
        resolved_url, sources["base_url"] = base_url, "argument"
    elif explicit is not None and file_url:
        resolved_url, sources["base_url"] = file_url, file_src
    elif env.get(ENV_BASE_URL):
        resolved_url, sources["base_url"] = env[ENV_BASE_URL], f"env:{ENV_BASE_URL}"
    elif file_url:
        resolved_url, sources["base_url"] = file_url, file_src
    else:
        resolved_url, sources["base_url"] = DEFAULT_BASE_URL, "default"
    normalized = strip_api_suffix(normalize_base_url(resolved_url))

    # A saved key or OAuth session belongs to its profile's server: never send it anywhere else.
    owner = strip_api_suffix(normalize_base_url(file_url)) if file_url else DEFAULT_BASE_URL
    same_owner = owner == normalized
    usable_file_key = file_key if file_key and same_owner else None
    usable_oauth_token = file_access_token if file_access_token and same_owner else None
    usable_oauth: OAuthConfig | None = None
    if has_file_oauth and same_owner and not file_key:
        usable_oauth = OAuthConfig(
            access_token=file_access_token,
            refresh_token=file_refresh_token,
            expires_at=_opt_str(entry, "expires_at"),
            token_endpoint=file_token_endpoint,
            revocation_endpoint=_opt_str(entry, "revocation_endpoint"),
            oauth_client_id=_opt_str(entry, "oauth_client_id"),
            oauth_resource=_opt_str(entry, "oauth_resource"),
            oauth_scope=_opt_str(entry, "oauth_scope"),
            profile=name,
            config_path=path,
        )

    resolved_key: str | None = None
    resolved_oauth: OAuthConfig | None = None
    if api_key is not None:
        resolved_key, sources["api_key"] = api_key, "argument"
    elif explicit is not None and usable_file_key:
        resolved_key, sources["api_key"] = usable_file_key, file_src
    elif env_key:
        resolved_key, sources["api_key"] = env_key, f"env:{env_key_name}"
    elif usable_file_key:
        resolved_key, sources["api_key"] = usable_file_key, file_src
    elif usable_oauth is not None:
        resolved_oauth = usable_oauth
        resolved_key = usable_oauth_token
        sources["api_key"] = file_src

    if resolved_key is not None:
        resolved_key = resolved_key.strip()
        if any(ch.isspace() for ch in resolved_key):
            raise GradConfigError("The API key contains whitespace; check GRADIATED_API_KEY.")
    can_refresh_oauth = bool(resolved_oauth and resolved_oauth.refresh_token and resolved_oauth.token_endpoint)
    if not resolved_key:
        if require_key and resolved_key is None and not can_refresh_oauth and not is_loopback(normalized):
            note = ""
            if (file_key or has_file_oauth) and not same_owner:
                note = f" (the key saved in profile '{name}' belongs to {owner}, so it was not sent)"
            raise GradConfigError(missing_key_message(normalized) + note)
        resolved_key = None
    return ResolvedConfig(base_url=normalized, api_key=resolved_key, profile=name, sources=sources, oauth=resolved_oauth)
