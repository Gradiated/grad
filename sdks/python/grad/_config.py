"""Client configuration: arguments > selected profile > environment > default profile > Cloud.

* ``GRADIATED_API_KEY``, ``GRADIATED_BASE_URL`` and ``GRADIATED_PROFILE`` are read from the
  environment; a profile selected by ``GRADIATED_PROFILE`` wins over the other two.
* The grad config file, ``$XDG_CONFIG_HOME/gradiated/config.json`` (default
  ``~/.config/gradiated/config.json``), holds ``{"profiles": {"default": {"base_url", "api_key"}}}``;
  it is used for whatever the arguments and the environment leave unset.
* The default base URL is Gradiated Cloud, ``https://api.gradiated.com``.

With no key, use the matching CLI session through the Grad credential helper.
"""

from __future__ import annotations

import ipaddress
import json
import os
import stat
import urllib.parse
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ._errors import GradConfigError

DEFAULT_BASE_URL = "https://api.gradiated.com"
ENV_API_KEY = "GRADIATED_API_KEY"
ENV_API_KEY_ALT = "GRAD_API_KEY"
ENV_BASE_URL = "GRADIATED_BASE_URL"
ENV_PROFILE = "GRADIATED_PROFILE"
DEFAULT_PROFILE = "default"


def _cli_config_path(env: Mapping[str, str]) -> Path | None:
    xdg = env.get("XDG_CONFIG_HOME")
    if xdg and Path(xdg).is_absolute():
        return Path(xdg) / "gradiated" / "config.json"
    home = env.get("HOME", env.get("USERPROFILE"))
    return Path(home) / ".config" / "gradiated" / "config.json" if home else None


def _is_cli_config(path: Path) -> bool:
    cli_path = _cli_config_path(os.environ)
    if cli_path is None:
        return False
    if str(path) == str(cli_path):
        return True
    try:
        # Atomic saves replace one directory entry, leaving other hard links stale.
        target = path.resolve(strict=True)
        cli = cli_path.resolve(strict=True)
        # A refresh can replace the same directory entry between two stats.
        if str(target) == str(cli):
            return True
        # A file-level mount can override one entry in a shared directory.
        if not target.parent.samefile(cli.parent) or not target.samefile(cli):
            return False
        if target.name == cli.name:
            return True
        name = cli.name.casefold()
        if target.name.casefold() != name:
            return False
        # A case-insensitive alias has just one spelling in the directory.
        return sum(entry.name.casefold() == name for entry in cli.parent.iterdir()) == 1
    except (OSError, RuntimeError):
        return False


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    """Location of the grad config file for this environment."""
    env = os.environ if env is None else env
    # Keep Python's broader home lookup for profiles with saved API keys.
    path = _cli_config_path(env)
    if path is not None:
        return path
    home = env.get("USERPROFILE")
    return (Path(home) if home else Path.home()) / ".config" / "gradiated" / "config.json"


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
class ResolvedConfig:
    """The configuration a client ended up with, and where each value came from."""

    base_url: str
    api_key: str | None
    profile: str
    sources: dict[str, str] = field(default_factory=dict)
    login_session: str | None = field(default=None, repr=False)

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


def _load_profile(path: Path, profile: str | None, *, required: bool) -> tuple[str, dict[str, Any]]:
    fallback = profile or DEFAULT_PROFILE
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if required:
            raise GradConfigError(f"Profile '{fallback}' was requested but {path} does not exist; run `grad login`.") from None
        return fallback, {}
    except OSError as exc:
        raise GradConfigError(f"Cannot read grad config file {path}: {exc}") from None
    if not text.strip():
        if required:
            raise GradConfigError(f"Profile '{fallback}' is not in {path} (profiles: none).")
        return fallback, {}
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise GradConfigError(f"Malformed grad config file {path}: {exc}. Fix it or run `grad login` again.") from None
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, dict):
        raise GradConfigError(f'Malformed grad config file {path}: expected {{"profiles": {{"{fallback}": {{...}}}}}}.')
    resolved_name = profile or _opt_str(data, "default_profile") or DEFAULT_PROFILE
    entry = profiles.get(resolved_name)
    if entry is None:
        if required:
            known = ", ".join(sorted(str(k) for k in profiles)) or "none"
            raise GradConfigError(f"Profile '{resolved_name}' is not in {path} (profiles: {known}).")
        return resolved_name, {}
    if not isinstance(entry, dict):
        raise GradConfigError(f"Malformed profile '{resolved_name}' in {path}: expected an object.")
    if entry.get("api_key") and os.name == "posix":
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
    return resolved_name, entry


def missing_key_message(base_url: str) -> str:
    """Explain how to authenticate when a remote server has no matching credentials."""
    return (
        f"No API key for {base_url}: run grad login, pass api_key=, set {ENV_API_KEY}, "
        f"or export {ENV_PROFILE}=local after starting the workspace with `grad --profile local ui --no-open`."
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
    4. the ``default`` profile of the grad config file;
    5. ``https://api.gradiated.com``.

    API keys take precedence over a CLI login. A key saved in a profile is only sent to that profile's
    own base URL. A selected profile that does not exist is an error. ``api_key=""``
    explicitly disables authentication. Otherwise, when ``require_key`` is set and
    neither a key nor a login applies to a remote server, this raises
    :class:`GradConfigError` before sending a request.
    """
    env = os.environ if env is None else env
    sources: dict[str, str] = {}

    explicit = profile or env.get(ENV_PROFILE) or None
    path = Path(config_path) if config_path is not None else default_config_path(env)
    env_key_primary = env.get(ENV_API_KEY)
    env_key_alt = env.get(ENV_API_KEY_ALT)
    env_key = env_key_primary or env_key_alt or None
    env_key_name = ENV_API_KEY if env_key_primary else ENV_API_KEY_ALT
    covered = (base_url is not None or bool(env.get(ENV_BASE_URL))) and (api_key is not None or bool(env_key))
    name, entry = (DEFAULT_PROFILE, {}) if covered and explicit is None else _load_profile(path, explicit, required=explicit is not None)
    file_url = _opt_str(entry, "base_url")
    file_key = _opt_str(entry, "api_key")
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

    # A saved key belongs to its profile's server: never send it anywhere else.
    owner = strip_api_suffix(normalize_base_url(file_url)) if file_url else DEFAULT_BASE_URL
    same_owner = owner == normalized
    usable_file_key = file_key if file_key and same_owner else None

    resolved_key: str | None = None
    if api_key is not None:
        resolved_key, sources["api_key"] = api_key, "argument"
    elif explicit is not None and usable_file_key:
        resolved_key, sources["api_key"] = usable_file_key, file_src
    elif env_key:
        resolved_key, sources["api_key"] = env_key, f"env:{env_key_name}"
    elif usable_file_key:
        resolved_key, sources["api_key"] = usable_file_key, file_src

    if resolved_key is not None:
        resolved_key = resolved_key.strip()
        if any(ch.isspace() for ch in resolved_key):
            raise GradConfigError("The API key contains whitespace; check GRADIATED_API_KEY.")
    # The CLI inherits the process environment, even when the SDK was given
    # a custom mapping. Only select a session the helper can actually read.
    session = None
    if same_owner and resolved_key is None and _is_cli_config(path):
        session = _opt_str(entry, "oauth_session_id")
    if not resolved_key:
        if not session and require_key and resolved_key is None and not is_loopback(normalized):
            note = ""
            if file_key and not same_owner:
                note = f" (the key saved in profile '{name}' belongs to {owner}, so it was not sent)"
            raise GradConfigError(missing_key_message(normalized) + note)
        resolved_key = None
    # A credential is an API key: a `grad login` token passed as one is refused.
    if resolved_key is not None and resolved_key.startswith(("grada_", "gradr_")):
        raise GradConfigError(
            f"The API key is a `grad login` token ({resolved_key[:6]}…), not an API key: create a key "
            "(`grad keys create`, or in the console) and pass it as api_key= or GRADIATED_API_KEY."
        )
    return ResolvedConfig(base_url=normalized, api_key=resolved_key, profile=name, sources=sources, login_session=session)
