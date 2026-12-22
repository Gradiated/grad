"""Resolve a launch lazily, after the script has elected to start training."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._errors import GradConfigError

if TYPE_CHECKING:
    from .client import Grad
    from ._models import Whoami


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def _source(root: Path) -> tuple[str, str] | None:
    url = _git(root, "remote", "get-url", "origin")
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+)", url, re.ASCII)
    if not match:
        return None
    return match[1].removesuffix(".git").lower(), _git(root, "rev-parse", "--show-prefix").rstrip("/")


def _link(root: Path, value: dict[str, Any]) -> None:
    state = root / ".grad"
    if state.is_symlink():
        raise GradConfigError("Refusing to link through a .grad symlink.")
    state.mkdir(exist_ok=True, mode=0o700)
    try:
        with (state / ".gitignore").open("x") as ignore:
            ignore.write("*\n")
    except FileExistsError:
        pass
    with tempfile.NamedTemporaryFile(dir=state, mode="w", delete=False) as tmp:
        json.dump(value, tmp)
    try:
        os.link(tmp.name, state / "project.json")
    except FileExistsError:
        if json.loads((state / "project.json").read_text()) != value:
            raise GradConfigError("Project association changed. Check grad projects list or run grad unlink.") from None
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def project_root(path: Path) -> Path:
    for root in (path, *path.parents):
        if (root / "grad.toml").is_file() or (root / ".grad/project.json").is_file():
            return root
        if (root / ".git").exists():
            break
    return path


def project_name(root: Path) -> str:
    file = root / "grad.toml"
    if file.is_symlink():
        raise GradConfigError("Expected a regular grad.toml")
    if not file.exists():
        name = re.sub("[^a-z0-9_-]+", "-", root.name.lower()).strip("-_")[:64] or "training"
        if name.startswith("prj_"):
            name = "project-" + name[4:60]
        with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as tmp:
            tmp.write(f'[project]\nname = "{name}"\n')
        try:
            os.link(tmp.name, file)
        except FileExistsError:
            pass
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    with file.open("rb") as stream:
        name = tomllib.load(stream).get("project", {}).get("name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 200 or not name.strip().isprintable():
        raise GradConfigError("Expected a valid [project] name in grad.toml.")
    return name.strip()


def _resolve(client: Grad, root: Path, who: Whoami | None = None) -> str:
    if isinstance(client.project, str) and client.project:
        index = client.wire.list_projects(name=client.project)
        if index.get("matched_name") != client.project or len(index["projects"]) != 1:
            raise GradConfigError("Unknown project. Check grad projects list.")
        return str(index["projects"][0]["id"])
    if who is None:
        who = client.whoami()
    ws = who.workspace_id
    target = {"workspace_id": ws, "base_url": client.base_url}
    state = root / ".grad"
    link = state / "project.json"
    if state.is_symlink() or link.is_symlink():
        raise GradConfigError("Expected a local .grad/project.json file.")
    if link.is_file():
        saved = json.loads(link.read_text())
        if any(saved.get(k) != v for k, v in target.items()):
            raise GradConfigError("Linked project belongs to another workspace or server. Switch profile or run grad unlink.")
        return str(saved["project_id"])

    source = state / "source.json"
    fork = json.loads(source.read_text()) if source.is_file() and not source.is_symlink() else {}
    slug = project_name(root)
    repo = _source(root)
    available = client.projects.list()
    matches = [
        p for p in available if repo and (str(p.get("repository") or "").lower(), p.get("directory") or "") == repo
    ]
    if len(matches) > 1:
        raise GradConfigError("Multiple projects match this repository path. Use grad link --project NAME.")
    if matches:
        project = matches[0]
    else:
        existing = next((p for p in available if p["name"] == slug), None)
        if existing and (existing.get("repository") or existing.get("origin") != fork.get("origin")):
            raise GradConfigError(f"Project {slug} has a different source. Use grad link --project NAME.")
        project = existing or client.projects.create(slug, origin=fork.get("origin"))
    _link(root, {**target, "project_id": project["id"], "name": project["name"]})
    print(f"Workspace  {who.workspace_name or ws}\nProject    {project['name']}\nLinked project", file=sys.stderr)
    return str(project["id"])


def prepare(client: Grad, body: dict[str, Any]) -> None:
    if "project_id" not in body:
        selected = client._submission_project()
        if selected is not None:
            body["project"] = selected
    script = os.getenv("GRAD_LAUNCH_SCRIPT")
    launch_id = os.getenv("GRAD_LAUNCH_ID")
    if body.get("mode") == "sample":
        return
    if not script or not launch_id:
        # A driver started with plain Python may supply its own launch.
        if isinstance(body.get("launch"), dict):
            _upstream(project_root(Path.cwd()), body["launch"])
        return
    root = project_root(Path(script).resolve().parent)
    if "project_id" not in body and "project" not in body and (root / ".grad/project.json").is_file():
        body["project_id"] = _resolve(client, root)
    launch = body.setdefault("launch", {})
    launch.setdefault("id", launch_id)
    entry = Path(script).resolve().relative_to(root).as_posix()
    launch.setdefault("script", entry)
    if "files" not in launch and os.getenv("GRAD_CAPTURE_SOURCE") == "1":
        paths = [entry, *(f for f in ("grad.toml", "requirements.txt", "pyproject.toml", "uv.lock") if (root / f).is_file())]
        launch["files"] = snapshot(paths, root=root)
    # A fork can sit inside another repository before its first commit.
    if (root / ".grad/source.json").is_file() and not _git(
        root, "--literal-pathspecs", "ls-tree", "HEAD", "--", entry, "grad.toml"
    ):
        _upstream(root, launch)
        return
    revision = _git(root, "rev-parse", "HEAD")
    if re.fullmatch("[0-9a-f]{40,64}", revision):
        launch["revision"] = revision
        launch["dirty"] = bool(_git(root, "status", "--porcelain", "--untracked-files=normal", "--", "."))


def _upstream(root: Path, launch: dict[str, Any]) -> None:
    # A materialized fork carries an upstream revision, not a clean-tree claim.
    source = root / ".grad/source.json"
    if source.is_file() and not source.is_symlink() and not source.parent.is_symlink():
        upstream = json.loads(source.read_text()).get("revision")
        if isinstance(upstream, str) and re.fullmatch("[0-9a-f]{40,64}", upstream):
            launch.setdefault("revision", upstream)


def snapshot(paths: list[str], *, root: Path | None = None) -> dict[str, str]:
    """Capture only explicitly selected UTF-8 project inputs, including local edits."""
    base = (root or Path.cwd()).resolve()
    files: dict[str, str] = {}
    size = 0
    for name in paths:
        path = base / name
        if (
            len(name) > 256 or len(files) >= 256
            or not all(re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]{0,127}", part) for part in name.split("/"))
            or path.suffix not in {".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".lock"}
            or any(part.lower() in {"venv", "__pycache__", "credentials.json", "secrets.json", "auth.json"} for part in name.split("/"))
            or not path.resolve().is_relative_to(base) or not path.is_file()
        ):
            raise GradConfigError(f"Unusable project input: {name}")
        with path.open("rb") as stream:
            raw = stream.read(800_001 - size)
        size += len(raw)
        if size > 800_000:
            raise GradConfigError("Project inputs exceed 800 KB.")
        text = raw.decode("utf-8")
        if re.search(r"(?im)-----BEGIN [A-Z ]*PRIVATE KEY|(?:password|token|secret|api[_-]?key)[\"']?\s*[:=]\s*[\"'][^\s\"']{6,}|https?://[^/\s]+:[^/\s]+@", text):
            raise GradConfigError(f"Possible credential in {name}. Remove it before capture.")
        files[name] = text
    return files


def current(client: Grad, directory: str = ".") -> str:
    """Resolve a cloud destination only once the caller opts into training."""
    return _resolve(client, project_root(Path(directory).resolve()))
