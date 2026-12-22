"""Workspace grouping for training launched with an explicit project selection."""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from ._errors import GradConfigError

if TYPE_CHECKING:
    from .client import Grad

_WORKSPACE = r"/api/v1/workspaces/[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}"
_RUN = r"(?:run|trn)_[a-zA-Z0-9_-]{1,100}"
_PROJECT_ROUTE = re.compile(_WORKSPACE + rf"/(?:training-projects|training-runs/{_RUN}/project)")


def project_route(path: str) -> bool:
    return _PROJECT_ROUTE.fullmatch(path) is not None


def resolve(client: Grad) -> tuple[str, str] | None:
    name = client.project
    if name is None:
        return None
    if not name.strip():
        raise GradConfigError("Expected a workspace project name.")
    base = f"/api/v1/workspaces/{client.whoami().workspace_id}"
    if not re.fullmatch(_WORKSPACE, base):
        raise GradConfigError("Workspace projects require a Gradiated workspace.")
    index = client._transport.request("GET", base + "/training-projects")
    for item in index["projects"]:
        if item["name"] == name.strip() and isinstance(item["id"], str):
            return base, item["id"]
    raise GradConfigError(f"Project {name!r} not found in this workspace. Check grad projects list.")


def assign(client: Grad, target: tuple[str, str] | None, run_id: str) -> None:
    if target is None:
        return
    base, project_id = target
    # Training has started. A failed membership update must not invite another launch.
    try:
        if not re.fullmatch(_RUN, run_id):
            raise ValueError("Invalid run ID")
        result = client._transport.request(
            "PUT", f"{base}/training-runs/{run_id}/project",
            json_body={"project_id": project_id, "initial": True},
        )
        if result["id"] != project_id:
            logging.getLogger(__name__).warning("Kept the existing project for %s.", run_id)
    except Exception:
        logging.getLogger(__name__).warning(
            "Training started (%r). Project assignment could not be confirmed. "
            "Use grad projects move with this ID. Do not resubmit.", run_id,
        )
