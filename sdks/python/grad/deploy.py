"""Deploy a trained artifact on Gradiated Cloud: ``client.deploy(...)``, the SDK form of ``grad deploy``.

It publishes the artifact as a version of a served model (the console's Deploy), optionally waits
while serving loads and tests the version, and promotes it to production. Publishing is idempotent:
the same artifact returns its version and tests it again. Routers (``router_bundle``), decision
models (``decision_bundle``), embedding models and LoRA chat models deploy the same way.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from ._errors import GradAPIError, GradError, NotFoundError
from ._models import Artifact, Run
from .contracts import KINDS

if TYPE_CHECKING:
    from .client import Grad

__all__ = ["DEFAULT_DEPLOY_TIMEOUT", "DeployError", "Deployment", "ModelVersion", "Qualification"]

DEFAULT_DEPLOY_TIMEOUT = 900.0
"""Seconds ``deploy(wait=True)`` waits for serving to load and test the version."""

DEFAULT_POLL_INTERVAL = 10.0
"""Seconds between attempts while serving can't test the version yet."""


class DeployError(GradError):
    """A deploy could not finish. ``code``: ``deploy_unavailable`` (a self-hosted server: deploy is
    Gradiated Cloud only), ``run_has_no_artifact``, ``deploy_rejected`` (serving refused the
    version; ``detail`` says why) or ``deploy_timeout`` (no serving capacity tested it in time; deploy
    again to keep waiting). ``version`` is the published version when there is one."""

    def __init__(self, message: str, *, code: str, version: ModelVersion | None = None, detail: str | None = None) -> None:
        super().__init__(message, code=code)
        self.version = version
        self.detail = detail


@dataclass(frozen=True)
class Qualification:
    """The serving check a publish ran: ``passed``, ``rejected`` or ``pending`` (no capacity yet)."""

    outcome: str
    detail: str | None = None


@dataclass(frozen=True)
class ModelVersion:
    """A version of a model served on Gradiated Cloud."""

    id: str
    name: str
    task: str = ""
    """The served model the version belongs to."""
    base_model_id: str = ""
    status: str = ""
    is_production: bool = False
    created_at: str = ""
    adapter: dict[str, Any] = field(default_factory=dict)
    """What the version serves: its format, source artifact and (routers) candidates or (decision models) questions."""
    qualification: Qualification | None = None

    @classmethod
    def from_api(cls, data: Mapping[str, Any]) -> ModelVersion:
        q = data.get("qualification")
        adapter = data.get("adapter")
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or ""),
            task=str(data.get("model") or data.get("task") or ""),
            base_model_id=str(data.get("base_model_id") or ""),
            status=str(data.get("status") or ""),
            is_production=data.get("is_production") is True,
            created_at=str(data.get("created_at") or ""),
            adapter=dict(adapter) if isinstance(adapter, Mapping) else {},
            qualification=Qualification(str(q.get("outcome") or ""), q.get("detail") if isinstance(q.get("detail"), str) else None)
            if isinstance(q, Mapping)
            else None,
        )


@dataclass(frozen=True)
class Deployment:
    """A deployed version. ``status`` is ``serving`` (promoted: calls to ``model`` reach it),
    ``available`` (tested, not promoted: call it as ``model@version``) or ``pending`` (serving hasn't
    tested it yet; deploy again to keep waiting)."""

    model: str
    """The served model's name, e.g. ``support-triage``."""
    version: str
    """The version's name."""
    status: str
    created: bool
    """``False`` when the artifact was already published (its version is returned)."""
    artifact: str
    kind: str
    """The shape: ``decision``, ``router``, ``embedding`` or ``chat``."""
    org: str
    info: ModelVersion
    """The Cloud API's version record."""

    @property
    def id(self) -> str:
        """The version's id."""
        return self.info.id

    @property
    def ref(self) -> str:
        """``model@version``: pass it to ``client.decision``/``client.router`` to call this version."""
        return f"{self.model}@{self.version}"

    @property
    def served_as(self) -> str:
        """The gateway model id for raw ``/v1/systemone`` or OpenAI-compatible calls: ``org/model``
        once serving, else ``org/model/version``."""
        return f"{self.org}/{self.model}" if self.status == "serving" else f"{self.org}/{self.model}/{self.version}"


def deploy(
    client: Grad,
    artifact_or_run: Any,
    *,
    model: str | None = None,
    version: str | None = None,
    promote: bool = True,
    wait: bool = True,
    timeout: float = DEFAULT_DEPLOY_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
) -> Deployment:
    """See :meth:`grad.Grad.deploy`."""
    if client._transport.uses_training_login():
        raise DeployError("Deployment requires a workspace API key. Set GRADIATED_API_KEY.", code="api_key_required")
    clock = client._transport.clock
    whoami = client.whoami()
    if whoami.deployment_mode != "cloud":
        raise DeployError(
            f"deploy is Gradiated Cloud only: {client.base_url} is a {whoami.deployment_mode or 'self-hosted'} grad server, "
            "which trains models but doesn't serve them. Download the artifact (client.artifacts.download) and serve it "
            "yourself: docs/ARTIFACT_FORMATS.md has a reference loader for every format.",
            code="deploy_unavailable",
        )
    artifact = _resolve(client, artifact_or_run)
    served = model or artifact.name
    credential = _json(client, "GET", "/api/v1/credentials/current")[1]
    workspace, org = str(credential.get("workspace_id") or ""), str(credential.get("organization_slug") or "")
    base = f"/api/v1/workspaces/{quote(workspace, safe='')}/models/{quote(served, safe='')}"
    deadline = clock.monotonic() + timeout
    reference = _reference(artifact_or_run)

    def timed_out() -> DeployError:
        return DeployError(
            f"No serving capacity could test the version within {timeout:g}s. Deploy {reference} again: it returns the "
            "same version and tests it again.",
            code="deploy_timeout",
        )

    body: dict[str, Any] = {"artifact": artifact.id}
    if version is not None:
        body["name"] = version
    while True:
        status, data = _json(client, "POST", f"{base}/versions", body)
        published, created = ModelVersion.from_api(data), status == 201
        outcome = published.qualification.outcome if published.qualification else ""
        if outcome == "rejected":
            raise _rejected(published, published.qualification.detail if published.qualification else None)
        if outcome != "pending" or not wait:
            break
        if clock.monotonic() >= deadline:
            raise timed_out()
        clock.sleep(poll_interval)

    state = "available" if outcome == "passed" else "pending"
    if promote:
        while True:
            try:
                _json(client, "PUT", f"{base}/production", {"version_id": published.id})
                state = "serving"
                published = _promoted(published)
                break
            except GradAPIError as exc:
                if exc.status == 409:
                    raise _rejected(published, exc.detail) from exc
                if exc.status != 503:
                    raise
                if not wait:
                    state = "pending"
                    break
                if clock.monotonic() >= deadline:
                    raise timed_out() from exc
                clock.sleep(poll_interval)

    return Deployment(
        model=served,
        version=published.name,
        status=state,
        created=created,
        artifact=artifact.id,
        kind=KINDS.get(str(artifact.format), "chat"),
        org=org,
        info=published,
    )


def _resolve(client: Grad, ref: Any) -> Artifact:
    """The artifact a reference names: an Artifact or Run object, ``name@version``/``name@latest``
    (an artifact id), else a run (id or name) and its released artifact, else an artifact name."""
    if isinstance(ref, Artifact):
        return ref
    if isinstance(ref, Run):
        return _run_artifact(client, ref)
    if not isinstance(ref, str) or not ref.strip():
        raise TypeError("deploy() takes an artifact ('name@version'), a run id or name, or an Artifact or Run object.")
    ref = ref.strip()
    if "@" in ref:
        return client.artifacts.get(ref)
    try:
        run = client.runs.get(ref)
    except NotFoundError:
        return client.artifacts.get(f"{ref}@latest")
    return _run_artifact(client, run)


def _run_artifact(client: Grad, run: Run) -> Artifact:
    if not run.artifact_id:
        raise DeployError(
            f"Run {run.id!r} has no artifact to deploy (status {run.status}): a run releases one when it completes.",
            code="run_has_no_artifact",
        )
    return client.artifacts.get(run.artifact_id)


def _reference(ref: Any) -> str:
    return ref if isinstance(ref, str) else str(getattr(ref, "id", ref))


def _rejected(version: ModelVersion, detail: str | None) -> DeployError:
    return DeployError(
        f"Serving rejected version {version.name!r}{f': {detail}' if detail else ''}. Check that the artifact was trained "
        "with the current recipe, then retrain if needed.",
        code="deploy_rejected",
        version=version,
        detail=detail,
    )


def _promoted(version: ModelVersion) -> ModelVersion:
    return ModelVersion(**{**version.__dict__, "is_production": True})


def _json(client: Grad, method: str, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
    """One Cloud API call: its status (publish answers 201 when it creates a version) and JSON object."""
    transport = client._transport
    url = transport.url(path)
    payload = None if body is None else json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
    headers = transport._headers(
        accept="application/json",
        content_type="application/json" if payload is not None else None,
        extra=None,
        auth=True,
    )
    resp = transport._execute(method, url, headers=headers, timeout=transport.timeout, body=payload)
    data = transport._read(method, url, resp)
    try:
        parsed = json.loads(data.decode("utf-8-sig")) if data.strip() else {}
    except ValueError:
        parsed = {}
    return resp.status_code, parsed if isinstance(parsed, dict) else {}
