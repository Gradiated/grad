import { KINDS } from "./contracts.js";
import type { Core } from "./core.js";
import { APIError, GradError, NotFoundError, type RawResponse } from "./transport.js";

/** Milliseconds `deploy` waits (by default) for serving to load and test the version. */
export const DEFAULT_DEPLOY_TIMEOUT_MS = 900_000;
/** Milliseconds between attempts while serving can't test the version yet. */
export const DEFAULT_DEPLOY_POLL_MS = 10_000;

/** A deploy could not finish: `deploy_unavailable` (self-hosted), `run_has_no_artifact`, `deploy_rejected` (serving refused the version) or `deploy_timeout`. */
export class DeployError extends GradError {
  readonly version: ModelVersion | undefined;
  readonly detail: string | undefined;

  constructor(message: string, code: string, extra: { version?: ModelVersion | undefined; detail?: string | undefined; cause?: unknown } = {}) {
    super(message, { code, cause: extra.cause });
    this.version = extra.version;
    this.detail = extra.detail;
  }
}

/** A version of a model served on Gradiated Cloud (the Cloud API's record). */
export interface ModelVersion {
  id: string;
  name: string;
  task: string;
  base_model_id: string;
  status: string;
  is_production: boolean;
  created_at: string;
  adapter: Record<string, unknown>;
  qualification?: { outcome: string; detail?: string } | undefined;
}

/** A deployed version. `status`: `serving` (promoted), `available` (tested, not promoted: call it as `model@version`) or `pending` (not tested yet; deploy again to keep waiting). */
export interface Deployment {
  /** The served model's name, e.g. `support-triage`. */
  model: string;
  /** The version's name. */
  version: string;
  /** The version's id. */
  id: string;
  status: "serving" | "available" | "pending";
  /** False when the artifact was already published (its version is returned). */
  created: boolean;
  artifact: string;
  /** The shape: `decision`, `router`, `embedding` or `chat`. */
  kind: string;
  /** `model@version`: pass it to `grad.decision`/`grad.router` to call this version. */
  ref: string;
  /** The gateway model id for raw calls: `org/model` once serving, else `org/model/version`. */
  servedAs: string;
  info: ModelVersion;
}

export interface DeployOptions {
  /** The model to publish under (default the artifact's name). */
  model?: string | undefined;
  /** The version name (default the artifact's version). */
  version?: string | undefined;
  /** Make it the production version (default true). */
  promote?: boolean | undefined;
  /** Wait for serving to test the version (default true), up to `timeoutMs`. */
  wait?: boolean | undefined;
  timeoutMs?: number | undefined;
  pollMs?: number | undefined;
}

type ArtifactLike = { id: string; name: string; format?: string | null | undefined };
type RunLike = { id: string; status: string; artifact_id?: string | null | undefined; artifactId?: string | null | undefined };

/** `grad deploy` as an SDK call: publish (idempotent), wait for the serving check, promote. Gradiated Cloud only. */
export const deploy = async (core: Core, ref: string | ArtifactLike | RunLike, options: DeployOptions = {}): Promise<Deployment> => {
  const whoami = (await core.transport.json({ method: "GET", path: "/v1/whoami", requiresWorkspaceKey: true })) as { deployment_mode?: string };
  if (whoami.deployment_mode !== "cloud") {
    throw new DeployError(
      `deploy is Gradiated Cloud only: ${await core.baseURL()} is a ${whoami.deployment_mode ?? "self-hosted"} grad server, which trains models but doesn't serve them. Download the artifact and serve it yourself: docs/ARTIFACT_FORMATS.md has a reference loader for every format.`,
      "deploy_unavailable",
    );
  }
  const artifact = await resolve(core, ref);
  const served = options.model ?? artifact.name;
  const credential = (await core.transport.json({ method: "GET", path: "/api/v1/credentials/current" })) as Record<string, unknown>;
  const workspace = String(credential.workspace_id ?? "");
  const org = String(credential.organization_slug ?? "");
  const base = `/api/v1/workspaces/${encodeURIComponent(workspace)}/models/${encodeURIComponent(served)}`;
  const wait = options.wait ?? true;
  const pollMs = options.pollMs ?? DEFAULT_DEPLOY_POLL_MS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_DEPLOY_TIMEOUT_MS;
  const deadline = Date.now() + timeoutMs;
  const label = typeof ref === "string" ? ref : ref.id;
  const timedOut = () => new DeployError(`No serving capacity could test the version within ${timeoutMs / 1000}s. Deploy ${label} again: it returns the same version and tests it again.`, "deploy_timeout");
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

  let version: ModelVersion;
  let created: boolean;
  let outcome: string;
  for (;;) {
    const response: RawResponse = await core.transport.raw({ method: "POST", path: `${base}/versions`, json: { artifact: artifact.id, ...(options.version ? { name: options.version } : {}) } });
    const record = (await new Response(response.body).json()) as Omit<ModelVersion, "task"> & { model: string };
    version = { ...record, task: record.model };
    created = response.status === 201;
    outcome = version.qualification?.outcome ?? "";
    if (outcome === "rejected") throw rejected(version, version.qualification?.detail);
    if (outcome !== "pending" || !wait) break;
    if (Date.now() >= deadline) throw timedOut();
    await sleep(pollMs);
  }

  let status: Deployment["status"] = outcome === "passed" ? "available" : "pending";
  if (options.promote ?? true) {
    for (;;) {
      try {
        await core.transport.json({ method: "PUT", path: `${base}/production`, json: { version_id: version.id } }, { maxRetries: 0 });
        status = "serving";
        version = { ...version, is_production: true };
        break;
      } catch (error) {
        if (!(error instanceof APIError)) throw error;
        if (error.status === 409) throw rejected(version, error.detail, error);
        if (error.status !== 503) throw error;
        if (!wait) {
          status = "pending";
          break;
        }
        if (Date.now() >= deadline) throw timedOut();
        await sleep(pollMs);
      }
    }
  }
  return {
    model: served,
    version: version.name,
    id: version.id,
    status,
    created,
    artifact: artifact.id,
    kind: KINDS[artifact.format ?? ""] ?? "chat",
    ref: `${served}@${version.name}`,
    servedAs: status === "serving" ? `${org}/${served}` : `${org}/${served}/${version.name}`,
    info: version,
  };
};

const rejected = (version: ModelVersion, detail: string | undefined, cause?: unknown): DeployError =>
  new DeployError(`Serving rejected version '${version.name}'${detail ? `: ${detail}` : ""}. Check that the artifact was trained with the current recipe, then retrain if needed.`, "deploy_rejected", { version, detail, cause });

const getArtifact = async (core: Core, id: string): Promise<ArtifactLike> => (await core.transport.json({ method: "GET", path: `/v1/artifacts/${encodeURIComponent(id)}` })) as ArtifactLike;

const runArtifact = async (core: Core, run: RunLike): Promise<ArtifactLike> => {
  const id = run.artifact_id ?? run.artifactId;
  if (!id) throw new DeployError(`Run '${run.id}' has no artifact to deploy (status ${run.status}): a run releases one when it completes.`, "run_has_no_artifact");
  return getArtifact(core, id);
};

/** An artifact (`name@version`, `name@latest`, an Artifact), a run (id, name or Run object) and its artifact, else an artifact name (its latest version). */
const resolve = async (core: Core, ref: string | ArtifactLike | RunLike): Promise<ArtifactLike> => {
  if (typeof ref !== "string") {
    if ("status" in ref) return runArtifact(core, ref);
    return ref;
  }
  const name = ref.trim();
  if (name === "") throw new TypeError("deploy() takes an artifact ('name@version'), a run id or name, or an Artifact or Run.");
  if (name.includes("@")) return getArtifact(core, name);
  try {
    return await runArtifact(core, (await core.transport.json({ method: "GET", path: `/v1/runs/${encodeURIComponent(name)}` })) as RunLike);
  } catch (error) {
    if (error instanceof NotFoundError) return getArtifact(core, `${name}@latest`);
    throw error;
  }
};
