import type {
  CreateEnvironmentRequest,
  DeleteEnvironmentResponse,
  Environment as EnvironmentData,
  EnvironmentFormat,
} from "../generated/models.js";
import type { RequestOptions } from "../transport.js";
import { isNodeRuntime, type Core } from "../core.js";
import { GradUsageError } from "../errors.js";
import { Paginator } from "../pagination.js";
import { artifactName } from "./artifacts.js";

export type EnvironmentRef = string | { id: string } | { name: string; version: string };

export const environmentRef = (ref: EnvironmentRef): string => {
  if (typeof ref === "string") return ref;
  if ("name" in ref && "version" in ref) return `${ref.name}@${ref.version}`;
  return (ref as { id: string }).id;
};

export interface EnvironmentListOptions extends RequestOptions {
  name?: string | undefined;
  q?: string | undefined;
  limit?: number | undefined;
}

export interface EnvironmentGetOptions extends RequestOptions {
  includeBundleUrl?: boolean | undefined;
}

export interface EnvironmentPushOptions extends RequestOptions {
  name?: string | undefined;
  version?: string | undefined;
  format?: EnvironmentFormat | undefined;
  defaultSpec?: Record<string, unknown> | undefined;
}

export interface Environment extends EnvironmentData {}
export class Environment {
  readonly #core: Core;

  constructor(core: Core, data: EnvironmentData) {
    this.#core = core;
    Object.assign(this, data);
  }

  get ref(): string {
    return `${this.name}@${this.version}`;
  }

  async refresh(options?: EnvironmentGetOptions): Promise<this> {
    Object.assign(
      this,
      await this.#core.api.getEnvironment(
        this.id,
        options?.includeBundleUrl !== undefined
          ? { includeBundleUrl: options.includeBundleUrl }
          : undefined,
        options,
      ),
    );
    return this;
  }

  async delete(options?: RequestOptions): Promise<DeleteEnvironmentResponse> {
    return this.#core.api.deleteEnvironment(this.id, options);
  }
}

export class EnvironmentsResource {
  readonly #core: Core;

  constructor(core: Core) {
    this.#core = core;
  }

  async create(
    body: CreateEnvironmentRequest,
    options?: RequestOptions,
  ): Promise<Environment> {
    return new Environment(
      this.#core,
      await this.#core.api.createEnvironment(body, options),
    );
  }

  /**
   * Pack a local environment directory (or `.tar.gz`), upload it via a presigned
   * `environment_bundle` upload ticket, and register it (`POST /v1/environments`).
   */
  async push(
    path: string,
    options: EnvironmentPushOptions = {},
  ): Promise<Environment> {
    if (!isNodeRuntime()) {
      throw new GradUsageError(
        "environments.push reads files from disk and needs Node.js.",
        "node_only",
      );
    }
    const { name, version, format, defaultSpec, ...request } = options;
    const envName = name ?? artifactName(path);
    const { describeFile, packArtifact } = await import("../node/files.js");
    const packed = await packArtifact(path);
    try {
      const file = await describeFile(packed.path);
      const ticket = await this.#core.api.createUpload(
        {
          purpose: "environment_bundle",
          filename: file.filename,
          sizeBytes: file.sizeBytes,
          sha256: file.sha256,
        },
        request,
      );
      const put = await this.#core.upload(
        ticket.url,
        ticket.headers,
        { path: file.path, sizeBytes: file.sizeBytes },
        request,
      );
      await put.cancel();
      return await this.create(
        {
          name: envName,
          uploadId: ticket.uploadId,
          ...(version !== undefined ? { version } : {}),
          ...(format !== undefined ? { format } : {}),
          ...(defaultSpec !== undefined ? { defaultSpec } : {}),
        },
        request,
      );
    } finally {
      await packed.cleanup();
    }
  }

  list(options: EnvironmentListOptions = {}): Paginator<Environment> {
    const { name, q, limit, ...request } = options;
    return new Paginator<Environment>(async (cursor) => {
      const page = await this.#core.api.listEnvironments(
        {
          ...(name !== undefined ? { name } : {}),
          ...(q !== undefined ? { q } : {}),
          ...(limit !== undefined ? { limit } : {}),
          ...(cursor !== undefined ? { cursor } : {}),
        },
        request,
      );
      return {
        data: page.data.map((item) => new Environment(this.#core, item)),
        nextCursor: page.nextCursor,
      };
    });
  }

  async get(
    ref: EnvironmentRef,
    options?: EnvironmentGetOptions,
  ): Promise<Environment> {
    const { includeBundleUrl, ...request } = options ?? {};
    return new Environment(
      this.#core,
      await this.#core.api.getEnvironment(
        environmentRef(ref),
        includeBundleUrl !== undefined ? { includeBundleUrl } : undefined,
        request,
      ),
    );
  }

  async delete(
    ref: EnvironmentRef,
    options?: RequestOptions,
  ): Promise<DeleteEnvironmentResponse> {
    return this.#core.api.deleteEnvironment(environmentRef(ref), options);
  }
}
