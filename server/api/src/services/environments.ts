import { createHash } from "node:crypto";

import type {
  CreateEnvironmentRequest,
  DeleteEnvironmentResponse,
  Environment,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { invalid, notFound } from "../errors.js";
import { newId } from "../ids.js";
import type { EnvironmentRecord, Page, PageRequest } from "../store/types.js";
import {
  inspectEnvironmentBundle,
  MAX_ENV_BUNDLE_BYTES,
} from "./environment-archive.js";

const BUNDLE_URL_TTL_SECONDS = 3600;
const BASE64_RE = /^[A-Za-z0-9+/]*={0,2}$/;

const decodeBundleBase64 = (raw: string): Buffer => {
  const cleaned = raw.replace(/\s+/g, "");
  if (!cleaned || cleaned.length % 4 !== 0 || !BASE64_RE.test(cleaned)) {
    throw invalid(
      "invalid_environment_bundle",
      "bundle_tar_gz_b64 must be valid base64.",
    );
  }

  const estimatedBytes = Math.floor((cleaned.length * 3) / 4);
  if (estimatedBytes > MAX_ENV_BUNDLE_BYTES + 4) {
    throw invalid(
      "invalid_environment_bundle",
      `Environment bundle exceeds the ${MAX_ENV_BUNDLE_BYTES / (1024 * 1024)} MiB decoded size limit.`,
    );
  }

  const bytes = Buffer.from(cleaned, "base64");
  if (bytes.byteLength === 0) {
    throw invalid(
      "invalid_environment_bundle",
      "bundle_tar_gz_b64 decoded to an empty payload.",
    );
  }
  if (bytes.byteLength > MAX_ENV_BUNDLE_BYTES) {
    throw invalid(
      "invalid_environment_bundle",
      `Environment bundle (${bytes.byteLength} bytes) exceeds the ${MAX_ENV_BUNDLE_BYTES / (1024 * 1024)} MiB decoded size limit.`,
    );
  }

  return bytes;
};

export const environmentBundleKey = (workspaceId: string, id: string): string =>
  `ws/${encodeURIComponent(workspaceId)}/environments/${id}/bundle.tar.gz`;

export const toPublicEnvironment = (
  record: EnvironmentRecord,
  bundleUrl?: string | null,
): Environment => ({
  id: record.id,
  workspace_id: record.workspace_id,
  name: record.name,
  version: record.version,
  format: record.format,
  bundle_sha256: record.bundle_sha256,
  bundle_bytes: record.bundle_bytes,
  task_count: record.task_count,
  tasks_meta: record.tasks_meta,
  default_spec: record.default_spec,
  requires_compose: record.requires_compose,
  created_at: record.created_at,
  ...(bundleUrl !== undefined ? { bundle_url: bundleUrl } : {}),
});

export interface EnvironmentService {
  create(
    workspaceId: string,
    request: CreateEnvironmentRequest,
  ): Promise<Environment>;
  list(
    workspaceId: string,
    filter: { name?: string | undefined; q?: string | undefined },
    page: PageRequest,
  ): Promise<Page<Environment>>;
  get(
    workspaceId: string,
    ref: string,
    options?: { includeBundleUrl?: boolean | undefined },
  ): Promise<Environment>;
  getRecord(workspaceId: string, ref: string): Promise<EnvironmentRecord>;
  delete(workspaceId: string, ref: string): Promise<DeleteEnvironmentResponse>;
}

export const createEnvironmentService = (
  deps: AppDependencies,
): EnvironmentService => {
  const { store, storage } = deps;

  const getRecord = async (
    workspaceId: string,
    ref: string,
  ): Promise<EnvironmentRecord> => {
    const decoded = decodeURIComponent(ref);
    const record = await store.environments.get(workspaceId, decoded);
    if (!record) throw notFound("environment", decoded);

    return record;
  };

  return {
    create: async (workspaceId, request) => {
      const bytes = decodeBundleBase64(request.bundle_tar_gz_b64);
      const inspected = inspectEnvironmentBundle(bytes, {
        name: request.name,
        format: request.format,
        defaultSpec: request.default_spec,
      });

      const id = newId("env");
      const bundleKey = environmentBundleKey(workspaceId, id);
      const bundleSha256 = createHash("sha256").update(bytes).digest("hex");

      await storage.put(bundleKey, bytes, {
        contentType: "application/gzip",
      });

      try {
        const record = await store.environments.create({
          id,
          workspaceId,
          name: request.name,
          version: request.version,
          format: inspected.format,
          bundleKey,
          bundleSha256,
          bundleBytes: bytes.byteLength,
          taskCount: inspected.taskCount,
          tasksMeta: inspected.tasksMeta,
          defaultSpec: request.default_spec ?? {},
          requiresCompose: inspected.requiresCompose,
        });

        return toPublicEnvironment(record);
      } catch (error) {
        await storage.delete(bundleKey).catch(() => undefined);
        throw error;
      }
    },

    list: async (workspaceId, filter, page) => {
      const result = await store.environments.list(workspaceId, filter, page);

      return {
        data: result.data.map((r) => toPublicEnvironment(r)),
        next_cursor: result.next_cursor,
      };
    },

    get: async (workspaceId, ref, options) => {
      const record = await getRecord(workspaceId, ref);
      const bundleUrl = options?.includeBundleUrl
        ? await storage.presignDownload(
            record.bundle_key,
            BUNDLE_URL_TTL_SECONDS,
            {
              forClient: true,
              filename: `${record.name}-${record.version}.tar.gz`,
            },
          )
        : undefined;

      return toPublicEnvironment(record, bundleUrl);
    },

    getRecord,

    delete: async (workspaceId, ref) => {
      const decoded = decodeURIComponent(ref);
      const deleted = await store.environments.softDelete(workspaceId, decoded);
      if (!deleted) throw notFound("environment", decoded);

      return { id: deleted.id, deleted: true };
    },
  };
};
