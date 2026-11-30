import { addSeconds } from "../clock.js";
import type { Artifact, ArtifactDownloadUrl } from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { notFound } from "../errors.js";
import type {
  ArtifactRecord,
  ListFilter,
  Page,
  PageRequest,
} from "../store/types.js";

/**
 * The immutable artifact registry: reading and downloading releases.
 * Releases are immutable and never deleted individually (only whole-workspace
 * purge removes a deleted workspace's artifacts); the orphaned-blob sweep
 * keeps every object a row references.
 */
export interface ArtifactService {
  /** A release (or checkpoint) by id or `name@version|latest`, else 404. */
  get(workspaceId: string, reference: string): Promise<ArtifactRecord>;
  /** Releases, newest first. */
  list(
    workspaceId: string,
    filter: ListFilter & { name?: string | undefined },
    page: PageRequest,
  ): Promise<Page<Artifact>>;
  /** A presigned GET of the bundle a browser or SDK downloads directly. */
  downloadUrl(
    workspaceId: string,
    reference: string,
  ): Promise<ArtifactDownloadUrl>;
  /** The bundle's bytes, streamed from storage, and the file name to save it as. */
  download(
    workspaceId: string,
    reference: string,
  ): Promise<{
    artifact: ArtifactRecord;
    filename: string;
    stream: ReadableStream<Uint8Array>;
  }>;
}

export const toPublicArtifact = ({
  storage_key: _key,
  ...artifact
}: ArtifactRecord): Artifact => artifact;

/** What a downloaded bundle is called: `support-router-2026-11-27-1.grad.tar.gz`. */
const bundleFilename = (a: { name: string; version: string }): string =>
  `${a.name}-${a.version}.grad.tar.gz`;

/** How long a download URL stays valid. */
const DOWNLOAD_URL_SECONDS = 900;

/**
 * Call inside the transaction that inserts a row referencing the blob `key`
 * (a release): holds it against deletes until that transaction ends, and
 * says whether the object is there. Checking before taking the lock could
 * pass just as a delete removes it.
 */
export const holdBlob = async (
  deps: Pick<AppDependencies, "store" | "storage">,
  key: string,
): Promise<boolean> => {
  await deps.store.artifacts.lockBlob(key, "shared");

  return (await deps.storage.head(key)) !== null;
};

/**
 * Deletes the blob `key` unless a row references it, under the blob lock (a
 * release created on it meanwhile keeps it). Returns whether it was deleted.
 */
export const deleteUnreferencedBlob = (
  deps: Pick<AppDependencies, "store" | "storage">,
  key: string,
): Promise<boolean> =>
  deps.store.transaction(async () => {
    await deps.store.artifacts.lockBlob(key, "exclusive");
    if ((await deps.store.unreferencedKeys([key])).length === 0) return false;
    await deps.storage.delete(key);

    return true;
  });

export const createArtifactService = (
  deps: AppDependencies,
): ArtifactService => {
  const { store, storage } = deps;

  const get = async (
    workspaceId: string,
    reference: string,
  ): Promise<ArtifactRecord> => {
    const artifact = await store.artifacts.get(workspaceId, reference);
    if (!artifact) throw notFound("artifact", reference);

    return artifact;
  };

  return {
    get,

    list: async (workspaceId, filter, page) => {
      const result = await store.artifacts.list(workspaceId, filter, page);

      return {
        data: result.data.map(toPublicArtifact),
        next_cursor: result.next_cursor,
      };
    },

    downloadUrl: async (workspaceId, reference) => {
      const artifact = await get(workspaceId, reference);
      const filename = bundleFilename(artifact);

      return {
        url: await storage.presignDownload(
          artifact.storage_key,
          DOWNLOAD_URL_SECONDS,
          { forClient: true, filename },
        ),
        expires_at: addSeconds(
          deps.clock.now(),
          DOWNLOAD_URL_SECONDS,
        ).toISOString(),
        sha256: artifact.sha256,
        size_bytes: artifact.size_bytes,
        filename,
      };
    },

    download: async (workspaceId, reference) => {
      const artifact = await get(workspaceId, reference);

      return {
        artifact,
        filename: bundleFilename(artifact),
        stream: await storage.getStream(artifact.storage_key),
      };
    },
  };
};
