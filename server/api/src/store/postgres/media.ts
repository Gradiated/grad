import type { Clock } from "../../clock.js";
import { newId } from "../../ids.js";
import type { MediaRecord, MediaRepository } from "../types.js";
import type { Db, Row } from "./db.js";
import { iso, n } from "./mappers.js";
import { first, nowIso } from "./shared.js";

const toMedia = (r: Row): MediaRecord => ({
  id: String(r.id),
  workspace_id: String(r.workspace_id),
  kind: String(r.kind) as MediaRecord["kind"],
  mime: String(r.mime) as MediaRecord["mime"],
  sha256: String(r.sha256),
  size_bytes: n(r.size_bytes),
  storage_key: String(r.storage_key),
  created_at: iso(r.created_at),
});

export const createMediaRepository = (
  db: Db,
  clock: Clock,
): MediaRepository => ({
  upsert: async (input) => {
    const id = newId("med");
    const inserted = first(
      await db.query(
        `INSERT INTO grad_media
           (id, workspace_id, kind, mime, sha256, size_bytes, storage_key, created_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8::timestamptz)
         ON CONFLICT (workspace_id, sha256) DO NOTHING
         RETURNING *`,
        [
          id,
          input.workspaceId,
          input.kind,
          input.mime,
          input.sha256,
          input.sizeBytes,
          input.storageKey,
          nowIso(clock),
        ],
      ),
    );
    if (inserted) return { media: toMedia(inserted), created: true };

    const existing = first(
      await db.query(
        `SELECT * FROM grad_media WHERE workspace_id = $1 AND sha256 = $2`,
        [input.workspaceId, input.sha256],
      ),
    );
    if (!existing) {
      throw new Error(
        `Media upsert conflict without existing row for workspace '${input.workspaceId}'.`,
      );
    }

    return { media: toMedia(existing), created: false };
  },

  get: async (workspaceId, id) => {
    const row = first(
      await db.query(
        `SELECT * FROM grad_media WHERE workspace_id = $1 AND id = $2`,
        [workspaceId, id],
      ),
    );

    return row ? toMedia(row) : null;
  },

  getMany: async (workspaceId, ids) => {
    if (ids.length === 0) return [];
    const rows = await db.query(
      `SELECT * FROM grad_media WHERE workspace_id = $1 AND id = ANY($2::text[])`,
      [workspaceId, [...ids]],
    );

    return rows.map(toMedia);
  },
});
