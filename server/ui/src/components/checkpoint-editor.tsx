import { useEffect, useMemo, useRef, useState } from "react";

import type { Checkpoint } from "@sdk/generated/models.js";

import {
  isCheckpointExpired,
  MAX_CHECKPOINT_METADATA_BYTES,
  MAX_CHECKPOINT_TTL_S,
  MIN_CHECKPOINT_TTL_S,
  updateCheckpoint,
  useApi,
  type UpdateCheckpointInput,
} from "../lib/api.js";
import { bytes, dateTime } from "../lib/format.js";
import { Banner, ErrorBanner, Segmented, useToast } from "./ui.js";

export type TtlChoice = "keep" | "1h" | "24h" | "7d" | "30d" | "custom" | "permanent";

const PRESET_SECONDS: Record<Exclude<TtlChoice, "keep" | "custom" | "permanent">, number> = {
  "1h": 3_600,
  "24h": 86_400,
  "7d": 604_800,
  "30d": 2_592_000,
};

const utf8ByteLength = (text: string): number => new TextEncoder().encode(text).length;

export const validateMetadataJson = (
  raw: string,
): { ok: true; value: Record<string, unknown>; sizeBytes: number } | { ok: false; error: string; sizeBytes: number } => {
  const trimmed = raw.trim();
  const text = trimmed || "{}";
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (e) {
    return { ok: false, error: `Invalid JSON: ${e instanceof Error ? e.message : String(e)}`, sizeBytes: utf8ByteLength(text) };
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { ok: false, error: "Metadata must be a JSON object (e.g. {\"tag\": \"best\"}).", sizeBytes: utf8ByteLength(text) };
  }
  const serialized = JSON.stringify(parsed);
  const sizeBytes = utf8ByteLength(serialized);
  if (sizeBytes > MAX_CHECKPOINT_METADATA_BYTES) {
    return {
      ok: false,
      error: `Metadata is ${bytes(sizeBytes)}; maximum is ${bytes(MAX_CHECKPOINT_METADATA_BYTES)}.`,
      sizeBytes,
    };
  }
  return { ok: true, value: parsed as Record<string, unknown>, sizeBytes };
};

export const parseCustomTtl = (raw: string): { ok: true; seconds: number } | { ok: false; error: string } => {
  const n = Number(raw.trim());
  if (!raw.trim() || !Number.isInteger(n) || n < MIN_CHECKPOINT_TTL_S || n > MAX_CHECKPOINT_TTL_S) {
    return { ok: false, error: `Custom TTL must be an integer between ${MIN_CHECKPOINT_TTL_S} and ${MAX_CHECKPOINT_TTL_S} seconds.` };
  }
  return { ok: true, seconds: n };
};

export interface CheckpointEditorProps {
  checkpointId: string;
  expiresAt?: string | null | undefined;
  metadata?: Record<string, unknown> | undefined;
  onSaved: (checkpoint: Checkpoint) => void;
  onClose: () => void;
}

/** Dialog to update a checkpoint's TTL (`ttl_s` or permanent `null`) and JSON metadata via `PATCH /v1/checkpoints/{id}`. */
export const CheckpointEditor = ({ checkpointId, expiresAt, metadata, onSaved, onClose }: CheckpointEditorProps) => {
  const api = useApi();
  const toast = useToast();
  const initialJson = useMemo(() => JSON.stringify(metadata ?? {}, null, 2), [metadata]);
  const [ttlChoice, setTtlChoice] = useState<TtlChoice>("keep");
  const [customSeconds, setCustomSeconds] = useState("86400");
  const [metaText, setMetaText] = useState(initialJson);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [expired, setExpired] = useState(false);
  const dialog = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    dialog.current?.querySelector<HTMLElement>("button, input, textarea")?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeRef.current();
    };
    addEventListener("keydown", onKey);
    return () => {
      removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);

  const metaCheck = useMemo(() => validateMetadataJson(metaText), [metaText]);
  const customCheck = useMemo(() => (ttlChoice === "custom" ? parseCustomTtl(customSeconds) : null), [ttlChoice, customSeconds]);
  const metaChanged = metaText.trim() !== initialJson.trim();
  const hasChange = ttlChoice !== "keep" || metaChanged;

  const canSave = !busy && !expired && hasChange && metaCheck.ok && (customCheck === null || customCheck.ok);

  const save = async () => {
    if (!canSave || !metaCheck.ok) return;
    const payload: UpdateCheckpointInput = {};
    if (ttlChoice === "permanent") payload.ttl_s = null;
    else if (ttlChoice === "custom") {
      if (!customCheck?.ok) return;
      payload.ttl_s = customCheck.seconds;
    } else if (ttlChoice !== "keep") {
      payload.ttl_s = PRESET_SECONDS[ttlChoice];
    }
    if (metaChanged) payload.metadata = metaCheck.value;

    setBusy(true);
    setError(null);
    try {
      const updated = await updateCheckpoint(api, checkpointId, payload);
      toast(`Updated checkpoint ${checkpointId}`);
      onSaved(updated);
      onClose();
    } catch (e) {
      if (isCheckpointExpired(e)) setExpired(true);
      setError(e);
      setBusy(false);
    }
  };

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={dialog} className="dialog dialog-wide" role="dialog" aria-modal="true" aria-labelledby="ckpt-editor-title">
        <h2 id="ckpt-editor-title">Edit checkpoint TTL &amp; metadata</h2>
        <div className="small muted">
          <span className="mono">{checkpointId}</span>
          {expiresAt !== undefined && (
            <>
              {" · "}
              {expiresAt ? `expires ${dateTime(expiresAt)}` : "permanent (never expires)"}
            </>
          )}
        </div>

        <div className="form">
          <div className="field-group">
            <span className="field-label">Expiration (TTL)</span>
            <Segmented<TtlChoice>
              label="Checkpoint TTL preset"
              value={ttlChoice}
              onChange={setTtlChoice}
              options={[
                { value: "keep", label: "Keep" },
                { value: "1h", label: "1h" },
                { value: "24h", label: "24h" },
                { value: "7d", label: "7d" },
                { value: "30d", label: "30d" },
                { value: "custom", label: "Custom" },
                { value: "permanent", label: "Make Permanent" },
              ]}
            />
            {ttlChoice === "permanent" && <div className="small muted">Sets ttl_s to null so this checkpoint never expires.</div>}
            {ttlChoice === "custom" && (
              <label className="field">
                TTL in seconds ({MIN_CHECKPOINT_TTL_S}–{MAX_CHECKPOINT_TTL_S})
                <input
                  id="ckpt-ttl-custom"
                  className="input mono"
                  type="number"
                  min={MIN_CHECKPOINT_TTL_S}
                  max={MAX_CHECKPOINT_TTL_S}
                  value={customSeconds}
                  onChange={(e) => setCustomSeconds(e.target.value)}
                />
              </label>
            )}
            {customCheck && !customCheck.ok && <div className="small error-text">{customCheck.error}</div>}
          </div>

          <label className="field">
            <span className="field-row">
              <span>User metadata (JSON object)</span>
              <span className={`mono small${metaCheck.sizeBytes > MAX_CHECKPOINT_METADATA_BYTES ? " error-text" : " faint"}`}>
                {bytes(metaCheck.sizeBytes)} / {bytes(MAX_CHECKPOINT_METADATA_BYTES)}
              </span>
            </span>
            <textarea
              id="ckpt-metadata-json"
              className="input textarea mono"
              rows={6}
              value={metaText}
              onChange={(e) => setMetaText(e.target.value)}
              spellCheck={false}
            />
          </label>
          {!metaCheck.ok && <div className="small error-text">{metaCheck.error}</div>}
        </div>

        {expired ? (
          <Banner tone="error">This checkpoint has expired (410) and can no longer be updated.</Banner>
        ) : (
          <ErrorBanner error={error} />
        )}

        <div className="actions">
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="button" className="btn primary" onClick={() => void save()} disabled={!canSave}>
            {busy && <span className="spinner" />}
            Save changes
          </button>
        </div>
      </div>
    </div>
  );
};
