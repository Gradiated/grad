import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { expect, it, vi } from "vitest";
import { packArtifact } from "../src/node/files.js";

it("packs a valid Unicode ustar path using a byte-valid split", async () => {
  const input = await mkdtemp(path.join(os.tmpdir(), "grad-artifact-input-"));
  try {
    const prefix = "p".repeat(140);
    const middle = "界".repeat(7);
    const file = "f".repeat(50);
    await mkdir(path.join(input, prefix, middle), { recursive: true });
    await writeFile(path.join(input, prefix, middle, file), "content");
    const packed = await packArtifact(input);
    try {
      const header = gunzipSync(await readFile(packed.path));
      const name = header.subarray(0, 100).toString().split("\0")[0];
      const directory = header.subarray(345, 500).toString().split("\0")[0];
      expect(`${directory}/${name}`).toBe(`${prefix}/${middle}/${file}`);
    } finally {
      await packed.cleanup();
    }
  } finally {
    await rm(input, { recursive: true, force: true });
  }
});

it("cleans up staging when packaging fails", async () => {
  const temp = await mkdtemp(path.join(os.tmpdir(), "grad-artifact-staging-"));
  vi.stubEnv(process.platform === "win32" ? "TEMP" : "TMPDIR", temp);
  try {
    const invalid = path.join(temp, "f".repeat(101));
    await writeFile(invalid, "content");
    await expect(packArtifact(invalid)).rejects.toMatchObject({ code: "path_too_long" });
    expect(await readdir(temp)).toEqual([path.basename(invalid)]);
  } finally {
    vi.unstubAllEnvs();
    await rm(temp, { recursive: true, force: true });
  }
});
