import { expect, it, vi } from "vitest";
import { FakeServer, json, makeGrad } from "./helpers.js";

vi.mock("../src/core.js", async (original) => ({
  ...await original<typeof import("../src/core.js")>(),
  isNodeRuntime: () => false,
}));
const route = "/v1/datasets/example/records";
const record = (content: string) => ({ messages: [{ role: "user" as const, content }] });

it("closes the producer when a browser batch fails", async () => {
  const server = new FakeServer().on("POST", route, json({ detail: "invalid batch" }, 400));
  const closed = vi.fn();
  async function* records() {
    try {
      for (const content of ["a", "b", "c"]) yield record(content);
    } finally {
      closed();
    }
  }
  await expect(makeGrad(server).grad.datasets.push("example", records(), { batchSize: 1 })).rejects.toThrow(/invalid batch/);
  expect(closed).toHaveBeenCalledOnce();
});

it("reports the push error even when closing the producer waits for the caller", async () => {
  const server = new FakeServer().on("POST", route, json({ detail: "invalid batch" }, 400));
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  const closing = vi.fn();
  async function* records() {
    try {
      yield record("a");
      yield record("b");
    } finally {
      closing();
      await pending;
      throw new Error("cleanup failed");
    }
  }
  try {
    await expect(makeGrad(server).grad.datasets.push("example", records(), { batchSize: 1 })).rejects.toThrow(/invalid batch/);
    expect(closing).toHaveBeenCalledOnce();
  } finally {
    release();
  }
});
