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
