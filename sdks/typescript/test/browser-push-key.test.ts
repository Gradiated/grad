import { expect, it, vi } from "vitest";
import { FakeServer, json, makeGrad, wire } from "./helpers.js";

vi.mock("../src/core.js", async (original) => ({
  ...await original<typeof import("../src/core.js")>(),
  isNodeRuntime: () => false,
}));
const route = "/v1/datasets/example/records";
const record = (content: string) => ({ messages: [{ role: "user" as const, content }] });

it("reuses distinct idempotency keys per browser batch", async () => {
  const server = new FakeServer().on("POST", route, json(wire("dataset.json")));
  const { grad } = makeGrad(server);
  const records = ["a", "b", "c"].map(record);
  for (let i = 0; i < 2; i++) {
    await grad.datasets.push("example", records, { batchSize: 1, idempotencyKey: "replay-example" });
  }
  const keys = server.callsTo("POST", route).map(call => call.headers.get("idempotency-key"));
  expect(keys).toHaveLength(6);
  expect(new Set(keys.slice(0, 3)).size).toBe(3);
  expect(keys.slice(3)).toEqual(keys.slice(0, 3));
});
