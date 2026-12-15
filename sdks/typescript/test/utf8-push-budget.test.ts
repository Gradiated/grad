import { expect, it, vi } from "vitest";
import { FakeServer, json, makeGrad, wire } from "./helpers.js";

vi.mock("../src/core.js", async (original) => ({
  ...await original<typeof import("../src/core.js")>(),
  isNodeRuntime: () => false,
}));
const route = "/v1/datasets/example/records";
const record = (content: string) => ({ messages: [{ role: "user" as const, content }] });

it("uses UTF-8 bytes for the browser batch budget", async () => {
  const server = new FakeServer().on("POST", route, json(wire("dataset.json")));
  const records = ["界".repeat(100), "語".repeat(100)].map(record);
  await makeGrad(server).grad.datasets.push("example", records, { maxBatchBytes: 550 });
  const calls = server.callsTo("POST", route);
  expect(calls).toHaveLength(2);
  expect(calls.map(call => JSON.parse(call.body!).records)).toEqual(records.map(item => [item]));
});
