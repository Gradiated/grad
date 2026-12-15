import { expect, it } from "vitest";

import { MemoryCacheBackend } from "../src/cache/index.js";
import type { AppDependencies } from "../src/deps.js";
import {
  createTrainerEndpointService,
  encodeFloat32Tensor,
  encodeInt32Tensor,
} from "../src/services/trainer-endpoint.js";
import type { TrainerService } from "../src/services/trainers.js";
import { ManualClock } from "./fixtures/clock.js";

const sessions = (
  clock = new ManualClock(),
  cacheBackend = new MemoryCacheBackend({ clock }),
  onSample?: () => Promise<void>,
) => {
  const result = {
    results: [
      {
        prompt_tokens: encodeInt32Tensor([7]),
        samples: [
          {
            tokens: encodeInt32Tensor([9]),
            logprobs: encodeFloat32Tensor([-0.5]),
            text: "ok",
            finish_reason: "stop",
          },
        ],
      },
    ],
  };
  const trainers = {
    get: async () => ({ id: "tr", model: "test", step: 0, next_seq: 1 }),
    submit: async () => ({ op: { id: "op" } }),
    getOp: async () => {
      await onSample?.();

      return { status: "done", result };
    },
  } as unknown as TrainerService;

  const service = createTrainerEndpointService(
    { clock } as unknown as AppDependencies,
    { trainers, cacheBackend },
  );

  return {
    turn: (sessionId: string) =>
      service.sampleTurn({
        workspaceId: "ws",
        trainerId: "tr",
        sessionId,
        explicitSession: true,
        messages: [{ role: "user", content: "hi" }],
        tools: null,
        snapshotSeq: null,
        maxTokens: 8,
        numSamples: 1,
        temperature: 1,
        topP: 1,
        topK: null,
        stop: null,
        seed: null,
        thinking: "off",
        preserveThinking: false,
        idPrefix: "call_",
        stream: false,
      }),
    list: (id?: string) => service.listTrajectories("ws", "tr", id),
    clear: (id?: string) => service.clearSessions("ws", "tr", id),
  };
};

it("lists and clears every concurrent first turn", async () => {
  const api = sessions();
  const ids = ["left", "right"];
  await Promise.all(ids.map(api.turn));

  expect((await api.list()).map((t) => t.session_id).sort()).toEqual(ids);
  expect(await api.clear()).toEqual({ cleared: 2 });
  for (const id of ids) expect(await api.list(id)).toEqual([]);
});

it("keeps the shared index current across replicas and active turns", async () => {
  const clock = new ManualClock();
  const backend = new MemoryCacheBackend({ clock });
  const a = sessions(clock, backend);
  const b = sessions(clock, backend);
  const reader = sessions(clock, backend);

  await a.turn("one");
  await b.turn("two");
  await a.turn("three");
  await Promise.all([a.turn("four"), b.turn("five")]);
  expect(await reader.list()).toHaveLength(5);

  clock.advanceSeconds(12 * 3600);
  await a.turn("one");
  clock.advanceSeconds(12 * 3600);
  expect(await sessions(clock, backend).list()).toMatchObject([
    { session_id: "one", turns: 2 },
  ]);
});

it("preserves sequential and overlapping turns across replicas", async () => {
  const clock = new ManualClock();
  const backend = new MemoryCacheBackend({ clock });
  const a = sessions(clock, backend);
  const b = sessions(clock, backend);

  await a.turn("s");
  await b.turn("s");
  await a.turn("s");
  expect(await b.list("s")).toMatchObject([{ turns: 3 }]);

  await Promise.all([a.turn("s"), b.turn("s")]);
  const [trajectory] = await sessions(clock, backend).list("s");
  expect(trajectory?.turns).toBe(5);
  expect(trajectory?.segments).toHaveLength(5);
});

it.each(["one", "all"])(
  "does not restore cleared history after deleting %s",
  async (scope) => {
    const clock = new ManualClock();
    const backend = new MemoryCacheBackend({ clock });
    const a = sessions(clock, backend);
    const b = sessions(clock, backend);
    await a.turn("s");
    const [original] = await a.list("s");

    const pending = sessions(clock, backend, async () => {
      expect(await b.clear(scope === "one" ? "s" : undefined)).toEqual({
        cleared: 1,
      });
      expect(await a.list("s")).toEqual([]);
      if (scope === "one") await a.turn("s");
    });
    await pending.turn("s");
    if (scope === "all") {
      expect(await a.list()).toEqual([]);
      await a.turn("s");
    }

    const [fresh] = await b.list("s");
    expect(fresh?.rollout_id).not.toBe(original?.rollout_id);
    expect(fresh?.turns).toBe(1);
    expect(await b.clear("s")).toEqual({ cleared: 1 });
    expect(await a.clear("s")).toEqual({ cleared: 0 });
  },
);
