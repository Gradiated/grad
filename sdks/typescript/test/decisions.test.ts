import { readFileSync } from "node:fs";
import path from "node:path";

import { afterEach, describe, expect, expectTypeOf, it, vi } from "vitest";
import { z } from "zod";

import {
  canonicalJson,
  checkReport,
  ContractMismatch,
  contractJson,
  DeadlineExceeded,
  DecisionSchemaError,
  decisionQuestions,
  DeployError,
  fingerprint,
  grad as g,
  InvalidInput,
  jsonSchemaOf,
  ModelNotFound,
  parseModelRef,
  RateLimited,
  Unavailable,
} from "../src/index.js";
import { contractFromVersion } from "../src/contracts.js";
import { CONTRACT_LOAD_TIMEOUT_MS } from "../src/deployed.js";
import { localFingerprint } from "../src/schemas.js";
import { FakeServer, json, makeGrad, repoRoot } from "./helpers.js";

const WS = "0193a1b2-0000-7000-8000-000000000001";
const VERSION = "0193a1b2-0000-7000-8000-0000000000bb";
const GENERATION = "0193a1b2-0000-7000-8000-0000000000ff";
const TASK = `/api/v1/workspaces/${WS}/models/support-triage`;
const TICKET = { subject: "Refund", body: "I was charged twice." };

const Triage = z.object({
  escalate: z.boolean().describe("Does this ticket need a human right now?"),
  category: z.enum(["billing", "technical", "account"]).describe("Which team should handle it?"),
  urgency: z.number().int().min(1).max(5).describe("How urgent is it?"),
});

const ADAPTER = {
  format: "decision_bundle",
  source: { kind: "grad", artifact_id: "support-triage@2026-12-03-1" },
  questions: {
    escalate: { type: "noul", options: ["true", "false"] },
    category: { type: "choice", options: ["billing", "technical", "account"] },
    urgency: { type: "score", options: ["0", "1", "2", "3", "4"] },
  },
};
const MANIFEST = {
  escalate: { type: "noul", options: ["true", "false"], instructions: "Does this ticket need a human right now?", criteria: null },
  category: { type: "choice", options: ["billing", "technical", "account"], instructions: "Which team should handle it? (trained)", criteria: { billing: "Charges", technical: null, account: null } },
  urgency: { type: "score", options: ["0", "1", "2", "3", "4"], instructions: "How urgent is it?", criteria: ["1", "2", "3", "4", "5"] },
};
const ANSWERS: Record<string, unknown> = {
  escalate: { type: "noul", noul: 0.93 },
  category: { type: "choice", choice: "billing", confidence: 0.81, probabilities: { billing: 0.81, technical: 0.1, account: 0.09 } },
  urgency: { type: "score", score: 2.2, confidence: 0.5, legend: {}, probabilities: { "0": 0.05, "1": 0.15, "2": 0.4, "3": 0.3, "4": 0.1 } },
};

const answer = (call: { body?: string | undefined }) => {
  const asked = Object.keys(JSON.parse(call.body!).questions);
  return json({ model: "acme/support-triage/2026-12-03-1", answers: Object.fromEntries(asked.map((n) => [n, ANSWERS[n]])), usage: { input_tokens: 120, cached_input_tokens: 64, output_tokens: 0 } }, 200, {
    "x-gradiated-generation-id": GENERATION,
  });
};

const cloud = (adapter: Record<string, unknown> = ADAPTER): FakeServer =>
  new FakeServer()
    .on("GET", "/v1/whoami", json({ workspace_id: WS, deployment_mode: "cloud" }))
    .on("GET", "/api/v1/credentials/current", json({ workspace_id: WS, organization_slug: "acme" }))
    .on("GET", TASK, json({ id: "t", production_version_id: VERSION }))
    .on("GET", `${TASK}/versions/${VERSION}`, json({ id: VERSION, name: "2026-12-03-1", base_model_id: "gradiated/linden-1", adapter }))
    .on("GET", `${TASK}/versions/v2`, json({ id: VERSION, name: "v2", adapter }))
    .on("GET", `${TASK}/versions`, json({ data: [{ id: VERSION, name: "2026-12-03-1", model: "support-triage" }] }))
    .on("GET", "/v1/artifacts/support-triage%402026-12-03-1", json({ id: "support-triage@2026-12-03-1", manifest: { questions: MANIFEST } }))
    .on("POST", "/v1/systemone", answer);

const bodies = (server: FakeServer) => server.callsTo("POST", "/v1/systemone").map((c) => JSON.parse(c.body!));

afterEach(() => vi.restoreAllMocks());

describe("grad.decision().decide", () => {
  it("uses configured yes/no thresholds without changing the raw score or request", async () => {
    const server = cloud().on("POST", "/v1/systemone", json(
      { answers: { escalate: { type: "noul", noul: 0.229 } }, latency_ms: 32.5 },
      200,
      { "x-request-id": "decision-request" },
    ));
    const { grad } = makeGrad(server);
    const state = { text: "Can you help?" };
    const Decision = z.object({ escalate: z.boolean() });
    const r = await grad.decision("support-triage", { schema: Decision, thresholds: { escalate: 0.2 } }).decide(state);
    const baseline = await grad.decision("support-triage", { schema: Decision }).decide(state);
    expect(r.escalate).toBe(true);
    expect(baseline.escalate).toBe(false);
    expect(r.answers.escalate?.probability).toBe(0.229);
    expect(r.requestId).toBe("decision-request");
    expect(r.serverLatencyMs).toBe(32.5);
    expect(bodies(server)[0]).toEqual(bodies(server)[1]);
    expect(bodies(server)[0].state).toEqual(state);
    expect(bodies(server)[0].questions.escalate.instructions).toEqual(MANIFEST.escalate.instructions);
  });

  it("rejects thresholds for unknown/non-boolean fields and invalid probabilities", async () => {
    const server = cloud();
    const { grad } = makeGrad(server);
    const schema = z.toJSONSchema(Triage);
    const questions = (thresholds: Record<string, number>) => grad.decision("support-triage", { schema, thresholds }).questions();
    await expect(questions({ category: 0.2 })).rejects.toThrow("thresholds.category");
    await expect(questions({ typo: 0.2 })).rejects.toThrow("thresholds.typo");
    await expect(questions({ escalate: NaN })).rejects.toThrow("thresholds.escalate");
    expect(server.calls).toHaveLength(0);
  });

  it("sends the trained wording and returns typed answers", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const server = cloud();
    const { grad } = makeGrad(server);
    const triage = grad.decision("support-triage", { schema: Triage });
    const r = await triage.decide(TICKET);

    expectTypeOf(r.category).toEqualTypeOf<"billing" | "technical" | "account">();
    expectTypeOf(r.escalate).toEqualTypeOf<boolean>();
    expect(warn.mock.calls[0]?.[0]).toContain("category: the wording differs from training");
    const body = bodies(server)[0];
    expect(body.model).toBe("acme/support-triage/2026-12-03-1");
    expect(body.state).toEqual(TICKET);
    expect(body.questions.category).toEqual({ type: "choice", instructions: "Which team should handle it? (trained)", criteria: { billing: "Charges", technical: null, account: null } });
    expect(body.questions.escalate).toEqual({ type: "noul", instructions: "Does this ticket need a human right now?" });
    expect([r.escalate, r.category, r.urgency]).toEqual([true, "billing", 3]);
    expect(r.answers.escalate).toEqual({ kind: "yes_no", value: true, probability: 0.93 });
    expect(r.answers.category?.confidence).toBe(0.81);
    expect(r.answers.urgency?.expected).toBeCloseTo(3.25);
    expect(r.answers.urgency?.probabilities).toEqual({ "1": 0.05, "2": 0.15, "3": 0.4, "4": 0.3, "5": 0.1 });
    expect([r.id, r.version, r.model, r.fallback]).toEqual([GENERATION, "2026-12-03-1", "support-triage", false]);
    expect(r.usage).toEqual({ inputTokens: 120, cachedInputTokens: 64, outputTokens: 0 });
    expect(() => r.value).toThrow(/exactly one/);

    const one = await triage.decide("plain text", { only: ["escalate"] });
    expect(one.value).toBe(true);
    expect(Object.keys(bodies(server)[1].questions)).toEqual(["escalate"]);
    expect(server.callsTo("GET", "/v1/whoami")).toHaveLength(1);
    await expect(triage.decide(TICKET, { only: ["nope" as "escalate"] })).rejects.toThrow(InvalidInput);
    await expect(triage.decide(42)).rejects.toThrow(TypeError);
  });

  it("pins a version", async () => {
    const server = cloud();
    const r = await makeGrad(server).grad.decision("support-triage@v2", { schema: Triage }).decide(TICKET);
    expect(bodies(server)[0].model).toBe("acme/support-triage/v2");
    expect(r.version).toBe("v2");
  });

  it("throws ContractMismatch on structural drift and warns on harmless differences", async () => {
    const Drifted = z.object({
      category: z.enum(["billing", "technical", "refunds"]).describe("Team?"),
      urgency: z.number().int().min(1).max(3).describe("Urgent?"),
      sentiment: z.boolean().describe("Angry?"),
    });
    const server = cloud();
    const error = await makeGrad(server).grad.decision("support-triage", { schema: Drifted }).decide(TICKET).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ContractMismatch);
    const text = (error as Error).message;
    expect(text).toContain("category: 'refunds' is not an option the deployed model was trained on");
    expect(text).toContain("category: the deployed model can answer 'account', which your schema doesn't allow");
    expect(text).toContain("urgency: trained with 5 levels, your schema has 3");
    expect(text).toContain("sentiment: not a question the deployed model was trained on");
    expect(bodies(server)).toHaveLength(0);

    const Retyped = z.object({ escalate: z.enum(["yes", "no"]).describe("x") });
    await expect(makeGrad(cloud()).grad.decision("support-triage", { schema: Retyped }).decide(TICKET)).rejects.toThrow(/escalate: trained as yes_no, your schema makes it choice/);

    const Reordered = z.object({ category: z.enum(["account", "billing", "technical"]).describe("Which team should handle it?") });
    const check = await makeGrad(cloud()).grad.decision("support-triage", { schema: Reordered }).check();
    expect(check.ok).toBe(true);
    expect(check.warnings).toContain("category: options are in another order than training (harmless)");
    expect(check.warnings).toContain("urgency: trained, but not in your schema (never asked)");
    expect(checkReport(check)).toContain("✓ support-triage@2026-12-03-1");

    const exact = await makeGrad(cloud()).grad.check(Triage, "support-triage");
    expect(exact.localFingerprint).toBe(exact.contract.fingerprint);
  });

  it("sends your wording when the trained wording is gone", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const server = cloud().on("GET", "/v1/artifacts/support-triage%402026-12-03-1", json({ code: "not_found", detail: "gone" }, 404));
    await makeGrad(server).grad.decision("support-triage", { schema: Triage }).decide(TICKET);
    expect(bodies(server)[0].questions.category.instructions).toBe("Which team should handle it?");
  });

  it("retries transient failures and throws typed errors", async () => {
    const flaky = cloud().on("POST", "/v1/systemone", json({ error: { message: "busy" } }, 503, { "retry-after": "0" }), json({ error: { message: "busy" } }, 429, { "retry-after": "0" }), answer);
    const r = await makeGrad(flaky).grad.decision("support-triage", { schema: Triage }).decide(TICKET, { only: ["escalate"] });
    expect(r.escalate).toBe(true);
    expect(bodies(flaky)).toHaveLength(3);

    const cases: [Response, new (...args: never[]) => Error, RegExp][] = [
      [json({ error: { code: "unavailable", message: "no capacity" } }, 503, { "retry-after": "0" }), Unavailable, /no capacity/],
      [json({ error: { message: "slow down" } }, 429, { "retry-after": "0" }), RateLimited, /slow down/],
      [json({ error: { code: "invalid_question", message: "options differ" } }, 422), InvalidInput, /options differ/],
      [json({ error: { message: "model not found" } }, 404), ModelNotFound, /Gradiated Cloud only/],
      [json({ answers: { escalate: { type: "noul", noul: 2 } } }), Unavailable, /escalate's probability/],
      [json({ answers: { escalate: { type: "choice" } } }), Unavailable, /answer type/],
      [json({}), Unavailable, /answers are missing/],
    ];
    for (const [reply, error, text] of cases) {
      const server = cloud().on("POST", "/v1/systemone", reply);
      const p = makeGrad(server).grad.decision("support-triage", { schema: Triage, maxRetries: 1 }).decide(TICKET, { only: ["escalate"] });
      await expect(p).rejects.toThrow(error);
      await expect(makeGrad(cloud().on("POST", "/v1/systemone", reply.clone())).grad.decision("support-triage", { schema: Triage, maxRetries: 0 }).decide(TICKET, { only: ["escalate"] })).rejects.toThrow(text);
    }
    for (const a of [
      { type: "choice", choice: "refunds", confidence: 0.5, probabilities: { billing: 0.5 } },
      { type: "choice", choice: "billing", confidence: 0.5, probabilities: { refunds: 0.5 } },
    ]) {
      const server = cloud().on("POST", "/v1/systemone", json({ answers: { category: a } }));
      await expect(makeGrad(server).grad.decision("support-triage", { schema: Triage }).decide(TICKET, { only: ["category"] })).rejects.toThrow(Unavailable);
    }
  });

  it("drops the cached contract after a 4xx", async () => {
    const server = cloud().on("POST", "/v1/systemone", json({ error: { message: "stale" } }, 422), answer);
    const triage = makeGrad(server).grad.decision("support-triage", { schema: Triage });
    await expect(triage.decide(TICKET, { only: ["escalate"] })).rejects.toThrow(InvalidInput);
    await triage.decide(TICKET, { only: ["escalate"] });
    expect(server.callsTo("GET", `${TASK}/versions/${VERSION}`)).toHaveLength(2);
  });

  it("bounds the whole call by its timeout", async () => {
    const server = cloud().on("POST", "/v1/systemone", () => new Promise<Response>(() => undefined));
    const triage = makeGrad(server).grad.decision("support-triage", { schema: Triage });
    await triage.contract();
    const started = Date.now();
    await expect(triage.decide(TICKET, { timeoutMs: 50 })).rejects.toThrow(DeadlineExceeded);
    expect(Date.now() - started).toBeLessThan(1_000);
  });

  it("honors the default when the first API key configuration load times out", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const server = cloud();
    const triage = makeGrad(server).grad.decision("support-triage", { schema: Triage });
    await triage.questions();
    vi.useFakeTimers();
    try {
      const fallback = triage.decide(TICKET, { default: { escalate: false, category: "account", urgency: 1 } });
      const strict = triage.decide(TICKET);
      // Resume both calls after validation, then expire the timer before config resolves.
      await Promise.resolve();
      vi.advanceTimersByTime(CONTRACT_LOAD_TIMEOUT_MS);
      await expect(strict).rejects.toThrow(DeadlineExceeded);
      await expect(fallback).resolves.toMatchObject({
        fallback: true, fallbackReason: "Timed out loading Grad credentials.", escalate: false, category: "account", urgency: 1,
      });
      expect(server.calls).toHaveLength(0);
    } finally {
      vi.useRealTimers();
    }
  });

  it("answers with default when the call fails", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const server = cloud().on("POST", "/v1/systemone", json({ error: { message: "down" } }, 503));
    const triage = makeGrad(server).grad.decision("support-triage", { schema: Triage, maxRetries: 0 });
    const r = await triage.decide(TICKET, { default: { escalate: false, category: "account", urgency: 1 } });
    expect([r.fallback, r.escalate, r.category, r.urgency, r.id]).toEqual([true, false, "account", 1, null]);
  });

  it("decides many in input order", async () => {
    const server = cloud().on("POST", "/v1/systemone", (call) =>
      json({ answers: { escalate: { type: "noul", noul: JSON.parse(call.body!).state === "yes" ? 0.9 : 0.1 } } }),
    );
    const triage = makeGrad(server).grad.decision("support-triage", { schema: Triage });
    const rs = await triage.decideMany(["yes", "no", "yes", "no"], { only: ["escalate"], concurrency: 2 });
    expect(rs.map((r) => r.escalate)).toEqual([true, false, true, false]);
    await expect(triage.decideMany(["x"], { concurrency: 0 })).rejects.toThrow(/concurrency/);
  });

  it("reports metadata errors as typed errors", async () => {
    const selfHosted = cloud().on("GET", "/v1/whoami", json({ workspace_id: WS, deployment_mode: "self-hosted" }));
    await expect(makeGrad(selfHosted).grad.decision("support-triage", { schema: Triage }).decide(TICKET)).rejects.toMatchObject({ code: "cloud_only" });
    const router = cloud({ format: "router_bundle", candidates: ["a", "b"], fallback_model: "a" });
    await expect(makeGrad(router).grad.decision("support-triage", { schema: Triage }).decide(TICKET)).rejects.toMatchObject({ code: "not_a_decision" });
    const unpromoted = cloud().on("GET", TASK, json({ id: "t", production_version_id: null }));
    await expect(makeGrad(unpromoted).grad.decision("support-triage", { schema: Triage }).decide(TICKET)).rejects.toMatchObject({ code: "no_production_version" });
    await expect(makeGrad(cloud()).grad.decision("other/support-triage", { schema: Triage }).decide(TICKET)).rejects.toThrow(ModelNotFound);
    await expect(makeGrad(cloud()).grad.decision("support-triage", { schema: z.object({ note: z.string().describe("x") }) }).decide(TICKET)).rejects.toThrow(DecisionSchemaError);
  });
});

describe("model discovery and names", () => {
  it("reads kind, contract and versions", async () => {
    const m = makeGrad(cloud()).grad.model("support-triage");
    expect(await m.kind()).toBe("decision");
    expect((await m.contractJson()).decision).toBeDefined();
    expect((await m.contract()).servedAs).toBe("acme/support-triage/2026-12-03-1");
    expect(await m.versions()).toMatchObject([{ name: "2026-12-03-1", task: "support-triage", model: "support-triage" }]);
    const chat = makeGrad(cloud({ format: "peft_lora" })).grad;
    expect(await chat.model("support-triage").kind()).toBe("chat");
    await expect(chat.check(Triage, "support-triage")).rejects.toThrow(/no typing to check/);
  });

  it("parses names", () => {
    expect(parseModelRef("support-triage@v3")).toEqual({ model: "support-triage", org: undefined, version: "v3" });
    expect(parseModelRef("acme/support-triage/v3")).toEqual({ model: "support-triage", org: "acme", version: "v3" });
    expect(parseModelRef("support-triage@live").version).toBeUndefined();
    for (const bad of ["", "a/b/c/d", "a//b", "x@"]) expect(() => parseModelRef(bad)).toThrow();
  });
});

describe("contracts", () => {
  const fixtures = path.join(repoRoot, "tests", "fixtures", "contracts");

  it("keeps all embedding keys when metadata is incomplete", async () => {
    const expected = { base_model: null, dimensions: null, max_seq_length: null, normalize: false, pooling: null };
    const encoder = await contractFromVersion("e", "acme", { adapter: { format: "encoder_safetensors", normalize: false } });
    expect(contractJson(encoder).embedding).toEqual(expected);
    expect(encoder.fingerprint).toBe(await fingerprint(expected));
  });

  it("reproduces the shared fingerprints", async () => {
    const cases = JSON.parse(readFileSync(path.join(fixtures, "fingerprints.json"), "utf8")).cases;
    for (const c of cases) {
      expect(canonicalJson(c.structure)).toBe(c.canonical);
      expect(await fingerprint(c.structure)).toBe(c.fingerprint);
    }
    const fixture = cases.find((c: { kind: string }) => c.kind === "embedding");
    const { base_model, ...fields } = fixture.structure;
    for (const version of [
      { base_model_id: base_model, adapter: { format: "encoder_safetensors", ...fields } },
      { contract: { kind: "embedding", embedding: fixture.structure } },
    ]) {
      const encoder = await contractFromVersion("e", "acme", version);
      expect(contractJson(encoder)).toMatchObject({ kind: "embedding", input: "text", embedding: fixture.structure, fingerprint: fixture.fingerprint });
    }
    const router = await contractFromVersion("r", "acme", { id: "v", name: "v1", adapter: { format: "router_bundle", candidates: ["openai/gpt-5.5", "anthropic/claude-sonnet-5-5", "openai/gpt-5-mini"], fallback_model: "openai/gpt-5.5" } });
    expect(router.fingerprint).toBe(cases[2].fingerprint);
    const chat = await contractFromVersion("c", "acme", { id: "v", name: "v1", base_model_id: "qwen/qwen3-8b", adapter: { format: "peft_lora" } });
    expect(chat.fingerprint).toBe(cases[3].fingerprint);
    const sent = await contractFromVersion("r", "acme", { id: "v", name: "v1", contract: contractJson(router) });
    expect(sent.fingerprint).toBe(router.fingerprint);
    const decision = await contractFromVersion("t", "acme", { id: "v", name: "v1", adapter: { format: "decision_bundle", questions: cases[0].structure } });
    expect(decision.fingerprint).toBe(cases[0].fingerprint);
    expect((await contractFromVersion("t", "acme", { id: "v", name: "v1", contract: contractJson(decision) })).fingerprint).toBe(decision.fingerprint);
  });

  it("converts the shared JSON Schemas like every SDK", async () => {
    const cases = JSON.parse(readFileSync(path.join(fixtures, "schemas.json"), "utf8")).cases;
    for (const c of cases) {
      if ("error_field" in c) {
        let error: unknown;
        try {
          decisionQuestions(c.json_schema);
        } catch (e) {
          error = e;
        }
        expect(error, c.name).toBeInstanceOf(DecisionSchemaError);
        expect((error as DecisionSchemaError).field, c.name).toBe(c.error_field);
        continue;
      }
      const questions = decisionQuestions(c.json_schema);
      expect(questions.map(({ name, kind, type, options, instructions, criteria, values }) => ({ name, kind, type, options, instructions, criteria, values })), c.name).toEqual(c.questions);
      expect(await localFingerprint(questions)).toBe(c.fingerprint);
    }
  });

  it("reads Zod schemas with grad annotations", async () => {
    const S = z.object({
      mood: g.ordinal(z.enum(["calm", "annoyed", "furious"])).describe("Mood?"),
      team: g.options(z.enum(["billing", "technical"]), { billing: "Charges" }).describe("Team?"),
    });
    const [mood, team] = decisionQuestions(await jsonSchemaOf(S));
    expect([mood!.type, mood!.criteria]).toEqual(["score", ["calm", "annoyed", "furious"]]);
    expect(team!.criteria).toEqual({ billing: "Charges", technical: null });
    expect(g.ordinal({ type: "string", enum: ["a", "b"] })).toMatchObject({ "x-grad-ordinal": true });
    expect(() => g.ordinal(3)).toThrow(TypeError);
    expect(() => g.options(z.enum(["a", "b"]), { a: 3 as unknown as string })).toThrow(TypeError);
    await expect(jsonSchemaOf(42)).rejects.toThrow(TypeError);
    expect(await jsonSchemaOf({ toJsonSchema: () => ({ type: "object" }) })).toEqual({ type: "object" });
  });
});

describe("typed routers", () => {
  const routerCloud = () =>
    cloud({ format: "router_bundle", candidates: ["openai/gpt-5-mini", "openai/gpt-5.5"], fallback_model: "openai/gpt-5.5" }).on("POST", "/v1/systemone", (call) =>
      json({ model: "acme/support-triage/2026-12-03-1", answers: { model: { type: "choice", choice: "openai/gpt-5-mini", confidence: 0.9, probabilities: Object.fromEntries(JSON.parse(call.body!).questions.model.criteria.map((m: string) => [m, 0.9])) } } }),
    );

  it("types pick.model from as-const arrays and Zod enums, and fails open on drift", async () => {
    const { grad } = makeGrad(routerCloud());
    const router = grad.router("support-triage", { candidates: ["openai/gpt-5-mini", "openai/gpt-5.5"] as const });
    const pick = await router.select([{ role: "user", content: "hi" }], { timeoutMs: 2_000 });
    expectTypeOf(pick.model).toEqualTypeOf<"openai/gpt-5-mini" | "openai/gpt-5.5">();
    expect([pick.model, pick.version, pick.fallback]).toEqual(["openai/gpt-5-mini", "2026-12-03-1", false]);
    const zodRouter = grad.router("support-triage", { candidates: z.enum(["openai/gpt-5-mini", "openai/gpt-5.5"]) });
    expectTypeOf((await zodRouter.select([{ role: "user", content: "hi" }], { timeoutMs: 2_000 })).model).toEqualTypeOf<"openai/gpt-5-mini" | "openai/gpt-5.5">();

    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const drifted = makeGrad(routerCloud()).grad.router("support-triage", { candidates: ["openai/gpt-5.5", "anthropic/claude"] as const, fallback: "openai/gpt-5.5" });
    await drifted.check().catch(() => undefined);
    const fallback = await drifted.select([{ role: "user", content: "hi" }], { timeoutMs: 2_000 });
    expect(fallback.fallback).toBe(true);
    expect(warn.mock.calls.at(-1)?.[0]).toContain("'anthropic/claude' is not a candidate the deployed router was trained on");
    await expect(drifted.select([{ role: "user", content: "hi" }], { strict: true, timeoutMs: 2_000 })).rejects.toThrow(ContractMismatch);
    expect((await drifted.check()).ok).toBe(false);
    expect(() => drifted.subset(["nope" as "openai/gpt-5.5"])).toThrow(/aren't among/);
    expect((await makeGrad(routerCloud()).grad.check(["openai/gpt-5.5"], "support-triage")).ok).toBe(true);
    expect(() => grad.router("x", { candidates: "a" as unknown as string[] })).toThrow(/not one string/);
    expect(() => grad.router("x", { candidates: ["a"], fallback: "b" as "a" })).toThrow(/one of the router's candidates/);
  });

  it("falls back to the trained fallback without one on the handle", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const server = routerCloud().on("POST", "/v1/systemone", json({ error: { message: "down" } }, 503));
    const pick = await makeGrad(server).grad.router("support-triage").select([{ role: "user", content: "hi" }], { timeoutMs: 2_000 });
    expect([pick.model, pick.fallback]).toEqual(["openai/gpt-5.5", true]);
    const dead = new FakeServer().on("GET", "/v1/whoami", json({ error: { message: "boom" } }, 500));
    await expect(makeGrad(dead).grad.router("acme/support-triage").select([{ role: "user", content: "hi" }])).rejects.toThrow(/pass fallback/);
  });
});

describe("grad.deploy", () => {
  const deployCloud = (opts: { cloud?: boolean; pending?: number; busy?: number; outcome?: string; promote?: number; format?: string } = {}) => {
    let publishes = 0;
    let promotes = 0;
    const version = (outcome: string) => ({ id: VERSION, name: "2026-12-03-1", model: "support-triage", is_production: false, adapter: {}, qualification: { outcome, ...(outcome === "rejected" ? { detail: "head is not finite" } : {}) } });
    const server = new FakeServer()
      .on("GET", "/v1/whoami", json({ workspace_id: WS, deployment_mode: opts.cloud === false ? "self-hosted" : "cloud" }))
      .on("GET", "/api/v1/credentials/current", json({ workspace_id: WS, organization_slug: "acme" }))
      .on("GET", "/v1/artifacts/support-triage%40latest", json({ id: "support-triage@2026-12-03-1", name: "support-triage", format: opts.format ?? "decision_bundle" }))
      .on("GET", "/v1/runs/run_1", json({ id: "run_1", status: "completed", artifact_id: "support-triage@latest" }))
      .on("GET", "/v1/runs/run_2", json({ id: "run_2", status: "running", artifact_id: null }))
      .on("GET", "/v1/runs/support-triage", json({ code: "run_not_found", detail: "Run not found." }, 404))
      .on("POST", `${TASK}/versions`, () => {
        const n = publishes++;
        return json(version(n < (opts.pending ?? 0) ? "pending" : (opts.outcome ?? "passed")), n === 0 ? 201 : 200);
      })
      .on("PUT", `${TASK}/production`, () => {
        promotes++;
        if (promotes <= (opts.busy ?? 0)) return json({ code: "qualification_unavailable", detail: "No serving capacity." }, 503);
        if (opts.promote && opts.promote !== 200) return json({ code: "qualification_failed", detail: "runtime refused it" }, opts.promote);
        return json({ id: "t", production_version_id: VERSION });
      });
    return { server, counts: () => ({ publishes, promotes }) };
  };

  it("publishes, waits and promotes", async () => {
    const { server, counts } = deployCloud({ pending: 2, busy: 1 });
    const dep = await makeGrad(server).grad.deploy("support-triage@latest", { pollMs: 1 });
    expect([dep.model, dep.version, dep.status, dep.kind, dep.ref, dep.servedAs, dep.created]).toEqual(["support-triage", "2026-12-03-1", "serving", "decision", "support-triage@2026-12-03-1", "acme/support-triage", false]);
    expect(dep.info.task).toBe("support-triage");
    expect(counts()).toEqual({ publishes: 3, promotes: 2 });
    expect(server.lastBody("PUT", `${TASK}/production`)).toEqual({ version_id: VERSION });
  });

  it("resolves runs and names, and reports pending, rejected, timeouts and self-hosted servers", async () => {
    const one = deployCloud({ format: "router_bundle" });
    const g1 = makeGrad(one.server).grad;
    expect((await g1.deploy("run_1", { promote: false, version: "v1" })).status).toBe("available");
    expect(one.server.lastBody("POST", `${TASK}/versions`)).toEqual({ artifact: "support-triage@2026-12-03-1", name: "v1" });
    expect((await g1.deploy("support-triage")).kind).toBe("router");
    expect((await g1.deploy({ id: "support-triage@2026-12-03-1", name: "support-triage", format: "peft_lora" })).kind).toBe("chat");
    await expect(g1.deploy("run_2")).rejects.toMatchObject({ code: "run_has_no_artifact" });
    await expect(g1.deploy(" ")).rejects.toThrow(TypeError);

    const pending = await makeGrad(deployCloud({ pending: 9, busy: 9 }).server).grad.deploy("support-triage@latest", { wait: false });
    expect([pending.status, pending.servedAs]).toEqual(["pending", "acme/support-triage/2026-12-03-1"]);
    await expect(makeGrad(deployCloud({ outcome: "rejected" }).server).grad.deploy("support-triage@latest")).rejects.toMatchObject({ code: "deploy_rejected", detail: "head is not finite" });
    await expect(makeGrad(deployCloud({ promote: 409 }).server).grad.deploy("support-triage@latest")).rejects.toThrow(/runtime refused it/);
    await expect(makeGrad(deployCloud({ promote: 403 }).server).grad.deploy("support-triage@latest")).rejects.toMatchObject({ status: 403 });
    await expect(makeGrad(deployCloud({ pending: 99 }).server).grad.deploy("support-triage@latest", { timeoutMs: 0, pollMs: 1 })).rejects.toMatchObject({ code: "deploy_timeout" });
    await expect(makeGrad(deployCloud({ busy: 99 }).server).grad.deploy("support-triage@latest", { timeoutMs: 0, pollMs: 1 })).rejects.toMatchObject({ code: "deploy_timeout" });
    const off = deployCloud({ cloud: false });
    await expect(makeGrad(off.server).grad.deploy("support-triage@latest")).rejects.toBeInstanceOf(DeployError);
    expect(off.server.calls.map((c) => c.url.pathname)).toEqual(["/v1/whoami"]);
  });
});

describe("review regressions", () => {
  it("2: a renumbered or reversed score scale is an error, not wording", async () => {
    const Renumbered = Triage.extend({ urgency: z.number().int().min(0).max(4).describe("How urgent is it?") });
    const check = await makeGrad(cloud()).grad.decision("support-triage", { schema: Renumbered }).check();
    expect(check.ok).toBe(false);
    expect(check.errors[0]).toContain('urgency: trained on levels ["1","2","3","4","5"], your schema\'s are [0,1,2,3,4]');
    const withLevels = (levels: number[]) => ({
      ...ADAPTER,
      questions: { ...ADAPTER.questions, urgency: { ...MANIFEST.urgency, criteria: ["calm", "b", "c", "d", "urgent"], levels } },
    });
    expect((await makeGrad(cloud(withLevels([5, 4, 3, 2, 1]))).grad.decision("support-triage", { schema: Triage }).check()).ok).toBe(false);
    expect((await makeGrad(cloud(withLevels([1, 2, 3, 4, 5]))).grad.decision("support-triage", { schema: Triage }).check()).ok).toBe(true);
    const r = await makeGrad(cloud(withLevels([1, 2, 3, 4, 5]))).grad.decision("support-triage", { schema: Triage }).decide(TICKET, { only: ["urgency"] });
    expect(r.urgency).toBe(3);
    const contract = await makeGrad(cloud(withLevels([1, 2, 3, 4, 5]))).grad.model("support-triage").contractJson();
    expect(((contract.decision as { questions: Record<string, { levels?: number[] }> }).questions.urgency!).levels).toEqual([1, 2, 3, 4, 5]);
  });

  it("3: default never hides a contract mismatch or an argument error", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const Drifted = z.object({ category: z.enum(["billing", "refunds"]).describe("Team?") });
    await expect(makeGrad(cloud()).grad.decision("support-triage", { schema: Drifted }).decide(TICKET, { default: { category: "billing" } })).rejects.toThrow(ContractMismatch);
    await expect(makeGrad(cloud()).grad.decision("support-triage", { schema: Triage }).decide(TICKET, { only: ["nope" as "escalate"], default: { escalate: true, category: "billing", urgency: 1 } })).rejects.toThrow(InvalidInput);
  });

  it("6 and 8: reserved names and unbounded ints are rejected naming the field", async () => {
    for (const name of ["model", "id", "version", "usage", "fallback", "answers", "value", "data", "values"]) {
      expect(() => decisionQuestions({ type: "object", properties: { [name]: { type: "boolean", description: "x" } } })).toThrow(DecisionSchemaError);
    }
    const unbounded = await jsonSchemaOf(z.object({ n: z.number().int().describe("N") }));
    expect(() => decisionQuestions(unbounded)).toThrow(/Field 'n': an integer is a score question only with bounds|Field 'n': a score needs 2 to 255 levels/);
    expect(() => decisionQuestions({ type: "object", properties: { n: { type: "integer", minimum: 0, maximum: 1e9, description: "N" } } })).toThrow("Field 'n': a score needs 2 to 255 levels, got 1000000001.");
  });

  it("7: a router without a fallback waits for its first metadata instead of throwing", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const delayed = (reply: Response) => async () => {
      await new Promise((r) => setTimeout(r, 120));
      return reply.clone();
    };
    const adapter = { format: "router_bundle", candidates: ["openai/gpt-5-mini", "openai/gpt-5.5"], fallback_model: "openai/gpt-5.5" };
    const slow = new FakeServer()
      .on("GET", "/v1/whoami", delayed(json({ workspace_id: WS, deployment_mode: "cloud" })))
      .on("GET", "/api/v1/credentials/current", delayed(json({ workspace_id: WS, organization_slug: "acme" })))
      .on("GET", TASK.replace("support-triage", "support-router"), delayed(json({ production_version_id: VERSION })))
      .on("GET", `${TASK.replace("support-triage", "support-router")}/versions/${VERSION}`, delayed(json({ id: VERSION, name: "v1", adapter })))
      .on("POST", "/v1/systemone", json({ error: { message: "down" } }, 503));
    const pick = await makeGrad(slow).grad.router("support-router").select([{ role: "user", content: "hi" }], { timeoutMs: 300 });
    expect([pick.model, pick.fallback]).toEqual(["openai/gpt-5.5", true]);
  });

  it("10: a contract without wording reads the manifest", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const questions = Object.fromEntries(Object.entries(ADAPTER.questions).map(([k, v]) => [k, { type: v.type, options: v.options }]));
    const server = cloud().on("GET", `${TASK}/versions/${VERSION}`, json({ id: VERSION, name: "2026-12-03-1", adapter: ADAPTER, contract: { kind: "decision", decision: { questions } } }));
    await makeGrad(server).grad.decision("support-triage", { schema: Triage }).decide(TICKET);
    expect(bodies(server)[0].questions.category.instructions).toBe("Which team should handle it? (trained)");
  });
});

describe("re-check regressions", () => {
  const moodCloud = (criteria: unknown[], levels?: unknown) =>
    cloud({
      ...ADAPTER,
      questions: { mood: { type: "score", options: criteria.map((_, i) => String(i)), instructions: "How upset?", criteria, ...(levels !== undefined ? { levels } : {}) } },
    });
  const checkMood = async (server: FakeServer, schema: z.ZodObject) => (await makeGrad(server).grad.decision("support-triage", { schema }).check());

  it("1: a reversed text scale or a partly described numeric scale is an error", async () => {
    const Ordinal = z.object({ mood: g.ordinal(z.enum(["low", "mid", "high"])).describe("How upset?") });
    const reversed = await checkMood(moodCloud(["high", "mid", "low"]), Ordinal);
    expect(reversed.ok).toBe(false);
    expect(reversed.errors[0]).toContain('mood: trained on levels ["high","mid","low"], your schema\'s are ["low","mid","high"]');
    expect((await checkMood(moodCloud(["calm", "annoyed", "furious"]), Ordinal)).ok).toBe(false);
    expect((await checkMood(moodCloud(["low", "mid", "high"]), Ordinal)).ok).toBe(true);
    const Described = z.object({ mood: g.ordinal(g.options(z.enum(["low", "mid", "high"]), { low: "Calm", mid: "Annoyed", high: "Furious" })).describe("How upset?") });
    expect((await checkMood(moodCloud(["Calm", "Annoyed", "Furious"]), Described)).ok).toBe(true);
    expect((await checkMood(moodCloud(["Furious", "Annoyed", "Calm"]), Described)).ok).toBe(false);

    const ZeroBased = z.object({ mood: z.number().int().min(0).max(2).describe("How upset?") });
    const shifted = await checkMood(moodCloud(["1 - calm", "2", "3"]), ZeroBased);
    expect(shifted.ok).toBe(false);
    expect(shifted.errors[0]).toContain('mood: trained on levels ["1 - calm","2","3"], your schema\'s are [0,1,2]');
    const OneBased = z.object({ mood: z.number().int().min(1).max(3).describe("How upset?") });
    expect((await checkMood(moodCloud(["1 - calm", "2", "3: furious"]), OneBased)).ok).toBe(true);
    expect((await checkMood(moodCloud(["0 issues", "1-2 issues", "3+ issues"]), ZeroBased)).ok).toBe(true);
    expect((await checkMood(moodCloud([0, 1, 2]), ZeroBased)).ok).toBe(true);
  });

  it("4: malformed levels throw instead of being dropped", async () => {
    for (const levels of [[1, 2], "123", [1, 2, 3, 4]]) {
      await expect(makeGrad(moodCloud(["a", "b", "c"], levels)).grad.model("support-triage").contract()).rejects.toThrow(/malformed levels/);
    }
  });

  it("5: a failed router metadata load falls back at once until the backoff passes", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const ROUTER = TASK.replace("support-triage", "support-router");
    const adapter = { format: "router_bundle", candidates: ["openai/gpt-5-mini", "openai/gpt-5.5"], fallback_model: "openai/gpt-5.5" };
    const server = new FakeServer()
      .on("GET", "/v1/whoami", json({ workspace_id: WS, deployment_mode: "cloud" }))
      .on("GET", "/api/v1/credentials/current", json({ workspace_id: WS, organization_slug: "acme" }))
      .on("GET", ROUTER, json({ error: { message: "down" } }, 503))
      .on("POST", "/v1/systemone", json({ error: { message: "down" } }, 503));
    const { grad } = makeGrad(server);
    const router = grad.router("support-router", { fallback: "openai/gpt-5.5" });
    const messages = [{ role: "user" as const, content: "hi" }];
    expect((await router.select(messages, { timeoutMs: 1_000 })).fallback).toBe(true);
    const loads = server.calls.filter((c) => c.method === "GET" && c.url.pathname.includes("/models/")).length;
    const started = Date.now();
    for (let i = 0; i < 5; i++) expect((await router.select(messages, { timeoutMs: 1_000 })).fallback).toBe(true);
    expect(Date.now() - started).toBeLessThan(100);
    expect(server.calls.filter((c) => c.method === "GET" && c.url.pathname.includes("/models/")).length).toBe(loads);
    // A cold handle with no fallback doesn't wait for a load per call either.
    const cold = grad.router("support-router");
    await expect(cold.select(messages)).rejects.toThrow();
    const coldStarted = Date.now();
    await expect(cold.select(messages)).rejects.toThrow();
    expect(Date.now() - coldStarted).toBeLessThan(100);
  });
});
