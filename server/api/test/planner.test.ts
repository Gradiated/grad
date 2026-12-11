import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { createModelCatalog } from "../src/catalog.js";
import {
  PlanRunRequestSchema,
  type DatasetRecord,
  type PlanRunRequest,
} from "../src/contracts.js";
import { ApiError } from "../src/errors.js";
import {
  formatUsd,
  planRun,
  splitForRecipe,
  splitRecords,
} from "../src/planner.js";
import { renderMessages } from "../src/render.js";
import {
  assessRecipeUsability,
  routerObservations,
  preferenceItems,
  recordConversation,
  recordPromptAndReference,
  levelIndex,
  parseDecisionQuestions,
  validateDecisionAnswer,
} from "../src/records.js";
import { TINY_MODELS_JSON } from "./fixtures/app.js";

const catalog = createModelCatalog(TINY_MODELS_JSON);

const chat = (i: number, session = `s${i}`): DatasetRecord => ({
  id: `r${i}`,
  session_id: session,
  messages: [
    { role: "user", content: `question ${i}` },
    { role: "assistant", content: `answer ${i}` },
  ],
});

const request = (
  recipe: Record<string, unknown>,
  extra: Record<string, unknown> = {},
): PlanRunRequest =>
  PlanRunRequestSchema.parse({ dataset: "ds", name: "run", recipe, ...extra });

const plan = (
  recipe: Record<string, unknown>,
  records: DatasetRecord[],
  extra: Record<string, unknown> = {},
) => planRun(request(recipe, extra), records, { catalog, datasetVersion: 3 });

const expectCode = (fn: () => unknown, code: string, message?: RegExp) => {
  try {
    fn();
  } catch (error) {
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe(code);
    if (message) expect((error as ApiError).detail).toMatch(message);
    return;
  }
  throw new Error(`expected ApiError ${code}`);
};

describe("splitRecords", () => {
  it("keeps sessions on one side and treats empty ids like missing ones", () => {
    const records = Array.from({ length: 200 }, (_, i) =>
      chat(i, `sess-${i % 20}`),
    );
    const { train, eval: evalSet } = splitRecords(records, {
      strategy: "by_session",
      eval_fraction: 0.2,
      seed: 7,
    });
    const trainSessions = new Set(train.map((r) => r.session_id));
    expect(evalSet.every((r) => !trainSessions.has(r.session_id))).toBe(true);

    const blank = splitRecords([{ id: "", session_id: "", messages: [] }], {
      strategy: "by_group",
      eval_fraction: 0.5,
      seed: 1,
    });
    expect(blank.train).toHaveLength(1);
    const random = splitRecords(records, {
      strategy: "random",
      eval_fraction: 0,
      seed: 1,
    });
    expect(random.eval).toHaveLength(0);
  });

  it("holds out a group whenever there are two or more (r8 reward-model flake)", () => {
    // 12 pairs at the default 10%: before, about 29% of pushes trained with no eval side.
    for (let seed = 0; seed < 200; seed += 1) {
      const records = Array.from({ length: 12 }, (_, i) => chat(i, `s-${i}`));
      const { train, eval: evalSet } = splitRecords(records, {
        strategy: "by_session",
        eval_fraction: 0.1,
        seed,
      });
      expect(evalSet.length).toBeGreaterThan(0);
      expect(train.length).toBeGreaterThan(0);
      expect(train.length + evalSet.length).toBe(12);
    }
    // The held-out group moves whole; one group alone stays on the train side.
    const grouped = Array.from({ length: 6 }, (_, i) => chat(i, `g-${i % 2}`));
    const split = splitRecords(grouped, {
      strategy: "by_session",
      eval_fraction: 0.01,
      seed: 3,
    });
    expect(new Set(split.eval.map((r) => r.session_id)).size).toBe(1);
    expect(split.eval).toHaveLength(3);
    const single = splitRecords(
      Array.from({ length: 6 }, (_, i) => chat(i, "only")),
      { strategy: "by_session", eval_fraction: 0.01, seed: 3 },
    );
    expect(single.eval).toHaveLength(0);
  });
});

describe("renderMessages", () => {
  const opts = {
    templateRevision: "qwen3@3",
    train_on: "last" as const,
    thinking: "auto" as const,
    preserve_thinking: false,
  };
  const messages = [
    { role: "user" as const, content: "hi" },
    { role: "assistant" as const, content: "<think>old</think>first" },
    { role: "user" as const, content: "again" },
    { role: "assistant" as const, content: "<think>new</think>second" },
  ];

  it("trains only the last assistant turn and strips earlier thinking", () => {
    const r = renderMessages("r", messages, opts);
    expect(r.spans.filter((s) => s.trained)).toHaveLength(1);
    expect(r.spans.map((s) => s.text).join("")).not.toContain("old");
    expect(r.template_revision).toBe("qwen3@3");
  });

  it("supports all_assistant, preserve_thinking, per-message overrides and thinking checks", () => {
    const all = renderMessages("r", messages, {
      ...opts,
      train_on: "all_assistant",
      preserve_thinking: true,
    });
    const trained = all.spans.filter((s) => s.trained);
    expect(trained.map((s) => s.text)).toEqual([
      "<think>\nold\n</think>\n\nfirst<|im_end|>",
      "<think>\nnew\n</think>\n\nsecond<|im_end|>",
    ]);
    const override = renderMessages(
      "r",
      [
        { role: "user", content: "x" },
        { role: "assistant", content: "y", train: false },
      ],
      opts,
    );
    expect(override.trained_tokens).toBe(0);
    expect(() =>
      renderMessages(
        "r",
        [
          { role: "user", content: "x", train: true },
          { role: "assistant", content: "y" },
        ],
        opts,
      ),
    ).toThrow(/only assistant turns can be trained/);
    expect(() =>
      renderMessages("r", messages, { ...opts, thinking: "off" }),
    ).toThrow(ApiError);
    expect(() =>
      renderMessages("r", [{ role: "assistant", content: "x" }], {
        ...opts,
        thinking: "on",
      }),
    ).toThrow(/thinking='on'/);
    expect(renderMessages("r", [], opts).trained_fraction).toBe(0);
  });
});

describe("planRun", () => {
  const records = Array.from({ length: 40 }, (_, i) => chat(i));

  it("refuses a merged export bigger than one upload at plan time", () => {
    const merged = (model: string) => ({
      kind: "sft",
      model,
      adapter: { kind: "lora", merge_on_export: true },
    });

    expectCode(
      () => plan(merged("qwen/qwen3.5-4b"), records),
      "merged_export_too_large",
      /9\.3 GB merged model.*at most 5 GiB.*merge_on_export=false.*merge_and_unload/,
    );
    expect(
      plan(merged("qwen/qwen3.5-2b"), records).resolved_config.adapter,
    ).toMatchObject({ merge_on_export: true });
    // Unprofiled bases are the trainer's to check once the weights load.
    expect(() => plan(merged("test/tiny-qwen3"), records)).not.toThrow();
    expect(() =>
      plan({ kind: "sft", model: "qwen/qwen3.5-9b" }, records),
    ).not.toThrow();
  });

  it("resolves defaults for every v0 recipe with the catalog's defaults", () => {
    const sft = plan({ kind: "sft" }, records);
    expect(sft.resolved_config).toMatchObject({
      model: "qwen/qwen3.5-9b",
      adapter: { kind: "lora", rank: 32 },
      dataset_version: 3,
    });
    expect(sft.price_per_million_tokens).toBe(1.5);
    expect(sft.resolved_config.lr_source).toMatch(/calibrated/);

    const router = plan(
      { kind: "router" },
      records.map((r) => ({
        ...r,
        scores: { "qwen/qwen3.5-9b": 0.4, "qwen/qwen3.8-27b": 0.9 },
      })),
    );
    expect(router.resolved_config.model).toBe("qwen/qwen3.5-2b");
    expect(router.resolved_config.recipe_params.models).toEqual([
      "qwen/qwen3.5-9b",
      "qwen/qwen3.8-27b",
    ]);

    const decision = plan(
      { kind: "decision" },
      records.map((r) => ({
        ...r,
        state: { a: 1 },
        questions: { label: { type: "choice", criteria: ["yes", "no"] } },
        expected_output: { label: "yes" },
      })),
    );
    expect(decision.resolved_config.model).toBe("gradiated/linden-1");
    expect(decision.resolved_config.adapter).toEqual({ kind: "frozen_head" });
    expect(decision.resolved_config.template_revision).toBe("gemma4@1");
    expect(decision.resolved_config.recipe_params).toEqual({
      max_seq_len: 8192,
    });
    expect(decision.min_gpu_memory_gb).toBe(78);

    const cartridge = plan(
      { kind: "cartridge", model: "test/tiny-qwen3", context_text: "doc" },
      records,
    );
    expect(cartridge.resolved_config.adapter).toEqual({
      kind: "prefix_kv",
      num_tokens: 256,
    });
    expect(cartridge.resolved_config.recipe_params.context_text).toBe("doc");

    const dpo = plan(
      { kind: "dpo", beta: 0.2 },
      records.map((_, i) => ({ prompt: `p${i}`, chosen: "a", rejected: "b" })),
    );
    expect(dpo.resolved_config.split.strategy).toBe("by_group");
    expect(dpo.resolved_config.recipe_params.loss).toEqual({
      kind: "dpo",
      beta: 0.2,
    });
  });

  it("rejects unknown models even with an explicit lr (no misleading lr hint)", () => {
    expectCode(
      () => plan({ kind: "sft", model: "meta/llama-405b", lr: 1e-4 }, records),
      "unknown_model",
      /GET \/v1\/base-models/,
    );
    expectCode(
      () => plan({ kind: "sft", model: "meta/llama-405b" }, records),
      "unknown_model",
      /^(?!.*(explicit lr|did you mean)).*grad models list/,
    );
    expectCode(
      () => plan({ kind: "sft", model: "qwen/qwen3.5-9" }, records),
      "unknown_model",
      /did you mean 'qwen\/qwen3\.5-9b'\?/,
    );
  });

  it("rejects recipes and adapters a model does not support", () => {
    expectCode(
      () => plan({ kind: "embedding", model: "qwen/qwen3.8-27b" }, records),
      "recipe_not_supported_for_model",
    );
    expectCode(
      () =>
        plan(
          {
            kind: "sft",
            model: "qwen/qwen3.5-0.8b",
            adapter: { kind: "frozen_head" },
          },
          records,
        ),
      "adapter_not_supported",
    );
    // The service resolves artifact references; an unresolved one is unknown.
    expectCode(
      () => plan({ kind: "sft", model: "sql-helper@latest" }, records),
      "unknown_model",
      /not found in this workspace/,
    );
  });

  it("trains decision models from recipe.questions (a schema): records carry only answers", () => {
    const questions = {
      route: {
        type: "choice",
        instructions: "Which team?",
        criteria: ["refund", "other"],
      },
      urgent: { type: "noul", instructions: "Now?" },
      rating: {
        type: "score",
        instructions: "How urgent?",
        criteria: ["1", "2", "3", "4", "5"],
      },
    };
    const bare = Array.from({ length: 40 }, (_, i) => ({
      session_id: `s${i}`,
      state: { ticket: `ticket ${i} `.repeat(10) },
      expected_output:
        i % 4
          ? { route: "refund", urgent: true, rating: 5 }
          : { route: "other" },
    }));
    const planned = plan({ kind: "decision", questions }, bare);
    expect(planned.resolved_config.recipe_params.questions).toEqual({
      route: {
        type: "choice",
        instructions: "Which team?",
        criteria: { refund: null, other: null },
      },
      urgent: { type: "noul", instructions: "Now?" },
      rating: {
        type: "score",
        instructions: "How urgent?",
        criteria: ["1", "2", "3", "4", "5"],
      },
    });
    expect(planned.usable_records).toBe(40);
    expect(planned.warnings.some((w) => /answers are missing/.test(w))).toBe(
      true,
    );
    // Without the schema the same records have no questions.
    expectCode(
      () => plan({ kind: "decision" }, bare),
      "no_usable_records",
      /questions/,
    );

    // Labels are checked against the schema before any GPU time.
    const relabel = (answer: Record<string, unknown>) =>
      bare.map((r) => ({ ...r, expected_output: answer }));
    expectCode(
      () =>
        plan(
          { kind: "decision", questions },
          relabel({ route: "refund", sentiment: "angry" }),
        ),
      "decision_labels_invalid",
      /'sentiment', which isn't a question in the schema/,
    );
    expectCode(
      () =>
        plan(
          { kind: "decision", questions },
          relabel({ route: "refund", rating: 0 }),
        ),
      "invalid_decision_schema",
      /Answer 0 for score question 'rating'/,
    );
    expectCode(
      () =>
        plan({ kind: "decision", questions }, relabel({ route: "refunds" })),
      "invalid_decision_schema",
    );
    for (const [bad, message] of [
      [{}, /1 to 64 questions/],
      [{ "a.b": { type: "noul" } }, /without '\.'/],
      [{ q: { type: "choice", criteria: ["only"] } }, /2 to 255 options/],
      [{ q: { type: "score", criteria: { a: 1 } } }, /ordered list/],
      [{ q: { type: "noul", criteria: { maybe: "x" } } }, /'true' and 'false'/],
      [
        Object.fromEntries(
          Array.from({ length: 65 }, (_, i) => [`q${i}`, { type: "noul" }]),
        ),
        /1 to 64 questions/,
      ],
    ] as const) {
      expectCode(
        () => plan({ kind: "decision", questions: bad } as never, bare),
        "recipe_param_invalid",
        message,
      );
    }
    // Review blocker: a described int scale trains by value (labels 1..3, levels [1, 2, 3]).
    const described = {
      u: {
        type: "score",
        instructions: "U",
        criteria: ["calm", "mild", "urgent"],
        levels: [1, 2, 3],
      },
    };
    const byValue = bare.map((r, i) => ({
      ...r,
      expected_output: { u: (i % 3) + 1 },
    }));
    expect(
      plan({ kind: "decision", questions: described }, byValue).usable_records,
    ).toBe(40);
    expectCode(
      () => plan({ kind: "decision", questions: described }, relabel({ u: 0 })),
      "invalid_decision_schema",
      /Answer 0 for question 'u' is not one of/,
    );
    const ordinal = {
      m: {
        type: "score",
        instructions: "M",
        criteria: ["Not at all", "mid", "high"],
        levels: ["low", "mid", "high"],
      },
    };
    expect(
      plan({ kind: "decision", questions: ordinal }, relabel({ m: "low" }))
        .usable_records,
    ).toBe(40);
    for (const levels of [
      [1, 2],
      [1, 1, 2],
      ["a", "b", "a"],
    ]) {
      expectCode(
        () =>
          plan(
            {
              kind: "decision",
              questions: { u: { ...described.u, levels } },
            } as never,
            byValue,
          ),
        "recipe_param_invalid",
        /levels must be 3 distinct/,
      );
    }
    expectCode(
      () =>
        plan(
          {
            kind: "decision",
            questions: { q: { type: "noul", levels: [0, 1] } },
          } as never,
          byValue,
        ),
      "recipe_param_invalid",
      /score questions only/,
    );

    // The planner applies the trainer's score rule to per-record questions too: with numeric
    // names, 0 isn't an index any more (and the change is flagged).
    const rated = bare.map((r) => ({
      ...r,
      questions: { r: { type: "score", criteria: ["1", "2", "3", "4", "5"] } },
      expected_output: { r: 5 },
    }));
    const planned5 = plan({ kind: "decision" }, rated);
    expect(
      planned5.warnings.some((w) =>
        /Score question 'r' has numeric level names \(1, 2, 3, 4, 5\)/.test(w),
      ),
    ).toBe(true);
    expectCode(
      () =>
        plan(
          { kind: "decision" },
          rated.map((r) => ({ ...r, expected_output: { r: 0 } })),
        ),
      "invalid_decision_schema",
      /read as a level name, not an index/,
    );

    // Re-check: a record's own levels are checked like recipe.questions' (malformed, non-score,
    // or different across records), and non-finite numbers name no level.
    const withLevels = (levels: unknown, type = "score") =>
      bare.map((r) => ({
        ...r,
        questions: {
          r:
            type === "score"
              ? { type, criteria: ["calm", "mild", "urgent"], levels }
              : { type, levels },
        },
        expected_output: { r: 2 },
      }));
    expect(
      plan({ kind: "decision" }, withLevels([1, 2, 3]) as never).usable_records,
    ).toBe(40);
    for (const levels of [[1, 2], [1, 1, 2], "123", [1, null, 3]]) {
      expectCode(
        () => plan({ kind: "decision" }, withLevels(levels) as never),
        "invalid_decision_schema",
        /Score question 'r': levels must be 3 distinct/,
      );
    }
    expectCode(
      () => plan({ kind: "decision" }, withLevels([0, 1], "noul") as never),
      "invalid_decision_schema",
      /levels apply to score questions only/,
    );
    const drifting = withLevels([1, 2, 3]).map((r, i) =>
      i === 5
        ? { ...r, questions: { r: { ...r.questions.r, levels: [3, 2, 1] } } }
        : r,
    );
    expectCode(
      () => plan({ kind: "decision" }, drifting as never),
      "invalid_decision_schema",
      /defined differently across records/,
    );
    // Levels map labels by value; NaN and infinities name no level.
    const byLevels = {
      type: "score" as const,
      options: ["a", "b", "c"],
      levels: [1, 2, 3],
    };
    expect(validateDecisionAnswer(byLevels, "3", "u")).toBe(true);
    expect(levelIndex(["low", "mid", "high"], "mid")).toBe(1);
    for (const answer of [Number.NaN, Number.POSITIVE_INFINITY, 0, true]) {
      expect(() => validateDecisionAnswer(byLevels, answer, "u")).toThrow(
        /is not one of its levels/,
      );
    }
    expect(levelIndex(["NaN", "Infinity"], Number.NaN)).toBe(-1);
    // spec/fixtures/score_labels.json: test_decision_levels.py checks the same table against the trainer.
    const table = JSON.parse(
      readFileSync(
        new URL("../../../spec/fixtures/score_labels.json", import.meta.url),
        "utf8",
      ),
    ) as {
      cases: {
        question: Record<string, unknown>;
        answer: unknown;
        index: number | null;
      }[];
    };
    for (const c of table.cases) {
      const spec = parseDecisionQuestions([
        { questions: { q: c.question } } as never,
      ]).get("q")!;
      const accepted = (() => {
        try {
          return validateDecisionAnswer(spec, c.answer, "q");
        } catch {
          return false;
        }
      })();
      expect(accepted, JSON.stringify(c)).toBe(c.index !== null);
    }
    expectCode(
      () =>
        plan(
          { kind: "decision" },
          withLevels([1, 2, 3]).map((r) => ({
            ...r,
            questions: { r: { ...r.questions.r, score_range: [1, 3] } },
          })) as never,
        ),
      "invalid_decision_schema",
      /levels or score_range, not both/,
    );

    const chat = [
      {
        messages: [
          { role: "user", content: "hi" },
          { role: "assistant", content: "hello" },
        ],
      },
    ];
    expectCode(
      () => plan({ kind: "sft", questions } as never, chat as never),
      "recipe_param_unsupported",
    );
  });

  it("trains decision models on frozen linden-1 only: one step over every question prompt", () => {
    const decisions = Array.from({ length: 40 }, (_, i) => ({
      session_id: `s${i}`,
      state: { ticket: `ticket ${i} `.repeat(10) },
      questions: {
        route: { type: "choice", criteria: { refund: "Money", other: null } },
        urgent: { type: "noul", instructions: "Now?" },
      },
      expected_output:
        i % 4 ? { route: "refund", urgent: true } : { route: "other" },
    }));
    for (const model of ["qwen/qwen3.5-9b", "qwen/qwen3.5-0.8b"]) {
      expectCode(
        () => plan({ kind: "decision", model }, decisions),
        "recipe_not_supported_for_model",
        /frozen gradiated\/linden-1.*no other base model.*Omit recipe.model/,
      );
    }
    expectCode(
      () =>
        plan(
          { kind: "decision", adapter: { kind: "lora", rank: 8, alpha: 8 } },
          decisions,
        ),
      "adapter_not_supported",
      /adapter 'lora' is not supported/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: "x",
            questions: Object.fromEntries(
              Array.from({ length: 65 }, (_, i) => [`q${i}`, { type: "noul" }]),
            ),
            expected_output: { q0: true },
          },
        ]),
      "invalid_decision_schema",
      /at most 64 questions/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: "x",
            questions: { ok: { type: "noul", criteria: { yes: "Y" } } },
            expected_output: { ok: true },
          },
        ]),
      "invalid_decision_schema",
      /only the keys 'true' and 'false'/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: "x",
            questions: Object.fromEntries(
              Array.from({ length: 64 }, (_, i) => [
                `q${i}`,
                { type: "noul", instructions: "w".repeat(4200) },
              ]),
            ),
            expected_output: { q0: true },
          },
        ]),
      "invalid_decision_schema",
      /instructions and criteria take \d+ bytes as JSON; a decision model allows 262144/,
    );
    const planned = plan({ kind: "decision", epochs: 3 }, decisions);
    expect(planned.estimated_steps).toBe(1);
    expect(planned.warnings.join(" ")).not.toMatch(/optimizer steps/);
    // 30 answered train records ask both questions, 10 only the route: one prompt each.
    const train = planned.resolved_config.split.train_records;
    expect(planned.estimated_tokens).toBeGreaterThan(train * 2 * 64);
    // The state is read twice in short requests, and each prompt is metered once.
    const longer = plan({ kind: "decision", max_seq_len: 4096 }, decisions);
    expect(longer.estimated_tokens).toBe(planned.estimated_tokens);
    expect(longer.resolved_config.recipe_params).toEqual({ max_seq_len: 4096 });
    const short = plan({ kind: "decision", max_seq_len: 64 }, decisions);
    expect(short.estimated_tokens).toBe(0);
    expect(short.warnings.join(" ")).toMatch(
      /training records have a question prompt over 64 tokens and will be skipped/,
    );
  });

  it("rejects records a recipe cannot train and explains the expected shape", () => {
    expectCode(
      () => plan({ kind: "sft" }, [{ metadata: { foo: "bar" } }]),
      "no_usable_records",
      /assistant/,
    );
    const encCatalog = createModelCatalog(
      JSON.stringify([
        {
          id: "test/tiny-bert",
          family: "encoder",
          adapters: ["encoder_full"],
          default_for: ["embedding"],
          price_per_million_tokens_usd: 0.08,
          max_context_tokens: 512,
          template_revision: "bge@1",
          calibrated_lrs: { embedding: 2e-5 },
          default_pooling: "cls",
        },
      ]),
    );
    expectCode(
      () =>
        planRun(request({ kind: "embedding" }), records, {
          catalog: encCatalog,
          datasetVersion: 3,
        }),
      "no_usable_records",
      /query/,
    );
    expectCode(
      () => plan({ kind: "router" }, records),
      "no_usable_records",
      /per-model scores/,
    );
    expectCode(
      () => plan({ kind: "decision" }, [{ metadata: {} }]),
      "no_usable_records",
    );
    expectCode(
      () =>
        plan(
          { kind: "decision" },
          records.map((r) => ({ ...r, expected_output: "33" })),
        ),
      "no_usable_records",
      /questions/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: { ticket: "refund" },
            questions: { route: { type: "regression", criteria: ["a", "b"] } },
            expected_output: { route: "a" },
          },
        ]),
      "invalid_decision_schema",
      /unknown type 'regression'/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: { ticket: "refund" },
            questions: { route: { type: "choice", criteria: ["only_one"] } },
            expected_output: { route: "only_one" },
          },
        ]),
      "invalid_decision_schema",
      /at least two criteria/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: { ticket: "refund" },
            questions: { ok: { type: "noul" } },
            expected_output: { ok: 1.5 },
          },
        ]),
      "invalid_decision_schema",
      /must be in \[0, 1\]/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: { ticket: "refund" },
            questions: {
              sev: { type: "score", criteria: ["low", "medium", "high"] },
            },
            expected_output: { sev: "critical" },
          },
        ]),
      "invalid_decision_schema",
      /not one of/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: { ticket: "refund" },
            questions: { route: { type: "choice", criteria: ["a", "b"] } },
            expected_output: "a",
          },
        ]),
      "invalid_decision_schema",
      /must map question -> answer/,
    );
    expectCode(
      () =>
        plan({ kind: "decision" }, [
          {
            state: { ticket: "1" },
            questions: { route: { type: "choice", criteria: ["a", "b"] } },
            expected_output: { route: "a" },
          },
          {
            state: { ticket: "2" },
            questions: { route: { type: "choice", criteria: ["a", "c"] } },
            expected_output: { route: "a" },
          },
        ]),
      "invalid_decision_schema",
      /defined differently across records/,
    );
    // Score answers given as numbers name levels before indexes (recipes/decision.py).
    const scored = (
      question: Record<string, unknown>,
      answer: unknown,
    ): DatasetRecord[] =>
      Array.from({ length: 12 }, (_, i) => ({
        state: { ticket: `${i}` },
        questions: { sev: question },
        expected_output: { sev: answer },
      }));
    const stars = { type: "score", criteria: ["1", "2", "3", "4", "5"] };
    expect(plan({ kind: "decision" }, scored(stars, 3)).usable_records).toBe(
      12,
    );
    expectCode(
      () => plan({ kind: "decision" }, scored(stars, 0)),
      "invalid_decision_schema",
      /read as a level name, not an index/,
    );
    expect(
      plan(
        { kind: "decision" },
        scored({ type: "score", criteria: ["low", "mid", "high"] }, 2),
      ).usable_records,
    ).toBe(12);
    const ten = { type: "score", score_range: [1, 10] };
    expect(plan({ kind: "decision" }, scored(ten, 10)).usable_records).toBe(12);
    expect(plan({ kind: "decision" }, scored(ten, "7")).usable_records).toBe(
      12,
    );
    // Numeric level names are decimal only ("0x1" and "1_0" are names, so a number is an index).
    expect(
      plan(
        { kind: "decision" },
        scored({ type: "score", criteria: ["0x1", "0x2", "0x3"] }, 1),
      ).usable_records,
    ).toBe(12);
    for (const answer of [0, 11, 7.5]) {
      expectCode(
        () => plan({ kind: "decision" }, scored(ten, answer)),
        "invalid_decision_schema",
        /score_range \[1, 10\]/,
      );
    }
    for (const question of [
      { type: "score", criteria: ["a", "b"], score_range: [1, 5] },
      { type: "score", score_range: [5, 1] },
      { type: "score", score_range: [1.5, 3] },
    ]) {
      expectCode(
        () => plan({ kind: "decision" }, scored(question, 1)),
        "invalid_decision_schema",
      );
    }

    expect(catalog.find("gradiated/linden-1")?.min_gpu_memory_gb).toBe(78);
    expectCode(() => plan({ kind: "sft" }, []), "empty_dataset");
    const partial = plan({ kind: "sft" }, [...records, { query: "x" }]);
    expect(partial.usable_records).toBe(40);
    expect(partial.warnings.join(" ")).toMatch(
      /1 of 41 records cannot be used/,
    );
  });

  it("accepts the documented DPO trajectory-group format and flags one-sided groups", () => {
    const group = (g: string, role: "chosen" | "rejected"): DatasetRecord => ({
      schema: "grad.trajectory/1",
      group_id: g,
      role,
      input: { messages: [{ role: "user", content: "q" }] },
      output: { turns: [{ role: "assistant", content: role }] },
    });
    const result = plan({ kind: "dpo" }, [
      group("a", "chosen"),
      group("a", "rejected"),
      group("b", "chosen"),
    ]);
    expect(result.usable_records).toBe(1);
    expect(result.warnings.join(" ")).toMatch(
      /only a chosen or only a rejected/,
    );
    expectCode(
      () => plan({ kind: "dpo" }, [group("b", "chosen")]),
      "no_usable_records",
      /group_id/,
    );
  });

  it("needs two router candidates and cartridge context", () => {
    const oneModel = records.map((r) => ({
      ...r,
      scores: { "qwen/qwen3-8b": 0.4 },
    }));
    expectCode(
      () => plan({ kind: "router" }, oneModel),
      "router_candidates_required",
    );
    // Candidates the records never score leave nothing to train on.
    expectCode(
      () => plan({ kind: "router", models: ["a/b", "c/d"] }, oneModel),
      "no_usable_records",
    );
    expectCode(
      () => plan({ kind: "cartridge", model: "test/tiny-qwen3" }, records),
      "cartridge_context_required",
    );
  });

  it("counts router prompt groups and prompt tokens, split by group like the trainer", () => {
    const models = [
      "qwen/qwen3-8b",
      "qwen/qwen3-14b",
      "qwen/qwen3-1.7b",
      "qwen/qwen3-4b",
    ];
    const prompt = (i: number) =>
      `Which planet is closest to the sun? Case ${i}.`;
    // One record per (prompt, model), as RouterBench: 300 prompts x 4 responses.
    const rows: DatasetRecord[] = Array.from({ length: 300 }, (_, i) =>
      models.map((m, j) => ({
        id: `r${i}-${j}`,
        session_id: `r${i}-${j}`,
        group_id: `g${i}`,
        messages: [
          { role: "user" as const, content: prompt(i) },
          { role: "assistant" as const, content: "A long answer ".repeat(40) },
        ],
        metadata: { model: m },
        scores: { correct: j % 2 },
      })),
    ).flat();
    const router = plan(
      { kind: "router", batch_size: 16, model: "test/tiny-qwen3" },
      rows,
    );
    const { train_records, eval_records, strategy } =
      router.resolved_config.split;
    expect(strategy).toBe("by_session");
    expect(train_records % 4).toBe(0); // whole groups land on one side
    expect(eval_records % 4).toBe(0);
    const groups = train_records / 4;
    // Training is one step, the head fit (recipes/router.py fixed_steps).
    expect(router.estimated_steps).toBe(1);
    expect(router.warnings.join(" ")).not.toMatch(/steps/);
    // Prompt tokens only, once per group: header 3 + text + footer 2 + generation header 3.
    const perGroup = 3 + Math.ceil(prompt(0).length / 4) + 2 + 3;
    expect(router.estimated_tokens).toBeGreaterThanOrEqual(groups * perGroup);
    expect(router.estimated_tokens).toBeLessThanOrEqual(
      groups * (perGroup + 1),
    );
    expect(router.trained_token_fraction).toBe(1);

    // Without group_id, records join on their prompt (recipes/router.py prompt_key).
    const ungrouped = plan(
      { kind: "router", batch_size: 16 },
      rows.map(({ group_id: _drop, ...r }) => r),
    );
    expect(ungrouped.resolved_config.split.train_records % 4).toBe(0);
    expect(ungrouped.estimated_tokens).toBeGreaterThan(0);

    // The router trains one configuration: a head on frozen Qwen3.5-2B cut after layer 12,
    // encoding each training prompt once whatever the epochs, reading its last 8192 tokens.
    const defaults = plan({ kind: "router", batch_size: 16 }, rows);
    expect(defaults.resolved_config.model).toBe("qwen/qwen3.5-2b");
    expect(defaults.resolved_config.adapter).toEqual({ kind: "frozen_head" });
    expect(defaults.resolved_config.recipe_params.max_seq_len).toBe(8192);
    const threeEpochs = plan(
      { kind: "router", batch_size: 16, epochs: 3 },
      rows,
    );
    expect(threeEpochs.estimated_tokens).toBe(defaults.estimated_tokens);
    expect(threeEpochs.estimated_steps).toBe(1);
    // The head's own schedule: lr, epochs and batch_size are ignored, and the plan says so.
    expect(threeEpochs.warnings.join(" ")).toMatch(
      /ignores recipe\.epochs, recipe\.batch_size: .*Omit them/,
    );
    expect(defaults.resolved_config.lr_source).toMatch(/^unused: /);
    expect(plan({ kind: "router", lr: 1e-3 }, rows).warnings.join(" ")).toMatch(
      /ignores recipe\.lr:/,
    );
    expect(plan({ kind: "router" }, rows).warnings.join(" ")).not.toMatch(
      /ignores recipe/,
    );
    for (const model of [
      "qwen/qwen3.5-0.8b",
      "qwen/qwen3.5-4b",
      "qwen/qwen3.5-9b",
    ]) {
      expectCode(
        () => plan({ kind: "router", model }, rows),
        "recipe_not_supported_for_model",
        /frozen qwen\/qwen3\.5-2b cut after layer 12.*no other base model/,
      );
    }
    expectCode(
      () =>
        plan(
          { kind: "router", adapter: { kind: "lora", rank: 8, alpha: 16 } },
          rows,
        ),
      "adapter_not_supported",
      /adapter 'lora' is not supported\. Omit recipe\.adapter/,
    );
    expect(
      plan({ kind: "router", adapter: { kind: "frozen_head" } }, rows)
        .resolved_config.adapter,
    ).toEqual({ kind: "frozen_head" });

    // recipe.candidates is the router's candidate list; recipe.models its deprecated alias.
    const named = plan(
      { kind: "router", candidates: ["qwen/qwen3-8b", "qwen/qwen3-14b"] },
      rows,
    );
    expect(named.resolved_config.recipe_params.models).toEqual([
      "qwen/qwen3-8b",
      "qwen/qwen3-14b",
    ]);
    expect(
      plan(
        {
          kind: "router",
          candidates: ["qwen/qwen3-8b", "qwen/qwen3-14b"],
          models: ["qwen/qwen3-8b", "qwen/qwen3-14b"],
        },
        rows,
      ).resolved_config.recipe_params.models,
    ).toEqual(["qwen/qwen3-8b", "qwen/qwen3-14b"]);
    expectCode(
      () =>
        plan(
          {
            kind: "router",
            candidates: ["qwen/qwen3-8b", "qwen/qwen3-14b"],
            models: ["qwen/qwen3-8b", "qwen/qwen3-4b"],
          },
          rows,
        ),
      "recipe_param_invalid",
      /candidates and recipe.models/,
    );
    expectCode(
      () => plan({ kind: "sft", candidates: ["qwen/qwen3-8b"] }, rows),
      "recipe_param_unsupported",
    );

    // max_seq_len caps each prompt (left truncation in the trainer) and the token estimate.
    const capped = plan({ kind: "router", max_seq_len: 16 }, rows);
    expect(capped.resolved_config.recipe_params.max_seq_len).toBe(16);
    expect(capped.estimated_tokens).toBeLessThanOrEqual(
      16 * capped.resolved_config.split.train_records,
    );
    expect(capped.warnings.join(" ")).toMatch(/exceed 16 tokens/);
    expectCode(
      () =>
        plan(
          { kind: "router", max_seq_len: 32_768, model: "test/tiny-qwen3" },
          rows,
        ),
      "max_seq_len_exceeds_context",
    );
  });

  it("keeps multi-turn conversations intact under by_session for router splits", () => {
    const models = ["qwen/qwen3-1.7b", "qwen/qwen3-8b"];
    // 20 conversations x 3 turns x 2 models = 120 rows; every turn shares session_id.
    const rows: DatasetRecord[] = [];
    for (let s = 0; s < 20; s += 1) {
      for (let t = 0; t < 3; t += 1) {
        for (const [j, m] of models.entries()) {
          rows.push({
            id: `s${s}-t${t}-m${j}`,
            session_id: `conv-${s}`,
            group_id: `s${s}-t${t}`,
            messages: [
              { role: "user", content: `Conversation ${s}, turn ${t}` },
              { role: "assistant", content: `Reply from ${m}` },
            ],
            metadata: { model: m },
            scores: { ok: j },
          });
        }
      }
    }

    const bySession = splitForRecipe("router", rows, {
      strategy: "by_session",
      eval_fraction: 0.3,
      seed: 42,
    });
    const trainSessions = new Set(bySession.train.map((r) => r.session_id));
    const evalSessions = new Set(bySession.eval.map((r) => r.session_id));
    expect(trainSessions.size).toBeGreaterThan(0);
    expect(evalSessions.size).toBeGreaterThan(0);
    for (const sid of evalSessions) {
      expect(trainSessions.has(sid)).toBe(false);
    }
    // Every conversation has 3 turns x 2 models = 6 rows.
    expect(bySession.train.length % 6).toBe(0);
    expect(bySession.eval.length % 6).toBe(0);

    // Explicitly opting into by_group splits turns independently while keeping prompt groups intact.
    const byGroup = splitForRecipe("router", rows, {
      strategy: "by_group",
      eval_fraction: 0.3,
      seed: 42,
    });
    expect(byGroup.train.length % 2).toBe(0);
    expect(byGroup.eval.length % 2).toBe(0);
    const groupTrainSessions = new Set(byGroup.train.map((r) => r.session_id));
    const groupEvalSessions = new Set(byGroup.eval.map((r) => r.session_id));
    expect(
      [...groupEvalSessions].some((sid) => groupTrainSessions.has(sid)),
    ).toBe(true);

    // Planner summary counts selection/heldout folds at the session granularity (multiples of 3 turns).
    const planned = plan({ kind: "router" }, rows, {
      split: { strategy: "by_session", eval_fraction: 0.3, seed: 42 },
    });
    const splitCounts = planned.router_summary?.split_counts;
    expect(splitCounts).toBeDefined();
    expect(splitCounts!.train_groups % 3).toBe(0);
    expect(splitCounts!.selection_groups % 3).toBe(0);
    expect(splitCounts!.heldout_groups % 3).toBe(0);
  });

  it("estimates chat tokens with exact ChatML framing and the trainer's 8,192-token cut", () => {
    const one = (content: string): DatasetRecord => ({
      id: "x",
      messages: [
        { role: "user", content: "abcd" },
        { role: "assistant", content },
      ],
    });
    const rendered = renderMessages("x", one("wxyz").messages ?? [], {
      templateRevision: "qwen3@3",
      train_on: "last",
      thinking: "auto",
      preserve_thinking: false,
    });
    // user: 3 + 1 + 2; assistant: 3 + 4 (empty think) + 1 + 2, of which the
    // answer and its <|im_end|> train (not the newline after it).
    expect(rendered.total_tokens).toBe(16);
    expect(rendered.trained_tokens).toBe(2);
    expect(rendered.spans[0]?.text).toContain("<think>\n\n</think>");
    const long = plan({ kind: "sft" }, [one("y".repeat(160_000))], {
      split: { eval_fraction: 0 },
    });
    expect(long.estimated_tokens).toBe(32768);
    expect(long.warnings.join(" ")).toMatch(/exceed 32768 tokens/);
  });

  it("estimates what the trainer bills: tokenizer density, both pair sides, whole batches per epoch", () => {
    // r8 trial: a dev-model SFT run planned $1.13 and billed about 2.3x that (chars/4
    // against a 1.5 characters-a-token tokenizer); DPO missed the rejected side and the
    // prompt's second pass; 3 epochs planned 32 steps where the trainer ran 33.
    const dense = createModelCatalog(
      JSON.stringify([
        {
          id: "test/dense",
          family: "llm",
          adapters: ["lora"],
          price_per_million_tokens_usd: 1,
          chars_per_token: 1.5,
          calibrated_lrs: { sft: 1e-3, dpo: 1e-4 },
        },
      ]),
    );
    expect(dense.charsPerToken("TEST/Dense")).toBe(1.5);
    expect(dense.charsPerToken("qwen/qwen3-8b")).toBe(4);
    expect(dense.find("test/dense")).not.toHaveProperty("chars_per_token");
    const long = (i: number): DatasetRecord => ({
      id: `r${i}`,
      messages: [
        { role: "user", content: "q".repeat(600) },
        { role: "assistant", content: "a".repeat(600) },
      ],
    });
    const rows = Array.from({ length: 83 }, (_, i) => long(i));
    const at = (cat: typeof catalog, recipe: Record<string, unknown>) =>
      planRun(
        request(
          { kind: "sft", model: "test/dense", batch_size: 8, ...recipe },
          { split: { eval_fraction: 0 } },
        ),
        rows,
        { catalog: cat, datasetVersion: 1 },
      );
    const sft = at(dense, {});
    expect(sft.estimated_tokens).toBe(83 * (3 + 400 + 2 + 3 + 4 + 400 + 2));
    expect(sft.cost_breakdown).toEqual({
      train_usd: sft.estimated_cost_usd,
      teacher_usd: 0,
      eval_usd: 0,
    });
    // ceil(83 / 8) = 11 steps per epoch, as the trainer's loop: 33, not ceil(249 / 8) = 32.
    expect(at(dense, { epochs: 3 }).estimated_steps).toBe(33);
    expect(at(dense, { epochs: 3 }).estimated_tokens).toBe(
      3 * sft.estimated_tokens,
    );

    const pairs = Array.from({ length: 40 }, (_, i) => ({
      id: `p${i}`,
      prompt: "q".repeat(300),
      chosen: "c".repeat(150),
      rejected: "r".repeat(30),
    }));
    const dpo = planRun(
      request(
        { kind: "dpo", model: "test/dense", batch_size: 8 },
        { split: { eval_fraction: 0 } },
      ),
      pairs,
      { catalog: dense, datasetVersion: 1 },
    );
    // Each pair: user prompt (3 + 200 + 2) on both sides, plus each answer (3 + 4 + n + 2).
    expect(dpo.estimated_tokens).toBe(40 * (2 * 205 + (9 + 100) + (9 + 20)));
    expect(dpo.estimated_steps).toBe(5);
  });

  it("defaults small datasets to a smaller batch and warns about few optimizer steps", () => {
    const rows = Array.from({ length: 40 }, (_, i) => chat(i));
    const small = plan({ kind: "sft" }, rows);
    const train = small.resolved_config.split.train_records;
    expect(small.resolved_config.batch_size).toBe(
      Math.max(8, Math.floor(train / 4)),
    );
    expect(small.estimated_steps).toBe(
      Math.ceil(train / small.resolved_config.batch_size),
    );
    const pinned = plan({ kind: "sft", batch_size: 128 }, rows);
    // The auto lr follows the batch size (sqrt scaling from the calibrated 128).
    const scale = Math.sqrt(small.resolved_config.batch_size / 128);
    expect(small.resolved_config.lr).toBeCloseTo(
      Number((pinned.resolved_config.lr * scale).toPrecision(3)),
      8,
    );
    expect(pinned.estimated_steps).toBe(1);
    expect(pinned.warnings).toContain(
      `${train} training examples at batch 128 is 1 step per epoch, below the 100 steps we recommend; consider more data, more epochs or a smaller batch_size.`,
    );
    const big = Array.from({ length: 2000 }, (_, i) => chat(i));
    expect(plan({ kind: "sft" }, big).resolved_config.batch_size).toBe(128);
    const embedding = Array.from({ length: 40 }, (_, i) => ({
      id: `e${i}`,
      query: `q${i}`,
      positive: `p${i}`,
    }));
    const encCatalog = createModelCatalog(
      JSON.stringify([
        {
          id: "test/tiny-bert",
          family: "encoder",
          adapters: ["encoder_full"],
          default_for: ["embedding"],
          price_per_million_tokens_usd: 0.08,
          max_context_tokens: 512,
          template_revision: "bge@1",
          calibrated_lrs: { embedding: 2e-5 },
          default_pooling: "cls",
        },
      ]),
    );
    expect(
      planRun(request({ kind: "embedding" }), embedding, {
        catalog: encCatalog,
        datasetVersion: 3,
      }).resolved_config.batch_size,
    ).toBe(128);
  });

  it("checkpoints every 10% of steps (at least every 20), evaluates every 25%, and estimates duration and GPU memory", () => {
    const many = Array.from({ length: 4000 }, (_, i) => chat(i));
    const big = plan({ kind: "sft", batch_size: 8 }, many);
    expect(big.estimated_steps).toBeGreaterThan(400);
    expect(big.resolved_config.checkpoint_every_steps).toBe(20);
    // Evals cost far more than checkpoints: every 25% of the run, at most every 20 steps.
    expect(big.resolved_config.eval_every_steps).toBe(
      Math.ceil(big.estimated_steps * 0.25),
    );
    const small = plan({ kind: "sft" }, records);
    expect(small.resolved_config.checkpoint_every_steps).toBe(1);
    expect(small.resolved_config.eval_every_steps).toBe(small.estimated_steps);
    const mid = plan({ kind: "sft", batch_size: 1 }, records.slice(0, 30));
    expect(mid.resolved_config.checkpoint_every_steps).toBe(
      Math.floor(mid.estimated_steps * 0.1),
    );

    expect(big.min_gpu_memory_gb).toBe(40);
    expect(big.estimated_duration_s).toBeGreaterThan(35);
    const slower = plan(
      { kind: "sft", batch_size: 8, model: "qwen/qwen3.8-27b" },
      many,
    );
    expect(slower.min_gpu_memory_gb).toBe(76);
    expect(slower.estimated_duration_s).toBeGreaterThan(
      big.estimated_duration_s,
    );
    // The CPU dev models finish in seconds, not a 9B's minutes.
    const dev = plan({ kind: "sft", model: "test/tiny-qwen3" }, records);
    expect(dev.min_gpu_memory_gb).toBeNull();
    expect(dev.estimated_duration_s).toBeLessThan(30);
    expect(
      plan({ kind: "sft", model: "test/tiny-qwen3" }, records)
        .min_gpu_memory_gb,
    ).toBeNull();
  });

  it("plans SFT and DPO on the production trainable bases with their own templates", () => {
    const builtin = createModelCatalog().list();
    expect(builtin.map((m) => m.id)).toEqual([
      "qwen/qwen3.5-0.8b",
      "qwen/qwen3.5-2b",
      "qwen/qwen3.5-4b",
      "qwen/qwen3.5-9b",
      "qwen/qwen3.8-27b",
      "gradiated/linden-1",
    ]);
    const bases = builtin.filter((m) => m.id !== "gradiated/linden-1");
    for (const model of bases) {
      expect(model.recipes).toEqual(
        model.id === "qwen/qwen3.5-2b"
          ? ["distill", "dpo", "grpo", "reward", "router", "sft"]
          : ["distill", "dpo", "grpo", "reward", "sft"],
      );
      expect(model.adapters).toEqual(["lora"]);
      // An "80 GB" H100 reports 79.6 GB to the claim: asking for 80 would never be claimed.
      expect(model.min_gpu_memory_gb).toBeLessThan(79.6);
      const p = plan({ kind: "sft", model: model.id }, records);
      expect(p.resolved_config.template_revision).toBe(model.template_revision);
      expect(p.resolved_config.lr_source).toMatch(/calibrated/);
      if (model.id !== "qwen/qwen3.5-2b") {
        expectCode(
          () => plan({ kind: "router", model: model.id }, records),
          "recipe_not_supported_for_model",
        );
      }
    }
  });

  it("plans GRPO with rollout+update token estimates, validators, advantages and max_steps", () => {
    const gsm8kRecords: DatasetRecord[] = Array.from(
      { length: 20 },
      (_, i) => ({
        id: `g${i}`,
        prompt: `What is ${i} + ${i + 1}?`,
        expected_output: `Work...\n#### ${2 * i + 1}`,
      }),
    );
    const defaults = plan({ kind: "grpo", validator: "math" }, gsm8kRecords);
    expect(defaults.resolved_config.model).toBe("qwen/qwen3.5-9b");
    expect(defaults.resolved_config.recipe_kind).toBe("grpo");
    expect(defaults.resolved_config.lr_source).toMatch(/calibrated/);
    expect(defaults.resolved_config.recipe_params).toEqual({
      validator: "math_equivalence",
      group_size: 8,
      max_tokens: 1024,
      temperature: 1.0,
      advantage: "group_std",
      kl_coef: 0.04,
      skip_zero_var: true,
      loss: { kind: "grpo", clip_low: 0.2, clip_high: 0.2 },
    });
    expect(defaults.usable_records).toBe(20);
    expect(defaults.estimated_tokens).toBeGreaterThan(0);

    // kl_coef=0 removes the reference forward pass (2x instead of 3x).
    const noKl = plan(
      {
        kind: "grpo",
        validator: "math",
        kl_coef: 0,
        advantage: "dr_grpo",
        clip_high: 0.28,
        system_prompt: "Show your work.",
      },
      gsm8kRecords,
    );
    expect(noKl.resolved_config.recipe_params).toMatchObject({
      advantage: "dr_grpo",
      kl_coef: 0,
      system_prompt: "Show your work.",
      loss: { kind: "grpo", clip_low: 0.2, clip_high: 0.28 },
    });
    expect(noKl.estimated_tokens).toBeLessThan(defaults.estimated_tokens);

    // max_steps caps steps and scales estimated tokens proportionally.
    const full = plan(
      { kind: "grpo", validator: "math", batch_size: 4, epochs: 2 },
      gsm8kRecords,
    );
    const capped = plan(
      {
        kind: "grpo",
        validator: "math",
        batch_size: 4,
        epochs: 2,
        max_steps: 2,
      },
      gsm8kRecords,
    );
    expect(capped.estimated_steps).toBe(2);
    expect(capped.estimated_tokens).toBeLessThan(full.estimated_tokens);

    // Prompt-only validators (json_valid, regex, non_empty) work without expected_output.
    const promptsOnly: DatasetRecord[] = Array.from({ length: 10 }, (_, i) => ({
      id: `p${i}`,
      prompt: `Return JSON for item ${i}`,
    }));
    const jsonPlan = plan(
      { kind: "grpo", validator: "json_valid", advantage: "rloo" },
      promptsOnly,
    );
    expect(jsonPlan.resolved_config.recipe_params).toMatchObject({
      validator: "json",
      advantage: "rloo",
    });
    expect(jsonPlan.usable_records).toBe(10);
    expectCode(
      () => plan({ kind: "grpo", validator: "exact_match" }, promptsOnly),
      "no_usable_records",
    );

    // Regex validator validation.
    const regexPlan = plan(
      { kind: "grpo", validator: "regex", validator_pattern: "^\\{.*\\}$" },
      promptsOnly,
    );
    expect(regexPlan.resolved_config.recipe_params).toMatchObject({
      validator: "regex",
      validator_pattern: "^\\{.*\\}$",
    });
    expectCode(
      () => plan({ kind: "grpo", validator: "regex" }, promptsOnly),
      "recipe_param_invalid",
    );
    expectCode(
      () =>
        plan(
          { kind: "grpo", validator: "regex", validator_pattern: "[unclosed" },
          promptsOnly,
        ),
      "recipe_param_invalid",
    );
    expectCode(
      () =>
        plan(
          { kind: "grpo", validator: "math", validator_pattern: "foo" },
          gsm8kRecords,
        ),
      "recipe_param_unsupported",
    );
  });

  it("plans distillation with the teacher's cost and validates the teacher", () => {
    const prompts = records.map((r) => ({
      ...r,
      messages: r.messages?.slice(0, 1),
    }));
    const distill = (
      recipe: Record<string, unknown>,
      rows: DatasetRecord[] = prompts,
    ) => plan({ kind: "distill", ...recipe }, rows);

    const onPolicy = distill({
      model: "qwen/qwen3.5-4b",
      teacher: "qwen/qwen3.5-9b",
      batch_size: 128,
      rollout: { kind: "on_policy", max_new_tokens: 64 },
    });
    expect(onPolicy.resolved_config.model).toBe("qwen/qwen3.5-4b");
    expect(onPolicy.resolved_config.lr).toBeCloseTo(2e-4, 8);
    expect(onPolicy.resolved_config.adapter).toMatchObject({ kind: "lora" });
    expect(onPolicy.resolved_config.recipe_params).toMatchObject({
      teacher: "qwen/qwen3.5-9b",
      rollout: { kind: "on_policy", max_new_tokens: 64 },
      loss: { kind: "top_k_kl_distill", top_k: 32 },
      teacher_token_weight: 1.875,
    });
    const teacher = onPolicy.teacher;
    expect(teacher).toMatchObject({
      model: "qwen/qwen3.5-9b",
      price_per_million_tokens: 1.5,
    });
    expect(teacher?.estimated_tokens).toBeGreaterThan(64 * prompts.length);
    const train = onPolicy.resolved_config.split.train_records;
    expect(onPolicy.estimated_tokens).toBeGreaterThan(
      (teacher?.estimated_tokens ?? 0) * 1.4,
    );
    expect(onPolicy.estimated_tokens).toBeGreaterThan(2 * 64 * train);
    expect(onPolicy.estimated_cost_usd).toBeCloseTo(
      (onPolicy.estimated_tokens / 1e6) * 0.8,
      4,
    );
    expect(onPolicy.labeling).toBeNull();

    // auto sizes answers from the records' own assistant turns (or 256 without any).
    const sized = distill(
      { model: "qwen/qwen3.5-4b", teacher: "qwen/qwen3.5-9b" },
      records,
    );
    expect(sized.resolved_config.recipe_params.rollout).toEqual({
      kind: "on_policy",
      max_new_tokens: 32,
    });
    expect(
      distill({ teacher: "qwen/qwen3.5-9b" }).resolved_config,
    ).toMatchObject({
      model: "qwen/qwen3.5-4b",
      recipe_params: { rollout: { max_new_tokens: 256 } },
    });

    expectCode(
      () => distill({ teacher: "qwen/qwen3.5-4b" }),
      "distill_teacher_is_student",
    );
    const contextOnly = distill({
      teacher: "qwen/qwen3.5-4b",
      context_text: "Refunds take 30 days.",
    });
    expect(contextOnly.teacher?.estimated_tokens).toBeGreaterThan(0);
    expect(
      distill({
        model: "qwen/qwen3.5-9b",
        teacher: "qwen/qwen3.5-4b",
      }).warnings.join(" "),
    ).toMatch(/smaller than the student/);
    // A 27B teacher beside the student doesn't fit one 80 GB GPU (same template_revision test via extra model).
    const bigTeacherCatalog = createModelCatalog(
      JSON.stringify([
        ...JSON.parse(TINY_MODELS_JSON),
        {
          id: "test/qwen3.5-huge",
          family: "llm",
          adapters: ["lora"],
          price_per_million_tokens_usd: 1.5,
          max_context_tokens: 262_144,
          template_revision: "qwen3.5@1",
          calibrated_lrs: {},
          min_gpu_memory_gb: 96,
        },
      ]),
    );
    expectCode(
      () =>
        planRun(
          request({
            kind: "distill",
            model: "qwen/qwen3.8-27b",
            teacher: "test/qwen3.5-huge",
          }),
          prompts,
          { catalog: bigTeacherCatalog, datasetVersion: 3 },
        ),
      "distill_tokenizer_mismatch",
    );
    expectCode(
      () =>
        planRun(
          request({
            kind: "distill",
            model: "qwen/qwen3.5-9b",
            teacher: "qwen/qwen3.5-9b",
          }),
          prompts,
          { catalog, datasetVersion: 3 },
        ),
      "distill_teacher_is_student",
    );
    expect(onPolicy.min_gpu_memory_gb).toBe(50);
    expectCode(
      () => distill({ teacher: "sft@2026-11-27-1" }),
      "distill_teacher_unsupported",
      /OffPolicy/,
    );
    expectCode(
      () => distill({ teacher: "openai/gpt-x" }),
      "unknown_model",
      /OffPolicy/,
    );
    expectCode(
      () => distill({ teacher: "gradiated/linden-1" }),
      "distill_tokenizer_mismatch",
    );
    expectCode(
      () =>
        distill(
          { teacher: "qwen/qwen3.5-9b" },
          records.map((r) => ({
            ...r,
            messages: [{ role: "system", content: "x" }],
          })),
        ),
      "no_usable_records",
      /no user prompt/,
    );

    // Off-policy: the teacher answers in a labeling eval, billed as an eval.
    const labeling = {
      estimated_model_calls: 40,
      estimated_judge_calls: 0,
      estimated_cost_usd: 0.05,
    };
    const offPolicy = planRun(
      request({
        kind: "distill",
        model: "qwen/qwen3.5-4b",
        teacher: "anthropic/claude-x",
        rollout: { kind: "off_policy" },
      }),
      prompts,
      { catalog, datasetVersion: 3, labeling },
    );
    expect(offPolicy.resolved_config.recipe_params).toEqual({
      teacher: "anthropic/claude-x",
      rollout: { kind: "off_policy", max_new_tokens: 1024 },
      loss: { kind: "cross_entropy" },
    });
    expect(offPolicy.teacher).toBeNull();
    expect(offPolicy.labeling).toEqual(labeling);
    expect(offPolicy.estimated_cost_usd).toBeGreaterThan(0.05);
    expect(offPolicy.warnings.join(" ")).toMatch(
      /teacher 'anthropic\/claude-x' answers each prompt/,
    );
    const crossFamilyOffPolicy = planRun(
      request({
        kind: "distill",
        model: "qwen/qwen3.5-4b",
        teacher: "qwen/qwen3.8-27b",
        rollout: { kind: "off_policy" },
      }),
      prompts,
      { catalog, datasetVersion: 3, labeling },
    );
    expect(crossFamilyOffPolicy.warnings.join(" ")).not.toMatch(
      /smaller than the student/,
    );
    const smallerOffPolicyTeacher = planRun(
      request({
        kind: "distill",
        model: "qwen/qwen3.5-4b",
        teacher: "qwen/qwen3.5-2b",
        rollout: { kind: "off_policy" },
      }),
      prompts,
      { catalog, datasetVersion: 3, labeling },
    );
    expect(smallerOffPolicyTeacher.warnings.join(" ")).toMatch(
      /smaller than the student/,
    );
    const moeCatalog = createModelCatalog(
      JSON.stringify([
        {
          id: "test/dense-12b",
          family: "llm",
          adapters: ["lora"],
          price_per_million_tokens_usd: 2.0,
          calibrated_lrs: { distill: 2e-4 },
          min_gpu_memory_gb: 48,
          param_billions: 12,
        },
        {
          id: "test/moe-26b-a4b",
          family: "llm",
          adapters: ["lora"],
          price_per_million_tokens_usd: 1.2,
          calibrated_lrs: { distill: 1.5e-4 },
          min_gpu_memory_gb: 68,
          param_billions: 26,
        },
      ]),
    );
    const moeTeacher = planRun(
      request({
        kind: "distill",
        model: "test/dense-12b",
        teacher: "test/moe-26b-a4b",
        rollout: { kind: "off_policy" },
      }),
      prompts,
      { catalog: moeCatalog, datasetVersion: 3, labeling },
    );
    expect(moeTeacher.warnings.join(" ")).not.toMatch(
      /smaller than the student/,
    );
    expect(() =>
      plan(
        { kind: "distill", teacher: "x/y", rollout: { kind: "off_policy" } },
        prompts,
      ),
    ).toThrow(/labeling eval/);
  });

  it("plans reward models on pairs and pointwise scores", () => {
    const pairs = Array.from({ length: 20 }, (_, i) => ({
      id: `p${i}`,
      prompt: `q${i}`,
      chosen: "good",
      rejected: "bad",
    }));
    const reward = plan({ kind: "reward", batch_size: 128 }, [
      ...pairs,
      ...records,
    ]);
    expect(reward.resolved_config).toMatchObject({
      model: "qwen/qwen3.5-9b",
      adapter: { kind: "lora", rank: 32 },
      recipe_kind: "reward",
      split: { strategy: "by_group" },
    });
    expect(reward.resolved_config.lr).toBeCloseTo(1e-4, 8);
    expect(reward.usable_records).toBe(20);
    expect(reward.warnings.join(" ")).toMatch(
      /40 of 60 records cannot be used by 'reward' .*for example 'r0', 'r1', 'r2'/,
    );
    const scored = records.map((r, i) => ({
      ...r,
      scores: { resolved: i % 2 },
    }));
    const pointwise = plan({ kind: "reward", rubric: "resolved" }, scored);
    expect(pointwise.usable_records).toBe(40);
    expect(pointwise.resolved_config.recipe_params).toEqual({
      rubric: "resolved",
    });
    expectCode(
      () => plan({ kind: "reward" }, scored),
      "no_usable_records",
      /Reward models need/,
    );
  });

  it("scales lr, warns on few steps, empty eval split and budget, and supports explicit lr", () => {
    const scaled = plan({ kind: "sft", batch_size: 512, lr_scale: 2 }, records);
    expect(scaled.resolved_config.lr).toBeCloseTo(5e-4 * 2 * 2, 8);
    expect(scaled.warnings.join(" ")).toMatch(/below the 100/);
    const explicit = plan({ kind: "sft", lr: 1e-4 }, records);
    expect(explicit.resolved_config.lr_source).toBe("explicit");
    const noEval = plan({ kind: "sft" }, records, {
      split: { eval_fraction: 0 },
    });
    expect(noEval.warnings.join(" ")).toMatch(/eval split is empty/);
    const budget = plan({ kind: "sft" }, records, { max_cost_usd: 0.0000001 });
    expect(budget.warnings.join(" ")).toMatch(/stopped_budget/);
    // Sub-cent amounts keep two significant digits instead of "$0.00 exceeds $0.00".
    expect(budget.warnings.join(" ")).toMatch(
      /\(\$0\.0\d*[1-9]\d*\) exceeds max_cost_usd \(\$0\.00000010\)/,
    );
    expect(formatUsd(0)).toBe("$0.00");
    expect(formatUsd(12.345)).toBe("$12.35");
    expect(formatUsd(0.00041)).toBe("$0.00041");
    expect(formatUsd(0.00001)).toBe("$0.000010");
    // One example per step at most: a batch size can't reach 100 steps, and "1 step" is singular.
    const one = plan({ kind: "sft" }, records.slice(0, 4));
    const few = one.warnings.find((w) => w.includes("below the 100"));
    expect(few).toMatch(
      /^\d training examples at batch 8 is 1 step per epoch, below the 100 steps we recommend; consider more data, more epochs or a smaller batch_size\.$/,
    );
    const many = Array.from({ length: 400 }, (_, i) => chat(i));
    const advice = plan({ kind: "sft", batch_size: 32 }, many).warnings.find(
      (w) => w.includes("below the 100"),
    );
    expect(advice).toMatch(
      /^\d+ training examples at batch 32 is \d+ steps per epoch, below the 100 steps we recommend; use batch_size=\d+ \(or add epochs or data\)\.$/,
    );
    const epochs = plan({ kind: "sft", batch_size: 32, epochs: 3 }, many);
    expect(epochs.warnings.join(" ")).toMatch(
      /at batch 32 is (\d+) steps per epoch \(\d+ over 3 epochs\)/,
    );
    const long = plan({ kind: "sft", model: "test/tiny-qwen3" }, [
      {
        messages: [
          { role: "user", content: "x".repeat(20_000) },
          { role: "assistant", content: "y" },
        ],
      },
    ]);
    expect(long.warnings.join(" ")).toMatch(/truncated/);
  });
});

describe("catalog", () => {
  it("extends and overrides via GRAD_EXTRA_MODELS_JSON and validates it", () => {
    expect(catalog.find("TEST/Tiny-Qwen3")?.price_per_million_tokens_usd).toBe(
      1,
    );
    expect(catalog.priceFor("qwen/qwen3.5-9b")).toBe(1.5);
    expect(catalog.priceFor("qwen/qwen3.8-27b")).toBe(4.2);
    expect(catalog.find("qwen/qwen3-8b")).toBeUndefined();
    expect(catalog.findRetired?.("qwen/qwen3-8b")?.hf_repo).toBe(
      "Qwen/Qwen3-8B",
    );
    expect(catalog.retiredPriceFor?.("qwen/qwen3-8b")).toBe(0.5);
    expect(catalog.judgePriceFor("qwen/qwen3-32b")).toBe(1.5);
    expect(catalog.priceFor("nope")).toBeUndefined();
    expect(createModelCatalog().find("test/tiny-qwen3")).toBeUndefined();
    expect(() => createModelCatalog("{nope")).toThrow(/not valid JSON/);
    expect(() => createModelCatalog('[{"id": "x"}]')).toThrow(/is invalid/);
    const override = createModelCatalog(
      '[{"id":"qwen/qwen3.5-9b","family":"llm","adapters":["lora"],"price_per_million_tokens_usd":9,"calibrated_lrs":{"sft":1e-4}}]',
    );
    expect(override.find("qwen/qwen3.5-9b")).toMatchObject({
      price_per_million_tokens_usd: 9,
      recipes: ["sft"],
    });
  });

  it("prices judges from the catalog and GRAD_JUDGE_MODELS_JSON only", () => {
    const judges = createModelCatalog(
      undefined,
      '[{"id":"Anthropic/Claude-X","price_per_million_tokens_usd":3}]',
    );
    expect(judges.judgePriceFor("anthropic/claude-x")).toBe(3);
    expect(judges.judgePriceFor("qwen/qwen3.5-9b")).toBe(1.5);
    expect(judges.judgePriceFor("nope")).toBeUndefined();
    expect(judges.judgeModels()).toContain("anthropic/claude-x");
    expect(judges.find("anthropic/claude-x")).toBeUndefined();
    expect(judges.priceVersion).not.toBe(createModelCatalog().priceVersion);
    expect(() => createModelCatalog(undefined, "{nope")).toThrow(
      /GRAD_JUDGE_MODELS_JSON is not valid JSON/,
    );
    expect(() =>
      createModelCatalog(
        undefined,
        '[{"id":"j","price_per_million_tokens_usd":0}]',
      ),
    ).toThrow(/GRAD_JUDGE_MODELS_JSON is invalid/);
  });
});

describe("record helpers", () => {
  it("extracts conversations and prompts from every documented shape", () => {
    expect(recordConversation({ prompt: "p", completion: "c" })).toHaveLength(
      2,
    );
    expect(
      recordConversation({
        prompt: [{ role: "user", content: "p" }],
        expected_output: { content: "e" },
      }),
    ).toHaveLength(2);
    expect(recordConversation({ prompt: "p" })).toHaveLength(1);
    expect(
      recordConversation({
        input: { messages: [{ role: "user", content: "u" }] },
        expected_output: "e",
      }),
    ).toHaveLength(2);
    expect(
      recordConversation({
        input: { messages: [{ role: "user", content: "u" }] },
      }),
    ).toHaveLength(1);
    expect(recordConversation({ query: "q" })).toEqual([]);

    expect(
      recordPromptAndReference({
        input: { messages: [{ role: "user", content: "u" }] },
        output: { turns: [{ role: "assistant", content: "a" }] },
      }),
    ).toEqual({ prompt: [{ role: "user", content: "u" }], reference: "a" });
    expect(
      recordPromptAndReference({
        prompt: "p",
        completion: [{ role: "assistant", content: "c" }],
      })?.reference,
    ).toBe("c");
    expect(
      recordPromptAndReference({ prompt: "p", expected_output: { label: "L" } })
        ?.reference,
    ).toBe("L");
    expect(recordPromptAndReference({ prompt: "p" })?.reference).toBeNull();
    expect(recordPromptAndReference(chat(1))).toEqual({
      prompt: [{ role: "user", content: "question 1" }],
      reference: "answer 1",
    });
    expect(
      recordPromptAndReference({
        messages: [{ role: "assistant", content: "x" }],
      }),
    ).toBeNull();
    expect(
      recordPromptAndReference({
        messages: [
          { role: "user", content: [{ type: "text", text: "multi" }] },
        ],
      })?.reference,
    ).toBeNull();
  });

  it("counts usable records per recipe", () => {
    const turn = (role: "user" | "assistant", content: string) => ({
      role,
      content,
    });
    // TRL's implicit-prompt pairs: the shared opening turns are the prompt.
    expect(
      assessRecipeUsability("dpo", [
        {
          chosen: [turn("user", "q"), turn("assistant", "good")],
          rejected: [turn("user", "q"), turn("assistant", "bad")],
        },
        { chosen: "good", rejected: "bad" },
      ]).usable,
    ).toBe(1);
    expect(assessRecipeUsability("cartridge", [{ prompt: "q" }]).usable).toBe(
      1,
    );
    expect(assessRecipeUsability("cartridge", [{}])).toMatchObject({
      usable: 0,
      unusable: 1,
      examples: ["#0"],
    });
    expect(
      assessRecipeUsability("sft", [
        {
          messages: [
            { role: "user", content: "call it" },
            { role: "assistant", content: "", tool_calls: [{ id: "t" }] },
          ],
        },
      ]).usable,
    ).toBe(1);
    // An answer with no prompt would train without context: counted and reported.
    expect(
      assessRecipeUsability("sft", [
        { id: "lonely", messages: [{ role: "assistant", content: "a" }] },
        { id: "no-answer", prompt: "q" },
      ]),
    ).toMatchObject({
      usable: 0,
      unusable: 2,
      examples: ["lonely", "no-answer"],
      reasons: [
        "record has no prompt (a user or system turn before the answer)",
        "record has no assistant answer (an assistant turn, completion or expected_output) to train on",
      ],
    });
    expect(
      assessRecipeUsability("embedding", [{ prompt: "q", positive: "p" }])
        .usable,
    ).toBe(1);
    expect(
      assessRecipeUsability("decision", [
        {
          state: { x: 1 },
          questions: {
            ok: { type: "noul" },
            tier: { type: "score", criteria: ["low", "high"] },
          },
          expected_output: { ok: 1, tier: 0 },
        },
      ]).usable,
    ).toBe(1);
    expect(
      assessRecipeUsability("router", [{ query: "q", scores: { "a/b": 1 } }])
        .discoveredModels,
    ).toEqual(["a/b"]);
  });

  it("keeps router model names' case and treats case variants as one model, like the trainer", () => {
    const records = [
      { query: "q1", scores: { "OpenAI/GPT-5.5": 1, "cheap/Mini": 0 } },
      { query: "q2", scores: { "openai/gpt-5.5": 1, "CHEAP/mini": 1 } },
    ];
    expect(assessRecipeUsability("router", records).discoveredModels).toEqual([
      "OpenAI/GPT-5.5",
      "cheap/Mini",
    ]);
    expect(
      routerObservations(records[1]!, { candidates: ["OpenAI/GPT-5.5"] })
        .models,
    ).toEqual(["OpenAI/GPT-5.5"]);
  });
});

describe("planRun on a sample of a bigger version", () => {
  it("scales counts, tokens and cost to the version's total and says so", () => {
    const records = Array.from({ length: 200 }, (_, i) => chat(i));
    const recipe = { kind: "sft", model: "test/tiny-qwen3" };
    const whole = plan(recipe, records);
    const sampled = planRun(request(recipe), records, {
      catalog,
      datasetVersion: 3,
      totalRecords: 2000,
    });

    expect(sampled.total_records).toBe(2000);
    expect(sampled.usable_records).toBe(whole.usable_records * 10);
    expect(sampled.resolved_config.split.train_records).toBe(
      whole.resolved_config.split.train_records * 10,
    );
    expect(sampled.estimated_tokens).toBe(whole.estimated_tokens * 10);
    expect(sampled.estimated_steps).toBeGreaterThan(whole.estimated_steps);
    expect(sampled.warnings).toContain(
      "Estimated from 200 of the 2000 records (pages spread over the dataset); the run trains on all of them.",
    );
    expect(whole.warnings.join(" ")).not.toMatch(/Estimated from/);
  });
});

describe("embedding overhaul & SFT thinking guardrail", () => {
  const encCatalog = createModelCatalog(
    JSON.stringify([
      {
        id: "baai/bge-small-en-v1.5",
        family: "encoder",
        adapters: ["encoder_full"],
        default_for: ["embedding"],
        price_per_million_tokens_usd: 0.08,
        max_context_tokens: 512,
        template_revision: "bge@1",
        calibrated_lrs: { embedding: 2e-5 },
        min_gpu_memory_gb: 4,
        default_pooling: "cls",
      },
      {
        id: "baai/bge-m3",
        family: "encoder",
        adapters: ["encoder_full"],
        price_per_million_tokens_usd: 0.2,
        max_context_tokens: 8192,
        template_revision: "bge@1",
        calibrated_lrs: { embedding: 1e-5 },
        min_gpu_memory_gb: 16,
        default_pooling: "cls",
      },
      {
        id: "nomic-ai/nomic-embed-text-v1.5",
        family: "encoder",
        adapters: ["encoder_full"],
        price_per_million_tokens_usd: 0.1,
        max_context_tokens: 8192,
        template_revision: "nomic@1",
        calibrated_lrs: { embedding: 2e-5 },
        min_gpu_memory_gb: 8,
        default_pooling: "mean",
      },
    ]),
  );
  const planEnc = (
    recipe: Record<string, unknown>,
    rows: DatasetRecord[],
    extra: Record<string, unknown> = {},
  ) =>
    planRun(request(recipe, extra), rows, {
      catalog: encCatalog,
      datasetVersion: 3,
    });

  it("counts and caps embedding tokens per individual text without false truncation warnings", () => {
    // Each text is 300 tokens (1200 chars / 4 + 2 = 302 <= 512), but the record sum is > 1200 tokens.
    const text = "word ".repeat(240); // 1200 chars -> 300 + 2 = 302 tokens
    const records: DatasetRecord[] = Array.from({ length: 20 }, (_, i) => ({
      id: `e${i}`,
      query: `${text} q${i}`,
      positive: `${text} p${i}`,
      negatives: [`${text} n1_${i}`, `${text} n2_${i}`],
    }));
    const p = planEnc(
      { kind: "embedding", model: "baai/bge-small-en-v1.5" },
      records,
      { split: { eval_fraction: 0 } },
    );
    expect(p.trained_token_fraction).toBe(1);
    expect(p.warnings.join(" ")).not.toMatch(/truncated/);
    // Must not cap the concatenated record sum at 512: each record has ~1210 tokens.
    expect(p.estimated_tokens).toBeGreaterThan(20 * 1000);

    // One individual text exceeding 512 DOES trigger truncation and caps only that text.
    const huge = "word ".repeat(800); // 4000 chars -> 1000 tokens > 512
    const trunc = planEnc(
      { kind: "embedding", model: "baai/bge-small-en-v1.5" },
      [{ id: "t0", query: "short", positive: huge, negatives: ["also short"] }],
      { split: { eval_fraction: 0 } },
    );
    expect(trunc.warnings.join(" ")).toMatch(/exceed 512 tokens/);
    // query (~4) + capped positive (512) + neg (~5) > 512.
    expect(trunc.estimated_tokens).toBeGreaterThan(512);
    expect(trunc.estimated_tokens).toBeLessThan(540);
  });

  it("enforces the contrastive batch-size floor (>= 16) in fewStepsWarning", () => {
    const small = Array.from({ length: 150 }, (_, i) => ({
      id: `e${i}`,
      query: `q ${i}`,
      positive: `p ${i}`,
    }));
    const p = planEnc(
      { kind: "embedding", model: "baai/bge-small-en-v1.5" },
      small,
      { split: { eval_fraction: 0 } },
    );
    const warn = p.warnings.find((w) => w.includes("below the 100"));
    expect(warn).toBeDefined();
    expect(warn).not.toMatch(/use batch_size=1\b/);
    expect(warn).toMatch(/batch_size >= 16/);

    // Large enough dataset (>= 1600 items) CAN recommend a batch_size >= 16.
    const large = Array.from({ length: 3200 }, (_, i) => ({
      id: `e${i}`,
      query: `q ${i}`,
      positive: `p ${i}`,
    }));
    const pLarge = planEnc(
      { kind: "embedding", model: "baai/bge-small-en-v1.5" },
      large,
      { split: { eval_fraction: 0 } },
    );
    expect(pLarge.warnings.join(" ")).toMatch(/use batch_size=32\b/);
  });

  it("supports extra encoders with native default_pooling, context windows, and GPU memory", () => {
    const expected: Record<string, { pool: string; ctx: number; gpu: number }> =
      {
        "baai/bge-small-en-v1.5": { pool: "cls", ctx: 512, gpu: 4 },
        "baai/bge-m3": { pool: "cls", ctx: 8192, gpu: 16 },
        "nomic-ai/nomic-embed-text-v1.5": { pool: "mean", ctx: 8192, gpu: 8 },
      };
    const rows = Array.from({ length: 20 }, (_, i) => ({
      id: `e${i}`,
      query: `q ${i}`,
      positive: `p ${i}`,
    }));
    for (const [id, spec] of Object.entries(expected)) {
      const entry = encCatalog.find(id);
      expect(entry, id).toBeDefined();
      expect(entry?.default_pooling, id).toBe(spec.pool);
      expect(entry?.max_context_tokens, id).toBe(spec.ctx);
      expect(entry?.min_gpu_memory_gb, id).toBe(spec.gpu);
      const p = planEnc({ kind: "embedding", model: id }, rows);
      expect(p.resolved_config.recipe_params.pool, id).toBe(spec.pool);
    }
    // Explicit pool overrides the model's default_pooling.
    const override = planEnc(
      {
        kind: "embedding",
        model: "baai/bge-small-en-v1.5",
        pool: { kind: "mean" },
      },
      rows,
    );
    expect(override.resolved_config.recipe_params.pool).toBe("mean");
  });

  it("rejects adapter and LLM-only fields on embedding runs with 422", () => {
    const rows = Array.from({ length: 20 }, (_, i) => ({
      id: `e${i}`,
      query: `q ${i}`,
      positive: `p ${i}`,
    }));
    expectCode(
      () =>
        planEnc(
          {
            kind: "embedding",
            model: "baai/bge-small-en-v1.5",
            adapter: { kind: "lora", rank: 16 },
          },
          rows,
        ),
      "adapter_not_supported",
    );
    for (const field of [
      { thinking: "off" },
      { thinking: "auto" },
      { train_on: "last" },
      { train_on: "all_assistant" },
      { preserve_thinking: true },
      { reduction: "per_token" },
    ]) {
      expectCode(
        () =>
          planEnc(
            { kind: "embedding", model: "baai/bge-small-en-v1.5", ...field },
            rows,
          ),
        "recipe_param_unsupported",
      );
    }
  });

  it("validates matryoshka_dims, query_prefix, doc_prefix, max_seq_len and embedding checkpoint cadence", () => {
    const rows = Array.from({ length: 20 }, (_, i) => ({
      id: `e${i}`,
      query: `q ${i}`,
      positive: `p ${i}`,
    }));
    const p = planEnc(
      {
        kind: "embedding",
        model: "baai/bge-m3",
        matryoshka_dims: [256, 64, 128],
        query_prefix: "query: ",
        doc_prefix: "passage: ",
        max_seq_len: 1024,
        batch_size: 4,
        epochs: 2,
      },
      rows,
      { split: { eval_fraction: 0 } },
    );
    expect(p.resolved_config.recipe_params).toMatchObject({
      pool: "cls",
      matryoshka_dims: [64, 128, 256],
      query_prefix: "query: ",
      doc_prefix: "passage: ",
      max_seq_len: 1024,
    });
    // 10 steps total -> checkpoint_every_steps is 10 (not 1).
    expect(p.estimated_steps).toBe(10);
    expect(p.resolved_config.checkpoint_every_steps).toBe(10);

    // Rejects embedding-only params on SFT, duplicate dims, and max_seq_len > model context.
    expectCode(
      () => plan({ kind: "sft", query_prefix: "q: " }, [chat(0)]),
      "recipe_param_unsupported",
    );
    expectCode(
      () =>
        planEnc(
          {
            kind: "embedding",
            model: "baai/bge-small-en-v1.5",
            matryoshka_dims: [64, 64],
          },
          rows,
        ),
      "recipe_param_invalid",
    );
    expectCode(
      () =>
        planEnc(
          {
            kind: "embedding",
            model: "baai/bge-small-en-v1.5",
            max_seq_len: 1024,
          },
          rows,
        ),
      "max_seq_len_exceeds_context",
    );

    // Tiny remainder (< 8) dropped when >1 batch: 133 items at batch 128 -> 1 step/epoch.
    const remainderRows = Array.from({ length: 133 }, (_, i) => ({
      id: `e${i}`,
      query: `q ${i}`,
      positive: `p ${i}`,
    }));
    expect(
      planEnc(
        { kind: "embedding", model: "baai/bge-small-en-v1.5" },
        remainderRows,
        { split: { eval_fraction: 0 } },
      ).estimated_steps,
    ).toBe(1);
    // Rejects whitespace-only query/positive.
    expect(
      assessRecipeUsability("embedding", [
        { query: "   ", positive: "doc" },
        { prompt: "hello", positive: "doc" },
      ]).usable,
    ).toBe(1);
  });

  it("warns when SFT trains a thinking model with thinking=auto and 0% <think> turns", () => {
    const plain = Array.from({ length: 20 }, (_, i) => chat(i));
    const withThink = Array.from({ length: 20 }, (_, i) => ({
      id: `t${i}`,
      messages: [
        { role: "user" as const, content: `q ${i}` },
        {
          role: "assistant" as const,
          content: i === 0 ? "<think>step</think>ans" : `ans ${i}`,
        },
      ],
    }));

    const qwenWarn = plan({ kind: "sft", model: "qwen/qwen3.5-9b" }, plain);
    expect(qwenWarn.warnings.join(" ")).toMatch(
      /0% of assistant turns contain <think>.*thinking='off'/,
    );

    const qwen38Warn = plan({ kind: "sft", model: "qwen/qwen3.8-27b" }, plain);
    expect(qwen38Warn.warnings.join(" ")).toMatch(
      /0% of assistant turns contain <think>.*thinking='off'/,
    );

    const explicitOff = plan(
      { kind: "sft", model: "qwen/qwen3.5-9b", thinking: "off" },
      plain,
    );
    expect(explicitOff.warnings.join(" ")).not.toMatch(/0% of assistant turns/);

    const reasoned = plan({ kind: "sft", model: "qwen/qwen3.5-9b" }, withThink);
    expect(reasoned.warnings.join(" ")).not.toMatch(/0% of assistant turns/);
  });

  it("trains assistant <|im_end|> and masks user <|im_end|> and trailing newline on Qwen3", () => {
    const msgs = [
      { role: "user" as const, content: "hi" },
      { role: "assistant" as const, content: "hello" },
    ];
    for (const templateRevision of ["qwen3@3", "qwen3.5@1"]) {
      const rendered = renderMessages("r", msgs, {
        templateRevision,
        train_on: "last",
        thinking: "off",
        preserve_thinking: false,
      });
      const trainedSpans = rendered.spans.filter((s) => s.trained);
      expect(trainedSpans).toHaveLength(1);
      expect(trainedSpans[0]?.text).toBe("hello<|im_end|>");
      expect(rendered.spans.at(-1)).toMatchObject({
        text: "\n",
        trained: false,
      });
    }
  });

  it("strips shared prefixes on UltraFeedback-shaped DPO records without duplicating prompt tokens", () => {
    const u = (content: string) => ({ role: "user" as const, content });
    const a = (content: string) => ({ role: "assistant" as const, content });
    const s = (content: string) => ({ role: "system" as const, content });

    const single = {
      id: "uf-1",
      prompt: "Write a poem about the sea.",
      chosen: [u("Write a poem about the sea."), a("Waves roll on")],
      rejected: [u("Write a poem about the sea."), a("Sea is blue")],
    };
    const multi = {
      id: "uf-2",
      prompt: "Q1",
      chosen: [u("Q1"), a("A1"), u("Q2"), a("Good A2")],
      rejected: [u("Q1"), a("A1"), u("Q2"), a("Bad A2")],
    };
    const withSys = {
      id: "uf-3",
      prompt: [s("Be concise."), u("Q1")],
      chosen: [u("Q1"), a("Short")],
      rejected: [u("Q1"), a("Verbose")],
    };
    const dup = {
      id: "uf-4",
      prompt: "Q",
      chosen: [u("Q"), a("Same")],
      rejected: [u("Q"), a("Same")],
    };

    expect(preferenceItems([single, multi, withSys, dup])).toEqual([
      [
        [u("Write a poem about the sea."), a("Waves roll on")],
        [u("Write a poem about the sea."), a("Sea is blue")],
      ],
      [
        [u("Q1"), a("A1"), u("Q2"), a("Good A2")],
        [u("Q1"), a("A1"), u("Q2"), a("Bad A2")],
      ],
      [
        [s("Be concise."), u("Q1"), a("Short")],
        [s("Be concise."), u("Q1"), a("Verbose")],
      ],
    ]);

    const ufRows = Array.from({ length: 20 }, (_, i) => ({
      id: `uf-${i}`,
      prompt: `Long prompt ${i}: ${"context ".repeat(30)}`,
      chosen: [
        u(`Long prompt ${i}: ${"context ".repeat(30)}`),
        a(`good answer ${i}`),
      ],
      rejected: [
        u(`Long prompt ${i}: ${"context ".repeat(30)}`),
        a(`bad answer ${i}`),
      ],
    }));
    const standardRows = ufRows.map((r, i) => ({
      id: `uf-${i}`,
      prompt: r.prompt,
      chosen: `good answer ${i}`,
      rejected: `bad answer ${i}`,
    }));

    const ufPlan = plan({ kind: "dpo", model: "test/tiny-qwen3" }, ufRows);
    const stdPlan = plan(
      { kind: "dpo", model: "test/tiny-qwen3" },
      standardRows,
    );
    expect(ufPlan.usable_records).toBe(stdPlan.usable_records);
    expect(ufPlan.estimated_tokens).toBe(stdPlan.estimated_tokens);
    expect(ufPlan.estimated_steps).toBe(stdPlan.estimated_steps);
  });
});
