import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

import type { ChatMessage, DatasetRecord } from "../src/contracts.js";
import { ApiError } from "../src/errors.js";
import {
  routerGroupKey,
  splitForRecipe,
  splitRecords,
} from "../src/planner.js";
import { promptMessages } from "../src/records.js";
import { renderMessages, type RenderOptions } from "../src/render.js";

// Golden files shared with the trainer's tests (server/trainer/tests): both
// sides replay the same inputs and must produce the same output.
const fixture = <T>(name: string): T =>
  JSON.parse(
    readFileSync(
      new URL(`../../trainer/tests/fixtures/${name}`, import.meta.url),
      "utf8",
    ),
  ) as T;

describe("trainer parity", () => {
  it("splits records like grad_trainer.splits", () => {
    const cases = fixture<
      Array<{
        kind?: "router";
        records: DatasetRecord[];
        options: Parameters<typeof splitRecords>[1];
      }>
    >("split_parity_records.json");
    const expected = fixture<Array<{ train: number[]; eval: number[] }>>(
      "split_parity_expected.json",
    );

    const actual = cases.map((c) => {
      const split = c.kind
        ? splitForRecipe(c.kind, c.records, c.options)
        : splitRecords(c.records, c.options);
      const index = (r: DatasetRecord) => c.records.indexOf(r);

      return { train: split.train.map(index), eval: split.eval.map(index) };
    });

    expect(actual).toEqual(expected);
  });

  describe("renders and groups prompts like grad_trainer.templates and recipes/data.py", () => {
    const { render, prompts } = fixture<{
      render: Array<{
        name: string;
        messages: ChatMessage[];
        tools: Array<Record<string, unknown>> | null;
        options: Omit<RenderOptions, "templateRevision"> & {
          template_revision?: string;
          add_generation_prompt?: boolean;
        };
        text?: string;
        trained_text?: string;
        error?: true;
      }>;
      prompts: Array<{
        name: string;
        record: DatasetRecord;
        prompt: ChatMessage[];
        key: string;
      }>;
    }>("render_parity.json");

    // Generation prompts are the trainer's alone (router/distill prompts); plans add a fixed header.
    const cases = render.filter((c) => !c.options.add_generation_prompt);
    it("covers every template revision", () => {
      const revisions = new Set(
        cases.map((c) => c.options.template_revision ?? "qwen3@3"),
      );
      expect([...revisions].sort()).toEqual([
        "gemma4-e@1",
        "gemma4@1",
        "qwen3.5@1",
        "qwen3.6@1",
        "qwen3.8@1",
        "qwen3@3",
      ]);
    });

    it.each(cases)("$name", (c) => {
      const run = () =>
        renderMessages(
          "r",
          c.messages,
          {
            ...c.options,
            templateRevision: c.options.template_revision ?? "qwen3@3",
          },
          c.tools ?? undefined,
        );
      if (c.error) {
        expect(run).toThrow(ApiError);
        return;
      }
      const { spans } = run();
      expect(spans.map((s) => s.text).join("")).toBe(c.text);
      const trained = spans.filter((s) => s.trained);
      expect(trained.map((s) => s.text).join("")).toBe(c.trained_text);
    });

    it.each(prompts)("prompt group: $name", (c) => {
      expect(promptMessages(c.record)).toEqual(c.prompt);
      expect(routerGroupKey(c.record)).toBe(c.key);
    });
  });
});
