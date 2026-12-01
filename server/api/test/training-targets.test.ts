import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import { createModelCatalog } from "../src/catalog.js";
import {
  PlanRunRequestSchema,
  type ChatMessage,
  type DatasetRecord,
} from "../src/contracts.js";
import { ApiError } from "../src/errors.js";
import { planRun } from "../src/planner.js";
import { renderMessages } from "../src/render.js";
import {
  assessRecipeUsability,
  preferenceItems,
  recordConversation,
} from "../src/records.js";

/**
 * Shared with the trainer (server/trainer/tests/test_training_targets.py,
 * which checks the real token masks): the conversation each record trains
 * on, and that expected_output never overwrites an existing assistant turn
 * or synthesizes DPO/reward pairs.
 */
const FIXTURE = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../tests/fixtures/records/training-targets.json",
);

interface Case {
  name: string;
  record: DatasetRecord;
  conversation: ChatMessage[];
  sft_usable: boolean;
}

const { cases } = JSON.parse(readFileSync(FIXTURE, "utf8")) as {
  cases: Case[];
};
const records = cases.map((c) => c.record);

describe("training targets (shared with the trainer)", () => {
  it.each(cases)("$name trains on its documented conversation", (c) => {
    expect(recordConversation(c.record)).toEqual(c.conversation);
  });

  it("previews the loss mask: the prompt is context, only the answer trains, and CoT is preserved", () => {
    for (const c of cases.filter((x) => x.sft_usable)) {
      const rendered = renderMessages(
        c.record.id ?? "r",
        recordConversation(c.record),
        {
          templateRevision: "qwen3@3",
          train_on: "last",
          thinking: "auto",
          preserve_thinking: false,
        },
      );
      const trained = rendered.spans
        .filter((s) => s.trained)
        .map((s) => s.text)
        .join("");
      const lastContent = c.conversation.at(-1)?.content as string;
      if (lastContent.includes("<think>")) {
        expect(trained).toContain("20 + 13 = 33");
        expect(trained).toContain("</think>");
        expect(trained).toContain("33<|im_end|>");
      } else {
        expect(trained).toBe(`${lastContent}<|im_end|>`);
      }
      const context = rendered.spans
        .filter((s) => !s.trained)
        .map((s) => s.text)
        .join("");
      for (const m of c.conversation.slice(0, -1)) {
        expect(context).toContain(m.content as string);
      }
    }
  });

  it("counts the same usable records as the trainer and rejects SFT+expected_output for DPO/reward", () => {
    const sft = assessRecipeUsability("sft", records);
    expect(sft.usable).toBe(cases.filter((c) => c.sft_usable).length);
    expect(sft.unusable).toBe(cases.length - sft.usable);
    expect(sft.examples).toEqual(["np", "ao", "po"]);

    const dpo = assessRecipeUsability("dpo", records);
    expect(dpo.usable).toBe(0);
    expect(dpo.unusable).toBe(cases.length);
    expect(preferenceItems(records)).toEqual([]);

    const reward = assessRecipeUsability("reward", records);
    expect(reward.usable).toBe(0);
    expect(reward.unusable).toBe(cases.length);
  });

  it("warns in the SFT plan and rejects DPO/reward plans when no explicit pairs exist", () => {
    const catalog = createModelCatalog();
    const many = Array.from({ length: 10 }, (_, i) =>
      records.map((r) => ({ ...r, id: `${r.id}-${i}`, session_id: `s${i}` })),
    ).flat();
    const plan = (kind: string) =>
      planRun(
        PlanRunRequestSchema.parse({
          dataset: "d",
          name: "r",
          recipe: { kind },
        }),
        many,
        { catalog, datasetVersion: 1 },
      );

    const sft = plan("sft");
    const warning = sft.warnings.find((w) => w.includes("cannot be used"));
    expect(warning).toMatch(
      /^30 of 190 records cannot be used by 'sft' and will be skipped \(record has no prompt .*; record has no assistant answer .*\); for example 'np-0', 'ao-0', 'po-0'\.$/,
    );
    expect(sft.usable_records).toBe(160);

    for (const kind of ["dpo", "reward"] as const) {
      let caught: unknown;
      try {
        plan(kind);
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(ApiError);
      expect((caught as ApiError).code).toBe("no_usable_records");
    }
  });
});
