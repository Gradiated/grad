/**
 * 5-minute local BYO eval in TypeScript using createRolloutProxy, runByoEval,
 * Braintrust/LangSmith adapters, and SFT/DPO converters.
 *
 * Runs completely offline against a local mock OpenAI server when --dry-run is passed:
 *   node --experimental-strip-types examples/byo_eval_typescript.ts --dry-run
 */

import http from "node:http";
import type { AddressInfo } from "node:net";

import {
  createRolloutProxy,
  fromBraintrustScorer,
  runByoEval,
  toDpoPairs,
  toSftRecords,
} from "../sdks/typescript/dist/index.js";

const tasks = [
  { id: "count-users", prompt: "Write a SQL SELECT query counting active users." },
  { id: "top-orgs", prompt: "Write a SQL SELECT query for top 5 orgs by revenue." },
];

const startOfflineMock = async (): Promise<{ url: string; close: () => Promise<void> }> => {
  const server = http.createServer(async (req, res) => {
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
    const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { model?: string };
    const model = body.model ?? "mock";
    const content = model.includes("strong")
      ? "SELECT count(*) FROM users WHERE active = true;"
      : "Check the users table.";

    const payload = JSON.stringify({
      id: "cmpl-ts-demo",
      model,
      choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
      usage: { prompt_tokens: 20, completion_tokens: 10 },
    });
    res.writeHead(200, { "content-type": "application/json" });
    res.end(payload);
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${addr.port}`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
};

const main = async (): Promise<void> => {
  const dryRun = process.argv.includes("--dry-run") || !process.env.OPENAI_API_KEY;
  const mock = dryRun ? await startOfflineMock() : undefined;
  const proxy = await createRolloutProxy(mock ? { openaiUpstream: mock.url } : {});

  try {
    const report = await runByoEval({
      tasks,
      models: dryRun ? ["strong-model", "baseline-model"] : ["gpt-4o-mini"],
      proxy,
      concurrency: 2,
      fn: async (task, rollout) => {
        const res = await fetch(`${rollout.openaiUrl}/chat/completions`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            authorization: `Bearer ${process.env.OPENAI_API_KEY ?? "sk-dry-run"}`,
          },
          body: JSON.stringify({
            model: rollout.model,
            messages: [{ role: "user", content: task.prompt }],
          }),
        });
        const data = (await res.json()) as { choices: Array<{ message: { content: string } }> };
        const answer = data.choices[0]?.message.content ?? "";
        const ok = /\bselect\b/i.test(answer);
        const scored = fromBraintrustScorer({
          name: "valid_sql",
          score: ok ? 1 : 0,
          metadata: { rationale: ok ? "Contains SELECT" : "Missing SELECT" },
        });
        return rollout.finish(scored);
      },
    });

    console.log(report.formatTable());
    const sft = toSftRecords(report.trajectories, { minReward: 0.8 });
    const dpo = toDpoPairs(report.trajectories, { minMargin: 0.2 });
    console.log(`\nConverted ${sft.length} SFT record(s) and ${dpo.length} DPO pair(s).`);
  } finally {
    await proxy.close();
    if (mock) await mock.close();
  }
};

void main();
