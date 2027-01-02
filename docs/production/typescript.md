# Use your model in production (TypeScript)

Train a decision model or a router with grad, deploy it on Gradiated Cloud, and call it from your service. The same typed handles exist in [Python](python.md), [Go](go.md) and [Rust](rust.md); [MODEL_CONTRACTS.md](../MODEL_CONTRACTS.md) specifies what they share.

## Install

```bash
npm install @gradiated/grad zod      # zod (or any Standard Schema library) types your decision schemas
export GRADIATED_API_KEY=grad_...
```

## Deploy

```ts
import { Grad } from "@gradiated/grad";

const client = new Grad();
const dep = await client.deploy(run, { model: "support-triage" }); // an artifact ("name@version"), a run, or an artifact name
dep.model, dep.version, dep.status; // "support-triage", "2026-12-03-1", "serving"
```

`deploy` publishes the artifact as a version of the model (deploying the same artifact again returns its version), waits until serving has loaded and tested it (`wait: true`, up to `timeoutMs`), and makes it the production version (`promote: false` deploys it without production traffic: call it as `dep.ref`). It works for decision models, routers and LoRA chat models, exactly like `grad deploy`. Failures throw `DeployError` (`code`: `deploy_rejected`, `deploy_unavailable`, `deploy_timeout`, `run_has_no_artifact`).

## Train with the same schema

```ts
import { Grad, recipes } from "@gradiated/grad";
import { z } from "zod";

const Triage = z.object({ escalate: z.boolean().describe("Does this ticket need a human right now?") }); // as above
const client = new Grad();
const run = await client.runs.create({
  dataset: "support-tickets", // records: { state, expected_output: { escalate: true, category: "billing", urgency: 4 } }
  name: "support-triage",
  recipe: recipes.decisionModel({ schema: Triage }),
  maxCostUsd: 20,
});
```

The schema's questions are sent as `recipe.questions`; records need only a state and answers keyed by field name, checked at plan time (unknown questions or options fail the plan; unanswered ones are masked). Routers: `recipes.router({ candidates: ["openai/gpt-5-mini", "openai/gpt-5.5"] as const })`.

## Call a decision model

Define the questions once, as a Zod object (or Valibot, ArkType: anything with Standard JSON Schema). Each field is a question and `.describe()` is the question text: `z.boolean()` is yes/no, `z.enum([...])` a choice, a bounded integer a score.

```ts
import { grad } from "@gradiated/grad";
import { z } from "zod";

const Triage = z.object({
  escalate: z.boolean().describe("Does this ticket need a human right now?"),
  category: grad.options(z.enum(["billing", "technical", "account"]), { billing: "Charges, refunds, invoices" }).describe("Which team should handle it?"),
  urgency: z.number().int().min(1).max(5).describe("How urgent is it?"),
  mood: grad.ordinal(z.enum(["calm", "annoyed", "furious"])).describe("How upset is the customer?"),
});

const triage = client.decision("support-triage", { schema: Triage }); // "support-triage@v3" pins a version
const r = await triage.decide(ticket); // text, an object, or chat messages

if (r.escalate) route(r.category); // typed like z.infer<typeof Triage>
r.answers.category?.confidence, r.answers.urgency?.expected, r.id, r.version;
```

- `decide(x, { only: ["escalate"] })` asks a subset (`r.value` is the answer of a one-question call); `decideMany(xs, { concurrency: 8 })` keeps input order.
- It always sends the **trained** question wording from the deployed version.
- On first use it checks your schema against the deployed version's contract: a structural difference throws `ContractMismatch` with one line per difference; different wording only warns.
- Failures throw typed errors after retrying 408/429/5xx and connection failures within `timeoutMs` (default 30 000): `ModelNotFound`, `RateLimited`, `Unavailable` (`DeadlineExceeded`), `InvalidInput`. Pass `{ default: {...} }` to get that answer (with `r.fallback`) when the deployed model can't answer; `ContractMismatch` and argument errors always throw. Field names `answers`, `data`, `fallback`, `id`, `model`, `usage`, `value`, `values` and `version` are reserved.

## Route with a router

```ts
const router = client.router("support-router", {
  candidates: ["openai/gpt-5-mini", "openai/gpt-5.5"] as const, // or z.enum([...])
  fallback: "openai/gpt-5.5",
});
const pick = await router.select(messages); // pick.model: "openai/gpt-5-mini" | "openai/gpt-5.5"
await openai.chat.completions.create({ model: pick.model, messages });
```

`candidates` is optional (without it `pick.model` is a `string`), checked against the deployed router's candidates; `select(messages, { candidates: [...] })` restricts one call and is type-checked. The first call resolves local configuration before selection, allowing up to 5 seconds. A training-only CLI login raises `api_key_required` even with a fallback. Once configured, a router timeout, gateway error or candidate mismatch returns the fallback (yours, else the trained one) with `pick.fallback` and a warning. Use `{ strict: true }` to throw instead. `select`'s timeout defaults to 3 s (`timeoutMs`, on the handle or per call). Node's `fetch` closes idle connections after about 4 s, so after a quiet spell a far-away router pays a new TCP and TLS handshake; to keep it warm between infrequent calls, pass a `fetch` bound to an undici `Agent` with a longer `keepAliveTimeout` (under 235 s).

## Check in CI

```ts
const check = await client.check(Triage, "support-triage@v3");
if (!check.ok) throw new Error(checkReport(check));
```

Or `grad check support-triage --schema triage.json` with `z.toJSONSchema(Triage)` written to a file (exit code 5 on a mismatch).

## Discover

`client.model("support-triage")`: `await m.kind()`, `m.contract()`, `m.versions()`. Chat fine-tunes are called through the OpenAI SDK (`baseURL: "https://api.gradiated.com/v1"`, `model: "<org>/<model>"`). Deployed models are served on Gradiated Cloud only.
