# Deployed models: contracts, handles and shapes

Every model deployed on Gradiated Cloud is a **model** with **versions**. Each version has a **shape** (its `kind`: `decision`, `router`, `chat`, ...) and a **contract**: what it takes, what it answers and, for typed shapes, the structure it was trained on. The SDKs call a deployed model through a typed handle made by one factory per shape, on one shared base. Your own schema or literal types type the calls; there is no codegen step.

| Shape | Artifact format | Factory | Verb | Typed by |
|---|---|---|---|---|
| `decision` | `decision_bundle` | `client.decision(name, schema=Triage)` | `decide(x)` | your own schema type: a Pydantic model, a Zod or Standard Schema object, a Go struct with `json`/`jsonschema` tags, a serde + schemars Rust type |
| `router` | `router_bundle` | `client.router(name, candidates=Models)` | `select(messages)` | optional candidates: a native literal or enum of model IDs; fails open by default |
| `chat` | `peft_lora` and other LLM fine-tunes | the OpenAI or Anthropic SDK (`base_url` + `org/name`) | `chat.completions.create` | — |

Planned shapes follow the same rules ([Adding a model shape](#adding-a-model-shape)): `classifier` (`client.classifier(name, Labels).classify(x)`), `embedding` (`client.embedder(name).embed(texts)`) and `reward` (`client.reward_model(name).score(prompt, response)`).

`client.model(name)` returns an untyped handle for discovery: its `kind`, `contract`, `versions()`, and `typed(...)`, which returns the right factory's handle. `client.deploy(artifact_or_run)` and `grad deploy` deploy any deployable shape.

## Names and versions

A handle names a model as:

- `name` (or `name@live`): the production version, re-resolved when the cached contract expires;
- `name@v3`: version `v3` (a version name or id), pinned;
- `org/name` and `org/name/v3`: the same, naming the organization explicitly. Without it the SDK reads your organization from the API key (`GET /api/v1/credentials/current`, once per client).

Requests always name the exact version whose contract the handle checked (`org/name/<version>`), so a promotion takes effect when the handle's cached contract refreshes (every 5 minutes, and after the model rejects a request).

## The shared base

Every handle:

- fetches the version's contract lazily on first use, caches it for 5 minutes and refreshes it in the background while the cached copy keeps serving;
- checks your local typing against it on first use (below), raising `ContractMismatch` on structural drift;
- sends one SystemOne or OpenAI-compatible request per call, retrying 408, 429, 5xx and connection failures with exponential backoff (the client's `max_retries`, default 2), all under a hard `timeout` for the whole call;
- raises typed errors: `ModelNotFound` (404, not that shape, no production version), `ContractMismatch`, `RateLimited` (429 after retries), `Unavailable` (5xx, connection failures; `DeadlineExceeded` when the timeout passes) and `InvalidInput` (400/422). All derive from `DeployedModelError` and keep the underlying error as `cause`;
- has a batched form (`decide_many`) that runs calls concurrently and returns results in input order, and an async form (Python `adecide`, `adecide_many`; TypeScript, Go and Rust are asynchronous already);
- falls back only where the shape allows and you opt in: `decide(..., default=...)` answers only when the deployed model can't (`ModelNotFound`, `RateLimited`, `Unavailable`, or `InvalidInput` from the server); `ContractMismatch` and argument errors always raise. A router fails open by default, and when it has no fallback yet, its first call waits for the router's metadata (the trained fallback) under its own budget;
- returns results that carry `id` (the gateway generation ID: log it beside your traces), `version` (the version name that answered), `model` and `usage`.
- keeps its connection warm. A call whose timeout passes still returns at once. When the caller gives up, its request may take one of 8 drain places per handle and finish in the background for up to 2 s more, so the next call doesn't pay a new TCP and TLS handshake. Without a free place, the request stops then. The handshake costs about 190 ms from 93 ms away: a call there takes about 236 ms on a warm connection and about 424 ms on a new one (measured). Python, Rust and Go keep idle connections to Gradiated Cloud for 235 s (4 s for a self-hosted server). Node's `fetch`, which the TypeScript SDK uses, keeps them about 4 s unless you pass your own `fetch`.
- resends a request once, at once, while the caller still waits, when the connection had already been dropped: in Python and Go, when a reused connection fails before any answer; in Rust, when writing the request fails. TypeScript can't tell a reused connection from a new one, so it doesn't resend. The server may have read the request before the connection dropped, so such a call can, rarely, run twice; inference calls change nothing, but the second run is a second request, with its own usage.

A router's `select` times out after 3 s by default; decision models after 30 s.

Deployed models are Gradiated Cloud only. On a self-hosted server every handle raises `ModelNotFound` with code `cloud_only`; download the artifact and use the reference loaders in [ARTIFACT_FORMATS.md](ARTIFACT_FORMATS.md).

## The contract

```json
{
  "kind": "decision",
  "model": "support-triage",
  "version": "v3",
  "version_id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774",
  "fingerprint": "5d0c…64 hex…",
  "input": "state",
  "decision": {
    "questions": {
      "escalate": {"type": "noul", "options": ["true", "false"], "instructions": "Does this ticket need a human right now?", "criteria": null},
      "category": {"type": "choice", "options": ["billing", "technical", "account"], "instructions": "Which team should handle it?", "criteria": {"billing": "Charges, refunds, invoices", "technical": null, "account": null}},
      "urgency":  {"type": "score", "options": ["0", "1", "2", "3", "4"], "instructions": "How urgent is it?", "criteria": ["calm", "2", "3", "4", "urgent"], "levels": [1, 2, 3, 4, 5]}
    }
  }
}
```

- `kind`: the shape. `input`: `state` (text, a JSON object or an array) for `decision`, `messages` (chat messages) for `router` and `chat`.
- **`decision`**: `questions` in trained order, each with its SystemOne `type`, `options` in trained order (`noul`: `["true", "false"]`; `score`: `"0"`…`"K-1"`), and the trained `instructions` and `criteria` (the wording `decide` sends).
  - **`levels`** (optional, `score` only): each level's native value in level order, as the schema the model was trained with gives them: `[1, 2, 3, 4, 5]` for a bounded int, `["low", "mid", "high"]` for ordinal strings. Present when the model was trained with `DecisionModelRecipe(schema=...)`. Training labels and `decide` answers map to levels **by value** (label `3` is the level whose value is 3, whatever its description), and the check compares them in order. Without `levels`, a score's values are its level names (`criteria`). `levels` has one entry per option; a contract whose `levels` don't (or that sets them on a non-score question) is malformed and fails to load rather than skipping the check. `levels` isn't part of the fingerprint.
- **`router`**: `{"candidates": [...], "fallback": "..."}`, candidates in trained order.
- **`chat`**: `{"base_model": "..."}`.

Gradiated Cloud returns it as the `contract` field of a model version (`GET /api/v1/workspaces/{ws}/tasks/{model}/versions/{version}`). Until a server sends it, the SDKs derive it from the same response: `adapter.format` gives the kind, `adapter.questions` the decision questions' types and options, `adapter.candidates` and `adapter.fallback_model` the router's, and the decision wording comes from the source artifact's manifest (`GET /v1/artifacts/{adapter.source.artifact_id}`).

### Fingerprint

The fingerprint is the lowercase hex SHA-256 of the canonical JSON of the shape's structure:

| Shape | Fingerprinted value |
|---|---|
| `decision` | `{name: {"type": type, "options": options}}` over the trained questions (options in trained order) |
| `router` | `{"candidates": sorted(candidates), "fallback": fallback}` |
| `chat` | `{"base_model": base_model}` |

Canonical JSON: object keys sorted by Unicode code point, no whitespace, strings UTF-8 with only `"`, `\` and control characters escaped (`\b \f \n \r \t`, others `\u00XX` lowercase), which is what `JSON.stringify` and Python's `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)` produce. `decision_bundle` v3's `questions` block gives the same value, so the fingerprint of a trained artifact equals its deployed version's. `tests/fixtures/contracts/fingerprints.json` pins examples every SDK checks.

Every SDK converts a decision schema the same way (the rules are in `sdks/python/grad/schemas.py`; `tests/fixtures/contracts/schemas.json` pins them). Field names `answers`, `data`, `fallback`, `id`, `model`, `usage`, `value`, `values` and `version` are reserved for a result's metadata, and a score needs 2 to 255 levels (an unbounded int is rejected naming the field).

### Checking your typing

On first use, and in `grad check`, the SDK compares your local typing with the contract:

- **Errors** (`ContractMismatch`, with one line per difference): a local question the model wasn't trained on, a different question type, a choice option the model wasn't trained on or can answer but your type doesn't allow, a different score level count, a score whose levels mean other values than yours: a renumbered `0..4` against a trained `1..5`, or a reversed scale. With the contract's `levels`, they're compared in order with your type's values. Without them (a model trained before `levels`), the trained level names decide: wording identical to yours, in order, is the same scale; names that are numbers or start with one (`"3"`, `"1 - calm"`, `"2: annoyed"`, not `"1-2 issues"`) must give each level your value; the same names as yours in another order is a reordered scale; and an undescribed string ordinal's values are its level names, so they must match in order; a router candidate the model can't choose. A router fails open on a mismatch (it logs the diff and returns the fallback) unless `strict=True`.
- **Warnings** (logged once per version): different wording (question text or option descriptions; `decide` sends the trained wording anyway), trained questions your schema leaves out, the same options in another order, router candidates your type leaves out (they're never offered).

A matching fingerprint means no errors. Pure reorders change the fingerprint but are harmless: the runtime reorders criteria to the trained order.

## Deploy

`client.deploy(artifact_or_run, model=None, version=None, promote=True, wait=True, timeout=900)` and `grad deploy REF [--model] [--version] [--no-promote] [--no-wait] [--timeout]` call the same routes, the console's Deploy:

1. `POST /api/v1/workspaces/{ws}/tasks/{model}/versions {"artifact": "name@version", "name"?}` publishes the artifact (idempotent: the same artifact returns its version, `201` only when it creates one) and runs the serving check (`qualification.outcome`: `passed`, `rejected`, `pending`);
2. while `pending` and waiting, publishes again every 10 seconds;
3. `PUT /api/v1/workspaces/{ws}/tasks/{model}/production {"version_id"}` promotes it (`409`: serving rejected it; `503`: no capacity tested it yet, retried while waiting).

The result's `status` is `serving` (promoted), `available` (tested, not promoted) or `pending` (not tested yet; deploy again to keep waiting). A rejected version raises `DeployError` (`deploy_rejected`), as do a self-hosted server (`deploy_unavailable`), a run without an artifact (`run_has_no_artifact`) and a wait that times out (`deploy_timeout`).

## Adding a model shape

A new shape (classifier, embedding, reward, …) follows these rules, so every shape feels the same in every SDK:

1. **One factory named for the thing, one verb.** `client.classifier(name, Labels).classify(x)`, not a generic `invoke`. Add `_many` and async forms of the verb through the base.
2. **Typing comes from the developer's own types**: a schema class, literal types or a validator they already use. No codegen.
3. **A contract section and a fingerprint.** Add the shape's `kind`, its artifact format, its section of the contract (only what calls and typing need) and its fingerprinted value to this document and to `tests/fixtures/contracts/fingerprints.json`. Fingerprint structure, never wording.
4. **The base behaviours unchanged**: name and version resolution, contract cache and check, retries and the hard timeout, the typed errors, result `id`/`version`/`model`/`usage`. Fail open only where a caller can't do without an answer (routers), and otherwise only with an explicit `default=`.
5. **Parity**: the four SDKs ship the factory together, with a shared fixture test, docs in each SDK README, and `grad check` support.
6. **Deploy**: Gradiated Cloud's publish learns the format and records the contract; `client.deploy` and `grad deploy` need no change.
