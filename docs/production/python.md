# Use your model in production (Python)

Train a decision model or a router with grad, deploy it on Gradiated Cloud, and call it from your service. The same typed handles exist in [TypeScript](typescript.md), [Go](go.md) and [Rust](rust.md); [MODEL_CONTRACTS.md](../MODEL_CONTRACTS.md) specifies what they share.

## Install

```bash
pip install grad-sdk pydantic        # pydantic types your decision schemas
export GRADIATED_API_KEY=grad_...    # or `grad login`
```

## Deploy

```python
from grad import Grad

client = Grad()
dep = client.deploy(run, model="support-triage")   # an artifact ("name@version"), a run, or an artifact name
dep.model, dep.version, dep.status                  # "support-triage", "2026-12-03-1", "serving"
```

`deploy` publishes the artifact as a version of the model (deploying the same artifact again returns its version), waits until serving has loaded and tested it (`wait=True`, up to `timeout=900` seconds), and makes it the production version (`promote=False` deploys it without production traffic: call it as `dep.ref`, `support-triage@2026-12-03-1`). It works for decision models, routers and LoRA chat models, exactly like `grad deploy`. A rejected version, a self-hosted server or a wait that runs out raise `grad.DeployError` (`code`: `deploy_rejected`, `deploy_unavailable`, `deploy_timeout`, `run_has_no_artifact`).

## Train with the same schema

```python
run = client.runs.create(
    dataset="support-tickets",              # records: {"state": ..., "expected_output": {"escalate": true, "category": "billing", "urgency": 4}}
    name="support-triage",
    recipe=grad.DecisionModelRecipe(schema=Triage),
    max_cost_usd=20,
)
```

The schema's questions (at most 64) are sent as `recipe.questions`, so records need only a state and answers keyed by field name. Answers to questions the schema doesn't have, or that aren't one of a question's options, fail the plan before any GPU time; unanswered questions are masked out and counted. A score answer that is a number names the level of that name (`4` is level `"4"` of a 1–5 rating). The trained model's wording is then exactly your schema's, so `decide` checks clean. Routers take candidates the same way: `RouterRecipe(candidates=Models)` (`models=` is an alias).

## Call a decision model

Define the questions once, as a Pydantic model. Each field is a question and its description is the question text: `bool` is yes/no, a `Literal` or `Enum` is a choice, a bounded `int` (or `IntEnum`) is a score.

```python
from typing import Annotated, Literal
from pydantic import BaseModel, Field
import grad

class Triage(BaseModel):
    escalate: bool = Field(description="Does this ticket need a human right now?")
    category: Annotated[
        Literal["billing", "technical", "account"],
        grad.options(billing="Charges, refunds, invoices"),       # optional option descriptions
    ] = Field(description="Which team should handle it?")
    urgency: int = Field(ge=1, le=5, description="How urgent is it?")
    mood: Annotated[Literal["calm", "annoyed", "furious"], grad.ordinal] = Field(description="How upset is the customer?")

triage = client.decision("support-triage", schema=Triage)     # "support-triage@v3" pins a version
r = triage.decide(ticket)                                      # text, a dict or Pydantic model, or chat messages

r.escalate, r.category, r.urgency            # typed like Triage (r.data is the Triage instance)
r.answers.escalate.probability               # yes/no: the calibrated probability (value = probability >= 0.5)
r.answers.category.confidence, r.answers.category.probabilities
r.answers.urgency.expected                   # score: the probability-weighted mean level
r.id, r.version                              # log the decision ID beside your own outcome
```

- `decide(x, only=["escalate"])` asks a subset (`r.value` is the answer of a one-question call); `decide_many(xs, concurrency=8)` keeps input order; `await triage.adecide(x)` and `adecide_many` don't block the event loop (`adecide`'s `timeout` counts from the call). A handle runs at most 64 requests at once (`decide_many` raises it to its `concurrency`); more wait for a slot, and the wait doesn't count against their timeout.
- It always sends the **trained** question wording from the deployed version, so production prompts match training.
- On first use it checks your schema against the deployed version's contract: a question, type, option or score level count the model wasn't trained on raises `grad.ContractMismatch` with one line per difference; different wording only logs a warning.
- Failures raise typed errors after retrying 408/429/5xx and connection failures within `timeout` (default 30 s): `grad.ModelNotFound`, `grad.RateLimited`, `grad.Unavailable` (`grad.DeadlineExceeded` past the timeout), `grad.InvalidInput`. Pass `default=Triage(...)` to get that answer (with `r.fallback`) when the deployed model can't answer; `ContractMismatch` and argument errors always raise. Field names `answers`, `data`, `fallback`, `id`, `model`, `usage`, `value`, `values` and `version` are reserved for the result's metadata.

## Route with a router

```python
from typing import Literal

Models = Literal["openai/gpt-5-mini", "openai/gpt-5.5"]
router = client.router("support-router", candidates=Models, fallback="openai/gpt-5.5")

pick = router.select(messages)              # 3 s default timeout
reply = openai.chat.completions.create(model=pick.model, messages=messages)
pick.confidence, pick.probabilities, pick.id, pick.version, pick.fallback
```

`candidates` is optional: a `Literal` or `Enum` of model IDs types `pick.model` (an `Enum` returns its members), restricts what the router chooses between, and is checked against the deployed router's candidates; `select(messages, candidates=[...])` restricts one call. `select` never raises by default: a timeout, an error or a candidate mismatch returns the fallback (yours, else the router's trained one) with `pick.fallback` set and a logged warning; `strict=True` raises instead. `timeout` (seconds, default 3) bounds each call. It leaves room for a call that has to open a new connection: the first call, or one after the connection idled out. Idle connections to Gradiated Cloud stay open for 235 s.

## Check in CI

```python
check = grad.check(Triage, "support-triage@v3")    # or router candidates: grad.check(Models, "support-router")
assert check.ok, check.report()
```

Or from the shell, with the schema as JSON Schema: `python -c 'import json; print(json.dumps(Triage.model_json_schema()))' > triage.json && grad check support-triage --schema triage.json` (exit code 5 on a mismatch).

## Discover

`client.model("support-triage")` is an untyped handle: `.kind` (`decision`, `router`, `chat`), `.contract()`, `.versions()`, and `.typed(Triage)`, which returns the decision or router handle. Chat fine-tunes are called through the OpenAI SDK (`base_url="https://api.gradiated.com/v1"`, `model="<org>/<model>"`).

Deployed models are served on Gradiated Cloud only; on a self-hosted server, download the artifact and use the reference loaders in [ARTIFACT_FORMATS.md](../ARTIFACT_FORMATS.md).
