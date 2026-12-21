#!/usr/bin/env python3
"""Run the Python and CLI code blocks of the v0 training docs against a live local stack.

    python3 scripts/check-docs-snippets.py --docs ../workspace/product/website/src/docs/training
    python3 scripts/check-docs-snippets.py --docs DOCS --cloud      # torch-worker blocks (uploads, adapters)
    python3 scripts/check-docs-snippets.py --docs DOCS --list       # show blocks, run nothing
    python3 scripts/check-docs-snippets.py --docs DOCS --offline    # skip the Hugging Face blocks
    python3 scripts/check-docs-snippets.py --docs DOCS --local --only evaluations  # on `grad local up` with a configured dev inference endpoint

It starts grad-test-stack (reference worker; with --cloud the fake Cloud API and
the torch worker, since reference artifacts aren't real adapters), extracts every ```python
and ```bash block from the v0 pages, and runs each one in a scratch directory with
GRADIATED_BASE_URL/GRADIATED_API_KEY pointing at the stack. Placeholders are filled from
the fixture maps below (files, seed datasets and artifacts, model and host rewrites).
Blocks that can't run self-contained are listed in SKIP with a reason. Hugging Face
imports run online (with a small `limit` injected) unless --offline. Blocks that load a
downloaded artifact with torch run in --cloud mode under GRAD_TRAINER_PYTHON. Stdlib + the
Python SDK only (PYTHONPATH=sdks/python is set for the blocks; the SDK needs httpx).

--local runs every block (with and without --cloud) against a running `grad local up` (with a configured dev inference endpoint)
stack instead (the 'local' profile, or --base-url/--api-key): its CPU torch trainer trains the
seeds, and the configured dev inference endpoint answers the evals, so every catalog model becomes a dev model
(the 8B-and-smaller Qwens test/tiny-qwen3, the larger ones test/tiny-qwen3-teacher) and every
judge test/tiny-judge. Blocks that need the harness's fixtures (the fake Cloud API, the fake
Langfuse, its tiny LoRA for uploads) are skipped.

    python3 scripts/check-docs-snippets.py --docs DOCS --compile    # TypeScript, Go and Rust blocks

--compile needs no stack: it type-checks every ```ts, ```go and ```rust block against this
checkout's SDK (tsc with sdks/typescript's node_modules, `go build`, `cargo check`). A block may
continue an earlier one on its page (`dataset` from the block above), so each is compiled after
the page's earlier blocks of its language, and only errors inside the block itself count.
Blocks that import another vendor's SDK are skipped. It also checks the API reference's request
samples (components/docs/training/api-samples.md next to DOCS, or that file as --docs), each on
its own: TypeScript, Go and Rust as above, Python with mypy against the SDK (attribute names
included), and CLI commands with grad's own argument parser (--grad-bin; they reach only a
local stub that answers 404).

    python3 scripts/check-docs-snippets.py --docs DOCS --api-examples   # the API reference's requests

--api-examples sends every request body the generated API reference shows
(components/docs/training/api-examples.json, next to DOCS) to a live stack, in file order, and
fails on any the server can't parse (400, or 422 validation_error or unknown_field). The core creates must
succeed; the rest may answer with a state error (a 404 for a placeholder id, a 409, a 501).
With --capture FILE it then waits for the run, GETs every read endpoint and writes each 2xx
response there, redacted: the API reference shows these recorded responses
(src/docs/training/generated/api-responses.json in the website).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TARGET = REPO / os.environ.get("CARGO_TARGET_DIR", "target")
STACK = REPO / os.environ.get("GRAD_TEST_STACK", TARGET / "debug" / "grad-test-stack")
sys.path.insert(0, str(REPO / "sdks" / "python"))

# Pages describing Wave 2 features: not run.
WAVE2 = {
    "environments.mdx", "trainer-api.mdx", "advanced-objectives.mdx", "recipes/rl-agents.mdx",
    "recipes/traces-to-environments.mdx",
}

# (page, text in the block, reason). The first match wins.
SKIP = [
    ("", "git clone", "clones the repository"),
    ("", "pip install", "installs a package"),
    ("", "npm install", "installs a package"),
    ("", "go get ", "installs a package"),
    ("", "cargo add", "installs a package"),
    ("", "cargo install", "installs the CLI"),
    ("", "localhost:8000", "calls the artifact served on your own vLLM"),
    ("", "from openai import", "needs the openai package and the Gradiated inference gateway"),
    ("", "/v1/chat/completions", "Gradiated inference gateway, not grad-server"),
    ("", "/v1/systemone", "Gradiated inference gateway, not grad-server"),
    ("", "typesafe_sdk", "needs the SystemOne SDK and the Gradiated inference gateway"),
    ("", "artifacts.from_hf(", "needs a Hugging Face repo holding an adapter for the base (trainer tests use a fake Hub)"),
    ("", "artifacts.fromHf(", "needs a Hugging Face repo holding an adapter for the base (trainer tests use a fake Hub)"),
    ("", "grad artifacts import hf://", "needs a Hugging Face repo holding an adapter for the base (trainer tests use a fake Hub)"),
    ("", "from router_bundle import", "needs the reference loader saved from the artifact format spec"),
    ("", "from sentence_transformers import", "needs sentence-transformers"),
    ("", "vllm serve", "needs a GPU and vLLM"),
    ("", "sglang.launch_server", "needs a GPU and SGLang"),
    ("", "grad local up", "starts a native server (the harness is already a local stack)"),
    ("self-hosting.mdx", "pg_dump", "backs up a real database and bucket"),
    ("", "helm upgrade", "needs a Kubernetes cluster"),
    ("", "kubectl ", "needs a Kubernetes cluster"),
    ("", "langfuse.create_score", "Langfuse SDK and account"),
    ("", "from langfuse", "Langfuse SDK and account"),
    ("", "/api/public/scores", "Langfuse API and account"),
    ("", "from langsmith", "LangSmith SDK and account"),
    ("", "from posthog", "PostHog SDK and project"),
    ("", "posthog.capture", "PostHog SDK and project"),
    ("self-hosting.mdx", "grad --profile local ui", "opens a browser on the `grad local up` profile (cli/tests/cli.rs covers grad ui)"),
]
# Hugging Face downloads: run online (the default), skipped with --offline.
HF = ("from_hf(", "import hf ", "from_benchmark(", "import benchmark ")
HF_LIMIT = 40
ONLINE_LIMITS = f"""
import grad._resources as _gr
for _m in ("from_hf", "from_benchmark"):
    def _limited(self, *a, _orig=getattr(_gr.Datasets, _m), **k):
        if k.get("limit") is None:
            k["limit"] = {HF_LIMIT}
        return _orig(self, *a, **k)
    setattr(_gr.Datasets, _m, _limited)
"""
# Blocks that load a downloaded artifact with torch: they run under the trainer's Python
# (GRAD_TRAINER_PYTHON) in --cloud mode, after the prelude binds the names they use.
TORCH = {
    ("recipes/reward-models.mdx", "from peft import"): (
        "sql-verifier", 'run = next(r for r in client.runs.list().data if r.name == "sql-verifier" and r.status == "completed")\n'),
}

# Blocks that need a real adapter or base config (continued training, evaluating an artifact,
# uploading one; the reference worker has neither): only run with --cloud. Uploads get the
# harness's tiny LoRA as ./my-lora.
CLOUD = re.compile(
    r"artifacts upload|artifacts\.upload\("
    r"|model=\w+\.artifact|model=sft_art|--model [\w-]+@|models=\[[^\]]*@|--models \S*@"
    r"|sources add gradiated|sources\.Gradiated"
    r"|\.download\("  # the SDKs check that a download is a servable adapter, which reference artifacts aren't
)

MODELS = {"{{SONNET_MODEL}}": "anthropic/claude-sonnet-5-5", "{{OPUS_MODEL}}": "anthropic/claude-opus-5-5", "{{GPT_MODEL}}": "openai/gpt-6.1-sol"}
# --local: what grad-dev-inference serves in their place (a larger Qwen stays a different model).
LOCAL_JUDGE = "test/tiny-judge"
LOCAL_MODELS = re.compile(r"\bqwen/qwen3-([0-9.]+)b\b|\bgradiated/linden-1\b|\bbaai/bge-small-en-v1\.5\b")
# --local: blocks that need a fixture only the harness has.
LOCAL_SKIP = [
    (re.compile(r"sources add gradiated|sources\.Gradiated"), "needs the harness's fake Gradiated Cloud API (--cloud)"),
    (re.compile(r"\./my-lora"), "uploads the harness's tiny LoRA (--cloud)"),
    (re.compile(r"langfuse|Langfuse|src_01"), "needs the harness's fake Langfuse"),
    (re.compile(r"DecisionModelRecipe\(|--recipe decision|ticket-triage@"),
     "the dev models have no decision recipe (422 recipe_not_supported_for_model; the harness's tiny-qwen3 has one)"),
    (re.compile(r"from peft import"), "loads the dev model's weights, which only the stack's trainer container has"),
]


def local_model(m: re.Match) -> str:
    if m.group(1) is not None:
        return "test/tiny-qwen3" if float(m.group(1)) <= 8 else "test/tiny-qwen3-teacher"
    return "test/tiny-bert" if m.group(0).startswith("baai/") else "test/tiny-qwen3"
# --cloud trains real (tiny) adapters with the torch worker, so catalog models map to the harness's tiny ones.
TINY = {"baai/bge-small-en-v1.5": "test/tiny-bert", "gradiated/linden-1": "test/tiny-qwen3"}
# ... including the recipes' default models, for blocks that don't pass `model=`.
TINY_DEFAULTS = """
import grad.recipes as _r
for _name, _model in {"SFTRecipe": "test/tiny-qwen3", "DPORecipe": "test/tiny-qwen3", "RouterRecipe": "test/tiny-qwen3",
                      "DecisionModelRecipe": "test/tiny-qwen3", "CartridgeRecipe": "test/tiny-qwen3", "EmbeddingRecipe": "test/tiny-bert",
                      "DistillRecipe": "test/tiny-qwen3", "RewardModelRecipe": "test/tiny-qwen3"}.items():
    _cls = getattr(_r, _name)
    def _init(self, *a, _orig=_cls.__init__, _model=_model, **k):
        _orig(self, *a, **k)
        if self.model is None:
            self.model = _model
    _cls.__init__ = _init
"""
HOSTS = ("https://api.gradiated.com", "https://grad.internal.example")

CHAT = [
    {"session_id": f"s{i}", "messages": [{"role": "user", "content": f"Count active users from day {i}."},
                                         {"role": "assistant", "content": f"SELECT count(*) FROM users WHERE day = {i};"}],
     "scores": {"resolved": 1.0 if i % 3 else 0.5, "tests_passed": 1.0 if i % 3 else 0.0}}
    for i in range(24)
]
ROUTER = [
    {"session_id": f"s{i}", "messages": [{"role": "user", "content": f"{'hard SQL join' if i % 2 else 'say hello'} {i}"}],
     "scores": {"qwen/qwen3-8b": 0.0 if i % 2 else 1.0, "qwen/qwen3-32b": 1.0}, "metrics": {"cost_usd": 0.001}}
    for i in range(40)
]
DPO = [{"prompt": f"Fix ticket {i}", "chosen": f"Sure, ticket {i} is fixed.", "rejected": "No."} for i in range(24)]
_Q = {"category": {"type": "choice", "instructions": "Choose the department.", "criteria": {"billing": "Charges", "other": "Else"}},
      "urgent": {"type": "noul", "instructions": "Is it urgent?"}}
DECISION = [{"state": {"ticket": f"ticket {i}"}, "questions": _Q, "expected_output": {"category": "billing" if i % 2 else "other", "urgent": float(i % 2)}}
            for i in range(24)]
TRIPLETS = [{"query": f"how do I do thing {i}?", "positive": f"Do thing {i} in Settings.", "negatives": [f"Thing {i + 1} is elsewhere."]} for i in range(24)]
OTEL = [
    {"trace_id": f"t{i}", "attributes": {"gen_ai.request.model": "qwen/qwen3-8b", "gen_ai.prompt.0.role": "user", "gen_ai.prompt.0.content": f"Where is invoice {i}?",
                                        "gen_ai.completion.0.role": "assistant", "gen_ai.completion.0.content": f"Invoice {i} is in Billing."}}
    for i in range(12)
]
PROMPTS = [{"messages": [{"role": "user", "content": f"What does endpoint {i} return?"}]} for i in range(12)]

def _jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)

# Files the blocks read, created in the scratch directory.
FILES = {
    "support_traces.jsonl": _jsonl(ROUTER), "train.jsonl": _jsonl(CHAT), "traces.jsonl": _jsonl(ROUTER),
    "api-docs-bundle.md": "# API docs\n\nGET /v1/users returns the users.\n" * 20,
    "context.md": "# Context\n\nThe refund window is 30 days.\n" * 20,
    # Writing Parquet needs pyarrow, so `traces.parquet` is rewritten to the same OTel rows as JSONL.
    "traces.otel.jsonl": _jsonl(OTEL),
}
ALIASES = {"traces.parquet": "traces.otel.jsonl", "grad_...": "$GRADIATED_API_KEY"}

# Seed datasets (created on first use when a block reads them).
DATASETS = {
    **{n: CHAT for n in ("support-sft", "support-gold", "diff-merge-prod", "diff-merge-gold", "diff-merge-clean", "my-sft",
                         "sql-eval-holdout", "sql-staging-sample", "sql-sft", "eval", "clean")},
    **{n: ROUTER for n in ("support-prod", "support-traces")},
    **{n: DPO for n in ("support-preferences", "diff-merge-preferences", "prefs", "sql-preferences")},
    "ticket-triage": DECISION, "docs-retrieval-triplets": TRIPLETS, "api-docs-qa-prompts": PROMPTS, "api-docs-corpus": PROMPTS,
    "support-prompts": PROMPTS,
}
# Seed artifacts: name -> (recipe, dataset), trained on first use.
ARTIFACTS = {
    "fast-diff-merge": ("sft", "diff-merge-gold"), "sql-agent": ("sft", "sql-eval-holdout"),
    "support-responder-sft": ("sft", "support-gold"), "support-router": ("router", "support-prod"),
    "ticket-triage": ("decision-model", "ticket-triage"), "docs-embedder": ("embedding", "docs-retrieval-triplets"),
    "api-docs-cartridge": ("cartridge", "api-docs-qa-prompts"), "support-4b-distilled": ("distill", "support-prompts"),
    "sql-verifier": ("reward", "sql-preferences"), "support-sft": ("sft", "support-sft"),
}
DATASET_REFS = re.compile(r"""datasets\.get\(["']([a-z0-9._-]+)|\bdataset=["']([a-z0-9._-]+)|EvalSpec\(["']([a-z0-9._-]+)|--dataset[ =]([a-z0-9._-]+)|^\s*dataset: ([a-z0-9._-]+)|grad datasets render ([a-z0-9._-]+)|/v1/datasets/([a-z0-9._-]+)/""", re.M)
ARTIFACT_REFS = re.compile(r"\b([a-z0-9][a-z0-9-]*)@(?:latest|20\d\d-\d\d-\d\d-\d+)")
DATED_REFS = re.compile(r"\b([a-z0-9][a-z0-9-]*)@(20\d\d-\d\d-\d\d-\d+)")
RUN_IDS = re.compile(r"\brun_01[0-9A-Z]+\b")
RUN_NAMES = re.compile(r"\bgrad runs (?:logs|wait|inspect|checkpoints) ([a-z][a-z0-9-]+)")
KEY_IDS = re.compile(r"\bkey_[0-9a-f]{16,}\b")
# Sources: every Langfuse integration holds the harness's fake Langfuse keys and points at the fake
# Langfuse, and the docs' placeholder source id a source seeded on first use.
INTEGRATION_REFS = re.compile(
    r"""integrations\.get\(["']([a-z0-9._-]+)|\bintegration[=:]\s*["']([a-z0-9._-]+)|--from[ =]([a-z0-9._-]+)""")
SOURCE_IDS = re.compile(r"\bsrc_01[0-9A-Z]+\b")
LANGFUSE_HOSTS = ("https://us.cloud.langfuse.com", "https://cloud.langfuse.com")
# Integration pages filter a dataset a source synced: support-prod also gets these traces
# through a real sync from the fake Langfuse (scored, tagged with a version).
SYNCED_TRACES = [
    {"id": f"docs-tr-{i}", "timestamp": "2026-11-01T00:00:00Z", "input": f"Where is invoice {i}?", "output": f"Invoice {i} is in Billing.",
     "sessionId": f"docs-s{i}", "version": "v42" if i % 2 else "v41"}
    for i in range(8)
]
SYNCED_SCORES = [
    {"id": f"docs-sc-{i}", "traceId": f"docs-tr-{i}", "name": "resolved", "dataType": "NUMERIC", "value": 1.0 if i % 4 else 0.0,
     "timestamp": "2026-11-01T00:01:00Z"}
    for i in range(8)
]


def blocks(docs: Path) -> list[dict]:
    """Every python/bash block of the v0 pages, in page order."""
    out = []
    for path in sorted(docs.rglob("*.mdx")):
        page = path.relative_to(docs).as_posix()
        if page in WAVE2:
            continue
        lines = path.read_text().split("\n")
        i = 0
        while i < len(lines):
            m = re.match(r"^```(python|bash|sh|shell|yaml)(?:\s+[^`]*)?$", lines[i])
            if m:
                j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```"))
                code = "\n".join(lines[i + 1 : j]) + "\n"
                if m.group(1) == "yaml":  # a `# name.yaml` block is a file the next blocks read
                    name = re.match(r"# ([\w.-]+\.ya?ml)\n", code)
                    if name:
                        out.append({"page": page, "line": i + 1, "lang": "file", "name": name.group(1), "code": code})
                    if page == "self-hosting.mdx":  # Helm values: rendered against the chart
                        out.append({"page": page, "line": i + 1, "lang": "helm", "code": code, "torch": None, "hf": False, "cloud": False,
                                    "skip": None if shutil.which("helm") else "needs helm"})
                    i = j + 1
                    continue
                lang = "python" if m.group(1) == "python" else "bash"
                skip = next((r for p, text, r in SKIP if page.startswith(p) and text in code), None)
                torch = next((v for (p, text), v in TORCH.items() if page.startswith(p) and text in code), None)
                out.append({"page": page, "line": i + 1, "lang": lang, "code": code, "skip": skip, "torch": torch,
                            "hf": any(t in code for t in HF), "cloud": bool(torch) or bool(CLOUD.search(code))})
                i = j
            i += 1
    return out


class Stack:
    """grad-test-stack, stopped by closing its stdin."""

    def __init__(self, cloud: bool, worker: str, log: Path, online: bool = True) -> None:
        args = [str(STACK), "--worker", worker]
        args += (["--cloud"] if cloud else []) + (["--online"] if online else [])
        self.log = open(log, "wb")
        self.proc = subprocess.Popen(args, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        buf, deadline = b"", time.monotonic() + 300
        while b"\n" not in buf:
            if self.proc.poll() is not None or time.monotonic() > deadline:
                raise SystemExit(f"stack did not start; see {log}")
            if select.select([self.proc.stdout], [], [], 0.5)[0]:
                buf += os.read(self.proc.stdout.fileno(), 65536)
        self.info = json.loads(buf.split(b"\n", 1)[0])

    def close(self) -> None:
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


class Runner:
    def __init__(self, base_url: str, api_key: str, cloud: bool, grad_bin: str, work: Path, timeout: int, info: dict | None = None,
                 local: bool = False) -> None:
        from grad import Grad

        self.client = Grad(api_key=api_key, base_url=base_url)
        self.langfuse_url = (info or {}).get("langfuse_url")
        # The fake Langfuse's key pair (the harness reports it as PUBLIC:SECRET).
        public_key, _, secret_key = ((info or {}).get("langfuse_secret") or "pk-lf-docs:sk-lf-docs").partition(":")
        self.langfuse_keys = {"public_key": public_key, "secret_key": secret_key}
        self.source_id: str | None = None
        # --local trains real tiny adapters like --cloud does.
        self.base_url, self.cloud, self.local, self.work, self.timeout = base_url, cloud or local, local, work, timeout
        self.run_id: str | None = None
        bindir = str(Path(grad_bin).resolve().parent)
        self.env = {
            **os.environ, "GRADIATED_BASE_URL": base_url, "GRADIATED_API_KEY": api_key, "XDG_CONFIG_HOME": str(work / ".config"),
            "PYTHONPATH": str(REPO / "sdks" / "python"), "MY_ADMIN_KEY": api_key, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
            # What `grad integrations add langfuse --from-env` reads.
            "LANGFUSE_PUBLIC_KEY": public_key, "LANGFUSE_SECRET_KEY": secret_key,
            **({"LANGFUSE_HOST": self.langfuse_url} if self.langfuse_url else {}),
        }
        for name, text in FILES.items():
            (work / name).write_text(text)
        # The `local` profile `grad local up` writes, for blocks that `export GRADIATED_PROFILE=local`.
        config = work / ".config" / "gradiated" / "config.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps({"profiles": {"local": {"base_url": base_url, "api_key": api_key}}}))
        config.chmod(0o600)
        self.synced: set[str] = set()
        self.helm_base: str | None = None
        self.tiny_lora = (info or {}).get("tiny_lora")

    def model(self, model: str) -> str:
        if not self.cloud:
            return model
        return TINY.get(model, "test/tiny-qwen3" if model.startswith("qwen/") else model)

    def rewrite(self, code: str, n: int) -> str:
        for k, v in MODELS.items():
            code = code.replace(k, LOCAL_JUDGE if self.local else v)
        if not self.local:  # the quickstart's dev-stack judge; the harness prices the catalog's
            code = code.replace(LOCAL_JUDGE, MODELS["{{SONNET_MODEL}}"])
        if self.local:
            code = LOCAL_MODELS.sub(local_model, code)
        for host in HOSTS:
            code = code.replace(host, self.base_url)
        for k, v in ALIASES.items():
            code = code.replace(k, v)
        if self.langfuse_url:
            for host in LANGFUSE_HOSTS:
                code = code.replace(host, self.langfuse_url)
        if self.source_id:
            code = SOURCE_IDS.sub(self.source_id, code)
        for name in {m[0] for m in DATED_REFS.findall(code)}:  # the k-th oldest dated ref -> the k-th oldest seed version
            dated = sorted({v for nm, v in DATED_REFS.findall(code) if nm == name})
            refs = self.versions(name) if name in ARTIFACTS else []
            for v, ref in zip(dated, refs):
                code = re.sub(rf"\b{re.escape(name)}@{v}\b", ref, code)
        code = re.sub(r"(@)20\d\d-\d\d-\d\d-\d+", r"\1latest", code)
        if self.run_id:
            code = RUN_IDS.sub(self.run_id, code)
        if KEY_IDS.search(code):  # a placeholder key id: revoke a fresh key instead
            code = KEY_IDS.sub(self.client.keys.create(name=f"docs-key-{n}", scopes=["artifacts:read"]).key.id, code)
        if self.cloud:  # the model a recipe trains becomes a tiny one; router/eval candidates stay catalog models
            code = re.sub(r"""((?:\bmodel=|\bmodel: |--model |\bbase=|--base )["']?)(qwen/qwen3-[0-9.]+b|baai/bge-small-en-v1\.5|gradiated/linden-1)""",
                          lambda m: m.group(1) + self.model(m.group(2)), code)
            code = re.sub(r"""((?:\bteacher=|\bteacher: )["']?)qwen/qwen3-[0-9.]+b""", r"\1test/tiny-qwen3-teacher", code)
            code = re.sub(r"^(grad train (?!.*(?:--model|-f )).*?)( --wait| --dry-run|$)",
                          lambda m: f"{m.group(1)} --model {'test/tiny-bert' if '--recipe embedding' in m.group(1) else 'test/tiny-qwen3'}{m.group(2)}",
                          code, flags=re.M)
        if "--limit" not in code:  # Hugging Face imports read only the first rows
            code = re.sub(r"\bgrad datasets import (hf|benchmark) ", rf"grad datasets import \1 --limit {HF_LIMIT} ", code)
        # A block that creates a dataset (or saves a filtered view) gets a fresh name so it never collides with an earlier block.
        views = re.findall(r"""\bname=["']([a-z0-9._-]+)["']""", code) if ".filter(" in code else []
        for name in set(re.findall(r"""datasets\.create\(["']([a-z0-9._-]+)""", code)) | set(views):
            code = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", f"{name}-b{n}", code)
        return code

    def run_file(self, code: str, n: int) -> str:
        """A `# name.yaml` block as the next blocks read it: without `model:` the recipe's default
        base (a real Qwen) would train, so it gets the tiny one, like `grad train` without --model."""
        code = self.rewrite(code, n)
        recipe = re.search(r"^recipe:\s*(\S+)", code, re.M)
        if self.cloud and recipe and not re.search(r"^model:", code, re.M):
            code += f"model: {'test/tiny-bert' if recipe[1] == 'embedding' else 'test/tiny-qwen3'}\n"
        return code

    def dataset(self, name: str) -> None:
        from grad import NotFoundError

        try:
            self.client.datasets.get(name)
        except NotFoundError:
            if name in DATASETS:
                self.client.datasets.push(name, DATASETS[name])

    def versions(self, name: str) -> list[str]:
        return [a.ref for a in self.client.artifacts.list(name=name, limit=50).data][::-1]  # oldest first

    def artifact(self, name: str, count: int = 1) -> None:
        from grad import recipes as r

        if len(self.versions(name)) >= count:
            return
        kind, ds = ARTIFACTS[name]
        self.dataset(ds)
        recipe = {
            "sft": lambda: r.SFTRecipe(model=self.model("qwen/qwen3-8b")),
            "router": lambda: r.RouterRecipe(model=self.model("qwen/qwen3-0.6b")),
            "decision-model": lambda: r.DecisionModelRecipe(model=self.model("gradiated/linden-1")),
            "embedding": lambda: r.EmbeddingRecipe(model=self.model("baai/bge-small-en-v1.5")),
            "cartridge": lambda: r.CartridgeRecipe(model=self.model("qwen/qwen3-8b"), context=__import__("grad").Context.from_text(FILES["context.md"])),
            "distill": lambda: r.DistillRecipe(model=self.model("qwen/qwen3-4b"), teacher="test/tiny-qwen3-teacher" if self.cloud else "qwen/qwen3-14b"),
            "reward": lambda: r.RewardModelRecipe(model=self.model("qwen/qwen3-8b")),
        }[kind]()
        run = self.client.runs.create(dataset=ds, name=name, recipe=recipe).wait(timeout=900)
        self.run_id = self.run_id or run.id
        self.artifact(name, count)

    def seed(self, code: str) -> None:
        for m in DATASET_REFS.finditer(code):
            self.dataset(next(g for g in m.groups() if g))
        for name in set(ARTIFACT_REFS.findall(code)):
            if name in ARTIFACTS and not re.search(rf"""name=["']{name}["']|--name {name}\b|^name: {name}$""", code, re.M):
                self.artifact(name, max(1, len({v for nm, v in DATED_REFS.findall(code) if nm == name})))
        if RUN_IDS.search(code) and not self.run_id:
            self.artifact("fast-diff-merge")
        for name in set(RUN_NAMES.findall(code)):
            if name in ARTIFACTS:
                self.artifact(name)
        for m in INTEGRATION_REFS.finditer(code):
            self.integration(next(g for g in m.groups() if g))
        if SOURCE_IDS.search(code) and not self.source_id:
            self.dataset("support-prod")
            self.source_id = self.add_source("support-prod")

    def cwd(self, n: int) -> Path:
        """A fresh directory per block (downloads never collide), with the shared files linked in."""
        d = self.work / f"block-{n}"
        d.mkdir(exist_ok=True)
        for f in self.work.iterdir():
            if f.is_file() and not (d / f.name).exists():
                (d / f.name).symlink_to(f)
        return d

    def sync(self, name: str) -> None:
        """Fill dataset `name` through a real source sync from the fake Langfuse (once)."""
        if name in self.synced or not self.langfuse_url:
            return
        import urllib.request

        for path, rows in (("traces", SYNCED_TRACES), ("scores", SYNCED_SCORES)):
            req = urllib.request.Request(f"{self.langfuse_url}/_control/{path}", data=json.dumps(rows).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=30).close()
        self.dataset(name)
        self.client.sources.get(self.add_source(name)).sync().wait(timeout=300)
        self.synced.add(name)

    def http(self):
        import httpx

        return httpx.Client(base_url=self.base_url, headers={"Authorization": f"Bearer {self.env['GRADIATED_API_KEY']}"}, timeout=60)

    def integration(self, name: str) -> None:
        """A Langfuse integration `name` holding the fake Langfuse's keys (other providers aren't seeded)."""
        if not name.startswith("langfuse"):
            return
        with self.http() as http:
            if http.get(f"/v1/integrations/{name}").status_code == 404:
                body = {"provider": "langfuse", "name": name, "credentials": self.langfuse_keys,
                        **({"host": self.langfuse_url} if self.langfuse_url else {})}
                http.post("/v1/integrations", json=body).raise_for_status()

    def add_source(self, dataset: str) -> str:
        """A Langfuse source on `dataset` through the `langfuse` integration; returns its id."""
        self.integration("langfuse")
        with self.http() as http:
            res = http.post(f"/v1/datasets/{dataset}/sources", json={"provider": {"integration": "langfuse"}})
            res.raise_for_status()
            return res.json()["id"]

    def helm(self, block: dict, n: int) -> tuple[bool, str]:
        """`helm template` the chart with the page's first values block plus this one (an overlay)."""
        files = []
        for k, code in enumerate(dict.fromkeys([self.helm_base or block["code"], block["code"]])):
            f = self.cwd(n) / f"values-{k}.yaml"
            f.write_text(code)
            files += ["-f", str(f)]
        self.helm_base = self.helm_base or block["code"]
        p = subprocess.run(["helm", "template", "grad", str(REPO / "server" / "helm" / "grad"), *files], capture_output=True, text=True, timeout=120)
        return p.returncode == 0, p.stderr.strip()[-1500:]

    def run(self, block: dict, n: int) -> tuple[bool, str]:
        if block["lang"] == "helm":
            return self.helm(block, n)
        self.seed(block["code"])
        if block["page"].startswith("integrations/") and re.search(r"\.filter\(|datasets\.records|\.records\(", block["code"]):
            for name in {next(g for g in m.groups() if g) for m in DATASET_REFS.finditer(block["code"])}:
                self.sync(name)
        python = sys.executable
        if block["torch"]:
            name, prelude = block["torch"]
            self.artifact(name)
            python = os.environ.get("GRAD_TRAINER_PYTHON", sys.executable)
        code = self.rewrite(block["code"], n)
        if self.tiny_lora and "./my-lora" in code:  # what `grad artifacts upload ./my-lora` uploads
            shutil.copytree(self.tiny_lora, self.cwd(n) / "my-lora", dirs_exist_ok=True)
        env = self.env
        if re.search(r"^\s*export GRADIATED_PROFILE=", code, re.M):  # only the profile may point the block at the stack
            env = {k: v for k, v in env.items() if k not in ("GRADIATED_BASE_URL", "GRADIATED_API_KEY")}
        if block["lang"] == "python":
            if block["torch"]:
                code = prelude + code
            if "client." in code and "client = " not in code:
                code = "from grad import Grad\nclient = Grad()\n" + code
            if block["hf"]:
                code = ONLINE_LIMITS + code
            if self.cloud:
                code = TINY_DEFAULTS + code
            if block["torch"]:
                # The SDK's own dependencies (httpx) come from this interpreter, after the trainer's packages.
                import sysconfig

                code = f"import sys\nsys.path.append({sysconfig.get_paths()['purelib']!r})\n" + code
            cmd = [python, "-c", code]
        else:
            code = re.sub(r"^grad login$", 'grad login --api-key "$GRADIATED_API_KEY"', code, flags=re.M)
            cmd = ["bash", "-euo", "pipefail", "-c", code]
        try:
            p = subprocess.run(cmd, cwd=self.cwd(n), env=env, capture_output=True, text=True, timeout=self.timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, f"timed out after {self.timeout}s"
        return p.returncode == 0, (p.stderr or p.stdout).strip()[-1500:]


# --compile: TypeScript, Go and Rust blocks, type-checked against this checkout's SDKs.
COMPILE_LANGS = {"ts": "ts", "typescript": "ts", "go": "go", "rust": "rust"}
# (page, text in the block, reason): fragments that continue another vendor's SDK.
COMPILE_SKIP = [("integrations/braintrust.mdx", "logger.logFeedback", "continues the Braintrust SDK block above")]
# Errors that come from compiling a block after the page's earlier ones, not from the block.
TS_IGNORED = {"TS2451", "TS2300", "TS6133", "TS6196", "TS7022"}  # redeclared, unused
GO_IGNORED = ("declared and not used", "imported and not used", "no new variables on left side of :=", "redeclared in this block")
RUST_IGNORED = ("unused variable", "unused import", "redefinition")
GO_IMPORTS = {"fmt": "fmt", "os": "os", "log": "log", "errors": "errors", "time": "time", "strings": "strings",
              "context": "context", "json": "encoding/json", "filepath": "path/filepath", "io": "io"}


def compile_blocks(docs: Path) -> list[dict]:
    """Every ts/go/rust block of the v0 pages, with the page's earlier blocks of its language."""
    out, earlier = [], {}
    for path in [docs] if docs.is_file() else sorted(docs.rglob("*.mdx")):
        page = path.name if docs.is_file() else path.relative_to(docs).as_posix()
        if page in WAVE2:
            continue
        lines = path.read_text().split("\n")
        i = 0
        while i < len(lines):
            m = re.match(r"^```(\w+)(?:\s+[^`]*)?$", lines[i])
            if m and m.group(1) in COMPILE_LANGS:
                lang = COMPILE_LANGS[m.group(1)]
                j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```"))
                code = "\n".join(lines[i + 1 : j]) + "\n"
                vendor = re.findall(r"""^import .* from ["']((?!@gradiated/grad)[^"'.][^"']*)["']""", code, re.M) if lang == "ts" else []
                skip = f"imports {vendor[0]}" if vendor else next((r for p, text, r in COMPILE_SKIP if page.startswith(p) and text in code), None)
                prior = earlier.setdefault((page, lang), [])
                out.append({"page": page, "line": i + 1, "lang": lang, "code": code, "skip": skip, "prior": list(prior)})
                if not skip:
                    prior.append(code)
                i = j
            i += 1
    return out


SAMPLE_LANGS = {"python": "python", "ts": "ts", "go": "go", "rust": "rust", "bash": "cli"}


def sample_blocks(path: Path) -> list[dict]:
    """The API reference's request samples: one standalone block per `## operationId` and language."""
    out, op = [], None
    lines = path.read_text().split("\n")
    i = 0
    while i < len(lines):
        if lines[i].startswith("## "):
            op = lines[i][3:].strip()
        m = re.match(r"^```(\w+)$", lines[i])
        if m and op and m.group(1) in SAMPLE_LANGS:
            j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```"))
            code = "\n".join(lines[i + 1 : j]) + "\n"
            out.append({"page": f"{path.name}#{op}", "line": i + 1, "lang": SAMPLE_LANGS[m.group(1)], "code": code,
                        "skip": None, "prior": [], "standalone": True})
            i = j
        i += 1
    return out


def _ts_source(block: dict) -> tuple[str, int, int]:
    """A module: the block's imports on top, then one async function running the page's earlier
    blocks and this one. Returns the source and the line range of this block."""
    if block.get("standalone"):  # a whole module (top-level await)
        return block["code"], 1, block["code"].count("\n")
    imports, body = [], []
    for code in [*block["prior"], block["code"]]:
        keep = []
        for line in code.split("\n"):
            (imports if line.startswith("import ") else keep).append(line)
        body.append(keep)
    head = ['import { Grad } from "@gradiated/grad";', *dict.fromkeys(i for i in imports if i), "",
            "export async function block(grad: Grad, ctx: unknown) {", "  void grad; void ctx;"]
    lines = list(head)
    for keep in body[:-1]:
        lines += keep
    start = len(lines) + 1
    lines += body[-1]
    end = len(lines)
    lines.append("}")
    return "\n".join(lines) + "\n", start, end


def _go_source(block: dict) -> tuple[str, int, int]:
    if block["code"].lstrip().startswith("package main"):  # a whole program
        return block["code"], 1, block["code"].count("\n")
    codes = [*block["prior"], block["code"]]
    text = "".join(codes)
    pkgs = sorted({GO_IMPORTS[p] for p in re.findall(r"\b(" + "|".join(GO_IMPORTS) + r")\.[A-Z]", text)} | {"context"})
    if block.get("standalone"):  # the body of main, which sets up its own ctx and client
        head = ["package main", "", "import (", *[f'\t"{p}"' for p in pkgs], '\tgrad "github.com/Gradiated/grad/sdks/go"', ")", "",
                "func main() {"]
        lines = [*head, *block["code"].rstrip("\n").split("\n"), "}"]
        return "\n".join(lines) + "\n", 1, len(lines)
    head = ["package main", "", "import (", *[f'\t"{p}"' for p in pkgs], '\tgrad "github.com/Gradiated/grad/sdks/go"', ")", "",
            "func main() { _ = block() }", "", "func block() error {", "\tctx := context.Background()", "\tclient := grad.NewClient()",
            "\t_, _ = ctx, client"]
    lines = list(head)
    for code in codes[:-1]:
        lines += code.rstrip("\n").split("\n")
    start = len(lines) + 1
    lines += codes[-1].rstrip("\n").split("\n")
    end = len(lines)
    lines += ["\treturn nil", "}"]
    return "\n".join(lines) + "\n", start, end


def _rust_source(block: dict) -> tuple[str, int, int]:
    codes = [*block["prior"], block["code"]]
    uses = [l for c in codes for l in c.split("\n") if l.startswith("use ")]
    head = ["#![allow(unused)]", *dict.fromkeys(uses), "", "async fn block() -> Result<(), Box<dyn std::error::Error>> {",
            *([] if block.get("standalone") else ["    let client = grad::Client::new();"])]
    lines = list(head)
    for code in codes[:-1]:
        lines += [l for l in code.rstrip("\n").split("\n") if not l.startswith("use ")]
    start = 1 if block.get("standalone") else len(lines) + 1  # a sample's `use` lines count too
    lines += [l for l in codes[-1].rstrip("\n").split("\n") if not l.startswith("use ")]
    end = len(lines)
    lines += ["    Ok(())", "}", "", "fn main() {}"]
    return "\n".join(lines) + "\n", start, end


# A CLI sample fails only when grad's argument parser (clap) refuses it; with no server to reach,
# a command it accepts fails later on the connection, a missing file or the empty stdin.
CLAP_ERROR = re.compile(r"^error: (unexpected argument|invalid value|the following required arguments|unrecognized subcommand|"
                        r"a value is required|the argument .* cannot be used)", re.M)


def _samples_path(docs: Path) -> Path | None:
    if docs.name == "api-samples.md":
        return docs
    if docs.is_dir():
        path = docs.resolve().parents[1] / "components" / "docs" / "training" / "api-samples.md"
        return path if path.exists() else None
    return None


_NOT_FOUND_URL: list[str] = []


def _not_found_url() -> str:
    """A loopback server that answers every request with a 404 problem at once, so a parsed
    command fails fast instead of retrying a refused port (`--follow` reconnects for minutes)."""
    if not _NOT_FOUND_URL:
        import http.server
        import threading

        class NotFound(http.server.BaseHTTPRequestHandler):
            def _answer(self) -> None:
                body = b'{"type":"about:blank","title":"Not Found","status":404,"code":"route_not_found"}'
                self.send_response(404)
                self.send_header("Content-Type", "application/problem+json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = _answer

            def log_message(self, *args: object) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), NotFound)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        _NOT_FOUND_URL.append(f"http://127.0.0.1:{server.server_address[1]}")
    return _NOT_FOUND_URL[0]


def _cli_check(code: str, grad_bin: str, work: Path) -> str | None:
    """None when grad parses every command of the block, else clap's complaint."""
    bindir = work / "cli-bin"
    bindir.mkdir(exist_ok=True)
    if not (bindir / "grad").exists():
        (bindir / "grad").symlink_to(Path(grad_bin).resolve())
    home = work / "cli-home"
    home.mkdir(exist_ok=True)
    env = {"PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}", "HOME": str(home), "XDG_CONFIG_HOME": str(home),
           "GRADIATED_BASE_URL": _not_found_url(), "GRADIATED_API_KEY": "docs-compile-check", "NO_COLOR": "1"}
    try:
        p = subprocess.run(["bash", "-c", code], cwd=home, env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return "timed out (does it wait for a server?)"
    m = CLAP_ERROR.search(p.stderr)
    return p.stderr[m.start():].strip()[:800] if m else None


def compile_check(docs: Path, only: str | None, grad_bin: str | None = None) -> int:
    samples = _samples_path(docs)
    found = [] if docs.name == "api-samples.md" else compile_blocks(docs)
    found += sample_blocks(samples) if samples else []
    found = [b for b in found if not only or only in b["page"]]
    work = Path(tempfile.mkdtemp(prefix="grad-docs-compile-"))
    results = {"pass": 0, "fail": 0, "skip": 0}
    by_lang: dict[str, list[tuple[int, dict, int, int]]] = {"ts": [], "go": [], "rust": [], "python": [], "cli": []}
    for n, b in enumerate(found):
        if b["lang"] == "cli" and not (grad_bin and Path(grad_bin).exists()):
            b["skip"] = "needs a grad binary (--grad-bin)"
        if b["skip"]:
            results["skip"] += 1
            print(f"SKIP {b['page']}:{b['line']} ({b['lang']}): {b['skip']}", flush=True)
            continue
        if b["lang"] in ("python", "cli"):
            if b["lang"] == "python":
                f = work / "py" / f"b{n}.py"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(b["code"])
            by_lang[b["lang"]].append((n, b, 1, b["code"].count("\n")))
            continue
        src, start, end = {"ts": _ts_source, "go": _go_source, "rust": _rust_source}[b["lang"]](b)
        if b["lang"] == "ts":
            f = work / "ts" / f"b{n}.ts"
        elif b["lang"] == "go":
            f = work / "go" / f"b{n}" / "main.go"
        else:
            f = work / "rust" / "src" / "bin" / f"b{n}.rs"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(src)
        by_lang[b["lang"]].append((n, b, start, end))
    errors: dict[int, list[str]] = {}

    def keep(n: int, line: int, msg: str, ignored) -> None:
        _, _, start, end = next(x for x in by_lang_flat if x[0] == n)
        if start <= line <= end and not any(i in msg for i in ignored):
            errors.setdefault(n, []).append(f"line {line - start + 1}: {msg}")

    by_lang_flat = [x for xs in by_lang.values() for x in xs]

    def check_output(tool: str, p: subprocess.CompletedProcess, located: str) -> None:
        """A failing tool must point at a block; anything else is a broken harness, not a pass."""
        if p.returncode != 0 and not re.search(located, p.stdout + p.stderr, re.M):
            raise SystemExit(f"{tool} failed without naming a block:\n{(p.stdout + p.stderr)[-3000:]}")
    ts_dir = REPO / "sdks" / "typescript"
    if by_lang["ts"]:
        if not (ts_dir / "node_modules").exists():
            raise SystemExit("run `pnpm -C sdks/typescript install` first (tsc and @types/node)")
        (work / "ts" / "tsconfig.json").write_text(json.dumps({"compilerOptions": {
            "target": "ES2022", "module": "NodeNext", "moduleResolution": "NodeNext", "strict": True, "skipLibCheck": True,
            "noEmit": True, "types": ["node"], "typeRoots": [str(ts_dir / "node_modules" / "@types")],
            "baseUrl": ".", "paths": {"@gradiated/grad": [str(ts_dir / "src" / "index.ts")]}}, "include": ["*.ts"]}))
        (work / "ts" / "package.json").write_text('{"type": "module"}')
        p = subprocess.run([str(ts_dir / "node_modules" / ".bin" / "tsc"), "-p", "."], cwd=work / "ts", capture_output=True, text=True)
        check_output("tsc", p, r"^b(\d+)\.ts\(\d+,\d+\): error")
        for m in re.finditer(r"^b(\d+)\.ts\((\d+),\d+\): error (TS\d+): (.*)$", p.stdout, re.M):
            if m.group(3) not in TS_IGNORED:
                keep(int(m.group(1)), int(m.group(2)), f"{m.group(3)} {m.group(4)}", ())
    if by_lang["go"]:
        (work / "go" / "go.mod").write_text(f"module docscheck\n\ngo 1.24\n\nrequire github.com/Gradiated/grad/sdks/go v0.0.0\n\n"
                                            f"replace github.com/Gradiated/grad/sdks/go => {REPO / 'sdks' / 'go'}\n")
        env = {**os.environ, "GOFLAGS": "-mod=mod", "GOPROXY": "off", "GOWORK": "off"}
        p = subprocess.run(["go", "build", "-gcflags=-e", "-o", str(work / "go-bin") + os.sep, "./..."], cwd=work / "go", capture_output=True, text=True, env=env)
        check_output("go build", p, r"b\d+/main\.go:\d+")
        for m in re.finditer(r"^(?:\./)?b(\d+)/main\.go:(\d+):\d+: (.*)$", p.stderr, re.M):
            keep(int(m.group(1)), int(m.group(2)), m.group(3), GO_IGNORED)
    if by_lang["rust"]:
        (work / "rust" / "Cargo.toml").write_text(
            '[package]\nname = "docscheck"\nversion = "0.0.0"\nedition = "2021"\npublish = false\n\n[workspace]\n\n'
            f'[dependencies]\ngrad = {{ package = "grad-sdk", path = "{REPO / "sdks" / "rust"}" }}\n'
            'serde_json = "1"\ntokio = { version = "1", features = ["full"] }\n')
        target = os.environ.get("CARGO_TARGET_DIR") or str(REPO / "target")
        p = subprocess.run(["cargo", "check", "--bins", "--keep-going", "--offline", "--message-format", "short", "--target-dir", target],
                           cwd=work / "rust", capture_output=True, text=True)
        check_output("cargo check", p, r"^src/bin/b\d+\.rs:\d+")
        for m in re.finditer(r"^src/bin/b(\d+)\.rs:(\d+):\d+: error[^:]*: (.*)$", p.stderr, re.M):
            keep(int(m.group(1)), int(m.group(2)), m.group(3), RUST_IGNORED)
    if by_lang["python"]:
        # mypy against this checkout's SDK: keyword arguments, attribute names and types, like tsc for TypeScript.
        # A copy of the SDK without APIObject's fallback to raw JSON fields, so a misspelt attribute fails.
        sdk = work / "py-sdk"
        shutil.copytree(REPO / "sdks" / "python" / "grad", sdk / "grad")
        models = sdk / "grad" / "_models.py"
        text, n_fallback = re.subn(r"\n    def __getattr__\(self, name: str\) -> Any:\n        if name\.startswith\(\"_\"\):\n"
                                   r"(?:        .*\n)+?        raise AttributeError\(f\"\{type\(self\)\.__name__\} has no attribute.*\n", "\n",
                                   models.read_text())
        if n_fallback != 1:
            raise SystemExit("update check-docs-snippets.py: APIObject.__getattr__ in sdks/python/grad/_models.py changed")
        models.write_text(text)
        env = {**os.environ, "MYPYPATH": str(sdk)}
        p = subprocess.run([sys.executable, "-m", "mypy", "--no-error-summary", "--show-error-codes", "--hide-error-context",
                            "--no-incremental", "--cache-dir", str(work / "mypy-cache"), "."], cwd=work / "py",
                           capture_output=True, text=True, env=env)
        if "No module named mypy" in p.stderr:
            raise SystemExit("install mypy next to the SDK (`pip install mypy httpx`) to check the Python samples")
        check_output("mypy", p, r"^b\d+\.py:\d+")
        for m in re.finditer(r"^b(\d+)\.py:(\d+): error: (.*)$", p.stdout, re.M):
            keep(int(m.group(1)), int(m.group(2)), m.group(3), ())
    for n, b, _, _ in by_lang["cli"]:
        complaint = _cli_check(b["code"], str(grad_bin), work)
        if complaint:
            errors.setdefault(n, []).append(complaint)
    for n, b, _, _ in sorted(by_lang_flat, key=lambda x: x[0]):
        where = f"{b['page']}:{b['line']} ({b['lang']})"
        if n in errors:
            results["fail"] += 1
            print(f"FAIL {where}\n  " + "\n  ".join(errors[n][:8]), flush=True)
        else:
            results["pass"] += 1
            print(f"PASS {where}", flush=True)
    print(f"\n{results['pass']} passed, {results['fail']} failed, {results['skip']} skipped")
    if results["fail"]:
        print(f"wrapped sources kept in {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if results["fail"] else 0


def skip_reason(b: dict, args: argparse.Namespace) -> str | None:
    """Why a block can't run in this mode at all (--cloud and plain runs split the rest between them)."""
    reason = b["skip"] or ("needs network access to Hugging Face (--offline)" if b["hf"] and args.offline else None)
    if args.local:
        reason = reason or next((why for pattern, why in LOCAL_SKIP if pattern.search(b["code"])), None)
    return reason


# The API reference's examples that must succeed on a fresh harness stack.
API_EXAMPLES_MUST_SUCCEED = {
    "createApiKey", "createDataset", "pushDatasetRecords", "scoreDataset", "filterDataset", "renderDataset",
    "planRun", "createRun", "createIntegration", "createDatasetSource", "updateSource",
}


# Path parameters the replay fills from what it created, by the route's collection.
API_ID_KINDS = {"/v1/runs": "run", "/v1/checkpoints": "checkpoint", "/v1/artifacts": "artifact", "/v1/artifact-imports": "artifact_import",
                "/v1/imports": "import", "/v1/evals": "eval", "/v1/sources": "source", "/v1/keys": "key"}
API_CREATES = {"createRun": "run", "createEval": "eval", "createDatasetSource": "source", "createDatasetImport": "import",
               "createArtifactImport": "artifact_import", "createApiKey": "key"}
FINAL_RUN = {"completed", "failed", "cancelled", "stopped_budget", "stopped_balance"}


def redact(value: object, base_url: str) -> object:
    """A recorded body as the docs show it: no local hosts, signatures, secrets or long pages."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in ("secret", "key") and isinstance(v, str) and v.startswith("grad_"):
                v = "grad_…"
            out[k] = redact(v, base_url)
        return out
    if isinstance(value, list):
        return [redact(v, base_url) for v in value[:2]]
    if isinstance(value, str):
        v = value.replace(base_url, "https://grad.example.com")
        v = re.sub(r"http://(127\.0\.0\.1|localhost):\d+", "https://storage.example.com", v)
        v = re.sub(r"(X-Amz-[A-Za-z]+=)[^&\s\"]+", r"\1…", v)
        return v if len(v) <= 400 else v[:400] + "…"
    return value


def api_examples_check(examples_path: Path, base_url: str, api_key: str, capture: Path | None = None) -> int:
    """Send each example body of the API reference; see the module docstring. With `capture`,
    also wait for the run, GET every read endpoint and write each 2xx body there (redacted)."""
    import uuid

    import httpx

    examples = json.loads(examples_path.read_text())
    client = httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=120)
    spec = client.get("/openapi.json").json()
    ops = {
        op["operationId"]: (method.upper(), path)
        for path, item in spec["paths"].items()
        for method, op in item.items()
        if isinstance(op, dict) and "operationId" in op and not path.startswith("/v1/trainer-jobs")
    }
    created: dict[str, str] = {}
    recorded: dict[str, dict] = {}

    def url_of(path: str) -> str:
        def fill(match: re.Match[str]) -> str:
            name = match.group(1)
            if name == "name":
                return "langfuse" if path.startswith("/v1/integrations") else "support-prod"
            if name == "holder":
                return "deploy:support-v3"
            kind = next((k for prefix, k in API_ID_KINDS.items() if path.startswith(prefix + "/")), "obj")
            return created.get(kind, f"{kind}_01JDS4QW8X3B9N7G6K2M5P0RTV")

        return re.sub(r"\{(\w+)\}", fill, path)

    def send(op_id: str, body: object = None) -> httpx.Response:
        method, path = ops[op_id]
        headers = {"Idempotency-Key": str(uuid.uuid4())} if method == "POST" else {}
        res = client.request(method, url_of(path), json=body, headers=headers)
        if res.status_code < 300 and "json" in res.headers.get("content-type", ""):
            data = res.json()
            items = data.get("data") if isinstance(data, dict) and isinstance(data.get("data"), list) else [data]
            if not any(isinstance(i, dict) and i.get("status") == "failed" for i in items):  # not an example to copy
                recorded[op_id] = {"status": res.status_code, "body": data}
            if op_id in API_CREATES and isinstance(data, dict) and isinstance(data.get("id"), str):
                created[API_CREATES[op_id]] = data["id"]
        return res

    failures = 0
    for op_id, body in examples.items():
        res = send(op_id, body)
        problem = res.json() if "json" in res.headers.get("content-type", "") else {}
        code = problem.get("code") if res.status_code >= 400 else None
        unparsed = res.status_code == 400 or code in ("validation_error", "unknown_field")
        ok = res.status_code < 300 if op_id in API_EXAMPLES_MUST_SUCCEED else not unparsed
        failures += not ok
        detail = f" {code}: {problem.get('detail', '')[:160]}" if code else ""
        print(f"{'PASS' if ok else 'FAIL'} {op_id} {ops[op_id][0]} {url_of(ops[op_id][1])} -> {res.status_code}{detail}", flush=True)
    print(f"\n{len(examples) - failures} passed, {failures} failed")

    if capture:
        deadline = time.monotonic() + 300
        run: dict = {}
        while created.get("run") and time.monotonic() < deadline:
            run = client.get(f"/v1/runs/{created['run']}").json()
            if run.get("status") in FINAL_RUN:
                break
            time.sleep(1)
        if run.get("artifact_id"):
            created["artifact"] = run["artifact_id"]
        checkpoints = client.get(f"/v1/runs/{created.get('run')}/checkpoints").json().get("data", []) if created.get("run") else []
        if checkpoints:
            created["checkpoint"] = checkpoints[-1]["id"]
            send("promoteCheckpoint", examples.get("promoteCheckpoint"))
        for op_id, (method, path) in ops.items():
            if method == "GET" and op_id not in recorded and not path.endswith("/download"):
                send(op_id)
        out = {"server": spec["info"]["version"], "responses": {k: redact(v, base_url) for k, v in sorted(recorded.items())}}
        capture.write_text(json.dumps(out, indent=1) + "\n")
        missing = sorted(set(ops) - set(recorded))
        print(f"recorded {len(recorded)} of {len(ops)} operations in {capture}; none for: {', '.join(missing)}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True, type=Path, help="product/website/src/docs/training in the docs repo (with --compile, also one .md file)")
    ap.add_argument("--cloud", action="store_true", help="run the blocks that need the torch worker (fake Cloud API)")
    ap.add_argument("--local", action="store_true", help="run every block on `grad local up` with a configured dev inference endpoint (the 'local' profile)")
    ap.add_argument("--base-url", help="use a running stack instead of starting one (with --api-key)")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--grad-bin", default=shutil.which("grad") or str(Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "debug" / "grad"))
    ap.add_argument("--only", help="run only pages whose path contains this")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per block")
    ap.add_argument("--list", action="store_true", help="list the blocks and exit")
    ap.add_argument("--offline", action="store_true", help="skip the blocks that download from Hugging Face")
    ap.add_argument("--compile", action="store_true", help="type-check the TypeScript, Go and Rust blocks instead (no stack)")
    ap.add_argument("--api-examples", action="store_true", help="send the API reference's request bodies to the stack instead")
    ap.add_argument("--capture", type=Path, help="with --api-examples: write every endpoint's recorded response here (the reference's api-responses.json)")
    args = ap.parse_args()
    if args.compile:
        return compile_check(args.docs, args.only, args.grad_bin)

    found = [b for b in blocks(args.docs) if not args.only or args.only in b["page"]]
    if args.list:
        for b in found:
            if b["lang"] == "file":
                continue
            skip = skip_reason(b, args)
            skip = skip and skip.removesuffix(" (--offline)")
            tag = f"skip: {skip}" if skip else ("cloud" if b["cloud"] and not args.local else "run")
            print(f"{b['page']}:{b['line']} {b['lang']} [{tag}]")
        return 0
    if not Path(args.grad_bin).exists():
        raise SystemExit(f"grad binary not found at {args.grad_bin} (build it with `cargo build -p grad-cli` or pass --grad-bin)")

    work = Path(tempfile.mkdtemp(prefix="grad-docs-"))
    stack = None
    if args.local and not args.base_url:
        from grad import _config

        env = {k: v for k, v in os.environ.items() if not k.startswith("GRADIATED_")}
        profile = _config.resolve_config(profile="local", env=env)
        args.base_url, args.api_key = profile.base_url, profile.api_key or ""
    if args.api_examples:
        examples = args.docs.resolve().parents[1] / "components" / "docs" / "training" / "api-examples.json"
        if not args.base_url:
            stack = Stack(False, "reference", work / "stack.log", online=False)
            args.base_url, args.api_key = stack.info["base_url"], stack.info["api_key"]
        try:
            return api_examples_check(examples, args.base_url, args.api_key, args.capture)
        finally:
            if stack:
                stack.close()
    if not args.base_url:
        worker = "torch" if args.cloud else "reference"
        stack = Stack(args.cloud, worker, work / "stack.log", online=not args.offline)
        args.base_url, args.api_key = stack.info["base_url"], stack.info["api_key"]
    results = {"pass": 0, "fail": 0, "skip": 0}
    try:
        runner = Runner(args.base_url, args.api_key, args.cloud, args.grad_bin, work, args.timeout, stack.info if stack else None, args.local)
        for n, b in enumerate(found):
            if b["lang"] == "file":
                (work / b["name"]).write_text(runner.run_file(b["code"], n))
                continue
            where = f"{b['page']}:{b['line']} ({b['lang']})"
            reason = skip_reason(b, args)
            if not args.local:  # a local stack runs both halves
                reason = reason or (None if b["cloud"] == args.cloud else ("needs --cloud" if b["cloud"] else "runs without --cloud"))
            if reason:
                results["skip"] += 1
                print(f"SKIP {where}: {reason}", flush=True)
                continue
            try:
                ok, out = runner.run(b, n)
            except Exception as exc:  # a seed failure is a failure of this block
                ok, out = False, f"fixture setup failed: {exc!r}"
            results["pass" if ok else "fail"] += 1
            print(f"{'PASS' if ok else 'FAIL'} {where}", flush=True)
            if not ok:
                print("  " + out.replace("\n", "\n  "), flush=True)
    finally:
        if stack:
            stack.close()
        if results["fail"]:
            print(f"scratch directory and stack log kept in {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    print(f"\n{results['pass']} passed, {results['fail']} failed, {results['skip']} skipped")
    return 1 if results["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
