#!/usr/bin/env python3
"""GEPA / Reflective Prompt Optimization over local BYO eval rollouts.

Run offline with zero API keys:
    python3 examples/gepa_prompt_opt.py --dry-run

Run live with your OpenAI key:
    export OPENAI_API_KEY="sk-..."
    python3 examples/gepa_prompt_opt.py --model gpt-4o-mini --reflection-model gpt-4o
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import threading
from typing import Any

import httpx

from grad import RolloutProxy, RolloutSession, Trajectory, optimize_prompt

TRAIN_TASKS = [
    {"id": "t-json", "prompt": "Return ticket status for #101."},
    {"id": "t-concise", "prompt": "Summarize ticket #102."},
]
VAL_TASKS = [
    {"id": "v-both", "prompt": "Return status for ticket #205."},
]


def _start_offline_mock_upstream() -> tuple[http.server.ThreadingHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            msgs = body.get("messages") or []
            sys_prompt = next((str(m.get("content") or "") for m in msgs if m.get("role") == "system"), "")
            wants_json = "json" in sys_prompt.lower()
            wants_concise = "concise" in sys_prompt.lower()
            if wants_json and wants_concise:
                reply = '{"status":"ok"}'
            elif wants_json:
                reply = '{"status":"ok","notes":"here is a very long unnecessary explanation"}'
            elif wants_concise:
                reply = "status ok"
            else:
                reply = "Here is a long plain-text explanation of the ticket status."
            raw = json.dumps(
                {
                    "id": "cmpl-gepa",
                    "model": str(body.get("model") or "mock"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _eval_ticket_agent(task: dict[str, str], rollout: RolloutSession) -> Trajectory:
    api_key = os.environ.get("OPENAI_API_KEY", "sk-dry-run")
    resp = httpx.post(
        f"{rollout.openai_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": rollout.model or "gpt-4o-mini",
            "messages": [{"role": "user", "content": task["prompt"]}],
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"].strip()
    is_json = text.startswith("{") and text.endswith("}")
    is_concise = len(text) <= 24
    reward = (0.5 if is_json else 0.0) + (0.5 if is_concise else 0.0)
    notes: list[str] = []
    if not is_json:
        notes.append("Output must be valid JSON.")
    if not is_concise:
        notes.append("Output must be concise (<= 24 chars).")
    return rollout.finish(
        reward,
        scores={"json": 1.0 if is_json else 0.0, "concise": 1.0 if is_concise else 0.0},
        feedback=" ".join(notes) if notes else "Meets all requirements.",
    )


def _offline_reflector(parent_prompt: str, failing: list[Trajectory]) -> str:
    fb = " ".join(str(t.metadata.get("feedback") or "") for t in failing).lower()
    additions: list[str] = []
    if "json" in fb and "json" not in parent_prompt.lower():
        additions.append("Always respond with raw JSON only.")
    if "concise" in fb and "concise" not in parent_prompt.lower():
        additions.append("Keep replies concise (under 24 characters).")
    return "\n".join([parent_prompt, *additions]) if additions else parent_prompt


def run_dry_run() -> dict[str, Any]:
    server, mock_url = _start_offline_mock_upstream()
    try:
        with RolloutProxy(openai_upstream=mock_url) as proxy:
            result = optimize_prompt(
                seed_prompt="You are a helpful support assistant.",
                train_tasks=TRAIN_TASKS,
                val_tasks=VAL_TASKS,
                fn=_eval_ticket_agent,
                model="mock-agent",
                proxy=proxy,
                reflector_fn=_offline_reflector,
                max_iterations=3,
                minibatch_size=2,
            )
    finally:
        server.shutdown()
        server.server_close()

    print(result.format_summary())
    return {
        "seed_score": result.seed_score,
        "best_score": result.best_score,
        "frontier_size": len(result.pareto_frontier),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize a system prompt with GEPA over RolloutProxy.")
    parser.add_argument("--dry-run", action="store_true", help="Run offline with a local mock upstream and reflector.")
    parser.add_argument("--model", default="gpt-4o-mini", help="Target model under evaluation.")
    parser.add_argument("--reflection-model", default="gpt-4o", help="Reflection LLM model.")
    parser.add_argument("--iterations", type=int, default=3, help="Maximum GEPA optimization iterations.")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run()
        return

    with RolloutProxy() as proxy:
        result = optimize_prompt(
            seed_prompt="You are a helpful support assistant.",
            train_tasks=TRAIN_TASKS,
            val_tasks=VAL_TASKS,
            fn=_eval_ticket_agent,
            model=args.model,
            proxy=proxy,
            reflection_model=args.reflection_model,
            max_iterations=args.iterations,
        )
    print(result.format_summary())


if __name__ == "__main__":
    main()
