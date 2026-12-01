#!/usr/bin/env python3
"""5-minute local BYO eval using RolloutProxy, run_byo_eval, and SFT/DPO/GRPO converters.

Run offline with zero API keys:
    python3 examples/byo_eval_python.py --dry-run

Run live against OpenAI + Gradiated models:
    export OPENAI_API_KEY="sk-..."
    export GRADIATED_API_KEY="grad_..."
    python3 examples/byo_eval_python.py --models gpt-4o-mini,qwen/qwen3-8b
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import threading
from typing import Any

import httpx

from grad import (
    RolloutProxy,
    RolloutSession,
    from_braintrust_score,
    run_byo_eval,
    to_dpo_pairs,
    to_grpo_groups,
    to_sft_records,
)

TASKS = [
    {"id": "count-active", "prompt": "Return a SQL SELECT query counting active users."},
    {"id": "top-orgs", "prompt": "Return a SQL SELECT query for top 5 orgs by revenue."},
    {"id": "recent-orders", "prompt": "Return a SQL SELECT query for orders in the last 7 days."},
]


def _start_offline_mock_upstream() -> tuple[http.server.ThreadingHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            model = str(body.get("model") or "mock")
            if "strong" in model or "gpt" in model:
                content = "SELECT count(*) FROM users WHERE active = true;"
            else:
                content = "You can inspect the users table."
            raw = json.dumps(
                {
                    "id": "cmpl-demo",
                    "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 24, "completion_tokens": 12, "total_tokens": 36},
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


def _eval_sql_agent(task: dict[str, str], rollout: RolloutSession) -> Any:
    api_key = os.environ.get("OPENAI_API_KEY", "sk-dry-run")
    resp = httpx.post(
        f"{rollout.openai_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": rollout.model or "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "Reply with a single SQL SELECT query."},
                {"role": "user", "content": task["prompt"]},
            ],
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    answer = resp.json()["choices"][0]["message"]["content"]
    has_select = "select " in answer.lower()
    scored = from_braintrust_score(
        {
            "name": "valid_sql",
            "score": 1.0 if has_select else 0.0,
            "metadata": {"rationale": "Contains SELECT" if has_select else "Missing SELECT statement"},
        }
    )
    return rollout.finish(scored["reward"], scores=scored["scores"], feedback=scored["feedback"])


def run_dry_run() -> dict[str, Any]:
    server, mock_url = _start_offline_mock_upstream()
    try:
        with RolloutProxy(openai_upstream=mock_url) as proxy:
            report = run_byo_eval(
                TASKS,
                _eval_sql_agent,
                models=["strong-model", "baseline-model"],
                proxy=proxy,
                max_concurrency=2,
            )
    finally:
        server.shutdown()
        server.server_close()

    sft = to_sft_records(report.trajectories, min_reward=0.8)
    dpo = to_dpo_pairs(report.trajectories, min_margin=0.2)
    grpo = to_grpo_groups(report.trajectories)
    print(report.format_table())
    return {
        "models": {k: v.pass_rate for k, v in report.models.items()},
        "sft_count": len(sft),
        "dpo_count": len(dpo),
        "grpo_groups": len(grpo),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local BYO eval via RolloutProxy.")
    parser.add_argument("--dry-run", action="store_true", help="Run offline against a local mock upstream.")
    parser.add_argument("--models", default="gpt-4o-mini", help="Comma-separated list of models to evaluate.")
    parser.add_argument("--out", default=None, help="Optional path to save grad.trajectory/1 JSONL.")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run()
        return

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    with RolloutProxy() as proxy:
        report = run_byo_eval(TASKS, _eval_sql_agent, models=models, proxy=proxy, max_concurrency=4)
    print(report.format_table())
    if args.out:
        report.save_jsonl(args.out)


if __name__ == "__main__":
    main()
