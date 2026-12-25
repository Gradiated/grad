"""Multi-turn RL agent using MCP.http(...) + ContextCompactor.

Bundles a tiny stdlib Streamable HTTP MCP server (``ThreadingHTTPServer`` on
``127.0.0.1:0``) so ``--dry-run`` exercises a real JSON-RPC 2.0 Streamable HTTP
transport, ``allow=`` filtering, tool prefixing, ``ContextCompactor`` segment
resets, and ``grad.with_advantages`` end-to-end with zero external services.

Usage:
    # Offline end-to-end smoke test (no GPU, API key, or network required)
    python examples/rl_mcp_http_agent.py --dry-run

    # Probe a public Streamable HTTP MCP server in read-only mode (no GRADIATED_API_KEY needed)
    python examples/rl_mcp_http_agent.py --probe-only \
        --mcp-url https://api.battle.training/mcp \
        --allow get_ladder,list_tournaments,list_matches,get_bot,get_match,get_rules,list_theaters \
        --tool get_ladder --args '{"theater":"armor"}'

    # Live RL training against a Streamable HTTP MCP server
    GRADIATED_API_KEY=... python examples/rl_mcp_http_agent.py \
        --model qwen/qwen3-8b \
        --mcp-url https://api.battle.training/mcp \
        --allow get_ladder,list_tournaments,list_matches,get_bot,get_match,get_rules,list_theaters

Security Note:
    Always pass an explicit ``allow=`` list restricted to read-only tools when
    connecting to third-party MCP servers, and never forward sensitive headers
    or credentials to untrusted endpoints.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import grad
from grad import (
    MCP,
    ContextCompactor,
    Grad,
    Rubric,
    Scorer,
    Task,
    ToolsEnvironment,
    advantages,
    losses,
    optim,
)

DEFAULT_MCP_URL = os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:8080/mcp")

_KB_DOCS: dict[str, str] = {
    "refund-policy": ("Refunds are allowed within 30 days of purchase with receipt. " + ("details " * 80)).strip(),
    "sla-policy": ("Enterprise support SLA response time is 1 hour for P1 incidents. " + ("details " * 80)).strip(),
}


def _handle_rpc_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP request for the built-in dry-run HTTP server."""
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "kb-mcp-http", "version": "0.1"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "search_kb",
                        "description": "Look up a policy document by slug.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"slug": {"type": "string"}},
                            "required": ["slug"],
                        },
                    },
                    {
                        "name": "secret_admin",
                        "description": "Admin-only tool (filtered out by allow=).",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        }
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "search_kb":
            slug = str(args.get("slug") or "")
            text = _KB_DOCS.get(slug)
            result = (
                {"content": [{"type": "text", "text": text}], "isError": False}
                if text is not None
                else {"content": [{"type": "text", "text": f"Unknown doc: {slug}"}], "isError": True}
            )
        else:
            result = {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method {method}"}}


@contextlib.contextmanager
def builtin_mcp_http_server() -> Iterator[str]:
    """Run a minimal stdlib Streamable HTTP MCP server on 127.0.0.1:0 in a background thread."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            msg = json.loads(raw.decode("utf-8"))
            reply = _handle_rpc_request(msg)
            if reply is None:
                self.send_response(202)
                self.send_header("Mcp-Session-Id", "dry-run-session")
                self.end_headers()
                return
            body = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "dry-run-session")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_DELETE(self) -> None:
            self.send_response(204)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


MCP_TASKS: list[Task] = [
    Task(id="kb-1", prompt="What is our refund window?", expected_output="30 days", metadata={"slug": "refund-policy"}),
    Task(id="kb-2", prompt="What is our P1 enterprise SLA?", expected_output="1 hour", metadata={"slug": "sla-policy"}),
]


def _parse_allow_list(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or None


def run_dry_run() -> dict[str, float]:
    """Run an end-to-end offline rollout against the bundled Streamable HTTP MCP server."""
    from grad.policies import TurnRequest, TurnResult

    class _FakeMCPPolicy:
        label = "dry-mcp-http@0"

        def info(self) -> dict[str, Any]:
            return {"label": self.label, "trainer_id": "trn_dry", "snapshot_seq": 1, "step": 0}

        def turn(self, req: TurnRequest) -> TurnResult:
            prompt = [10, 11, 12] if req.tokens is None else [*req.tokens, 50, 51]
            tool_turns = sum(1 for m in req.messages if m["role"] == "tool")
            if tool_turns < 2:
                slug = "refund-policy" if "refund" in req.messages[1]["content"].lower() else "sla-policy"
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"c_{tool_turns}",
                            "type": "function",
                            "function": {"name": "kb_search_kb", "arguments": json.dumps({"slug": slug})},
                        }
                    ],
                }
                tokens = [20, 21, 99]
            else:
                good = ((req.seed or 0) // 1000) % 2 == 0
                ans = "30 days" if "refund" in req.messages[1]["content"].lower() else "1 hour"
                msg = {"role": "assistant", "content": f"Policy says: {ans}." if good else "Policy says: unknown."}
                tokens = [30, 31, 99]
            return TurnResult(
                message=msg,
                text=str(msg["content"]),
                prompt_tokens=prompt,
                tokens=tokens,
                logprobs=[-0.3] * len(tokens),
            )

    compactor = ContextCompactor(
        max_context_tokens=120,
        compact_at=0.8,
        keep_recent_turns=1,
        max_tool_output_chars=80,
        strategy="truncate_tools",
    )
    rubric = Rubric([Scorer("contains_expected", fn=lambda t: str(t.expected_output) in t.text)])

    with (
        builtin_mcp_http_server() as url,
        MCP.http(url, prefix="kb_", allow=["search_kb"]) as kb_server,
    ):
        env = ToolsEnvironment(
            mcp=kb_server,
            compaction=compactor,
            rubric=rubric,
            tasks=MCP_TASKS,
            max_turns=5,
            system_prompt="Answer policy questions using kb_search_kb.",
        )
        groups = env.rollout_groups(_FakeMCPPolicy(), group_size=2, max_tokens=128, seed=11)
        batch = grad.with_advantages(groups, advantages.GroupStd())
        compactions = sum(t.metrics.get("compactions", 0.0) for g in groups for t in g)
        summary = {
            "tools": float(len(env.tools() or [])),
            "mean_reward": grad.mean_reward(groups),
            "compactions": compactions,
            "datums": float(len(batch)),
        }
        print(f"[dry-run] MCP.http + ContextCompactor RL OK: {summary}")
        return summary


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    """Connect to a Streamable HTTP MCP server, list tools, and optionally invoke one tool."""
    allow = _parse_allow_list(args.allow)
    with MCP.http(args.mcp_url, allow=allow, prefix=args.prefix) as server:
        tools = server.list_tools()
        summary: dict[str, Any] = {
            "mcp_url": args.mcp_url,
            "tool_count": len(tools),
            "tools": [t.name for t in tools],
        }
        if args.tool:
            raw_args = json.loads(args.args)
            if not isinstance(raw_args, dict):
                raise ValueError("--args must decode to a JSON object")
            target = next((t for t in tools if t.name == args.tool or t.raw_name == args.tool), None)
            if target is None:
                raise LookupError(f"Tool {args.tool!r} not found in allowed tools: {[t.name for t in tools]}")
            output = target(**raw_args)
            summary["call"] = {"tool": target.name, "output_preview": output[:600]}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    allow = _parse_allow_list(args.allow)
    compactor = ContextCompactor(max_context_tokens=4096, compact_at=0.8, keep_recent_turns=4, strategy="truncate_tools")
    rubric = Rubric([Scorer("contains_expected", fn=lambda t: str(t.expected_output) in t.text)])
    with (
        MCP.http(args.mcp_url, allow=allow, prefix=args.prefix) as mcp_server,
        client.trainers.create(model=args.model, name="rl-mcp-http-agent", max_cost_usd=args.max_cost_usd) as trainer,
    ):
        env = ToolsEnvironment(
            mcp=mcp_server,
            compaction=compactor,
            rubric=rubric,
            tasks=MCP_TASKS,
            max_turns=6,
            system_prompt="Answer questions accurately using the available MCP tools.",
        )
        groups = env.rollout_groups(trainer, group_size=args.group_size, max_tokens=256)
        batch = grad.with_advantages(groups, advantages.GroupStd())
        if batch:
            fb = trainer.forward_backward(batch, loss=losses.PPO()).result()
            opt = trainer.optim_step(optim.AdamW(lr="auto", objective="rl")).result()
            print(f"step={opt.step} reward={grad.mean_reward(groups):.3f} loss={fb.loss:.4f} datums={len(batch)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-turn MCP.http + ContextCompactor RL agent.")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline end-to-end smoke test.")
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Connect via MCP.http, list tools, and optionally call --tool without GRADIATED_API_KEY.",
    )
    parser.add_argument("--mcp-url", default=DEFAULT_MCP_URL, help="Streamable HTTP MCP endpoint URL.")
    parser.add_argument("--allow", default=None, help="Comma-separated allowlist of MCP tool names.")
    parser.add_argument("--prefix", default="", help="Optional prefix added to discovered MCP tool names.")
    parser.add_argument("--tool", default=None, help="Optional tool name to call during --probe-only.")
    parser.add_argument("--args", default="{}", help="JSON object of arguments for --tool during --probe-only.")
    parser.add_argument("--model", default="qwen/qwen3-8b")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-cost-usd", type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run()
    elif args.probe_only:
        run_probe(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
