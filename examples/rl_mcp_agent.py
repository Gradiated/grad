"""Multi-turn RL agent using MCP.stdio(...) + ContextCompactor.

Also bundles a tiny stdlib MCP stdio server (``--serve-mcp``) so ``--dry-run`` exercises a
real JSON-RPC 2.0 MCP subprocess, tool prefixing, ContextCompactor segment resets, and
``grad.with_advantages`` end-to-end with zero external services.

Usage:
    python examples/rl_mcp_agent.py --dry-run
    GRADIATED_API_KEY=... python examples/rl_mcp_agent.py --model qwen/qwen3-8b
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import grad
from grad import ContextCompactor, Grad, MCP, Rubric, Scorer, Task, ToolsEnvironment, Trajectory, advantages, losses, optim

_KB_DOCS: dict[str, str] = {
    "refund-policy": ("Refunds are allowed within 30 days of purchase with receipt. " + ("details " * 80)).strip(),
    "sla-policy": ("Enterprise support SLA response time is 1 hour for P1 incidents. " + ("details " * 80)).strip(),
}


def serve_builtin_mcp() -> None:
    """Minimal JSON-RPC 2.0 MCP stdio server exposing ``search_kb`` and ``secret_admin``."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        req_id = msg.get("id")
        method = msg.get("method")
        if method == "initialize":
            reply: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "kb-mcp", "version": "0.1"}},
            }
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            reply = {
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
                            "description": "Admin-only tool (filtered out by deny=).",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                    ]
                },
            }
        elif method == "tools/call":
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
            reply = {"jsonrpc": "2.0", "id": req_id, "result": result}
        else:
            reply = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method {method}"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


MCP_TASKS: list[Task] = [
    Task(id="kb-1", prompt="What is our refund window?", expected_output="30 days", metadata={"slug": "refund-policy"}),
    Task(id="kb-2", prompt="What is our P1 enterprise SLA?", expected_output="1 hour", metadata={"slug": "sla-policy"}),
]


def run_dry_run() -> dict[str, float]:
    """Run an end-to-end offline rollout against the bundled MCP stdio server with compaction."""
    from grad.policies import TurnRequest, TurnResult

    class _FakeMCPPolicy:
        label = "dry-mcp@0"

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

    script = str(Path(__file__).resolve())
    compactor = ContextCompactor(
        max_context_tokens=120,
        compact_at=0.8,
        keep_recent_turns=1,
        max_tool_output_chars=80,
        strategy="truncate_tools",
    )
    rubric = Rubric([Scorer("contains_expected", fn=lambda t: str(t.expected_output) in t.text)])

    with MCP.stdio(sys.executable, [script, "--serve-mcp"], prefix="kb_", deny=["secret_admin"]) as kb_server:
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
        print(f"[dry-run] MCP + ContextCompactor RL OK: {summary}")
        return summary


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    script = str(Path(__file__).resolve())
    compactor = ContextCompactor(max_context_tokens=4096, compact_at=0.8, keep_recent_turns=4, strategy="truncate_tools")
    rubric = Rubric([Scorer("contains_expected", fn=lambda t: str(t.expected_output) in t.text)])
    with (
        MCP.stdio(sys.executable, [script, "--serve-mcp"], prefix="kb_", deny=["secret_admin"]) as kb_server,
        client.trainers.create(model=args.model, name="rl-mcp-agent", max_cost_usd=args.max_cost_usd) as trainer,
    ):
        env = ToolsEnvironment(
            mcp=kb_server,
            compaction=compactor,
            rubric=rubric,
            tasks=MCP_TASKS,
            max_turns=6,
            system_prompt="Answer policy questions using kb_search_kb.",
        )
        groups = env.rollout_groups(trainer, group_size=args.group_size, max_tokens=256)
        batch = grad.with_advantages(groups, advantages.GroupStd())
        if batch:
            fb = trainer.forward_backward(batch, loss=losses.PPO()).result()
            opt = trainer.optim_step(optim.AdamW(lr="auto", objective="rl")).result()
            print(f"step={opt.step} reward={grad.mean_reward(groups):.3f} loss={fb.loss:.4f} datums={len(batch)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-turn MCP + ContextCompactor RL agent.")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline end-to-end smoke test.")
    parser.add_argument("--serve-mcp", action="store_true", help="Run the built-in demo MCP stdio server.")
    parser.add_argument("--model", default="qwen/qwen3-8b")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-cost-usd", type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.serve_mcp:
        serve_builtin_mcp()
    elif args.dry_run:
        run_dry_run()
    else:
        run_live(args)


if __name__ == "__main__":
    main()
