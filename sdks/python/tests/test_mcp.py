"""Unit tests for MCP stdio & Streamable HTTP transports and ToolsEnvironment(mcp=...) rollouts."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import textwrap
import unittest
from typing import Any

import httpx

import _fakes  # noqa: F401

import grad
from grad import MCP, MCPClient, MCPError, Rubric, Scorer, Task, ToolsEnvironment
from grad.policies import TurnRequest, TurnResult

# Self-contained JSON-RPC 2.0 MCP stdio server launched via ``sys.executable -c``.
_STDIO_SERVER_CODE = textwrap.dedent(
    """
    import json, sys, time

    for i in range(10):
        sys.stderr.write(f"startup-log-{i}\\n")
    sys.stderr.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "initialize":
            # Emit a stray non-JSON line and a server notification first to verify reader resilience.
            sys.stdout.write("not-json-noise\\n")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}) + "\\n")
            reply = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "fixture-mcp", "version": "1.0"}},
            }
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            cursor = params.get("cursor")
            if cursor is None:
                reply = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "add",
                                "description": "Add two integers.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                                    "required": ["a", "b"],
                                },
                            },
                            {
                                "name": "secret",
                                "description": "Should be filtered out.",
                                "inputSchema": {"type": "object", "properties": {}},
                            },
                        ],
                        "nextCursor": "page2",
                    },
                }
            else:
                reply = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "echo",
                                "description": "Echo payload with optional mode.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"text": {"type": "string"}, "mode": {"type": "string"}},
                                    "required": ["text"],
                                },
                            }
                        ]
                    },
                }
        elif method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "add":
                total = int(args["a"]) + int(args["b"])
                reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": str(total)}], "isError": False}}
            elif name == "echo":
                mode = args.get("mode", "text")
                text = str(args.get("text", ""))
                if mode == "sleep":
                    time.sleep(float(args.get("seconds", 0.5)))
                    reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "awake"}]}}
                elif mode == "is_error":
                    reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "tool failed badly"}], "isError": True}}
                elif mode == "rpc_error":
                    reply = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "boom rpc"}}
                elif mode == "resource":
                    reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "resource", "resource": {"uri": "mem://1", "text": text}}]}}
                elif mode == "resource_bin":
                    reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "resource", "resource": {"uri": "mem://bin", "blob": "AA=="}}]}}
                elif mode == "image":
                    reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "image", "mimeType": "image/png", "data": "AA=="}]}}
                elif mode == "structured":
                    reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [], "structuredContent": {"val": text}}}
                elif mode == "crash":
                    sys.stderr.write("fatal crash!\\n")
                    sys.stderr.flush()
                    sys.exit(2)
                else:
                    reply = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}
            else:
                reply = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"unknown tool {name}"}}
        else:
            reply = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"unknown method {method}"}}
        sys.stdout.write(json.dumps(reply) + "\\n")
        sys.stdout.flush()
    """
)


class MCPTests(unittest.TestCase):
    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            MCP.stdio("")
        with self.assertRaises(ValueError):
            MCP.http("   ")
        with self.assertRaises(ValueError):
            MCP.http("http://localhost:8000", timeout_s=0)
        with self.assertRaises(ValueError):
            MCP.http("http://localhost:8000", max_output_chars=0)
        with self.assertRaises(TypeError):
            MCP.http("http://localhost:8000", prefix=123)  # type: ignore[arg-type]
        with self.assertRaises(MCPError):
            with MCP.stdio("/nonexistent/binary/grad-mcp-test-xyz") as _:
                pass

    def test_stdio_lifecycle_pagination_filtering_formatting_and_concurrency(self) -> None:
        with MCP.stdio(
            sys.executable,
            ["-c", _STDIO_SERVER_CODE],
            prefix="m_",
            deny=["secret"],
            max_output_chars=40,
            timeout_s=5.0,
        ) as server:
            self.assertEqual(server.server_info["serverInfo"]["name"], "fixture-mcp")
            tools = server.list_tools()
            names = [t.name for t in tools]
            self.assertEqual(names, ["m_add", "m_echo"])
            schema = tools[0].to_openai_schema()
            self.assertEqual(schema["function"]["name"], "m_add")
            self.assertEqual(schema["function"]["parameters"]["required"], ["a", "b"])

            # Direct calls (raw and prefixed)
            self.assertEqual(server.call_tool("add", {"a": 19, "b": 23}), "42")
            self.assertEqual(server.call_tool("m_add", {"a": 1, "b": 2}), "3")
            self.assertEqual(tools[0](a=5, b=6), "11")

            # Denied tool cannot be called directly
            with self.assertRaises(MCPError):
                server.call_tool("secret", {})

            # Result formatting variants + truncation
            long_out = server.call_tool("echo", {"text": "Z" * 100})
            self.assertIn("truncated: 60 chars omitted", long_out)
            self.assertEqual(json.loads(server.call_tool("echo", {"text": "x", "mode": "is_error"})), {"error": "tool failed badly"})
            self.assertEqual(server.call_tool("echo", {"text": "res-txt", "mode": "resource"}), "res-txt")
            self.assertIn("mem://bin", server.call_tool("echo", {"text": "", "mode": "resource_bin"}))
            self.assertIn("image/png", server.call_tool("echo", {"text": "", "mode": "image"}))
            self.assertEqual(json.loads(server.call_tool("echo", {"text": "ok", "mode": "structured"})), {"val": "ok"})
            with self.assertRaises(MCPError) as ctx:
                server.call_tool("echo", {"text": "", "mode": "rpc_error"})
            self.assertIn("boom rpc", str(ctx.exception))

            # Concurrent thread-safe calls
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(server.call_tool, "add", {"a": i, "b": i * 2}) for i in range(12)]
                results = [f.result() for f in futs]
            self.assertEqual(results, [str(i * 3) for i in range(12)])

            proc = server._proc
            self.assertIsNotNone(proc)

        # Subprocess cleanly exited after context exit, and close() is idempotent
        assert proc is not None
        self.assertIsNotNone(proc.poll())
        server.close()
        with self.assertRaises(MCPError):
            server.list_tools()

    def test_stdio_allow_filter_timeout_and_crash(self) -> None:
        with MCP.stdio(
            sys.executable,
            ["-c", _STDIO_SERVER_CODE],
            allow=["echo"],
            timeout_s=0.15,
        ) as server:
            self.assertEqual([t.name for t in server.list_tools()], ["echo"])
            with self.assertRaises(MCPError):
                server.call_tool("add", {"a": 1, "b": 2})
            with self.assertRaises(MCPError) as tctx:
                server.call_tool("echo", {"text": "hi", "mode": "sleep", "seconds": 1.0})
            self.assertIn("timed out", str(tctx.exception))

        with MCP.stdio(sys.executable, ["-c", _STDIO_SERVER_CODE], timeout_s=5.0) as crashing:
            with self.assertRaises(MCPError) as cctx:
                crashing.call_tool("echo", {"text": "x", "mode": "crash"})
            self.assertIn("exited", str(cctx.exception))
            self.assertIn("fatal crash!", str(cctx.exception))

    def test_http_json_and_sse_transports_with_session_id(self) -> None:
        seen_headers: list[dict[str, str]] = []
        deleted_sessions: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append(dict(request.headers))
            if request.method == "DELETE":
                deleted_sessions.append(request.headers.get("mcp-session-id", ""))
                return httpx.Response(204)
            body = json.loads(request.content.decode("utf-8"))
            method = body.get("method")
            req_id = body.get("id")
            if method == "initialize":
                return httpx.Response(
                    200,
                    headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-123"},
                    json={"jsonrpc": "2.0", "id": req_id, "result": {"serverInfo": {"name": "http-mcp"}}},
                )
            if method == "notifications/initialized":
                return httpx.Response(202)
            if method == "tools/list":
                sse = (
                    ": keep-alive comment\n\n"
                    'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{}}\n\n'
                    f'event: message\ndata: {json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "ping", "description": "Ping.", "inputSchema": {"properties": {"host": {"type": "string"}}}}]}})}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=sse)
            if method == "tools/call":
                args = body["params"]["arguments"]
                if args.get("host") == "err":
                    return httpx.Response(
                        200,
                        headers={"Content-Type": "application/json"},
                        json={"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": "host unreachable"}},
                    )
                return httpx.Response(
                    200,
                    headers={"Content-Type": "application/json"},
                    json=[{"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": f"pong:{args['host']}"}]}}],
                )
            return httpx.Response(404, text="not found")

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            with MCP.http("http://mcp.local/mcp", headers={"X-Custom": "1"}, prefix="net_", client=http_client) as client:
                tools = client.as_tools()
                self.assertEqual([t.name for t in tools], ["net_ping"])
                self.assertEqual(tools[0].to_openai_schema()["function"]["parameters"]["type"], "object")
                self.assertEqual(client.call_tool("net_ping", {"host": "127.0.0.1"}), "pong:127.0.0.1")
                with self.assertRaises(MCPError) as ectx:
                    client.call_tool("ping", {"host": "err"})
                self.assertIn("host unreachable", str(ectx.exception))
            self.assertEqual(deleted_sessions, ["sess-123"])
            # Session header sent on subsequent calls
            self.assertTrue(any(h.get("mcp-session-id") == "sess-123" for h in seen_headers[1:]))
            self.assertTrue(all(h.get("x-custom") == "1" for h in seen_headers[:-1]))
        finally:
            http_client.close()

    def test_http_error_handling(self) -> None:
        def bad_status(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="service unavailable")

        with httpx.Client(transport=httpx.MockTransport(bad_status)) as hc:
            client = MCP.http("http://mcp.local/mcp", client=hc)
            with self.assertRaises(MCPError) as ctx:
                client.list_tools()
            self.assertIn("503", str(ctx.exception))

        def bad_sse(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text="data: {not-json}\n\n")

        with httpx.Client(transport=httpx.MockTransport(bad_sse)) as hc:
            client = MCP.http("http://mcp.local/mcp", client=hc)
            with self.assertRaises(MCPError):
                client.list_tools()

        def missing_id(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"Content-Type": "application/json"}, json={"jsonrpc": "2.0", "id": 999, "result": {}})

        with httpx.Client(transport=httpx.MockTransport(missing_id)) as hc:
            client = MCP.http("http://mcp.local/mcp", client=hc)
            with self.assertRaises(MCPError):
                client.list_tools()

        def timeout_handler(_req: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        with httpx.Client(transport=httpx.MockTransport(timeout_handler)) as hc:
            client = MCP.http("http://mcp.local/mcp", client=hc, timeout_s=1.0)
            with self.assertRaises(MCPError) as ctx:
                client.list_tools()
            self.assertIn("timed out", str(ctx.exception))

        # Connect error, invalid JSON, non-dict JSON root, bad tools/list payload, bad tools/call payload
        def conn_handler(_req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        with httpx.Client(transport=httpx.MockTransport(conn_handler)) as hc:
            with self.assertRaises(MCPError):
                MCP.http("http://mcp.local/mcp", client=hc).list_tools()

        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="not-json"))) as hc:
            with self.assertRaises(MCPError):
                MCP.http("http://mcp.local/mcp", client=hc).list_tools()

        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json="scalar"))) as hc:
            with self.assertRaises(MCPError):
                MCP.http("http://mcp.local/mcp", client=hc).list_tools()

        def bad_payloads(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            m, rid = body.get("method"), body.get("id")
            if m == "initialize":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {}})
            if m == "notifications/initialized":
                return httpx.Response(202)
            if m == "tools/list":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {"tools": "not-a-list"}})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": "not-a-dict"})

        with httpx.Client(transport=httpx.MockTransport(bad_payloads)) as hc:
            c = MCP.http("http://mcp.local/mcp", client=hc)
            with self.assertRaises(MCPError):
                c.list_tools()
            with self.assertRaises(MCPError):
                c.call_tool("anything", {})

        # Owned client close() is idempotent
        owned = MCP.http("http://mcp.local/mcp")
        owned.close()
        owned.close()

        # _format_mcp_result & _parse_sse_json_messages edge cases
        from grad.mcp import _format_mcp_result, _parse_sse_json_messages

        self.assertEqual(_format_mcp_result({"content": ["plain"]}, max_output_chars=100), "plain")
        self.assertEqual(_format_mcp_result({"content": "raw-str"}, max_output_chars=100), "raw-str")
        self.assertIn("MCP tool returned an error", _format_mcp_result({"isError": True}, max_output_chars=100))
        self.assertEqual(len(_parse_sse_json_messages('data: [{"id": 1}, {"id": 2}]\n\n')), 2)

    def test_tools_environment_mcp_end_to_end_rollout_and_error_containment(self) -> None:
        def local_mul(x: int, y: int) -> int:
            """Multiply two integers."""
            return x * y

        with (
            MCP.stdio(sys.executable, ["-c", _STDIO_SERVER_CODE], prefix="s1_", deny=["secret"]) as s1,
            MCP.stdio(sys.executable, ["-c", _STDIO_SERVER_CODE], prefix="s2_", allow=["add"]) as s2,
        ):
            # Invalid mcp= argument rejected cleanly
            with self.assertRaises(TypeError):
                ToolsEnvironment(mcp="not_mcp")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                ToolsEnvironment(mcp=["not_mcp"])  # type: ignore[list-item]

            # Duplicate tool name across two unprefixed servers raises clear ValueError mentioning prefix=
            with MCP.stdio(sys.executable, ["-c", _STDIO_SERVER_CODE], allow=["add"]) as dup1, MCP.stdio(
                sys.executable, ["-c", _STDIO_SERVER_CODE], allow=["add"]
            ) as dup2:
                with self.assertRaises(ValueError) as dctx:
                    ToolsEnvironment(mcp=[dup1, dup2])
                self.assertIn("prefix=", str(dctx.exception))

            env = ToolsEnvironment(
                [local_mul],
                mcp=[s1, s2],
                rubric=Rubric([Scorer("exact", fn=lambda t: "52" in t.text)]),
                tasks=[Task(id="t1", prompt="Compute 6*7 + 10.")],
                max_turns=5,
            )
            tool_names = [t["function"]["name"] for t in (env.tools() or [])]
            self.assertEqual(tool_names, ["local_mul", "s1_add", "s1_echo", "s2_add"])

            class _AgentPolicy:
                label = "mcp-agent@0"

                def info(self) -> dict[str, Any]:
                    return {"label": self.label, "trainer_id": "trn_mcp", "snapshot_seq": 1, "step": 0}

                def turn(self, req: TurnRequest) -> TurnResult:
                    prompt = [1, 2, 3] if req.tokens is None else [*req.tokens, 50]
                    step_n = sum(1 for m in req.messages if m["role"] == "assistant")
                    if step_n == 0:
                        msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "local_mul", "arguments": '{"x": 6, "y": 7}'}},
                                # Trigger an MCP tool-level isError in parallel — must be contained as a tool message!
                                {"id": "c2", "type": "function", "function": {"name": "s1_echo", "arguments": '{"text": "x", "mode": "is_error"}'}},
                            ],
                        }
                        tokens = [10, 11, 99]
                    elif step_n == 1:
                        prod = int(next(m["content"] for m in req.messages if m.get("tool_call_id") == "c1"))
                        msg = {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c3", "type": "function", "function": {"name": "s2_add", "arguments": json.dumps({"a": prod, "b": 10})}}
                            ],
                        }
                        tokens = [20, 21, 99]
                    else:
                        total = req.messages[-1]["content"]
                        msg = {"role": "assistant", "content": f"Final answer: {total}"}
                        tokens = [30, 31, 99]
                    return TurnResult(
                        message=msg,
                        text=str(msg["content"]),
                        prompt_tokens=prompt,
                        tokens=tokens,
                        logprobs=[-0.2] * len(tokens),
                    )

            groups = env.rollout_groups(_AgentPolicy(), group_size=2, max_tokens=64)
            traj = groups[0][0]
            self.assertEqual(traj.finish_reason, "done")
            self.assertEqual(traj.reward, 1.0)
            self.assertIn("52", traj.text)
            # Tool-level isError was contained as a tool message
            err_msg = next(m for m in traj.messages if m.get("tool_call_id") == "c2")
            self.assertIn("tool failed badly", err_msg["content"])
            # Exact single token segment ready for RL
            self.assertEqual(len(traj.segments), 1)
            datums = grad.Datum.from_trajectory(traj, advantage=1.0)
            self.assertEqual(len(datums), 1)

    def test_stdio_cleanup_on_failed_init_prefix_collision_and_server_requests(self) -> None:
        # 1. Hanging server during initialize inside `with` must clean up subprocess (no leak/zombie)
        hang_code = "import time; time.sleep(60)"
        client = MCP.stdio(sys.executable, ["-c", hang_code], timeout_s=0.15)
        with self.assertRaises(MCPError):
            with client:
                pass
        self.assertIsNone(client._proc)

        # 2. Prefix collision (prefix="fs_" with raw tool name "fs_read") + interleaved server request with id=1 & bool id
        tricky_server = """
import json, sys
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    rid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        # Emit an interleaved server-to-client request with same id and a bool id before the real response
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": "ping"}) + "\\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": True, "result": {"wrong": True}}) + "\\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"serverInfo": {"name": "tricky"}}}) + "\\n")
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"tools": [
            {"name": "fs_read", "description": "read", "inputSchema": {"type": "object", "properties": {"p": {"type": "string"}}}}
        ]}}) + "\\n")
    elif method == "tools/call":
        name = (msg.get("params") or {}).get("name")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"called:{name}"}]}}) + "\\n")
    sys.stdout.flush()
"""
        with MCP.stdio(sys.executable, ["-c", tricky_server], prefix="fs_", allow=["fs_read"]) as c:
            self.assertEqual(c.server_info.get("serverInfo"), {"name": "tricky"})
            tools = c.list_tools()
            self.assertEqual(len(tools), 1)
            self.assertEqual(tools[0].name, "fs_fs_read")
            self.assertEqual(tools[0].raw_name, "fs_read")
            # MCPTool.__call__ must NOT double-strip "fs_"
            self.assertEqual(tools[0](p="a.txt"), "called:fs_read")
            # Direct call_tool works with both prefixed and raw name
            self.assertEqual(c.call_tool("fs_fs_read", {"p": "a.txt"}), "called:fs_read")
            self.assertEqual(c.call_tool("fs_read", {"p": "a.txt"}), "called:fs_read")

    def test_http_rejects_non_2xx_and_ignores_server_requests_and_bool_ids(self) -> None:
        # 302 redirect -> MCPError with status 302
        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(302, text="redirect"))) as hc:
            with self.assertRaises(MCPError) as ctx:
                MCP.http("http://mcp.local/mcp", client=hc).list_tools()
            self.assertIn("302", str(ctx.exception))

        # SSE response containing interleaved server request with id=1 and bool id=True before real response
        def sse_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            if "id" not in body:
                return httpx.Response(202)
            rid = body["id"]
            if body["method"] == "initialize":
                sse = (
                    f'data: {json.dumps({"jsonrpc": "2.0", "id": rid, "method": "roots/list"})}\n\n'
                    f'data: {json.dumps({"jsonrpc": "2.0", "id": True, "result": {"wrong": 1}})}\n\n'
                    f'data: {json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"serverInfo": {"name": "sse-ok"}}})}\n\n'
                )
                return httpx.Response(200, headers={"Content-Type": "text/event-stream", "Mcp-Session-Id": "sid-1"}, text=sse)
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": {"tools": []}})

        with httpx.Client(transport=httpx.MockTransport(sse_handler)) as hc:
            with MCP.http("http://mcp.local/mcp", client=hc) as c:
                self.assertEqual(c.server_info.get("serverInfo"), {"name": "sse-ok"})
                self.assertEqual(c.list_tools(), [])

    def test_stdio_scrubs_sensitive_env_and_respects_explicit_env(self) -> None:
        import os
        from unittest import mock

        env_server = textwrap.dedent(
            """
            import json, os, sys
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                rid = msg.get("id")
                method = msg.get("method")
                if method == "initialize":
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"serverInfo": {"name": "env-test"}}}) + "\\n")
                elif method == "tools/call":
                    keys = ["GRADIATED_API_KEY", "GRAD_API_KEY", "AWS_SECRET_ACCESS_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "SAFE_TEST_VAR"]
                    seen = {k: os.environ.get(k) for k in keys}
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps(seen)}]}}) + "\\n")
                sys.stdout.flush()
            """
        )
        fake_env = {
            "GRADIATED_API_KEY": "dummy",
            "GRAD_API_KEY": "dummy",
            "AWS_SECRET_ACCESS_KEY": "dummy",
            "OPENAI_API_KEY": "dummy",
            "ANTHROPIC_API_KEY": "dummy",
            "HF_TOKEN": "dummy",
            "SAFE_TEST_VAR": "keep_me",
        }
        with mock.patch.dict(os.environ, fake_env):
            # Default env=None scrubs all sensitive vars but keeps safe ones
            with MCP.stdio(sys.executable, ["-c", env_server]) as c:
                seen = json.loads(c.call_tool("dump", {}))
                self.assertIsNone(seen["GRADIATED_API_KEY"])
                self.assertIsNone(seen["GRAD_API_KEY"])
                self.assertIsNone(seen["AWS_SECRET_ACCESS_KEY"])
                self.assertIsNone(seen["OPENAI_API_KEY"])
                self.assertIsNone(seen["ANTHROPIC_API_KEY"])
                self.assertIsNone(seen["HF_TOKEN"])
                self.assertEqual(seen["SAFE_TEST_VAR"], "keep_me")

            # Explicit caller env={"HF_TOKEN": "explicit_val"} is preserved
            with MCP.stdio(sys.executable, ["-c", env_server], env={"HF_TOKEN": "explicit_val"}) as c2:
                seen2 = json.loads(c2.call_tool("dump", {}))
                self.assertEqual(seen2["HF_TOKEN"], "explicit_val")
                self.assertIsNone(seen2["GRADIATED_API_KEY"])
                self.assertNotIn("explicit_val", repr(c2))

    def test_http_url_scheme_validation_and_response_size_caps(self) -> None:
        for bad_url in ("file:///etc/passwd", "ftp://example.com/mcp", "javascript:alert(1)", "http://"):
            with self.subTest(url=bad_url), self.assertRaises(ValueError):
                MCP.http(bad_url)
        with self.assertRaises(ValueError):
            MCP.http("https://mcp.example/v1", max_response_bytes=0)

        # Secret-safe repr never leaks headers
        hclient = MCP.http("https://mcp.example/v1", headers={"Authorization": "Bearer secret_mcp_tok"}, prefix="m_")
        self.assertNotIn("secret_mcp_tok", repr(hclient))
        self.assertIn("https://mcp.example/v1", repr(hclient))
        hclient.close()

        # Oversized HTTP response rejected with MCPError
        big_payload = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"data": "x" * 1024}})
        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=big_payload))) as hc:
            with self.assertRaises(MCPError) as ctx:
                MCP.http("http://mcp.local/mcp", client=hc, max_response_bytes=256).list_tools()
            self.assertIn("exceeded 256 bytes", str(ctx.exception))

        # Oversized stdio line rejected with MCPError
        big_stdio_server = textwrap.dedent(
            """
            import json, sys
            for raw in sys.stdin:
                msg = json.loads(raw)
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"big": "y" * 2048}}) + "\\n")
                sys.stdout.flush()
            """
        )
        with self.assertRaises(MCPError) as ctx2:
            with MCP.stdio(sys.executable, ["-c", big_stdio_server], max_response_bytes=256) as c:
                c.list_tools()
        self.assertIn("exceeded 256 bytes", str(ctx2.exception))


if __name__ == "__main__":
    unittest.main()
