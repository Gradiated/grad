"""Unit tests for Phase 9 Wave 1B Python SDK additions."""

from __future__ import annotations

import unittest
from typing import Any

from _fakes import FakeClock, FakeSender, json_reply

import grad
from grad import Datum, Grad, SamplingClient, StableReinforce, losses, validators
from grad.trainers import encode_tensor


def _client(routes: dict[str, Any]) -> tuple[Grad, FakeSender]:
    sender = FakeSender(routes)
    client = Grad(api_key="gk_test", base_url="https://api.test", _http_transport=sender, _clock=FakeClock())
    return client, sender


class P9PythonSDKTests(unittest.TestCase):
    def test_math_equivalence_and_ifeval_validators(self) -> None:
        me = validators.MathEquivalence()
        ie = validators.IFEval()
        self.assertEqual(me.to_wire_item(), {"name": "math_equivalence", "kind": "validator", "validator": "math_equivalence", "weight": 1.0})
        self.assertEqual(ie.to_wire_item("follow", 0.5), {"name": "follow", "kind": "validator", "validator": "ifeval", "weight": 0.5})
        self.assertIsInstance(validators.math_equivalence(), validators.MathEquivalence)
        self.assertIsInstance(validators.ifeval(), validators.IFEval)
        self.assertEqual(me("42", "42"), 1.0)
        self.assertEqual(me(r"\frac{1}{2}", "0.5"), 1.0)
        self.assertEqual(me("41", "42"), 0.0)
        self.assertEqual(ie("hello world", '{"instruction_id_list": ["keywords:existence"], "kwargs": [{"keywords": ["hello"]}]}'), 1.0)
        self.assertEqual(ie("hello world", '{"instruction_id_list": ["keywords:forbidden_words"], "kwargs": [{"forbidden_words": ["hello"]}]}'), 0.0)

    def test_json_fenced_validator(self) -> None:
        jf = validators.JSONFenced()
        self.assertEqual(jf.to_wire_item(), {"name": "valid_json_fenced", "kind": "validator", "validator": "json_fenced", "weight": 1.0})
        self.assertIsInstance(validators.json_fenced(), validators.JSONFenced)
        self.assertEqual(jf('{"a": 1}'), 1.0)
        self.assertEqual(jf('```json\n{"a": 1}\n```'), 1.0)
        self.assertEqual(jf('<think>plan</think>\n```json\n{"a": 1}\n```'), 1.0)
        self.assertEqual(jf('```json\n{"snippet": "```py\\nprint(1)\\n```"}\n```'), 1.0)
        self.assertEqual(jf('Here:\n```json\n{"a": 1}\n```'), 0.0)
        self.assertEqual(jf('```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```'), 0.0)
        self.assertEqual(jf('```python\n{"a": 1}\n```'), 0.0)
        self.assertEqual(jf('{"score": NaN}'), 0.0)
        self.assertEqual(jf("[" * 100_000), 0.0)
        is_json = validators.JSON()
        duplicate = '{"x":' + "[" * 127 + "0" + "]" * 127 + ',"x":0}'
        for bad in ("```json\n{} ```", '{"amount":1e309}', "9" * 400, duplicate, "\x1c{}", "<think>x</think>\x1c{}", r'"\ud800"', r'{"\ud800":0}', "NaN"):
            with self.subTest(bad=bad):
                self.assertEqual(jf(bad), 0.0)
                self.assertEqual(is_json(bad, None), 0.0)
        self.assertEqual(is_json("[" * 100_000, None), 0.0)
        self.assertEqual(is_json("{}\u00a0", None), 0.0)
        self.assertEqual(is_json("<think>x</think>\u00a0{}", None), 1.0)
        self.assertEqual(is_json(r'"\ud83d\ude00"', None), 1.0)
        self.assertEqual(jf("\u00a0<think>x</think>\n```json\n1e308\n  ```"), 1.0)
        # Nesting boundary matches serde_json's default 128 remaining_depth limit (127 ok, 128 rejected)
        self.assertEqual(jf("```json\n" + "[" * 127 + "0" + "]" * 127 + "\n```"), 1.0)
        self.assertEqual(jf("```json\n" + "[" * 128 + "0" + "]" * 128 + "\n```"), 0.0)
        self.assertEqual(jf("```json\n" + '{"a":' * 127 + "0" + "}" * 127 + "\n```"), 1.0)
        self.assertEqual(jf("```json\n" + '{"a":' * 128 + "0" + "}" * 128 + "\n```"), 0.0)

    def test_stable_reinforce_spec_and_wire(self) -> None:
        self.assertIs(StableReinforce, losses.StableReinforce)
        spec = StableReinforce()
        self.assertEqual(spec.to_dict(), {"kind": "stable_reinforce", "clip_low": 0.2, "clip_high": 0.28, "kl_coef": 0.0})
        custom = losses.StableReinforce(clip_low=0.15, clip_high=0.3, kl_coef=0.04, scale=0.5)
        self.assertEqual(custom.to_dict(), {"kind": "stable_reinforce", "clip_low": 0.15, "clip_high": 0.3, "kl_coef": 0.04, "scale": 0.5})

        for kwargs in (
            {"clip_low": -0.1},
            {"clip_high": 1.5},
            {"clip_low": True},
            {"kl_coef": -0.01},
            {"kl_coef": 11.0},
            {"kl_coef": False},
        ):
            with self.assertRaises(ValueError):
                StableReinforce(**kwargs)  # type: ignore[arg-type]

        tr_body = {
            "id": "trn_sr",
            "name": "sr",
            "model": "qwen/qwen3-8b",
            "mode": "train",
            "adapter": {"kind": "lora", "rank": 32, "alpha": 32},
            "status": "ready",
            "step": 0,
            "next_seq": 1,
            "pending_ops": 0,
            "closing": False,
            "max_cost_usd": 1.0,
            "reserved_cost_usd": 0.0,
            "price_per_million_tokens": 1.0,
            "idle_timeout_s": 300,
            "max_seq_len": 4096,
            "console_url": "https://console.test/trainers/trn_sr",
        }
        fb_op = {
            "id": "op_1",
            "seq": 1,
            "type": "forward_backward",
            "status": "done",
            "result": {
                "loss": -0.25,
                "loss_sum": -0.75,
                "weight_sum": 3.0,
                "metrics": {
                    "tokens": 4,
                    "trained_tokens": 3,
                    "token_accuracy": 0.8,
                    "entropy": 1.15,
                    "clip_fraction": 0.12,
                },
            },
        }
        client, sender = _client(
            {
                "POST /v1/trainers": json_reply(tr_body, 202),
                "POST /v1/trainers/trn_sr/forward_backward": json_reply(fb_op, 202),
                "POST /v1/trainers/trn_sr/close": json_reply({**tr_body, "status": "closed"}, 200),
            }
        )
        with client.trainers.create("qwen/qwen3-8b", max_cost_usd=1.0) as tr:
            self.assertEqual(tr.mode, "train")
            self.assertEqual(tr.console_url, "https://console.test/trainers/trn_sr")
            datum = Datum(tokens=[1, 2, 3, 4], weights=[0.0, 1.0, 1.0, 1.0], sampling_logprobs=[0.0, -1.0, -1.0, -1.0], advantages=[0.0, 0.5, 0.5, 0.5])
            out = tr.forward_backward([datum], loss=custom).result()
            self.assertAlmostEqual(out.metrics.entropy, 1.15)
            self.assertAlmostEqual(out.metrics.clip_fraction, 0.12)
        fb_req = next(s for s in sender.sent if s.path.endswith("/forward_backward")).json
        self.assertEqual(fb_req["loss"], {"type": "stable_reinforce", "clip_low": 0.15, "clip_high": 0.3, "kl_coef": 0.04, "scale": 0.5})
        self.assertEqual(fb_req["temperature"], 1.0)

    def test_sampling_client_open_sampler_and_mode(self) -> None:
        tr_body = {
            "id": "trn_smp",
            "name": "qwen3-32b-sampler",
            "model": "qwen/qwen3-32b",
            "mode": "sample",
            "adapter": {"kind": "lora", "rank": 32, "alpha": 32},
            "status": "ready",
            "step": 0,
            "next_seq": 1,
            "pending_ops": 0,
            "closing": False,
            "max_cost_usd": 2.0,
            "reserved_cost_usd": 0.0,
            "price_per_million_tokens": 1.0,
            "idle_timeout_s": 300,
            "max_seq_len": 4096,
            "usage": {"tokens": 10, "prompt_tokens": 4, "sampled_tokens": 6, "cost_usd": 1e-5},
            "console_url": "https://console.test/trainers/trn_smp",
        }
        tok_b64 = encode_tensor([1, 2, 3], "int32")
        lp_b64 = encode_tensor([0.0, -0.5, -0.4], "float32")
        client, sender = _client(
            {
                "POST /v1/trainers": json_reply(tr_body, 202),
                "GET /v1/trainers/trn_smp": json_reply(tr_body, 200),
                "POST /v1/trainers/trn_smp/sample": json_reply(
                    {
                        "id": "op_s1",
                        "seq": 1,
                        "type": "sample",
                        "status": "done",
                        "result": {"results": [{"prompt_tokens": tok_b64, "reset": False, "samples": [{"tokens": tok_b64, "logprobs": lp_b64, "text": "hi", "finish_reason": "stop"}]}]},
                    },
                    202,
                ),
                "POST /v1/trainers/trn_smp/forward": json_reply(
                    {"id": "op_f2", "seq": 2, "type": "forward", "status": "done", "result": {"logprobs": [lp_b64]}},
                    202,
                ),
                "POST /v1/trainers/trn_smp/render": json_reply(
                    {"id": "op_r3", "seq": 3, "type": "render", "status": "done", "result": {"data": [{"tokens": tok_b64, "weights": lp_b64, "truncated": False}]}},
                    202,
                ),
                "POST /v1/trainers/trn_smp/snapshot": json_reply(
                    {"id": "op_sn4", "seq": 4, "type": "snapshot", "status": "done", "result": {"snapshot": {"seq": 4, "step": 0, "status": "live"}}},
                    202,
                ),
                "GET /v1/trainers/trn_smp/snapshots": json_reply({"data": [{"seq": 4, "step": 0, "status": "live"}]}, 200),
                "DELETE /v1/trainers/trn_smp/snapshots/4": json_reply({"seq": 4, "step": 0, "status": "released"}, 200),
                "POST /v1/trainers/trn_smp/close": json_reply({**tr_body, "status": "closed"}, 200),
            }
        )

        with self.assertRaises(ValueError):
            client.open_sampler(max_cost_usd=1.0)
        with self.assertRaises(ValueError):
            client.open_sampler("qwen/qwen3-32b", checkpoint="ckpt_1", max_cost_usd=1.0)
        with self.assertRaises(ValueError):
            client.trainers.create("qwen/qwen3-8b", max_cost_usd=1.0, mode="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.trainers.resume("ckpt_1", max_cost_usd=1.0, mode="bad")  # type: ignore[arg-type]

        with client.open_sampler("qwen/qwen3-32b", max_cost_usd=2.0) as sampler:
            self.assertIsInstance(sampler, SamplingClient)
            self.assertEqual(sampler.id, "trn_smp")
            self.assertEqual(sampler.model, "qwen/qwen3-32b")
            self.assertEqual(sampler.mode, "sample")
            self.assertEqual(sampler.status, "ready")
            self.assertEqual(sampler.console_url, "https://console.test/trainers/trn_smp")
            self.assertEqual(sampler.raw["id"], "trn_smp")
            self.assertIn("SamplingClient(", repr(sampler))
            sampler.refresh()
            u = sampler.usage()
            self.assertEqual(u.prompt_tokens, 4)
            self.assertEqual(u.sampled_tokens, 6)
            sr = sampler.sample([1, 2, 3], max_tokens=4).result()
            self.assertEqual(sr.samples[0].text, "hi")
            fr = sampler.forward(Datum(tokens=[1, 2, 3])).result()
            self.assertEqual(len(fr.logprobs), 1)
            rr = sampler.render({"messages": [{"role": "user", "content": "hi"}]}).result()
            self.assertEqual(len(rr.data), 1)
            with sampler.snapshot() as snap:
                self.assertEqual(snap.step, 0)
                self.assertEqual(len(sampler.snapshots()), 1)

        create_req = sender.sent[0].json
        self.assertEqual(create_req["mode"], "sample")
        self.assertEqual(create_req["model"], "qwen/qwen3-32b")

        # Also test open_sampler from checkpoint and exception exit path
        client2, sender2 = _client(
            {
                "POST /v1/trainers": json_reply(tr_body, 202),
                "POST /v1/trainers/trn_smp/close": json_reply({**tr_body, "status": "closed"}, 200),
            }
        )
        with self.assertRaises(RuntimeError):
            with client2.open_sampler(checkpoint="ckpt_1", max_cost_usd=1.0) as s2:
                self.assertEqual(s2.mode, "sample")
                raise RuntimeError("abort")
        self.assertEqual(sender2.sent[0].json["from_checkpoint"], "ckpt_1")
        self.assertEqual(sender2.sent[0].json["mode"], "sample")
        self.assertEqual(sender2.sent[1].json, {"abort": True})

    def test_checkpoint_update_console_url_and_usage(self) -> None:
        ckpt_body = {
            "id": "ckpt_1",
            "run_id": "run_1",
            "step": 10,
            "expires_at": None,
            "metadata": {"stage": "kept"},
            "console_url": "https://console.test/artifacts?checkpoint=ckpt_1",
        }
        client, sender = _client(
            {
                "PATCH /v1/checkpoints/ckpt_1": [
                    json_reply(ckpt_body, 200),
                    json_reply({**ckpt_body, "expires_at": "2026-12-01T00:00:00Z"}, 200),
                ],
                "GET /v1/runs/run_1": json_reply({"id": "run_1", "name": "r", "status": "completed", "console_url": "https://console.test/runs/run_1"}),
                "GET /v1/evals/ev_1": json_reply({"id": "ev_1", "name": "e", "status": "completed", "console_url": "https://console.test/evals/ev_1"}),
                "GET /v1/usage": json_reply(
                    {
                        "data": [
                            {
                                "id": "u_1",
                                "kind": "trainer",
                                "ref_id": "trn_1",
                                "tokens": 18,
                                "prompt_tokens": 8,
                                "sampled_tokens": 10,
                                "cost_usd": 0.001,
                            }
                        ],
                        "next_cursor": None,
                    }
                ),
                "GET /v1/usage/summary": json_reply(
                    {
                        "from": "2026-11-01T00:00:00Z",
                        "to": "2026-12-01T00:00:00Z",
                        "cost_usd": 0.001,
                        "tokens": 18,
                        "sampled_tokens": 10,
                        "records": 1,
                        "by_kind": [],
                        "top_runs": [],
                        "top_evals": [],
                    }
                ),
            }
        )
        with self.assertRaises(ValueError):
            client.checkpoints.update("ckpt_1")

        updated = client.checkpoints.update("ckpt_1", ttl_s=None, metadata={"stage": "kept"})
        self.assertIsNone(updated.expires_at)
        self.assertEqual(updated.metadata, {"stage": "kept"})
        self.assertEqual(updated.console_url, "https://console.test/artifacts?checkpoint=ckpt_1")
        self.assertEqual(sender.sent[0].json, {"ttl_s": None, "metadata": {"stage": "kept"}})

        updated.update(ttl_s=3600)
        self.assertEqual(updated.expires_at, "2026-12-01T00:00:00Z")
        self.assertEqual(sender.sent[1].json, {"ttl_s": 3600})

        self.assertEqual(client.runs.get("run_1").console_url, "https://console.test/runs/run_1")
        self.assertEqual(client.evals.get("ev_1").console_url, "https://console.test/evals/ev_1")

        records = client.usage.list().to_list()
        self.assertEqual(records[0].prompt_tokens, 8)
        self.assertEqual(records[0].sampled_tokens, 10)
        summary = client.usage.summary()
        self.assertEqual(summary.sampled_tokens, 10)


if __name__ == "__main__":
    unittest.main()
