"""Sampler protocol, HFSampler parity, VLLMSampler socketpair bridge, and _vllm_worker tests."""

from __future__ import annotations

import json
import os
import select
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import types
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from helpers import TorchCase
from test_engine import ADAPTER, QWEN_ID, RECORDS, engine

_FAKE_WORKER_CODE = r"""
import argparse, json, os, select, socket, struct, sys, time

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(n - len(buf))
        if not c:
            raise EOFError()
        buf.extend(c)
    return bytes(buf)

def recv_msg(sock):
    (n,) = struct.unpack("!I", recv_exact(sock, 4))
    return json.loads(recv_exact(sock, n).decode("utf-8"))

def send_msg(sock, obj):
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)

p = argparse.ArgumentParser()
p.add_argument("--ipc-fd", type=int, required=True)
args = p.parse_args()
sock = socket.socket(fileno=args.ipc_fd)

log_path = os.environ.get("FAKE_VLLM_LOG")
mode = os.environ.get("FAKE_VLLM_MODE", "normal")

def record(event):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

record({
    "event": "boot",
    "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    "v1_mp": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"),
    "no_usage": os.environ.get("VLLM_NO_USAGE_STATS"),
    "dnt": os.environ.get("DO_NOT_TRACK"),
})

while True:
    try:
        msg = recv_msg(sock)
    except EOFError:
        break
    cmd = msg.get("cmd")
    record({"event": "cmd", "msg": msg})
    if cmd == "abort":
        continue
    if cmd == "init":
        warm = msg["gpu_memory_utilization"] < 0.9
        if mode == "solo_oom_warm_short" and warm:
            send_msg(sock, {"ok": True, "max_model_len": 900})
            continue
        if mode == "warm_large_oom" and warm and msg["max_model_len"] > 900:
            send_msg(sock, {"ok": False, "error": "larger warm cache unavailable"})
            break
        if not warm and msg["max_model_len"] > 1400:
            if mode == "grow_oom":
                send_msg(sock, {"ok": False, "error": "growth unavailable"})
                break
            if mode == "grow_kv":
                send_msg(sock, {"ok": False, "code": "kv_capacity", "retry_max_model_len": 1100})
                break
            if mode == "grow_short":
                send_msg(sock, {"ok": True, "max_model_len": 1100})
                continue
        solo_sizes = {"solo_short": 512, "solo_medium": 1400, "solo_shrink": 1100, "solo_1000": 1000}
        if mode in solo_sizes and not warm:
            send_msg(sock, {"ok": True, "max_model_len": solo_sizes[mode]})
            continue
        if mode in ("solo_oom_shrink", "warm_shrink") and warm and msg["max_model_len"] > 900:
            send_msg(sock, {"ok": False, "code": "kv_capacity", "retry_max_model_len": 900})
            break
        if mode == "fail_init" or (mode == "warm_oom" and warm) or (mode.startswith("solo_oom") and not warm):
            send_msg(sock, {"ok": False, "error": "injected init failure"})
            break
        if mode == "warm_first" and warm and msg["max_model_len"] > 1024:
            send_msg(sock, {"ok": False, "code": "kv_capacity", "retry_max_model_len": 1024})
            break
        if mode == "warm_short" and warm:
            send_msg(sock, {"ok": True, "max_model_len": 2})
            continue
        send_msg(sock, {"ok": True})
    elif cmd == "sample":
        req_seq = msg.get("req_seq", 0)
        if mode == "crash_on_sample":
            os._exit(2)
        if mode == "error_on_sample":
            send_msg(sock, {"ok": False, "error": "injected sample error", "req_seq": req_seq})
            continue
        if mode == "bad_logprob_len":
            send_msg(sock, {
                "ok": True,
                "req_seq": req_seq,
                "results": [[{"tokens": [10, 11], "logprobs": [-0.5], "finish_reason": "length"}]],
            })
            continue
        if mode == "slow_abortable":
            aborted = False
            for _ in range(80):
                r, _, _ = select.select([sock], [], [], 0.01)
                if r:
                    m2 = recv_msg(sock)
                    record({"event": "inner_cmd", "msg": m2})
                    if m2.get("cmd") == "abort":
                        aborted = True
                        break
            if aborted:
                send_msg(sock, {"ok": False, "aborted": True, "req_seq": req_seq})
                mode = "normal"
                continue
        results = []
        prompt_lps = []
        any_prompt_lp = any(bool(it.get("prompt_logprobs", False)) for it in msg["items"])
        for item in msg["items"]:
            n = int(item["num_samples"])
            mt = int(item["max_tokens"])
            stop_ids = list(item.get("stop_ids") or [])
            stop_strings = list(item.get("stop_strings") or [])
            seed = int(item["seed"] or 0)
            req_top_lp = int(item.get("top_logprobs") or 0)
            want_plp = bool(item.get("prompt_logprobs", False))
            prompt_toks = list(item.get("prompt_tokens") or [])
            prompt_lps.append([0.0] + [-0.1 * (i + 1) for i in range(len(prompt_toks) - 1)] if want_plp else None)
            group = []
            for k in range(n):
                if stop_ids and mt >= 2:
                    toks = [10 + (seed % 7) + k, stop_ids[0]]
                    fr = "stop"
                elif stop_strings and mt >= 2:
                    toks = [10 + k, 11 + k]
                    fr = "stop"
                else:
                    toks = [20 + ((seed + k + t) % 13) for t in range(mt)]
                    fr = "length"
                entry = {
                    "tokens": toks,
                    "logprobs": [-0.25 - 0.01 * t for t in range(len(toks))],
                    "finish_reason": fr,
                }
                if req_top_lp > 0:
                    entry["top_logprobs"] = [
                        [{"token_id": tok + j, "logprob": -0.25 - 0.1 * j} for j in range(req_top_lp)]
                        for tok in toks
                    ]
                group.append(entry)
            results.append(group)
        reply = {"ok": True, "req_seq": req_seq, "results": results}
        if any_prompt_lp:
            reply["prompt_logprobs"] = prompt_lps
        send_msg(sock, reply)
    elif cmd in ("sleep", "wake_up", "remove_lora"):
        send_msg(sock, {"ok": True})
    elif cmd == "shutdown":
        if mode == "hang_shutdown":
            time.sleep(30)
        send_msg(sock, {"ok": True})
        break
    else:
        send_msg(sock, {"ok": False, "error": f"unknown {cmd}"})
sock.close()
"""


def _write_fake_worker(root: Path) -> Path:
    script = root / "fake_vllm_worker.py"
    script.write_text(_FAKE_WORKER_CODE)
    return script


def _read_events(log_file: Path) -> list[dict[str, Any]]:
    if not log_file.is_file():
        return []
    return [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]


class HFSamplerParityTests(TorchCase):
    def test_hf_sampler_handles_max_tokens_zero_empty_items_and_weights_version(self) -> None:
        from grad_trainer.engine import AdamW, OpAborted
        from grad_trainer.losses import CrossEntropy
        from grad_trainer.sampler import HFSampler, SampleItem

        eng = engine()
        self.assertIsInstance(eng._sampler, HFSampler)
        self.assertEqual(eng._weights_version, 0)

        # Skipped optim_step does not bump _weights_version; real optim_step does.
        self.assertIsNone(eng.optim_step(AdamW(lr=1e-2)))
        self.assertEqual(eng._weights_version, 0)
        datums = [eng.render(r["messages"])[0] for r in RECORDS[:2]]
        eng.forward_backward(datums, CrossEntropy())
        eng.optim_step(AdamW(lr=1e-2))
        self.assertEqual(eng._weights_version, 1)

        # load_state bumps _weights_version.
        state_dir = self.tmpdir() / "state"
        eng.save_state(state_dir, last_applied_seq=1)
        eng.load_state(state_dir)
        self.assertEqual(eng._weights_version, 2)

        # Empty items & max_tokens == 0.
        self.assertEqual(eng.sample_many([], weights="current"), [])
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
        zero_out = eng.sample([prompt], num_samples=2, max_tokens=0, temperature=1.0, top_p=1.0)
        self.assertEqual(
            zero_out,
            [[{"tokens": [], "text": "", "logprobs": [], "finish_reason": "length"}] * 2],
        )
        with self.assertRaises(OpAborted):
            eng.sample([prompt], num_samples=1, max_tokens=0, temperature=1.0, top_p=1.0, abort=lambda: True)

        # Heterogeneous sample_many preserves original prompt order.
        items = [
            SampleItem(prompt, 1, 3, 0.0, 1.0, [], [], 1),
            SampleItem(prompt, 2, 0, 0.0, 1.0, [], [], 2),
            SampleItem(prompt, 1, 5, 0.0, 1.0, [], [], 3),
        ]
        many = eng.sample_many(items, weights="current")
        self.assertEqual([len(g) for g in many], [1, 2, 1])
        self.assertEqual(len(many[0][0]["tokens"]), 3)
        self.assertEqual(many[1][0]["tokens"], [])
        self.assertEqual(len(many[2][0]["tokens"]), 5)
        eng.close()

    def test_hf_top_k_top_logprobs_and_prompt_logprobs(self) -> None:
        import math

        import numpy as np

        from grad_trainer.errors import RecipeDataError
        from grad_trainer.losses import Datum
        from grad_trainer.session import Session, decode, encode

        eng = engine()
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hello"}])

        # top_k=1 concentrates 100% of probability mass on the argmax token (logprob == 0.0)
        greedy = eng.sample([prompt], num_samples=1, max_tokens=4, temperature=0.0, top_p=1.0, stop=[])
        top1 = eng.sample([prompt], num_samples=1, max_tokens=4, temperature=1.0, top_p=1.0, top_k=1, top_logprobs=3, stop=[], seed=7)
        self.assertEqual(top1[0][0]["tokens"], greedy[0][0]["tokens"])
        for lp in top1[0][0]["logprobs"]:
            self.assertAlmostEqual(lp, 0.0, places=5)
        # Only finite entries are kept when top_k < top_logprobs (top_k=1 -> 1 finite token)
        for step_top in top1[0][0]["top_logprobs"]:
            self.assertEqual(len(step_top), 1)
            self.assertAlmostEqual(step_top[0]["logprob"], 0.0, places=5)

        # top_k=4 + top_logprobs=4 -> probabilities sum to ~1.0, sorted descending, sampled token in top 4
        top4 = eng.sample([prompt], num_samples=1, max_tokens=3, temperature=1.0, top_p=1.0, top_k=4, top_logprobs=4, stop=[], seed=11)
        s4 = top4[0][0]
        self.assertEqual(len(s4["top_logprobs"]), len(s4["tokens"]))
        for tok, lp, candidates in zip(s4["tokens"], s4["logprobs"], s4["top_logprobs"]):
            self.assertEqual(len(candidates), 4)
            lps = [c["logprob"] for c in candidates]
            self.assertEqual(lps, sorted(lps, reverse=True))
            self.assertAlmostEqual(sum(math.exp(x) for x in lps), 1.0, places=4)
            by_id = {c["token_id"]: c["logprob"] for c in candidates}
            self.assertIn(tok, by_id)
            self.assertAlmostEqual(by_id[tok], lp, places=5)

        # prompt_logprobs matches engine.forward() at the requested temperature (index 0 = 0.0)
        for temp in (0.5, 0.7, 0.8, 1.0):
            fwd_t, _ = eng.forward([Datum(tokens=np.asarray(prompt, dtype=np.int64))], temperature=temp)
            plp_t = eng.sample(
                [prompt], num_samples=1, max_tokens=2, temperature=temp, top_p=0.9, prompt_logprobs=True, stop=[], seed=3
            )
            self.assertEqual(plp_t[0][0]["prompt_logprobs"][0], 0.0)
            np.testing.assert_allclose(plp_t[0][0]["prompt_logprobs"], fwd_t[0], atol=1e-5, rtol=1e-5)
        # Greedy (temperature=0.0) reports plain T=1.0 prompt_logprobs
        fwd_lps, _ = eng.forward([Datum(tokens=np.asarray(prompt, dtype=np.int64))], temperature=1.0)
        greedy_plp = eng.sample(
            [prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, prompt_logprobs=True, stop=[]
        )
        np.testing.assert_allclose(greedy_plp[0][0]["prompt_logprobs"], fwd_lps[0], atol=1e-5, rtol=1e-5)
        # Verify T=0.5 actually differs from T=1.0 (non-trivial temperature scaling)
        fwd_05, _ = eng.forward([Datum(tokens=np.asarray(prompt, dtype=np.int64))], temperature=0.5)
        self.assertGreater(float(np.max(np.abs(fwd_05[0] - fwd_lps[0]))), 1e-3)

        # max_tokens == 0 also returns temperature-scaled prompt_logprobs and empty top_logprobs
        zero_plp = eng.sample([prompt], num_samples=1, max_tokens=0, temperature=0.5, top_p=1.0, top_logprobs=3, prompt_logprobs=True)
        self.assertEqual(zero_plp[0][0]["top_logprobs"], [])
        np.testing.assert_allclose(zero_plp[0][0]["prompt_logprobs"], fwd_05[0], atol=1e-5, rtol=1e-5)

        # Session wire roundtrip (including base64 temperature-scaled prompt_logprobs and top_logprobs)
        session = Session(eng)
        outcome = session.sample(
            {
                "prompts": [{"tokens": encode(prompt, "int32")}],
                "max_tokens": 3,
                "temperature": 0.7,
                "top_p": 1.0,
                "top_k": 5,
                "top_logprobs": 3,
                "prompt_logprobs": True,
                "stop": [],
                "seed": 19,
            }
        )
        fwd_07, _ = eng.forward([Datum(tokens=np.asarray(prompt, dtype=np.int64))], temperature=0.7)
        wire_res = outcome.result["results"][0]
        self.assertIn("prompt_logprobs", wire_res)
        np.testing.assert_allclose(decode(wire_res["prompt_logprobs"]), fwd_07[0], atol=1e-5, rtol=1e-5)
        self.assertEqual(len(wire_res["samples"][0]["top_logprobs"]), 3)
        self.assertEqual(len(wire_res["samples"][0]["top_logprobs"][0]), 3)

        # Validation bounds
        for bad in ({"top_k": 0}, {"top_k": 1001}, {"top_k": True}, {"top_logprobs": -1}, {"top_logprobs": 21}, {"top_logprobs": True}):
            with self.assertRaises(RecipeDataError):
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, **bad)  # type: ignore[arg-type]
        eng.close()


class AutoSelectionAndMemoryPolicyTests(TorchCase):
    def test_available_host_ram_respects_cgroup_v2_v1_and_meminfo(self) -> None:
        from grad_trainer.sampler import _available_host_ram_bytes

        # cgroup v2 finite limit smaller than MemAvailable
        cg = self.tmpdir() / "cg2"
        cg.mkdir()
        (cg / "memory.max").write_text(str(32 * 1024**3))
        (cg / "memory.current").write_text(str(12 * 1024**3))
        meminfo = self.tmpdir() / "meminfo"
        meminfo.write_text("MemTotal:       262144000 kB\nMemAvailable:   200000000 kB\n")
        self.assertEqual(_available_host_ram_bytes(cgroup_root=cg, meminfo_path=meminfo), 20 * 1024**3)

        # cgroup v2 "max" falls back to MemAvailable
        (cg / "memory.max").write_text("max\n")
        self.assertEqual(_available_host_ram_bytes(cgroup_root=cg, meminfo_path=meminfo), 200_000_000 * 1024)

        # cgroup v1 finite limit
        cg1 = self.tmpdir() / "cg1"
        (cg1 / "memory").mkdir(parents=True)
        (cg1 / "memory" / "memory.limit_in_bytes").write_text(str(16 * 1024**3))
        (cg1 / "memory" / "memory.usage_in_bytes").write_text(str(6 * 1024**3))
        self.assertEqual(_available_host_ram_bytes(cgroup_root=cg1, meminfo_path=meminfo), 10 * 1024**3)

        # Missing both returns None
        missing = self.tmpdir() / "does-not-exist"
        self.assertIsNone(_available_host_ram_bytes(cgroup_root=missing, meminfo_path=missing / "meminfo"))

    def test_vllm_importable_checks_current_and_external_python(self) -> None:
        from grad_trainer.sampler import _vllm_importable

        # Current Python without vllm installed (or mocked spec)
        with mock.patch("importlib.util.find_spec", return_value=object()):
            self.assertTrue(_vllm_importable(sys.executable))
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(_vllm_importable(sys.executable))

        # Non-existent interpreter
        self.assertFalse(_vllm_importable(str(self.tmpdir() / "no-such-python")))

        # External executable returning 0 vs 1
        ok_bin = self.tmpdir() / "fake-py-ok"
        ok_bin.write_text("#!/bin/sh\nexit 0\n")
        ok_bin.chmod(ok_bin.stat().st_mode | stat.S_IXUSR)
        bad_bin = self.tmpdir() / "fake-py-bad"
        bad_bin.write_text("#!/bin/sh\nexit 1\n")
        bad_bin.chmod(bad_bin.stat().st_mode | stat.S_IXUSR)
        self.assertTrue(_vllm_importable(str(ok_bin)))
        self.assertFalse(_vllm_importable(str(bad_bin)))

    def test_select_memory_mode_matrix_matches_design_policy(self) -> None:
        from grad_trainer.sampler import _GiB, _select_memory_mode

        # 1.7B on 80 GiB H100 -> coresident
        mode, util, _ = _select_memory_mode(
            total_vram=80 * _GiB, free_vram=76 * _GiB, base_bytes=int(3.4 * _GiB), kv_per_tok=114_688, avail_host_ram=60 * _GiB
        )
        self.assertEqual(mode, "coresident")
        self.assertLessEqual(util, 0.45)

        # 1.7B on 24 GiB GPU -> sleep-swap
        mode, util, _ = _select_memory_mode(
            total_vram=24 * _GiB, free_vram=20 * _GiB, base_bytes=int(3.4 * _GiB), kv_per_tok=114_688, avail_host_ram=30 * _GiB
        )
        self.assertEqual(mode, "sleep")
        self.assertLessEqual(util, 0.55)

        # 14B on 80 GiB with 64 GiB RAM -> sleep-swap
        mode, util, _ = _select_memory_mode(
            total_vram=80 * _GiB, free_vram=50 * _GiB, base_bytes=int(29.5 * _GiB), kv_per_tok=163_840, avail_host_ram=55 * _GiB
        )
        self.assertEqual(mode, "sleep")
        self.assertLessEqual(util, 0.55)

        # 14B on 80 GiB with 32 GiB pod cgroup RAM -> fallback (low RAM)
        mode, _, reason = _select_memory_mode(
            total_vram=80 * _GiB, free_vram=50 * _GiB, base_bytes=int(29.5 * _GiB), kv_per_tok=163_840, avail_host_ram=25 * _GiB
        )
        self.assertIsNone(mode)
        self.assertIn("RAM", reason)

        # 32B on 80 GiB -> fallback (low VRAM)
        mode, _, reason = _select_memory_mode(
            total_vram=80 * _GiB, free_vram=15 * _GiB, base_bytes=64 * _GiB, kv_per_tok=262_144, avail_host_ram=200 * _GiB
        )
        self.assertIsNone(mode)
        self.assertIn("VRAM", reason)

        # sample_only=True gives higher VRAM utilization headroom (up to 0.75 vs 0.45)
        mode, util, _ = _select_memory_mode(
            total_vram=80 * _GiB,
            free_vram=76 * _GiB,
            base_bytes=int(3.4 * _GiB),
            kv_per_tok=114_688,
            avail_host_ram=60 * _GiB,
            sample_only=True,
        )
        self.assertEqual(mode, "coresident")
        self.assertGreater(util, 0.45)
        self.assertLessEqual(util, 0.75)

    def test_make_sampler_selection_and_fallback_matrix(self) -> None:
        import torch

        from grad_trainer.errors import RecipeConfigError
        from grad_trainer.sampler import HFSampler, VLLMSampler, _GiB, make_sampler

        eng = engine()
        orig_batch = eng.sample_batch_tokens

        # Invalid GRAD_SAMPLER
        with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "bogus"}):
            with self.assertRaises(RecipeConfigError):
                make_sampler(eng)

        # Forced hf
        with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "hf"}):
            self.assertIsInstance(make_sampler(eng), HFSampler)

        # CPU in auto vs vllm
        with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "auto"}):
            self.assertIsInstance(make_sampler(eng), HFSampler)
        with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "vllm"}):
            with self.assertRaisesRegex(RecipeConfigError, "not CUDA"):
                make_sampler(eng)

        # Pretend CUDA device for remaining checks
        eng.device = torch.device("cuda", 0)
        try:
            # Missing vllm -> warn + HF in auto; RecipeConfigError in vllm
            with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "auto"}), mock.patch(
                "grad_trainer.sampler._vllm_importable", return_value=False
            ), mock.patch("grad_trainer.sampler.logs.log") as mock_log:
                self.assertIsInstance(make_sampler(eng), HFSampler)
                self.assertTrue(mock_log.called)
            with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "vllm"}), mock.patch(
                "grad_trainer.sampler._vllm_importable", return_value=False
            ):
                with self.assertRaisesRegex(RecipeConfigError, "not importable"):
                    make_sampler(eng)

            # Unsupported architecture -> fallback; GRAD_VLLM_ALLOW_ARCHS overrides
            orig_archs = eng.lm.config.architectures
            eng.lm.config.architectures = ["Gemma4ForConditionalGeneration"]
            try:
                with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "auto"}), mock.patch(
                    "grad_trainer.sampler._vllm_importable", return_value=True
                ), mock.patch("grad_trainer.sampler.logs.log"):
                    self.assertIsInstance(make_sampler(eng), HFSampler)
                with mock.patch.dict(
                    os.environ, {"GRAD_SAMPLER": "auto", "GRAD_VLLM_ALLOW_ARCHS": "Gemma4ForConditionalGeneration"}
                ), mock.patch("grad_trainer.sampler._vllm_importable", return_value=True), mock.patch(
                    "grad_trainer.sampler._cuda_memory_bytes", return_value=(80 * _GiB, 76 * _GiB)
                ), mock.patch("grad_trainer.sampler._available_host_ram_bytes", return_value=64 * _GiB):
                    s = make_sampler(eng)
                    self.assertIsInstance(s, VLLMSampler)
                    assert isinstance(s, VLLMSampler)
                    self.assertEqual(s.memory_mode, "coresident")
                    self.assertEqual(eng.sample_batch_tokens, 256 * 1024)
            finally:
                eng.lm.config.architectures = orig_archs
                eng.sample_batch_tokens = orig_batch

            # Low cgroup RAM in sleep mode -> fallback
            with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "auto"}), mock.patch(
                "grad_trainer.sampler._vllm_importable", return_value=True
            ), mock.patch("grad_trainer.sampler._cuda_memory_bytes", return_value=(24 * _GiB, 20 * _GiB)), mock.patch(
                "grad_trainer.sampler._estimate_base_bytes", return_value=int(3.4 * _GiB)
            ), mock.patch("grad_trainer.sampler._available_host_ram_bytes", return_value=4 * _GiB), mock.patch(
                "grad_trainer.sampler.logs.log"
            ) as mock_log:
                self.assertIsInstance(make_sampler(eng), HFSampler)
                self.assertIn("RAM", str(mock_log.call_args))

            # CUDA memory query error -> fallback
            with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "auto"}), mock.patch(
                "grad_trainer.sampler._vllm_importable", return_value=True
            ), mock.patch("grad_trainer.sampler._cuda_memory_bytes", side_effect=RuntimeError("no driver")), mock.patch(
                "grad_trainer.sampler.logs.log"
            ):
                self.assertIsInstance(make_sampler(eng), HFSampler)
        finally:
            eng.device = torch.device("cpu")
            eng.sample_batch_tokens = orig_batch


class VLLMSamplerFakeWorkerTests(TorchCase):
    def _attach_fake_vllm(
        self,
        eng: Any,
        *,
        memory_mode: str = "coresident",
        strict: bool = False,
        total_vram: int = 80 * 1024**3,
        shm_dir: Path | None = None,
    ) -> tuple[Any, Path]:
        from grad_trainer.sampler import VLLMSampler

        root = self.tmpdir()
        worker_script = _write_fake_worker(root)
        log_file = root / "worker.jsonl"
        sampler = VLLMSampler(
            eng,
            python_bin=sys.executable,
            memory_mode=memory_mode,
            gpu_memory_utilization=0.45,
            total_vram=total_vram,
            strict=strict,
            worker_script=worker_script,
            shm_dir=shm_dir if shm_dir is not None else root / "shm",
        )
        if shm_dir is None:
            (root / "shm").mkdir(exist_ok=True)
        eng._sampler = sampler
        self.addCleanup(eng.close)
        return sampler, log_file

    def test_lazy_init_never_spawns_on_train_forward_or_close(self) -> None:
        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy

        eng = engine()
        sampler, log_file = self._attach_fake_vllm(eng, memory_mode="sleep")
        datums = [eng.render(r["messages"])[0] for r in RECORDS[:2]]
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file)}):
            eng.forward_backward(datums, CrossEntropy())
            eng.optim_step(AdamW(lr=1e-2))
            eng.forward(datums)
            eng.close()
        self.assertIsNone(sampler._proc)
        self.assertEqual(_read_events(log_file), [])

    def test_auto_init_failure_falls_back_to_hf_and_strict_raises(self) -> None:
        from grad_trainer.errors import RecipeConfigError
        from grad_trainer.sampler import HFSampler

        eng = engine()
        orig_batch = eng.sample_batch_tokens
        sampler, log_file = self._attach_fake_vllm(eng, strict=False)
        self.assertEqual(eng.sample_batch_tokens, 256 * 1024)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hello"}])
        with mock.patch.dict(
            os.environ, {"FAKE_VLLM_LOG": str(log_file), "FAKE_VLLM_MODE": "fail_init"}
        ), mock.patch("grad_trainer.sampler.logs.log") as mock_log:
            out = eng.sample([prompt], num_samples=1, max_tokens=3, temperature=0.0, top_p=1.0, stop=[])
        self.assertEqual(len(out[0][0]["tokens"]), 3)
        self.assertIsInstance(sampler._fallback, HFSampler)
        self.assertEqual(eng.sample_batch_tokens, orig_batch)
        self.assertTrue(mock_log.called)
        # Subsequent drop_snapshots / on_train_start delegate cleanly to fallback
        eng.drop_snapshots([])
        sampler.on_train_start()

        # Strict mode (GRAD_SAMPLER=vllm) raises RecipeConfigError
        eng2 = engine()
        _, log_file2 = self._attach_fake_vllm(eng2, strict=True)
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file2), "FAKE_VLLM_MODE": "fail_init"}):
            with self.assertRaisesRegex(RecipeConfigError, "injected init failure"):
                eng2.sample([prompt], num_samples=1, max_tokens=3, temperature=0.0, top_p=1.0, stop=[])

    def test_sampling_stops_max_tokens_zero_env_isolation_and_seed_rng(self) -> None:
        import torch

        from grad_trainer.engine import SnapshotReleased
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.sampler import SampleItem

        eng = engine()
        sampler, log_file = self._attach_fake_vllm(eng)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])

        # max_tokens=0 short-circuits locally without spawning worker, still validates weights
        with self.assertRaises(SnapshotReleased):
            eng.sample([prompt], num_samples=1, max_tokens=0, temperature=1.0, top_p=1.0, weights="snapshot:99")
        with self.assertRaises(RecipeDataError):
            eng.sample([prompt], num_samples=1, max_tokens=0, temperature=1.0, top_p=1.0, weights="invalid")
        out0 = eng.sample([prompt], num_samples=2, max_tokens=0, temperature=1.0, top_p=1.0)
        self.assertEqual(out0, [[{"tokens": [], "text": "", "logprobs": [], "finish_reason": "length"}] * 2])
        self.assertIsNone(sampler._proc)

        # Spawn with PYTORCH_CUDA_ALLOC_CONF set in parent env; verify child unsets it
        with mock.patch.dict(
            os.environ,
            {"FAKE_VLLM_LOG": str(log_file), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        ):
            # Explicit seed must not touch trainer RNG
            rng_before = torch.get_rng_state().clone()
            res_default_stop = eng.sample([prompt], num_samples=2, max_tokens=4, temperature=0.7, top_p=0.9, seed=17)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
            self.assertEqual(len(res_default_stop[0]), 2)
            for s in res_default_stop[0]:
                self.assertEqual(s["finish_reason"], "stop")
                self.assertEqual(s["text"], eng.tokenizer.decode(s["tokens"], skip_special_tokens=True))
                self.assertEqual(len(s["tokens"]), len(s["logprobs"]))

            # stop=[] disables stops; stop=["END", 42] forwards both
            res_no_stop = eng.sample([prompt], num_samples=1, max_tokens=4, temperature=0.7, top_p=1.0, stop=[], seed=5)
            self.assertEqual((res_no_stop[0][0]["finish_reason"], len(res_no_stop[0][0]["tokens"])), ("length", 4))
            res_mixed_stop = eng.sample(
                [prompt], num_samples=1, max_tokens=4, temperature=0.7, top_p=1.0, stop=["END", 42], seed=5
            )
            self.assertEqual(res_mixed_stop[0][0]["finish_reason"], "stop")
            self.assertEqual(res_mixed_stop[0][0]["tokens"][-1], 42)

            # Mixed max_tokens=0 and max_tokens>0 in one sample_many preserves order
            mixed = eng.sample_many(
                [
                    SampleItem(prompt, 1, 0, 1.0, 1.0, [], [], 1),
                    SampleItem(prompt, 1, 3, 1.0, 1.0, [], [], 2),
                ],
                weights="base",
            )
            self.assertEqual(mixed[0][0]["tokens"], [])
            self.assertEqual(len(mixed[1][0]["tokens"]), 3)

            # weights="base" and weights="initial" on fresh LoRA both send lora=None
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, stop=[], seed=1, weights="initial")

            # Empty items and pre-aborted sample_many
            self.assertEqual(eng.sample_many([], weights="base"), [])
            from grad_trainer.engine import OpAborted

            with self.assertRaises(OpAborted):
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, abort=lambda: True)

            # seed=None advances RNG on success
            rng_pre_unseeded = torch.get_rng_state().clone()
            eng.sample([prompt], num_samples=1, max_tokens=3, temperature=1.0, top_p=1.0, stop=[], seed=None)
            self.assertFalse(torch.equal(torch.get_rng_state(), rng_pre_unseeded))

        events = _read_events(log_file)
        boot = next(e for e in events if e["event"] == "boot")
        self.assertIsNone(boot["alloc_conf"])
        self.assertEqual((boot["v1_mp"], boot["no_usage"], boot["dnt"]), ("0", "1", "1"))
        sample_cmds = [e["msg"] for e in events if e["event"] == "cmd" and e["msg"]["cmd"] == "sample"]
        self.assertEqual(sample_cmds[0]["items"][0]["stop_ids"], eng.stop_ids())
        self.assertEqual(sample_cmds[1]["items"][0]["stop_ids"], [])
        self.assertEqual(sample_cmds[2]["items"][0]["stop_ids"], [42])
        self.assertEqual(sample_cmds[2]["items"][0]["stop_strings"], ["END"])
        self.assertIsNone(sample_cmds[3]["lora"])  # weights="base"
        self.assertIsNone(sample_cmds[4]["lora"])  # weights="initial" on fresh LoRA

    def test_shared_batch_seed_derives_distinct_deterministic_item_seeds(self) -> None:
        from grad_trainer.sampler import SampleItem

        eng = engine()
        _, log_file = self._attach_fake_vllm(eng)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
        items = [SampleItem(prompt, 1, 3, 1.0, 1.0, [], [], 77) for _ in range(4)]
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file)}):
            eng.sample_many(items, weights="base")
            eng.sample_many(items, weights="base")
            eng.sample_many([SampleItem(prompt, 1, 3, 1.0, 1.0, [], [], 77)], weights="base")
        sample_cmds = [e["msg"] for e in _read_events(log_file) if e["event"] == "cmd" and e["msg"]["cmd"] == "sample"]
        seeds1 = [it["seed"] for it in sample_cmds[0]["items"]]
        seeds2 = [it["seed"] for it in sample_cmds[1]["items"]]
        self.assertEqual(len(set(seeds1)), 4)
        self.assertEqual(seeds1[0], 77)
        self.assertEqual(seeds1, seeds2)
        self.assertEqual([it["seed"] for it in sample_cmds[2]["items"]], [77])

    def test_vllm_sampler_forwards_top_k_top_logprobs_and_prompt_logprobs(self) -> None:
        import numpy as np

        from grad_trainer.losses import Datum

        eng = engine()
        sampler, log_file = self._attach_fake_vllm(eng)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
        fwd_lps, _ = eng.forward([Datum(tokens=np.asarray(prompt, dtype=np.int64))])

        # max_tokens == 0 + prompt_logprobs computes locally without spawning worker
        zero = eng.sample([prompt], num_samples=1, max_tokens=0, temperature=1.0, top_p=1.0, top_logprobs=2, prompt_logprobs=True)
        self.assertIsNone(sampler._proc)
        self.assertEqual(zero[0][0]["top_logprobs"], [])
        np.testing.assert_allclose(zero[0][0]["prompt_logprobs"], fwd_lps[0], atol=1e-5, rtol=1e-5)

        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file)}):
            out = eng.sample(
                [prompt],
                num_samples=2,
                max_tokens=3,
                temperature=1.0,
                top_p=0.95,
                top_k=40,
                top_logprobs=3,
                prompt_logprobs=True,
                stop=[],
                seed=12,
            )
            out_scaled = eng.sample(
                [prompt],
                num_samples=1,
                max_tokens=3,
                temperature=0.5,
                top_p=0.95,
                prompt_logprobs=True,
                stop=[],
                seed=13,
            )
        self.assertEqual(len(out[0]), 2)
        for s in out[0]:
            self.assertEqual(len(s["top_logprobs"]), 3)
            self.assertEqual(len(s["top_logprobs"][0]), 3)
            self.assertEqual(len(s["prompt_logprobs"]), len(prompt))
            self.assertEqual(s["prompt_logprobs"][0], 0.0)
        fwd_05, _ = eng.forward([Datum(tokens=np.asarray(prompt, dtype=np.int64))], temperature=0.5)
        np.testing.assert_allclose(out_scaled[0][0]["prompt_logprobs"], fwd_05[0], atol=1e-5, rtol=1e-5)
        events = _read_events(log_file)
        sample_cmd = next(e["msg"] for e in events if e["event"] == "cmd" and e["msg"]["cmd"] == "sample")
        item = sample_cmd["items"][0]
        self.assertEqual((item["top_k"], item["top_logprobs"], item["prompt_logprobs"]), (40, 3, True))

    def test_lora_lifecycle_snapshots_current_initial_and_shm_fallback(self) -> None:
        from safetensors.torch import load_file

        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy

        # First train and export an artifact so we also test weights="initial"
        base_eng = engine()
        datums = [base_eng.render(r["messages"])[0] for r in RECORDS[:2]]
        base_eng.forward_backward(datums, CrossEntropy())
        base_eng.optim_step(AdamW(lr=5e-2))
        art_dir = self.tmpdir() / "init-art"
        base_eng.export_peft(art_dir)

        work_dir = self.tmpdir() / "job-work"
        work_dir.mkdir()
        eng = engine(adapter_dir=art_dir, work_dir=work_dir)
        # Force /dev/shm low-space fallback via disk_usage mock
        fake_shm = self.tmpdir() / "tiny-shm"
        fake_shm.mkdir()
        sampler, log_file = self._attach_fake_vllm(eng, shm_dir=fake_shm)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
        eng.take_snapshot(1)
        eng.take_snapshot(2)

        low_disk = shutil._ntuple_diskusage(total=64 * 1024**2, used=60 * 1024**2, free=4 * 1024**2)
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file)}), mock.patch(
            "shutil.disk_usage", return_value=low_disk
        ):
            # Snapshot 1 exported lazily to work_dir/vllm-lora in bf16, then reused
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="snapshot:1")
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="snapshot:1")
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="snapshot:2")

            snap1_id, snap1_path = sampler._snapshot_loras[1]
            self.assertTrue(str(snap1_path).startswith(str(work_dir / "vllm-lora")))
            tensors = load_file(str(snap1_path / "adapter_model.safetensors"))
            self.assertEqual({str(t.dtype) for t in tensors.values()}, {"torch.bfloat16"})

            # drop_snapshots([2]) evicts snapshot 1 (remove_lora + rmtree)
            eng.drop_snapshots([2])
            self.assertNotIn(1, sampler._snapshot_loras)
            self.assertFalse(snap1_path.exists())

            # weights="current" exports v0, reuses v0, then optim_step bumps to v1 and evicts v0
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="current")
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="current")
            assert sampler._current_lora is not None
            v0, id0, path0 = sampler._current_lora
            eng.forward_backward(datums, CrossEntropy())
            eng.optim_step(AdamW(lr=5e-2))
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="current")
            v1, id1, path1 = sampler._current_lora
            self.assertGreater(v1, v0)
            self.assertGreater(id1, id0)
            self.assertFalse(path0.exists())
            self.assertTrue(path1.exists())

            # weights="initial" exports once and reuses
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="initial")
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="initial")
            assert sampler._initial_lora is not None
            self.assertTrue(sampler._initial_lora[2].exists())

            lora_root = sampler._lora_root
            assert lora_root is not None
            eng.close()
            self.assertFalse(lora_root.exists())

        events = _read_events(log_file)
        sample_loras = [e["msg"]["lora"] for e in events if e["event"] == "cmd" and e["msg"]["cmd"] == "sample"]
        self.assertEqual(sample_loras[0]["id"], sample_loras[1]["id"])  # snap 1 reused
        self.assertGreater(sample_loras[2]["id"], sample_loras[1]["id"])  # snap 2 monotonic
        self.assertEqual(sample_loras[3]["id"], sample_loras[4]["id"])  # current v0 reused
        self.assertGreater(sample_loras[5]["id"], sample_loras[4]["id"])  # current v1 monotonic
        self.assertEqual(sample_loras[6]["id"], sample_loras[7]["id"])  # initial reused
        removed = [e["msg"]["lora_int_id"] for e in events if e["event"] == "cmd" and e["msg"]["cmd"] == "remove_lora"]
        self.assertIn(snap1_id, removed)
        self.assertIn(id0, removed)

    def test_sleep_swap_vs_coresident_transitions(self) -> None:
        from grad_trainer.engine import AdamW
        from grad_trainer.losses import CrossEntropy

        # Co-resident: never sleeps
        eng_co = engine()
        _, log_co = self._attach_fake_vllm(eng_co, memory_mode="coresident")
        prompt = eng_co.prompt_tokens([{"role": "user", "content": "Hi"}])
        datums = [eng_co.render(r["messages"])[0] for r in RECORDS[:2]]
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_co)}):
            eng_co.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[])
            eng_co.forward_backward(datums, CrossEntropy())
            eng_co.optim_step(AdamW(lr=1e-2))
            eng_co.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[])
        cmds_co = [e["msg"]["cmd"] for e in _read_events(log_co) if e["event"] == "cmd"]
        self.assertNotIn("sleep", cmds_co)
        self.assertNotIn("wake_up", cmds_co)

        # Sleep-swap: stays awake across consecutive sample_many, sleeps once on train, wakes on sample
        eng_sl = engine()
        _, log_sl = self._attach_fake_vllm(eng_sl, memory_mode="sleep")
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_sl)}):
            eng_sl.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[])
            eng_sl.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[])
            eng_sl.forward_backward(datums, CrossEntropy())
            eng_sl.optim_step(AdamW(lr=1e-2))
            eng_sl.forward(datums)
            eng_sl.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[])
        cmds_sl = [e["msg"]["cmd"] for e in _read_events(log_sl) if e["event"] == "cmd"]
        # optim_step bumped _weights_version, so wake_up is followed by remove_lora(v0) then sample(v1).
        self.assertEqual(cmds_sl, ["init", "sample", "sample", "sleep", "wake_up", "remove_lora", "sample"])

    def test_mid_step_abort_restores_rng_and_keeps_worker_clean(self) -> None:
        import torch

        from grad_trainer.engine import OpAborted

        eng = engine()
        _, log_file = self._attach_fake_vllm(eng)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
        rng_before = torch.get_rng_state().clone()
        started = time.monotonic()

        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file), "FAKE_VLLM_MODE": "slow_abortable"}):
            with self.assertRaises(OpAborted):
                eng.sample(
                    [prompt],
                    num_samples=1,
                    max_tokens=4,
                    temperature=1.0,
                    top_p=1.0,
                    stop=[],
                    seed=None,
                    abort=lambda: (time.monotonic() - started) > 0.05,
                )
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
            # Worker recovered cleanly and serves next sample
            out = eng.sample([prompt], num_samples=1, max_tokens=3, temperature=1.0, top_p=1.0, stop=[], seed=7)
            self.assertEqual(len(out[0][0]["tokens"]), 3)

    def test_clamped_continue_budgets_coalesce_into_one_vllm_rpc(self) -> None:
        from grad_trainer.session import Session, decode, encode

        eng = engine(max_seq_len=64)
        _, log_file = self._attach_fake_vllm(eng)
        session = Session(eng)
        eng.take_snapshot(1)

        im_end = eng.tokenizer.convert_tokens_to_ids("<|im_end|>")
        user = [{"role": "user", "content": "Hi."}]
        base_prompt = eng.prompt_tokens(user)
        fill = eng.tokenizer("x", add_special_tokens=False)["input_ids"]
        p1 = base_prompt + fill * 18 + [im_end]
        p_full = base_prompt + fill * 55 + [im_end]
        p2 = base_prompt + fill * 22 + [im_end]
        m1 = [*user, {"role": "assistant", "content": "x" * 18}, {"role": "user", "content": "a"}]
        m_full = [*user, {"role": "assistant", "content": "x" * 55}, {"role": "user", "content": "a"}]
        m2 = [*user, {"role": "assistant", "content": "x" * 22}, {"role": "user", "content": "a"}]

        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file)}):
            outcomes = session.sample_batch(
                1,
                [
                    {
                        "max_tokens": 40,
                        "stop": [],
                        "prompts": [
                            {"continue": {"tokens": encode(p1, "int32"), "messages": m1}},
                            {"continue": {"tokens": encode(p_full, "int32"), "messages": m_full}},
                            {"continue": {"tokens": encode(p2, "int32"), "messages": m2}},
                        ],
                    }
                ],
            )
        results = outcomes[0].result["results"]
        self.assertEqual(results[0]["samples"][0]["finish_reason"], "length")
        self.assertEqual(results[1]["samples"][0]["finish_reason"], "context_full")
        self.assertEqual(results[2]["samples"][0]["finish_reason"], "length")
        self.assertGreater(len(decode(results[0]["samples"][0]["tokens"])), len(decode(results[2]["samples"][0]["tokens"])))

        sample_cmds = [e["msg"] for e in _read_events(log_file) if e["event"] == "cmd" and e["msg"]["cmd"] == "sample"]
        self.assertEqual(len(sample_cmds), 1)
        self.assertEqual(len(sample_cmds[0]["items"]), 2)
        self.assertGreater(sample_cmds[0]["items"][0]["max_tokens"], sample_cmds[0]["items"][1]["max_tokens"])

    def test_worker_crash_error_and_close_kill_cleanup(self) -> None:
        import torch

        eng = engine()
        sampler, log_file = self._attach_fake_vllm(eng)
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])

        # Sample error restores trainer RNG
        rng_before = torch.get_rng_state().clone()
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file), "FAKE_VLLM_MODE": "error_on_sample"}):
            with self.assertRaisesRegex(RuntimeError, "injected sample error"):
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, stop=[], seed=None)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        eng.close()

        # Bad logprobs length raises RuntimeError
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file), "FAKE_VLLM_MODE": "bad_logprob_len"}):
            with self.assertRaisesRegex(RuntimeError, "logprobs"):
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, stop=[], seed=1)
        eng.close()

        # Child crash cleans up process and lora dir; next call recovers with fresh worker
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file), "FAKE_VLLM_MODE": "crash_on_sample"}):
            with self.assertRaisesRegex(RuntimeError, "exited unexpectedly"):
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, stop=[], seed=1)
        self.assertIsNone(sampler._proc)
        self.assertIsNone(sampler._lora_root)

        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file), "FAKE_VLLM_MODE": "normal"}):
            recovered = eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, stop=[], seed=1)
            self.assertEqual(len(recovered[0][0]["tokens"]), 2)
        eng.close()

        # Child ignoring shutdown is killed cleanly by close()
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file), "FAKE_VLLM_MODE": "hang_shutdown"}):
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1.0, top_p=1.0, stop=[], seed=1)
            with mock.patch("grad_trainer.sampler._SHUTDOWN_WAIT_S", 0.1):
                eng.close()
        self.assertIsNone(sampler._proc)

        # _select_lora_root tempdir fallback when shm unavailable and work_dir is None
        import tempfile

        from grad_trainer.sampler import _MAX_FRAME_BYTES, _recv_msg, _select_lora_root

        root_dir = _select_lora_root(eng, shm_dir=self.tmpdir() / "missing-shm")
        self.assertEqual(root_dir.parent, Path(tempfile.gettempdir()))

        # Oversized IPC frame rejected
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            a.sendall((_MAX_FRAME_BYTES + 1).to_bytes(4, "big"))
            with self.assertRaises(ValueError):
                _recv_msg(b)
        finally:
            a.close()
            b.close()

        # on_train_start cleans up a dead worker without crashing training
        eng_sleep = engine()
        s_sleep, log_sleep = self._attach_fake_vllm(eng_sleep, memory_mode="sleep")
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_sleep)}):
            eng_sleep.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[])
            assert s_sleep._proc is not None
            s_sleep._proc.kill()
            s_sleep._proc.wait(timeout=5.0)
            s_sleep.on_train_start()
        self.assertIsNone(s_sleep._proc)

    def test_sleep_swap_sleeps_before_zero_max_tokens_prompt_logprobs_and_evicts_stale_caches(self) -> None:
        eng = engine()
        sampler, log_file = self._attach_fake_vllm(eng, memory_mode="sleep")
        prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
        eng.take_snapshot(5)
        eng.initial = {n: p.detach().to("cpu", copy=True) for n, p in eng.params.items()}
        with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log_file)}):
            # 1) Wake vLLM via normal sample on snapshot:5 and initial
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="snapshot:5")
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="initial")
            self.assertFalse(sampler._asleep)
            snap5_id_before = sampler._snapshot_loras[5][0]
            init_id_before = sampler._initial_lora[1] if sampler._initial_lora else None

            # 2) max_tokens=0 + prompt_logprobs=True runs PyTorch forward: MUST sleep vLLM first in sleep-swap mode
            out = eng.sample(
                [prompt],
                num_samples=1,
                max_tokens=0,
                temperature=0.0,
                top_p=1.0,
                stop=[],
                prompt_logprobs=True,
                weights="snapshot:5",
            )
            self.assertEqual(len(out[0][0]["prompt_logprobs"]), len(prompt))
            self.assertTrue(sampler._asleep)

            # 3) Overwriting snapshot:5 via take_snapshot(5) must evict the old cached LoRA
            eng.take_snapshot(5)
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="snapshot:5")
            self.assertGreater(sampler._snapshot_loras[5][0], snap5_id_before)

            # 4) load_state restoring snapshot:5 and initial must evict BOTH cached snapshot:5 and initial LoRAs
            ckpt_dir = self.tmpdir() / "ckpt"
            eng.save_state(ckpt_dir, last_applied_seq=5)
            snap5_id_mid = sampler._snapshot_loras[5][0]
            eng.load_state(ckpt_dir)
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="snapshot:5")
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0.0, top_p=1.0, stop=[], weights="initial")
            self.assertGreater(sampler._snapshot_loras[5][0], snap5_id_mid)
            self.assertIsNotNone(sampler._initial_lora)
            assert sampler._initial_lora is not None and init_id_before is not None
            self.assertGreater(sampler._initial_lora[1], init_id_before)
        eng.close()

    def test_cgroup_ram_accounts_for_reclaimable_page_cache_and_malformed_values(self) -> None:
        from grad_trainer.sampler import VLLMSampler, _available_host_ram_bytes, _self_cgroup_v2_dirs

        # Cgroup v2: 64 GiB max, 36 GiB current of which 28 GiB is reclaimable inactive_file -> 56 GiB working avail
        cg = self.tmpdir() / "cg_reclaim"
        cg.mkdir()
        (cg / "memory.max").write_text(str(64 * 1024**3))
        (cg / "memory.current").write_text(str(36 * 1024**3))
        (cg / "memory.stat").write_text(f"anon {8 * 1024**3}\ninactive_file {28 * 1024**3}\n")
        meminfo = self.tmpdir() / "meminfo_big"
        meminfo.write_text("MemTotal:       131072000 kB\nMemAvailable:   120000000 kB\n")
        avail = _available_host_ram_bytes(cgroup_root=cg, meminfo_path=meminfo)
        self.assertEqual(avail, 56 * 1024**3)

        # Nested cgroup hierarchy via /proc/self/cgroup walks ancestors up to root
        proc_cg = self.tmpdir() / "proc_cgroup"
        proc_cg.write_text("0::/kubepods.slice/pod-abc\n")
        self.assertEqual(
            _self_cgroup_v2_dirs(cg, proc_cg),
            [cg, cg / "kubepods.slice" / "pod-abc", cg / "kubepods.slice"],
        )

        # Malformed memory.current must not raise ValueError; falls back cleanly to /proc/meminfo
        cg_bad = self.tmpdir() / "cg_bad"
        cg_bad.mkdir()
        (cg_bad / "memory.max").write_text(str(64 * 1024**3))
        (cg_bad / "memory.current").write_text("not-a-number\n")
        avail_bad = _available_host_ram_bytes(cgroup_root=cg_bad, meminfo_path=meminfo)
        self.assertEqual(avail_bad, 120000000 * 1024)

        # _reap_resources cleans up socket, running proc, and lora_root directory
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        lora_dir = self.tmpdir() / "reap-lora"
        lora_dir.mkdir()
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            VLLMSampler._reap_resources(proc, a, lora_dir)
            self.assertIsNotNone(proc.poll())
            self.assertFalse(lora_dir.exists())
        finally:
            b.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

        # resolve_stops ignores booleans (isinstance(True, int) in Python)
        eng = engine()
        self.assertEqual(eng.resolve_stops([True, False, 42, "END"]), ([42], ["END"]))


class VLLMWorkerUnitTests(unittest.TestCase):
    def test_extract_logprobs_and_build_sampling_params(self) -> None:
        from grad_trainer import _vllm_worker as w

        @dataclass
        class LP:
            logprob: float

        # Empty
        self.assertEqual(w._extract_logprobs([], None), [])
        # Flat floats
        self.assertEqual(w._extract_logprobs([1, 2], [-0.5, -1.25]), [-0.5, -1.25])
        # Direct Logprob objects
        self.assertEqual(w._extract_logprobs([1, 2], [LP(-0.2), LP(-0.4)]), [-0.2, -0.4])
        # Dicts of Logprob and dicts of float (like vLLM FlatLogprobs / standard logprobs)
        self.assertEqual(w._extract_logprobs([5, 6], [{5: LP(-0.1), 9: LP(-2.0)}, {6: -0.3}]), [-0.1, -0.3])

        # Error paths
        with self.assertRaises(RuntimeError):
            w._extract_logprobs([1], None)
        with self.assertRaises(RuntimeError):
            w._extract_logprobs([1, 2], [-0.5])
        with self.assertRaises(RuntimeError):
            w._extract_logprobs([7], [{99: LP(-0.1)}])

        # SamplingParams with flat_logprobs + logprobs=0, TypeError fallback, and logprobs=0 ValueError -> 1
        item = {
            "prompt_tokens": [1, 2],
            "num_samples": 2,
            "max_tokens": 8,
            "temperature": 0.7,
            "top_p": 0.9,
            "stop_ids": [151645],
            "stop_strings": ["END"],
            "seed": 42,
        }

        class SPModern:
            def __init__(self, **kw: Any) -> None:
                self.kw = kw

        sp = w._build_sampling_params(item, SPModern)
        self.assertEqual(sp.kw["logprobs"], 0)
        self.assertTrue(sp.kw["flat_logprobs"])
        self.assertEqual(sp.kw["top_k"], -1)
        self.assertEqual(sp.kw["min_p"], 0.0)
        self.assertTrue(sp.kw["ignore_eos"])
        self.assertTrue(sp.kw["include_stop_str_in_output"])
        self.assertTrue(sp.kw["detokenize"])

        class SPNeedsLogprobs1:
            def __init__(self, *, logprobs: int, **kw: Any) -> None:
                if "flat_logprobs" in kw:
                    raise TypeError("no flat_logprobs")
                if logprobs < 1:
                    raise ValueError("logprobs must be >= 1")
                self.kw = {"logprobs": logprobs, **kw}

        sp2 = w._build_sampling_params({**item, "stop_strings": []}, SPNeedsLogprobs1)
        self.assertEqual(sp2.kw["logprobs"], 1)
        self.assertFalse(sp2.kw["detokenize"])
        self.assertIsNone(sp2.kw["stop"])

        # top_k, top_logprobs > 0 (disables flat_logprobs), and prompt_logprobs
        sp3 = w._build_sampling_params(
            {**item, "top_k": 25, "top_logprobs": 5, "prompt_logprobs": True},
            SPModern,
        )
        self.assertEqual(sp3.kw["top_k"], 25)
        self.assertEqual(sp3.kw["logprobs"], 5)
        self.assertNotIn("flat_logprobs", sp3.kw)
        self.assertEqual(sp3.kw["prompt_logprobs"], 1)

        # Greedy (temperature=0) disables top_k in vLLM just like HFSampler
        sp_greedy = w._build_sampling_params({**item, "temperature": 0.0, "top_k": 25}, SPModern)
        self.assertEqual(sp_greedy.kw["top_k"], -1)

        # _extract_top_logprobs sorts descending, filters non-finite, and truncates to k
        top = w._extract_top_logprobs(
            [10, 11],
            [
                {10: LP(-0.4), 2: LP(-0.1), 3: LP(-2.0), 4: LP(float("-inf"))},
                {11: -0.2, 5: -0.5, 6: -0.05},
            ],
            2,
        )
        self.assertEqual(
            top,
            [
                [{"token_id": 2, "logprob": -0.1}, {"token_id": 10, "logprob": -0.4}],
                [{"token_id": 6, "logprob": -0.05}, {"token_id": 11, "logprob": -0.2}],
            ],
        )
        self.assertEqual(w._extract_top_logprobs([], None, 3), [])
        with self.assertRaises(RuntimeError):
            w._extract_top_logprobs([10], None, 2)

        # _extract_prompt_logprobs sets index 0 to 0.0 and extracts token logprobs
        plp = w._extract_prompt_logprobs([5, 6, 7], [None, {6: LP(-1.2), 9: LP(-0.3)}, {7: -0.8}])
        self.assertEqual(plp, [0.0, -1.2, -0.8])
        self.assertEqual(w._extract_prompt_logprobs([], None), [])
        with self.assertRaises(RuntimeError):
            w._extract_prompt_logprobs([5, 6], None)
        with self.assertRaises(RuntimeError):
            w._extract_prompt_logprobs([5, 6], [None, {99: LP(-0.1)}])

    def test_create_vllm_engine_passes_required_engine_args(self) -> None:
        from grad_trainer import _vllm_worker as w

        captured: dict[str, Any] = {}

        @dataclass
        class FakeEngineArgs:
            model: str
            dtype: str
            lora_dtype: str
            enable_lora: bool
            max_loras: int
            max_cpu_loras: int
            max_lora_rank: int
            max_model_len: int
            enable_prefix_caching: bool
            logprobs_mode: str
            generation_config: str
            enable_sleep_mode: bool
            gpu_memory_utilization: float
            compilation_config: dict[str, Any]
            disable_log_stats: bool = False

        class FakeLLMEngine:
            @classmethod
            def from_engine_args(cls, args: Any) -> Any:
                captured["args"] = args
                return "engine-obj"

        vllm_mod = types.ModuleType("vllm")
        vllm_mod.EngineArgs = FakeEngineArgs  # type: ignore[attr-defined]
        vllm_mod.LLMEngine = FakeLLMEngine  # type: ignore[attr-defined]
        vllm_mod.SamplingParams = object  # type: ignore[attr-defined]
        inputs_mod = types.ModuleType("vllm.inputs")
        inputs_mod.TokensPrompt = object  # type: ignore[attr-defined]
        lora_mod = types.ModuleType("vllm.lora")
        lora_req_mod = types.ModuleType("vllm.lora.request")
        lora_req_mod.LoRARequest = object  # type: ignore[attr-defined]

        with mock.patch.dict(
            sys.modules,
            {
                "vllm": vllm_mod,
                "vllm.inputs": inputs_mod,
                "vllm.lora": lora_mod,
                "vllm.lora.request": lora_req_mod,
            },
        ):
            eng, _, _, _ = w._create_vllm_engine(
                {
                    "model": "/models/qwen3",
                    "max_lora_rank": 64,
                    "max_model_len": 4096,
                    "enable_sleep_mode": True,
                    "gpu_memory_utilization": 0.5,
                }
            )
        self.assertEqual(eng, "engine-obj")
        a = captured["args"]
        self.assertEqual((a.dtype, a.lora_dtype, a.enable_lora, a.max_loras, a.max_cpu_loras), ("bfloat16", "bfloat16", True, 2, 4))
        self.assertEqual((a.logprobs_mode, a.generation_config, a.enable_prefix_caching), ("processed_logprobs", "vllm", True))
        self.assertTrue(a.enable_sleep_mode)
        self.assertEqual(a.compilation_config, {"cudagraph_capture_sizes": w.DEFAULT_CUDAGRAPH_CAPTURE_SIZES})

    def test_serve_loop_step_abort_sleep_lora_and_errors(self) -> None:
        from grad_trainer import _vllm_worker as w

        @dataclass
        class LP:
            logprob: float

        class FakeTokensPrompt:
            def __init__(self, prompt_token_ids: list[int]) -> None:
                self.prompt_token_ids = prompt_token_ids

        class FakeLoRARequest:
            def __init__(self, name: str, lora_int_id: int, path: str) -> None:
                self.name, self.lora_int_id, self.path = name, lora_int_id, path

        class FakeSP:
            def __init__(self, **kw: Any) -> None:
                self.kw = kw

        class FakeEngine:
            def __init__(self) -> None:
                self.reqs: dict[str, tuple[Any, Any, Any, int]] = {}
                self.aborted: list[str] = []
                self.events: list[Any] = []
                self.slow = False

            def add_request(self, rid: str, prompt: Any, params: Any, lora_request: Any = None) -> None:
                self.reqs[rid] = (prompt, params, lora_request, 0)
                self.events.append(("add", rid, lora_request.lora_int_id if lora_request else None))

            def has_unfinished_requests(self) -> bool:
                return bool(self.reqs)

            def abort_request(self, rid: str) -> None:
                self.aborted.append(rid)
                self.reqs.pop(rid, None)

            def step(self) -> list[Any]:
                if self.slow:
                    time.sleep(0.03)
                outs = []
                for rid in list(self.reqs):
                    prompt, params, lora_req, steps = self.reqs[rid]
                    steps += 1
                    if steps >= 2:
                        self.reqs.pop(rid)
                        # Emit outputs in reverse index order to verify sorting
                        n = params.kw["n"]
                        completions = [
                            SimpleNamespace(
                                index=i,
                                token_ids=[100 + i, 101 + i],
                                logprobs=[{100 + i: LP(-0.1)}, {101 + i: LP(-0.2)}],
                                finish_reason="stop" if i == 0 else "length",
                            )
                            for i in reversed(range(n))
                        ]
                        outs.append(SimpleNamespace(request_id=rid, finished=True, outputs=completions))
                    else:
                        self.reqs[rid] = (prompt, params, lora_req, steps)
                return outs

            def sleep(self, level: int = 1) -> None:
                self.events.append(("sleep", level))

            def wake_up(self) -> None:
                self.events.append(("wake_up",))

            def remove_lora(self, lora_int_id: int) -> None:
                self.events.append(("remove_lora", lora_int_id))

        fake_engine = FakeEngine()

        def create(_cfg: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
            return fake_engine, FakeSP, FakeTokensPrompt, FakeLoRARequest

        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        t = threading.Thread(target=w.serve_loop, args=(child,), kwargs={"create_engine": create}, daemon=True)
        t.start()
        try:
            # Sample before init -> error
            w.send_msg(parent, {"cmd": "sample", "req_seq": 0, "items": []})
            self.assertFalse(w.recv_msg(parent)["ok"])

            # Unknown cmd -> error
            w.send_msg(parent, {"cmd": "bogus"})
            self.assertFalse(w.recv_msg(parent)["ok"])

            # Init + stale abort ignored
            w.send_msg(parent, {"cmd": "init", "model": "/m"})
            self.assertTrue(w.recv_msg(parent)["ok"])
            w.send_msg(parent, {"cmd": "abort", "req_seq": 999})

            # Normal multi-sample with LoRA (verifies output index ordering + logprob extraction)
            item = {
                "prompt_tokens": [1, 2, 3],
                "num_samples": 2,
                "max_tokens": 4,
                "temperature": 0.8,
                "top_p": 0.95,
                "stop_ids": [],
                "stop_strings": [],
                "seed": 7,
            }
            w.send_msg(
                parent,
                {"cmd": "sample", "req_seq": 1, "items": [item], "lora": {"id": 3, "name": "snap-1", "path": "/p"}},
            )
            rep = w.recv_msg(parent)
            self.assertTrue(rep["ok"])
            self.assertEqual([o["tokens"] for o in rep["results"][0]], [[100, 101], [101, 102]])
            self.assertEqual([o["finish_reason"] for o in rep["results"][0]], ["stop", "length"])

            # Mid-step abort interrupts cleanly
            fake_engine.slow = True
            w.send_msg(parent, {"cmd": "sample", "req_seq": 2, "items": [item], "lora": None})
            time.sleep(0.01)
            w.send_msg(parent, {"cmd": "abort", "req_seq": 2})
            rep_abort = w.recv_msg(parent)
            self.assertTrue(rep_abort["aborted"])
            self.assertEqual(fake_engine.aborted, ["r2-0"])
            fake_engine.slow = False

            # sleep / wake_up / remove_lora / shutdown
            for cmd in ({"cmd": "sleep", "level": 1}, {"cmd": "wake_up"}, {"cmd": "remove_lora", "lora_int_id": 3}, {"cmd": "shutdown"}):
                w.send_msg(parent, cmd)
                self.assertTrue(w.recv_msg(parent)["ok"])
        finally:
            parent.close()
            t.join(timeout=5.0)
            child.close()
        self.assertFalse(t.is_alive())
        self.assertIn(("sleep", 1), fake_engine.events)
        self.assertIn(("wake_up",), fake_engine.events)
        self.assertIn(("remove_lora", 3), fake_engine.events)

    def test_worker_framing_accepted_kwargs_direct_cudagraph_and_main(self) -> None:
        from grad_trainer import _vllm_worker as w

        # _accepted_kwargs for non-dataclass classes (with and without **kwargs)
        class Fixed:
            def __init__(
                self,
                model: str,
                logprobs_mode: str = "processed_logprobs",
                generation_config: str = "vllm",
                cudagraph_capture_sizes: list[int] | None = None,
            ) -> None:
                self.model = model
                self.logprobs_mode = logprobs_mode
                self.generation_config = generation_config
                self.cudagraph_capture_sizes = cudagraph_capture_sizes

        class Flexible:
            def __init__(self, **kw: Any) -> None:
                self.kw = kw

        self.assertEqual(
            w._accepted_kwargs(Fixed),
            {"model", "logprobs_mode", "generation_config", "cudagraph_capture_sizes"},
        )
        self.assertIsNone(w._accepted_kwargs(Flexible))

        # Direct cudagraph_capture_sizes path in _create_vllm_engine
        captured: dict[str, Any] = {}

        class FakeLLM:
            @classmethod
            def from_engine_args(cls, args: Any) -> Any:
                captured["args"] = args
                return "ok"

        vllm_mod = types.ModuleType("vllm")
        vllm_mod.EngineArgs = Fixed  # type: ignore[attr-defined]
        vllm_mod.LLMEngine = FakeLLM  # type: ignore[attr-defined]
        vllm_mod.SamplingParams = object  # type: ignore[attr-defined]
        inputs_mod = types.ModuleType("vllm.inputs")
        inputs_mod.TokensPrompt = object  # type: ignore[attr-defined]
        lora_mod = types.ModuleType("vllm.lora")
        lora_req_mod = types.ModuleType("vllm.lora.request")
        lora_req_mod.LoRARequest = object  # type: ignore[attr-defined]

        with mock.patch.dict(
            sys.modules,
            {"vllm": vllm_mod, "vllm.inputs": inputs_mod, "vllm.lora": lora_mod, "vllm.lora.request": lora_req_mod},
        ):
            w._create_vllm_engine(
                {"model": "/m", "max_lora_rank": 64, "max_model_len": 1024, "gpu_memory_utilization": 0.4}
            )
        self.assertEqual(captured["args"].cudagraph_capture_sizes, w.DEFAULT_CUDAGRAPH_CAPTURE_SIZES)

        # Oversized frame error on send & recv, plus EOF exit
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            a.sendall((w.MAX_FRAME_BYTES + 1).to_bytes(4, "big"))
            with self.assertRaises(ValueError):
                w.recv_msg(b)
            with mock.patch.object(w, "MAX_FRAME_BYTES", 8):
                with self.assertRaises(ValueError):
                    w.send_msg(a, {"payload": "0123456789"})
        finally:
            a.close()
            b.close()

        # main() exits cleanly if parent already died (mismatched GRAD_VLLM_PARENT_PID)
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        raw_fd = os.dup(child.fileno())
        child.close()
        try:
            with mock.patch("os.dup2"), mock.patch.dict(os.environ, {"GRAD_VLLM_PARENT_PID": "99999999"}):
                rc = w.main(["--ipc-fd", str(raw_fd)])
            self.assertEqual(rc, 0)
        finally:
            parent.close()

        # main() parses --ipc-fd, redirects stdout->stderr, runs serve_loop, closes socket on EOF
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        raw_fd = os.dup(child.fileno())
        child.close()
        parent.close()
        with mock.patch("os.dup2") as mock_dup2:
            rc = w.main(["--ipc-fd", str(raw_fd)])
        self.assertEqual(rc, 0)
        mock_dup2.assert_called_once_with(2, 1)

    def test_greedy_top_p_num_samples_and_failed_request_cleanup(self) -> None:
        from grad_trainer import _vllm_worker as w

        @dataclass
        class LP:
            logprob: float

        class StrictGreedySP:
            """Mirrors real vLLM SamplingParams greedy checks (top_p==1, top_k==-1, n==1)."""

            def __init__(self, **kw: Any) -> None:
                if kw.get("temperature", 1.0) == 0.0:
                    if kw.get("top_p", 1.0) < 1.0:
                        raise ValueError("top_p must be 1 when using greedy sampling.")
                    if kw.get("top_k", -1) != -1:
                        raise ValueError("top_k must be -1 when using greedy sampling.")
                    if kw.get("n", 1) != 1:
                        raise ValueError("n must be 1 when using greedy sampling.")
                self.kw = kw

        greedy_item = {
            "prompt_tokens": [1, 2, 3],
            "num_samples": 3,
            "max_tokens": 4,
            "temperature": 0.0,
            "top_p": 0.85,
            "top_k": 20,
            "stop_ids": [],
            "stop_strings": [],
            "seed": 7,
        }
        sp = w._build_sampling_params(greedy_item, StrictGreedySP)
        self.assertEqual(sp.kw["top_p"], 1.0)
        self.assertEqual(sp.kw["top_k"], -1)
        self.assertEqual(sp.kw["n"], 1)

        # In _run_sample, greedy with num_samples=3 replicates the single deterministic completion 3x
        class GreedyEngine:
            def __init__(self) -> None:
                self.reqs: dict[str, Any] = {}
                self.aborted: list[str] = []
                self.fail_second_add = False

            def add_request(self, rid: str, prompt: Any, params: Any, lora_request: Any = None) -> None:
                if self.fail_second_add and rid.endswith("-1"):
                    raise ValueError("bad second item")
                self.reqs[rid] = params

            def has_unfinished_requests(self) -> bool:
                return bool(self.reqs)

            def abort_request(self, rid: str) -> None:
                self.aborted.append(rid)
                self.reqs.pop(rid, None)

            def step(self) -> list[Any]:
                outs = []
                for rid in list(self.reqs):
                    self.reqs.pop(rid)
                    outs.append(
                        SimpleNamespace(
                            request_id=rid,
                            finished=True,
                            outputs=[
                                SimpleNamespace(
                                    index=0,
                                    token_ids=[10, 11],
                                    logprobs=[{10: LP(-0.2)}, {11: LP(-0.3)}],
                                    finish_reason="stop",
                                )
                            ],
                        )
                    )
                return outs

        class FakePrompt:
            def __init__(self, prompt_token_ids: list[int]) -> None:
                self.prompt_token_ids = prompt_token_ids

        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            eng = GreedyEngine()
            rep = w._run_sample(
                child,
                eng,
                StrictGreedySP,
                FakePrompt,
                object,
                {"cmd": "sample", "req_seq": 1, "items": [greedy_item], "lora": None},
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(len(rep["results"][0]), 3)
            self.assertEqual([s["tokens"] for s in rep["results"][0]], [[10, 11]] * 3)

            # If item 1 fails in add_request, item 0 MUST be aborted from engine (no leaked request)
            eng.fail_second_add = True
            with self.assertRaisesRegex(ValueError, "bad second item"):
                w._run_sample(
                    child,
                    eng,
                    StrictGreedySP,
                    FakePrompt,
                    object,
                    {"cmd": "sample", "req_seq": 2, "items": [greedy_item, greedy_item], "lora": None},
                )
            self.assertEqual(eng.aborted, ["r2-0"])
            self.assertFalse(eng.has_unfinished_requests())
        finally:
            parent.close()
            child.close()

    def test_create_vllm_engine_fails_closed_when_logprobs_mode_missing(self) -> None:
        from grad_trainer import _vllm_worker as w

        @dataclass
        class OldEngineArgs:
            model: str
            generation_config: str = "vllm"

        vllm_mod = types.ModuleType("vllm")
        vllm_mod.EngineArgs = OldEngineArgs  # type: ignore[attr-defined]
        vllm_mod.LLMEngine = object  # type: ignore[attr-defined]
        vllm_mod.SamplingParams = object  # type: ignore[attr-defined]
        inputs_mod = types.ModuleType("vllm.inputs")
        inputs_mod.TokensPrompt = object  # type: ignore[attr-defined]
        lora_mod = types.ModuleType("vllm.lora")
        lora_req_mod = types.ModuleType("vllm.lora.request")
        lora_req_mod.LoRARequest = object  # type: ignore[attr-defined]

        with mock.patch.dict(
            sys.modules,
            {"vllm": vllm_mod, "vllm.inputs": inputs_mod, "vllm.lora": lora_mod, "vllm.lora.request": lora_req_mod},
        ):
            with self.assertRaisesRegex(RuntimeError, "logprobs_mode"):
                w._create_vllm_engine(
                    {"model": "/m", "max_lora_rank": 64, "max_model_len": 1024, "gpu_memory_utilization": 0.4}
                )

    def test_output_kind_final_only_and_incomplete_group_error(self) -> None:
        from grad_trainer import _vllm_worker as w

        class StructLikeSP:
            __struct_fields__ = ("n", "max_tokens", "temperature", "top_p", "output_kind", "logprobs")

            def __init__(self, **kw: Any) -> None:
                self.kw = kw

        class FakeKind:
            FINAL_ONLY = "FINAL_ONLY"

        sp_mod = types.ModuleType("vllm.sampling_params")
        sp_mod.RequestOutputKind = FakeKind  # type: ignore[attr-defined]
        item = {
            "prompt_tokens": [1, 2],
            "num_samples": 4,
            "max_tokens": 8,
            "temperature": 1.0,
            "top_p": 1.0,
            "stop_ids": [],
            "stop_strings": [],
            "seed": 9,
        }
        with mock.patch.dict(sys.modules, {"vllm.sampling_params": sp_mod}):
            sp = w._build_sampling_params(item, StructLikeSP)
        self.assertEqual(sp.kw["output_kind"], "FINAL_ONLY")
        self.assertIn("output_kind", w._accepted_kwargs(StructLikeSP) or set())

        # Non-greedy request returning fewer than num_samples raises instead of silently dropping completions
        class ShortEngine:
            def __init__(self) -> None:
                self.reqs: dict[str, Any] = {}

            def add_request(self, rid: str, prompt: Any, params: Any, lora_request: Any = None) -> None:
                self.reqs[rid] = params

            def has_unfinished_requests(self) -> bool:
                return bool(self.reqs)

            def abort_request(self, rid: str) -> None:
                self.reqs.pop(rid, None)

            def step(self) -> list[Any]:
                rid = next(iter(self.reqs))
                self.reqs.pop(rid)
                return [
                    SimpleNamespace(
                        request_id=rid,
                        finished=True,
                        outputs=[
                            SimpleNamespace(index=0, token_ids=[5], logprobs=[{5: -0.1}], finish_reason="stop")
                        ],
                    )
                ]

        class FakePrompt:
            def __init__(self, prompt_token_ids: list[int]) -> None:
                self.prompt_token_ids = prompt_token_ids

        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with self.assertRaisesRegex(RuntimeError, "num_samples=4"):
                w._run_sample(
                    child,
                    ShortEngine(),
                    StructLikeSP,
                    FakePrompt,
                    object,
                    {"cmd": "sample", "req_seq": 1, "items": [item], "lora": None},
                )
        finally:
            parent.close()
            child.close()

    def test_security_env_scrubbing_shm_permissions_ipc_cap_and_trust_remote_code(self) -> None:
        import ast
        import stat

        from grad_trainer import _vllm_worker as w
        from grad_trainer.multimodal import MediaItem
        from grad_trainer.sampler import SampleItem, VLLMSampler, _scrub_subprocess_env

        # 1. IPC frame cap is strictly 64 MiB
        self.assertEqual(w.MAX_FRAME_BYTES, 64 * 1024 * 1024)

        # 2. Subprocess env scrubbing removes credentials while preserving CUDA/vLLM/HF cache vars
        dirty_env = {
            "PATH": "/usr/bin",
            "CUDA_VISIBLE_DEVICES": "0",
            "VLLM_CACHE_ROOT": "/cache/vllm",
            "HF_HOME": "/cache/hf",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "GRAD_WORKER_TOKEN": "gradwt_secret",
            "GRAD_WORKER_TOKEN_FILE": "/var/run/secrets/grad/worker/token",
            "TRAINER_API_KEY": "grad_secret",
            "GRAD_API_KEY": "grad_secret",
            "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE",
            "AWS_SECRET_ACCESS_KEY": "aws_secret",
            "AWS_SESSION_TOKEN": "aws_session",
            "WANDB_API_KEY": "wandb_secret",
            "HF_TOKEN": "hf_secret",
            "HUGGING_FACE_HUB_TOKEN": "hf_secret2",
            "DATABASE_URL": "postgres://grad:pw@db/grad",
            "CUSTOM_PASSWORD": "pw",
        }
        cleaned = _scrub_subprocess_env(dirty_env)
        for keep in ("PATH", "CUDA_VISIBLE_DEVICES", "VLLM_CACHE_ROOT", "HF_HOME", "HF_HUB_OFFLINE", "TOKENIZERS_PARALLELISM"):
            self.assertEqual(cleaned.get(keep), dirty_env[keep])
        for strip in (
            "GRAD_WORKER_TOKEN",
            "GRAD_WORKER_TOKEN_FILE",
            "TRAINER_API_KEY",
            "GRAD_API_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "WANDB_API_KEY",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "DATABASE_URL",
            "CUSTOM_PASSWORD",
        ):
            self.assertNotIn(strip, cleaned)

        # 3. _ensure_lora_root and staged media files enforce 0o700 / 0o600 permissions
        import tempfile

        eng = engine()
        with tempfile.TemporaryDirectory() as tmp:
            shm_root = Path(tmp) / "shm"
            shm_root.mkdir()
            sampler = VLLMSampler(
                eng,
                python_bin=sys.executable,
                memory_mode="colocate",
                gpu_memory_utilization=0.5,
                shm_dir=shm_root,
            )
            with mock.patch.dict(os.environ, dirty_env, clear=True):
                worker_env = sampler._worker_env()
            self.assertNotIn("GRAD_WORKER_TOKEN", worker_env)
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", worker_env)
            self.assertEqual(worker_env["VLLM_NO_USAGE_STATS"], "1")

            lora_root = sampler._ensure_lora_root()
            self.assertEqual(stat.S_IMODE(lora_root.stat().st_mode), 0o700)

            seen_modes: list[tuple[int, int]] = []
            sampler._ensure_worker_or_fallback = lambda: True  # type: ignore[method-assign]
            sampler._resolve_lora = lambda weights: None  # type: ignore[method-assign]
            sampler.engine.processor = None

            def check_mm_modes(payload: dict[str, Any], abort: Any = None) -> dict[str, Any]:
                for item in payload["items"]:
                    for ref in item.get("media", []):
                        p = Path(ref["path"])
                        seen_modes.append((stat.S_IMODE(p.parent.stat().st_mode), stat.S_IMODE(p.stat().st_mode)))
                return {"results": [[{"tokens": [1], "logprobs": [-0.1], "finish_reason": "stop"}]]}

            sampler._sample_rpc = check_mm_modes  # type: ignore[method-assign]
            media = MediaItem("image", "image/png", b"\x89PNG\r\n\x1a\nfake")
            sampler.sample_many(
                [SampleItem([1, 2], 1, 2, 0.0, 1.0, [], [], 1, media=(media,))],
                weights="current",
            )
            self.assertEqual(seen_modes, [(0o700, 0o600)])
            sampler.close()
            self.assertFalse(lora_root.exists())

        # 4. _create_vllm_engine explicitly passes trust_remote_code=False
        captured: dict[str, Any] = {}

        class FakeEngineArgs:
            def __init__(self, **kw: Any) -> None:
                captured.update(kw)

        class FakeLLMEngine:
            @classmethod
            def from_engine_args(cls, args: Any) -> str:
                return "ok"

        vllm_mod = types.ModuleType("vllm")
        vllm_mod.EngineArgs = FakeEngineArgs  # type: ignore[attr-defined]
        vllm_mod.LLMEngine = FakeLLMEngine  # type: ignore[attr-defined]
        vllm_mod.SamplingParams = object  # type: ignore[attr-defined]
        vllm_inputs = types.ModuleType("vllm.inputs")
        vllm_inputs.TokensPrompt = object  # type: ignore[attr-defined]
        vllm_lora = types.ModuleType("vllm.lora.request")
        vllm_lora.LoRARequest = object  # type: ignore[attr-defined]
        with mock.patch.dict(
            sys.modules,
            {"vllm": vllm_mod, "vllm.inputs": vllm_inputs, "vllm.lora.request": vllm_lora},
        ):
            w._create_vllm_engine(
                {"model": "/local/model", "max_lora_rank": 16, "max_model_len": 128, "gpu_memory_utilization": 0.5}
            )
        self.assertIs(captured["trust_remote_code"], False)

        # 5. Every transformers Auto*.from_pretrained call in grad_trainer passes trust_remote_code=False
        pkg_root = Path(w.__file__).resolve().parent
        for py_path in sorted(pkg_root.rglob("*.py")):
            tree = ast.parse(py_path.read_text(), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
                    target_src = ast.unparse(node.func.value)
                    if "PeftModel" in target_src:
                        continue
                    kw = {k.arg: k.value for k in node.keywords}
                    self.assertIn("trust_remote_code", kw, f"{py_path}:{node.lineno} missing trust_remote_code=False")
                    self.assertIsInstance(kw["trust_remote_code"], ast.Constant)
                    self.assertIs(kw["trust_remote_code"].value, False, f"{py_path}:{node.lineno} must pass trust_remote_code=False")


class SampleOnlyLazyTorchTests(TorchCase):
    """mode='sample' on CUDA skips loading a duplicate in-process PyTorch model when vLLM can serve."""

    def test_select_memory_mode_non_resident_sample_only_fits_27b_on_80g_h100(self) -> None:
        from grad_trainer.sampler import _GiB, _select_memory_mode

        # With PyTorch resident on an 80 GiB H100, a 27B model (~54 GiB) cannot fit a second vLLM copy.
        mode_res, _, reason = _select_memory_mode(
            total_vram=80 * _GiB,
            free_vram=24 * _GiB,
            base_bytes=54 * _GiB,
            kv_per_tok=131_072,
            avail_host_ram=200 * _GiB,
            sample_only=True,
            model_resident=True,
        )
        self.assertIsNone(mode_res)
        self.assertIn("VRAM", reason)

        # Without a resident PyTorch copy, the same 27B model fits comfortably at up to 0.90 util.
        mode_lazy, util_lazy, reason_lazy = _select_memory_mode(
            total_vram=80 * _GiB,
            free_vram=78 * _GiB,
            base_bytes=54 * _GiB,
            kv_per_tok=131_072,
            avail_host_ram=200 * _GiB,
            sample_only=True,
            model_resident=False,
        )
        self.assertEqual(mode_lazy, "coresident")
        self.assertEqual(reason_lazy, "")
        self.assertEqual(util_lazy, 0.9)

    def test_estimate_base_bytes_from_path_reads_index_and_safetensors(self) -> None:
        from types import SimpleNamespace

        from grad_trainer.sampler import _estimate_base_bytes_from_path

        d = self.tmpdir() / "m1"
        d.mkdir()
        (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 1000}}))
        self.assertEqual(_estimate_base_bytes_from_path(d, SimpleNamespace(dtype="bfloat16")), 1000)
        self.assertEqual(_estimate_base_bytes_from_path(d, SimpleNamespace(dtype="float32")), 500)

        d2 = self.tmpdir() / "m2"
        d2.mkdir()
        (d2 / "part1.safetensors").write_bytes(b"\x00" * 128)
        (d2 / "part2.safetensors").write_bytes(b"\x00" * 256)
        self.assertEqual(_estimate_base_bytes_from_path(d2), 384)

    def test_replan_keeps_both_models_when_they_fit(self) -> None:
        from types import SimpleNamespace

        import numpy as np
        import torch

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import LoraEngine
        from grad_trainer.losses import Datum
        from grad_trainer.models import resolve_model
        from grad_trainer.sampler import _GiB

        resolved = resolve_model(QWEN_ID)
        real_load = tc.load_causal_lm

        def load_cpu(res: Any, dev: Any, *, packed: bool = False) -> Any:
            return real_load(res, torch.device("cpu"), packed=packed)

        for mode, route in (("auto", "direct"), ("vllm", "tokens"), ("vllm", "messages"), ("vllm", "direct")):
            with self.subTest(mode=mode, route=route), mock.patch.dict(os.environ, {"GRAD_SAMPLER": mode}), mock.patch(
                "torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=80 * _GiB)
            ), mock.patch("grad_trainer.sampler._vllm_importable", return_value=True), mock.patch(
                "grad_trainer.sampler._cuda_memory_bytes", return_value=(80 * _GiB, 78 * _GiB)
            ), mock.patch.object(tc, "load_causal_lm", new=load_cpu):
                eng = LoraEngine.load(
                    QWEN_ID, ADAPTER, device=torch.device("cuda", 0), seed=3, resolved=resolved, sample_only=True
                )
                self.addCleanup(eng.close)
                original = eng._sampler
                eng.ensure_torch_model()
                self.assertIsNot(eng._sampler, original)
                self.assertFalse(eng._sampler._vllm_only)
                self.assertEqual(eng._sampler.strict, mode == "vllm")
                resident = eng.model
                with self.assertRaisesRegex(RuntimeError, "replaced"):
                    original.ensure_ready()
                self.assertIs(eng.model, resident)
                eng.device = torch.device("cpu")
                eng._sampler._worker_script = _write_fake_worker(self.tmpdir())
                prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
                if mode == "vllm":
                    from grad_trainer.session import Session

                    session = Session(eng)
                    req = {"prompts": [{"tokens": prompt}], "max_tokens": 0, "prompt_logprobs": True}
                    with mock.patch.object(eng._sampler, "ensure_ready", side_effect=AssertionError("unexpected worker")):
                        result = session._sample(req, weights="current", abort=None, seed=3, pre_prompts=[(prompt, False, ())])
                    self.assertTrue(result[0][0]["prompt_logprobs"])
                    self.assertIsNone(eng._sampler._proc)
                    with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "warm_first"}):
                        self.assertEqual(eng.sample_max_len(), 1024)
                    self.assertFalse(eng._sampler._vllm_only)
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
                worker = eng._sampler._proc
                self.assertIsNotNone(worker)
                eng.forward([Datum(tokens=np.array(prompt))])
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
                self.assertIs(eng._sampler._proc, worker)
                self.assertIs(eng.model, resident)
                if mode == "vllm":
                    # Scoring came first, so only the warm limit has been measured.
                    # A later request may fit only on the original solo plan.
                    long_prompt = [prompt[0]] * (1023 if route == "messages" else 1025)
                    if route == "direct":
                        samples = eng.sample([long_prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
                        self.assertEqual(len(samples[0][0]["tokens"]), 2)
                    else:
                        wire = {"messages": []} if route == "messages" else {"tokens": long_prompt}
                        result = session._sample(
                            {"prompts": [wire], "max_tokens": 2},
                            weights="current", abort=None, seed=3, pre_prompts=[(long_prompt, False, ())],
                        )
                        self.assertEqual(result[0][2], 2)
                    self.assertIsNone(eng.model)
                    self.assertIsNot(eng._sampler._proc, worker)
                    self.assertGreaterEqual(eng.sample_max_len(), len(long_prompt) + 2)
                    # A capacity switch should leave warm scoring available. When
                    # the next generation is long, skip the known-short warm init.
                    eng.device = torch.device("cuda", 0)
                    eng.ensure_torch_model()
                    eng.device = torch.device("cpu")
                    self.assertFalse(eng._sampler._vllm_only)
                    self.assertEqual(eng.sample_max_len(), 1024)
                    log = self.tmpdir() / "restart.jsonl"
                    with mock.patch.dict(os.environ, {"FAKE_VLLM_LOG": str(log)}):
                        if route == "tokens":
                            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
                            self.assertIsNotNone(eng.model)
                        else:
                            eng.sample([long_prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
                            self.assertIsNone(eng.model)
                    cmds = [e["msg"] for e in _read_events(log) if e["event"] == "cmd"]
                    self.assertEqual(
                        [m["gpu_memory_utilization"] for m in cmds if m["cmd"] == "init"],
                        [0.75 if route == "tokens" else 0.9],
                    )
                eng.close()

    @contextmanager
    def _shared_session(self) -> Iterator[tuple[Any, Any, list[int], list[int], dict[str, Any]]]:
        """Start a shared worker with a measured 1024-token cache and a 2048-token solo plan."""
        import torch

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import LoraEngine
        from grad_trainer.models import resolve_model
        from grad_trainer.sampler import _GiB
        from grad_trainer.session import Session

        resolved = resolve_model(QWEN_ID)
        real_load = tc.load_causal_lm

        def load_cpu(res: Any, dev: Any, *, packed: bool = False) -> Any:
            return real_load(res, torch.device("cpu"), packed=packed)

        with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "vllm"}), mock.patch(
            "torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=80 * _GiB)
        ), mock.patch("grad_trainer.sampler._vllm_importable", return_value=True), mock.patch(
            "grad_trainer.sampler._cuda_memory_bytes", return_value=(80 * _GiB, 78 * _GiB)
        ), mock.patch.object(tc, "load_causal_lm", new=load_cpu):
            eng = LoraEngine.load(
                QWEN_ID, ADAPTER, device=torch.device("cuda", 0), seed=3, resolved=resolved, sample_only=True
            )
            self.addCleanup(eng.close)
            eng.ensure_torch_model()
            eng.device = torch.device("cpu")
            eng._sampler._worker_script = _write_fake_worker(self.tmpdir())
            session = Session(eng)
            prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
            long_prompt = [prompt[0]] * 1500
            req = {"prompts": [{"tokens": long_prompt}], "max_tokens": 2}
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "warm_first"}):
                self.assertEqual(eng.sample_max_len(), 1024)
            yield eng, session, prompt, long_prompt, req

    @staticmethod
    def _score_and_replan(eng: Any) -> Any:
        import torch

        eng.device = torch.device("cuda", 0)
        eng.ensure_torch_model()
        eng.device = torch.device("cpu")
        return eng._sampler

    def test_strict_context_probe_preserves_short_requests(self) -> None:
        from grad_trainer.errors import RecipeDataError
        from grad_trainer.sampler import _VLLMPlan

        with self._shared_session() as (eng, session, _, long_prompt, req):
            worker, model = eng._sampler._proc, eng.model
            # The exact request cannot fit either plan. Do not disturb the worker.
            with mock.patch.object(_VLLMPlan, "max_model_len", return_value=1400):
                with self.assertRaises(RecipeDataError):
                    session.validate_sample_prompts(req, [(long_prompt, False, ())])
            self.assertIs(eng._sampler._proc, worker)
            self.assertIs(eng.model, model)
            sampler = eng._sampler
            # A small profile suppresses repeated swaps, but expires independently
            # of the launch size so a later request can regain the full context.
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_short"}):
                with self.assertRaises(RecipeDataError):
                    session.validate_sample_prompts(req, [(long_prompt, False, ())])
            self.assertEqual(sampler._solo_probe_limit, 512)
            self.assertIsNone(sampler._solo_context.last)
            worker = sampler._proc
            with self.assertRaises(RecipeDataError):
                session.validate_sample_prompts(req, [(long_prompt, False, ())])
            self.assertIs(sampler._proc, worker)

            sampler._solo_retry_after = 0.0
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                with self.assertRaises(RecipeDataError):
                    session.validate_sample_prompts(req, [(long_prompt, False, ())])
            self.assertEqual(sampler._solo_probe_limit, 1400)
            # A smaller request can probe once early. If the cache shrinks
            # again, decreasing budgets cannot trigger repeated model swaps.
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_shrink"}):
                with self.assertRaises(RecipeDataError):
                    eng.sample([long_prompt[:1200]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(sampler._solo_probe_limit, 1100)
            worker = sampler._proc
            with self.assertRaises(RecipeDataError):
                eng.sample([long_prompt[:1050]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertIs(sampler._proc, worker)
            # The failed early retry consumed its one opportunity. A later
            # shared startup failure should use the normal solo launch plan.
            sampler.close()
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "warm_oom"}):
                sampler.ensure_ready()
            self.assertTrue(sampler._vllm_only)
            self.assertEqual(eng.sample_max_len(), 2048)

    def test_single_multi_chat_request_uses_largest_preferred_budget(self) -> None:
        with self._shared_session() as (eng, session, prompt, long_prompt, _):
            chat = {"prompts": [{"messages": []}], "max_tokens": 100, "stop": []}
            prompts = [(long_prompt[:950], False, ()), (prompt, False, ())]
            # The same two prompts can be two independent operations or one.
            merged = session.sample_batch(0, [chat, chat], weights="current", pre_prompts=prompts)
            self.assertEqual([outcome.sampled_tokens for outcome in merged], [74, 100])
            self.assertFalse(eng._sampler._vllm_only)
            single = {**chat, "prompts": chat["prompts"] * 2}
            outcomes = session.sample_batch(0, [single], weights="current", pre_prompts=prompts)
            self.assertEqual(outcomes[0].sampled_tokens, 200)
            self.assertTrue(eng._sampler._vllm_only)

    def test_multi_chat_rejects_smaller_solo_cache(self) -> None:
        with self._shared_session() as (eng, session, prompt, long_prompt, _):
            requests = [{"prompts": [{"messages": []}, {"messages": []}], "max_tokens": 100, "stop": []}]
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_1000"}):
                outcomes = session.sample_batch(
                    0, requests, weights="current",
                    pre_prompts=[(long_prompt[:950], False, ()), (prompt, False, ())],
                )
            # 1000 would fit the minimum of 951 but is worse than 1024.
            self.assertEqual(eng._sampler._solo_probe_limit, 1000)
            self.assertFalse(eng._sampler._vllm_only)
            self.assertEqual(eng.sample_max_len(), 1024)
            self.assertEqual(outcomes[0].sampled_tokens, 174)

    def test_merged_chat_clamps_without_disrupting_raw_sibling(self) -> None:
        with self._shared_session() as (eng, session, prompt, long_prompt, _):
            worker = eng._sampler._proc
            requests = [
                {"prompts": [{"messages": []}], "max_tokens": 100, "stop": []},
                {"prompts": [{"tokens": prompt}], "max_tokens": 100, "stop": []},
            ]
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_oom_shrink"}):
                outcomes = session.sample_batch(
                    0, requests, weights="current", abort=None,
                    pre_prompts=[(long_prompt[:950], False, ()), (prompt, False, ())],
                )
            self.assertEqual([outcome.sampled_tokens for outcome in outcomes], [74, 100])
            self.assertIs(eng._sampler._proc, worker)

    def test_seeded_split_preserves_the_original_batch_growth_policy(self) -> None:
        with self._shared_session() as (eng, session, _, long_prompt, _):
            requests = [
                {"prompts": [{"messages": []}], "max_tokens": 100, "stop": [], "seed": 3},
                {"prompts": [{"messages": []}], "max_tokens": 100, "stop": []},
            ]
            worker = eng._sampler._proc
            # Force the sequential path to exercise both the seeded request
            # and the remaining unseeded request against the same budget.
            with mock.patch.object(eng, "_uses_shared_rng", return_value=True):
                outcomes = session.sample_batch(
                    0, requests, weights="current",
                    pre_prompts=[(long_prompt[:950], False, ()), (long_prompt[:980], False, ())],
                )
            self.assertEqual([outcome.sampled_tokens for outcome in outcomes], [74, 44])
            self.assertIs(eng._sampler._proc, worker)

    def test_strict_budgets_use_the_restarted_worker_profile(self) -> None:
        from grad_trainer.errors import RecipeDataError

        with self._shared_session() as (eng, session, _, long_prompt, _):
            sampler = eng._sampler
            eng.sample([long_prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(eng.sample_max_len(), 2048)
            sampler._proc.kill()
            sampler._proc.wait(timeout=5)
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                result = session._sample(
                    {"prompts": [{"messages": []}], "max_tokens": 100, "stop": []},
                    weights="current", abort=None, seed=3, pre_prompts=[(long_prompt[:1380], False, ())],
                )
            self.assertEqual(result[0][2], 20)
            sampler.close()
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_shrink"}):
                with self.assertRaisesRegex(RecipeDataError, "1100"):
                    session.validate_sample_prompts(
                        {"prompts": [{"tokens": long_prompt[:1200]}], "max_tokens": 2},
                        [(long_prompt[:1200], False, ())],
                    )
            self.assertEqual(eng.sample_max_len(), 1100)

    def test_continuation_grows_solo_cache_only_when_no_token_fits(self) -> None:
        with self._shared_session() as (eng, session, _, long_prompt, _):
            sampler = eng._sampler
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                eng.sample([long_prompt[:1200]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(eng.sample_max_len(), 1400)
            worker = sampler._proc

            def resume(*lengths: int) -> list[int]:
                results = session._sample(
                    {"prompts": [{"continue": {}} for _ in lengths], "max_tokens": 2},
                    weights="current", abort=None, seed=3,
                    pre_prompts=[([long_prompt[0]] * length, False, ()) for length in lengths],
                )
                return [sampled for _, _, sampled in results]

            self.assertEqual(resume(1500), [0])  # growth is still throttled
            sampler._solo_context = replace(sampler._solo_context, retry_after=0.0)
            self.assertEqual(resume(1399, eng.max_len), [1, 0])
            self.assertIs(sampler._proc, worker)
            self.assertEqual(resume(1500, eng.max_len), [2, 0])
            self.assertEqual(eng.sample_max_len(), 2048)

    def test_optional_continuation_does_not_restart_a_worker_needed_by_other_prompts(self) -> None:
        with self._shared_session() as (eng, session, _, long_prompt, _):
            sampler = eng._sampler
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                eng.sample([long_prompt[:1200]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            sampler._solo_context = replace(sampler._solo_context, retry_after=0.0)
            worker = sampler._proc
            continuation = {"continue": {}}
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "fail_init"}):
                session.validate_sample_prompts(
                    {"prompts": [continuation], "max_tokens": 2}, [(long_prompt, False, ())]
                )
                for short in ({"tokens": long_prompt[:1300]}, {"messages": []}, continuation):
                    results = session._sample(
                        {"prompts": [short, continuation], "max_tokens": 2},
                        weights="current", abort=None, seed=3,
                        pre_prompts=[(long_prompt[:1300], False, ()), (long_prompt, False, ())],
                    )
                    self.assertEqual([sampled for _, _, sampled in results], [2, 0])
                    self.assertEqual(results[1][0]["samples"][0]["finish_reason"], "context_full")
            self.assertIs(sampler._proc, worker)

    def test_hard_capped_continuation_never_starts_a_worker(self) -> None:
        with self._shared_session() as (eng, session, _, long_prompt, _):
            sampler = eng._sampler
            sampler.close()
            with mock.patch.dict(os.environ, {"GRAD_VLLM_MAX_MODEL_LEN": "1024", "FAKE_VLLM_MODE": "fail_init"}):
                result = session._sample(
                    {"prompts": [{"continue": {}}], "max_tokens": 2},
                    weights="current", abort=None, seed=3, pre_prompts=[(long_prompt, False, ())],
                )
            self.assertEqual(result[0][0]["samples"][0]["finish_reason"], "context_full")
            self.assertIsNone(sampler._proc)
            self.assertIsNotNone(eng.model)

    def test_failed_first_early_probe_does_not_commit_a_profile(self) -> None:
        from grad_trainer.errors import RecipeDataError

        with self._shared_session() as (eng, session, _, long_prompt, req):
            sampler = eng._sampler
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                with self.assertRaises(RecipeDataError):
                    session.validate_sample_prompts(req, [(long_prompt, False, ())])
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_oom"}):
                with self.assertRaises(RecipeDataError):
                    eng.sample([long_prompt[:1200]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertIsNone(sampler._solo_context.last)
            self.assertEqual(eng.sample_max_len(), 1024)

    def test_failed_growth_and_restart_back_off_independently(self) -> None:
        from grad_trainer.errors import RecipeConfigError

        with self._shared_session() as (eng, _, prompt, long_prompt, _):
            sampler = eng._sampler
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                eng.sample([long_prompt[:1200]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            sampler._solo_context = replace(sampler._solo_context, retry_after=0.0)
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "fail_init"}):
                with self.assertRaises(RecipeConfigError):
                    eng.sample_max_len(1502)
            sampler._init_error_until = 0.0
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(eng.sample_max_len(), 1400)
            self.assertEqual(sampler._solo_context.target, 2048)

    def test_shared_growth_fallback_keeps_minimum_until_recovery(self) -> None:
        with self._shared_session() as (eng, _, _, long_prompt, _):
            sampler = eng._sampler
            sampler.close()
            sampler._shared_context = replace(sampler._shared_context, target=2048)
            # Both launch sizes get a KV hint below the 1024-token minimum.
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "warm_shrink"}):
                eng.sample([long_prompt[:1000]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertTrue(sampler._vllm_only)
            self.assertEqual(eng.sample_max_len(), 2048)

    def test_rejected_solo_growth_keeps_cooldown_for_early_retry(self) -> None:
        from grad_trainer.errors import RecipeDataError

        with self._shared_session() as (eng, session, _, long_prompt, req):
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                eng.sample([long_prompt[:1200]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            sampler = self._score_and_replan(eng)
            sampler._solo_context = replace(sampler._solo_context, retry_after=0.0)
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "grow_oom"}):
                with self.assertRaises(RecipeDataError):
                    session.validate_sample_prompts(req, [(long_prompt, False, ())])
            self.assertEqual(sampler._solo_probe_limit, 1400)
            # The next request fits the fallback. It must not probe 2048 again.
            eng.sample([long_prompt[:1300]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(eng.sample_max_len(), 1400)
            self.assertEqual(sampler._solo_context.target, 2048)

    def test_shared_restart_respects_lower_explicit_context_limit(self) -> None:
        with self._shared_session() as (eng, _, _, _, _):
            sampler = eng._sampler
            sampler.close()
            with mock.patch.dict(os.environ, {"GRAD_VLLM_MAX_MODEL_LEN": "900"}):
                sampler.ensure_ready()
                self.assertEqual(eng.sample_max_len(), 900)
                self.assertFalse(sampler._vllm_only)
                self.assertIsNotNone(eng.model)

    def test_solo_growth_preserves_working_size_across_scoring(self) -> None:
        from grad_trainer.errors import RecipeDataError

        with self._shared_session() as (eng, session, prompt, long_prompt, req):
            # A successful early retry must remain usable across scoring.
            sampler = eng._sampler
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                with self.assertRaises(RecipeDataError):
                    session.validate_sample_prompts(req, [(long_prompt, False, ())])
            # A larger launch now fails outright. The early retry can use
            # the measured size directly without a second growth attempt.
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "grow_oom"}):
                eng.sample([long_prompt[:1200]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertFalse(sampler._early_probe_used)
            self.assertEqual(sampler._solo_retry_after, 0.0)
            sampler = self._score_and_replan(eng)
            eng.sample([long_prompt[:1200]], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(eng.sample_max_len(), 1400)
            self.assertEqual(eng.sample_max_len(1502), 1400)

            # A preference alone never restarts a working solo cache. A real
            # growth attempt must retry 1400 before accepting anything smaller.
            for failure in ("grow_oom", "grow_kv", "grow_short"):
                with self.subTest(failure=failure), mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": failure}):
                    sampler._solo_context = replace(sampler._solo_context, retry_after=0.0)
                    worker = sampler._proc
                    self.assertEqual(eng.sample_max_len(500, 2048), 1400)
                    self.assertIs(sampler._proc, worker)
                    self.assertEqual(eng.sample_max_len(1502), 1400)
                    self.assertIsNot(sampler._proc, worker)
                    self.assertEqual(sampler._solo_context.target, 2048)
                    self.assertGreater(sampler._solo_context.retry_after, time.monotonic() + 250)
                    worker = sampler._proc
                    self.assertEqual(eng.sample_max_len(1502), 1400)
                    self.assertIs(sampler._proc, worker)

            # Growth backoff must not prevent fallback to the working solo size.
            sampler = self._score_and_replan(eng)
            self.assertEqual(sampler._solo_context.last, 1400)
            self.assertEqual(sampler._solo_context.target, 2048)
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "warm_oom"}):
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertTrue(sampler._vllm_only)
            self.assertEqual(eng.sample_max_len(), 1400)
            sampler._warm_retry_after = 0.0
            sampler._solo_context = replace(sampler._solo_context, retry_after=0.0)
            eng.sample([long_prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(eng.sample_max_len(), 2048)

    def test_shared_cache_recovery_keeps_last_size_and_growth_target(self) -> None:
        from grad_trainer.errors import RecipeConfigError, RecipeDataError

        with self._shared_session() as (eng, session, prompt, long_prompt, req):
            eng.sample([long_prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            sampler = self._score_and_replan(eng)
            sampler.ensure_ready()
            worker = sampler._proc
            self.assertEqual(sampler._solo_context.last, 2048)
            for failure in ("solo_oom", "solo_short", "solo_oom_shrink"):
                sampler._solo_retry_after = 0.0  # expire the previous probe's backoff
                with self.subTest(failure=failure), mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": failure}):
                    with self.assertRaises(RecipeDataError):
                        session.validate_sample_prompts(req, [(long_prompt, False, ())])
                    self.assertIsNot(eng._sampler._proc, worker)
                    worker = eng._sampler._proc
                    self.assertIsNotNone(eng.model)
                    limit = 900 if failure == "solo_oom_shrink" else 1024
                    self.assertEqual(eng.sample_max_len(), limit)
                    self.assertIsNone(sampler._init_error)
                    self.assertEqual(sampler._solo_context.last, 2048)
                    self.assertGreater(sampler._solo_retry_after, time.monotonic())
                    # Batch validation and execution may ask for the same budget twice.
                    with self.assertRaises(RecipeDataError):
                        session.validate_sample_prompts(req, [(long_prompt, False, ())])
                    chat = {"prompts": [{"messages": []}], "max_tokens": 2}
                    rendered = [([prompt[0]] * (limit - 1), False, ())]
                    session.validate_sample_prompts(chat, rendered)
                    result = session._sample(chat, weights="current", abort=None, seed=3, pre_prompts=rendered)
                    self.assertEqual(result[0][2], 1)
                    samples = eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
                    self.assertEqual(len(samples[0][0]["tokens"]), 2)
                    self.assertIs(eng._sampler._proc, worker)

            # A larger shared cache can be retried after the cooldown.
            sampler.close()
            sampler._shared_context = replace(sampler._shared_context, retry_after=0.0)
            sampler._solo_retry_after = 0.0
            sampler.ensure_ready()
            self.assertEqual(eng.sample_max_len(), 1024)

            # A short shared restart followed by a failed solo attempt must
            # preserve the previously working target for the next recovery.
            sampler.close()
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_oom_warm_short"}):
                with self.assertRaises(RecipeConfigError):
                    sampler.ensure_ready()
            self.assertEqual(sampler._shared_context.target, 1024)
            eng.ensure_torch_model()  # scoring makes the shared plan the next startup
            self.assertIs(eng._sampler, sampler)
            sampler._init_error_until = sampler._solo_retry_after = 0.0
            sampler.ensure_ready()
            self.assertFalse(sampler._vllm_only)
            self.assertEqual(eng.sample_max_len(), 1024)

            # When neither worker started, repeated queries must not report
            # stale limits or launch another worker until backoff expires.
            log = self.tmpdir() / "failures.jsonl"
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "fail_init", "FAKE_VLLM_LOG": str(log)}):
                with self.assertRaisesRegex(RecipeConfigError, "Shared vLLM worker recovery failed"):
                    session.validate_sample_prompts(req, [(long_prompt, False, ())])
                with self.assertRaisesRegex(RecipeConfigError, "Shared vLLM worker recovery failed"):
                    eng.sample_max_len()
                with self.assertRaisesRegex(RecipeConfigError, "Shared vLLM worker recovery failed"):
                    eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            cmds = [e["msg"] for e in _read_events(log) if e["event"] == "cmd"]
            self.assertEqual([m["gpu_memory_utilization"] for m in cmds if m["cmd"] == "init"], [0.9, 0.75])
            self.assertEqual(sampler._warm_retry_after, 0.0)
            self.assertGreater(sampler._init_error_until, time.monotonic())
            sampler._init_error_until = sampler._solo_retry_after = 0.0
            # PyTorch is still loaded. Shared startup can now fit a smaller
            # cache and should keep serving even if solo is still unavailable.
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_oom_shrink"}):
                self.assertEqual(eng.sample_max_len(len(prompt) + 2), 900)
                eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertIsNone(sampler._init_error)
            self.assertIsNotNone(eng.model)
            sampler.close()
            sampler._shared_context = replace(sampler._shared_context, retry_after=0.0)
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "warm_large_oom"}):
                sampler.ensure_ready()
            self.assertEqual(eng.sample_max_len(), 900)
            self.assertIsNotNone(eng.model)
            sampler.close()
            sampler.ensure_ready()
            self.assertEqual(eng.sample_max_len(), 900)
            sampler._solo_retry_after = 0.0
            eng.sample([long_prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(eng.sample_max_len(), 2048)
            self.assertIsNone(eng.model)

            # Preserve both the working shared size and the growth target.
            sampler = self._score_and_replan(eng)
            self.assertEqual(sampler._shared_context.last, 900)
            self.assertEqual(sampler._shared_context.target, 1024)
            sampler.ensure_ready()
            self.assertEqual(eng.sample_max_len(), 900)
            sampler.close()
            sampler._shared_context = replace(sampler._shared_context, retry_after=0.0)
            sampler.ensure_ready()
            self.assertEqual(eng.sample_max_len(), 1024)

    def test_failed_torch_reload_keeps_both_startup_plans(self) -> None:
        from grad_trainer.errors import RecipeConfigError

        with self._shared_session() as (eng, session, prompt, long_prompt, req):
            sampler = eng._sampler

            # A broken PyTorch reload must not prevent solo generation once
            # startup can be retried.
            def fail_both() -> None:
                with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_oom"}), mock.patch.object(
                    eng.runtime.adapter, "load", side_effect=RuntimeError("torch unavailable")
                ):
                    with self.assertRaisesRegex(RecipeConfigError, "torch unavailable"):
                        session.validate_sample_prompts(req, [(long_prompt, False, ())])
                self.assertIsNone(eng.model)
                sampler._init_error_until = sampler._solo_retry_after = 0.0

            # If scoring is the next operation after both startup attempts
            # fail, reloading torch must preserve the solo fallback.
            sampler.close()
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "fail_init"}):
                with self.assertRaises(RecipeConfigError):
                    sampler.ensure_ready()
            self.assertIsNone(eng.model)
            eng.ensure_torch_model()
            self.assertIs(eng._sampler, sampler)
            self.assertEqual(eng.sample_batch_tokens, sampler._vllm_batch_tokens)
            self.assertIsNotNone(sampler._solo_plan)
            sampler._init_error_until = sampler._solo_retry_after = 0.0
            sampler.ensure_ready()

            fail_both()
            # With PyTorch absent we try solo first. If it still fails, a
            # recovered torch loader should let this very request run shared.
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_oom"}):
                samples = eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(len(samples[0][0]["tokens"]), 2)
            self.assertIsNotNone(eng.model)
            self.assertFalse(sampler._vllm_only)
            self.assertIsNotNone(sampler._solo_plan)
            sampler._solo_retry_after = 0.0

            fail_both()
            with mock.patch.object(eng.runtime.adapter, "load", side_effect=AssertionError("unexpected torch reload")):
                samples = eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            self.assertEqual(len(samples[0][0]["tokens"]), 2)
            self.assertTrue(sampler._vllm_only)

    def test_strict_replan_retries_original_worker_on_oom_or_lost_context(self) -> None:
        import torch

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import LoraEngine
        from grad_trainer.models import resolve_model
        from grad_trainer.sampler import SampleItem, _GiB

        resolved = resolve_model(QWEN_ID)
        real_load = tc.load_causal_lm

        def load_cpu(res: Any, dev: Any, *, packed: bool = False) -> Any:
            return real_load(res, torch.device("cpu"), packed=packed)

        for failure in ("warm_oom", "warm_short"):
            root = self.tmpdir()
            log = root / "worker.jsonl"
            env = {"GRAD_SAMPLER": "vllm", "FAKE_VLLM_MODE": failure, "FAKE_VLLM_LOG": str(log)}
            with self.subTest(failure=failure), mock.patch.dict(os.environ, env), mock.patch(
                "torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=80 * _GiB)
            ), mock.patch("grad_trainer.sampler._vllm_importable", return_value=True), mock.patch(
                "grad_trainer.sampler._cuda_memory_bytes", return_value=(80 * _GiB, 78 * _GiB)
            ), mock.patch.object(tc, "load_causal_lm", new=load_cpu):
                eng = LoraEngine.load(
                    QWEN_ID, ADAPTER, device=torch.device("cuda", 0), seed=3, resolved=resolved, sample_only=True
                )
                self.addCleanup(eng.close)
                eng._sampler._worker_script = _write_fake_worker(root)
                limit = eng.sample_max_len()
                prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
                eng.ensure_torch_model()
                self.assertIsNotNone(eng.model)
                self.assertEqual(eng.sample_max_len(), limit)
                eng.device = torch.device("cpu")
                items = [
                    SampleItem(prompt, 1, 0, 1.0, 1.0, [], [], 1, prompt_logprobs=True),
                    SampleItem(prompt, 1, 2, 1.0, 1.0, [], [], 2),
                ]
                scores, generated = eng.sample_many(items)
                self.assertEqual(len(scores[0]["prompt_logprobs"]), len(prompt))
                self.assertTrue(generated[0]["tokens"])
                self.assertIsNone(eng.model)
                self.assertEqual(eng.sample_max_len(), limit)
                self.assertTrue(eng._sampler._vllm_only)
                cmds = [e["msg"] for e in _read_events(log) if e["event"] == "cmd"]
                self.assertEqual([m["gpu_memory_utilization"] for m in cmds if m["cmd"] == "init"], [0.9, 0.75, 0.9])
                self.assertEqual(sum(m["cmd"] == "sample" for m in cmds), 1)
                eng.close()

    def test_strict_worker_restarts_after_scoring_without_rewinding_rng(self) -> None:
        import weakref
        from types import SimpleNamespace

        import numpy as np
        import torch

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import LoraEngine
        from grad_trainer.losses import Datum
        from grad_trainer.models import resolve_model
        from grad_trainer.sampler import _GiB

        resolved = resolve_model(QWEN_ID)
        real_load = tc.load_causal_lm

        def load_cpu(res: Any, dev: Any, *, packed: bool = False) -> Any:
            return real_load(res, torch.device("cpu"), packed=packed)

        with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "vllm"}), mock.patch(
            "torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=80 * _GiB)
        ), mock.patch("grad_trainer.sampler._vllm_importable", return_value=True), mock.patch(
            "grad_trainer.sampler._cuda_memory_bytes", return_value=(80 * _GiB, 78 * _GiB)
        ), mock.patch.object(tc, "load_causal_lm", new=load_cpu):
            eng = LoraEngine.load(
                QWEN_ID, ADAPTER, device=torch.device("cuda", 0), seed=3, resolved=resolved, sample_only=True
            )
            self.addCleanup(eng.close)
            eng._sampler._worker_script = _write_fake_worker(self.tmpdir())
            prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
            eng.take_snapshot(1)
            eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0)
            rng = torch.get_rng_state()
            eng.device = torch.device("cpu")  # no second vLLM plan is possible
            original_budgets = (eng.micro_batch_tokens, eng.sample_batch_tokens)
            with mock.patch.object(eng.runtime.adapter, "attach", side_effect=RuntimeError("attach failed")):
                with self.assertRaisesRegex(RuntimeError, "attach failed"):
                    eng.ensure_torch_model()
            self.assertEqual((eng.micro_batch_tokens, eng.sample_batch_tokens), original_budgets)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            eng.forward([Datum(tokens=np.array(prompt))], weights="snapshot:1")
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            ref = weakref.ref(eng.model)
            self.assertEqual(eng.sample_max_len(), eng._sampler._known_max_model_len)
            self.assertIsNone(eng._sampler._proc)
            self.assertIsNotNone(ref())
            out = eng.sample([prompt], num_samples=1, max_tokens=2, temperature=1, top_p=1.0, weights="snapshot:1")
            self.assertIsNone(ref())
            self.assertTrue(out[0][0]["tokens"])
            self.assertFalse(torch.equal(torch.get_rng_state(), rng))
            scored = eng.sample([prompt], num_samples=1, max_tokens=1, temperature=0.5, top_p=1.0, prompt_logprobs=True)
            self.assertEqual(len(scored[0][0]["prompt_logprobs"]), len(prompt))

    def test_sample_only_cuda_skips_torch_load_and_loads_lazily_on_forward(self) -> None:
        from types import SimpleNamespace

        import numpy as np
        import torch

        from grad_trainer.backends import torch_common as tc
        from grad_trainer.engine import LoraEngine
        from grad_trainer.losses import Datum
        from grad_trainer.models import resolve_model
        from grad_trainer.sampler import HFSampler, VLLMSampler, _GiB

        resolved = resolve_model(QWEN_ID)
        fake_props = SimpleNamespace(total_memory=80 * _GiB)

        def fake_load_causal_lm(res: Any, dev: Any, *, packed: bool = False) -> Any:
            return real_load(res, torch.device("cpu"), packed=packed)

        real_load = tc.load_causal_lm
        with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "auto"}), mock.patch(
            "torch.cuda.get_device_properties", return_value=fake_props
        ), mock.patch("grad_trainer.sampler._vllm_importable", return_value=True), mock.patch(
            "grad_trainer.sampler._cuda_memory_bytes", return_value=(80 * _GiB, 78 * _GiB)
        ), mock.patch("grad_trainer.sampler._available_host_ram_bytes", return_value=200 * _GiB), mock.patch(
            "grad_trainer.backends.torch_common.load_causal_lm", side_effect=fake_load_causal_lm
        ) as mock_load:
            eng = LoraEngine.load(
                QWEN_ID,
                ADAPTER,
                device=torch.device("cuda", 0),
                seed=3,
                resolved=resolved,
                sample_only=True,
            )
            # Duplicate PyTorch weights were NOT loaded on GPU.
            self.assertEqual(mock_load.call_count, 0)
            self.assertIsNone(eng.model)
            self.assertIsNone(eng.lm)
            self.assertIsInstance(eng._sampler, VLLMSampler)
            assert isinstance(eng._sampler, VLLMSampler)
            self.assertEqual(eng._sampler.memory_mode, "coresident")
            self.assertEqual(eng._sampler.gpu_memory_utilization, 0.9)

            # Metadata, token validation, stop ids, snapshots, and adapter resolution work without PyTorch.
            prompt = eng.prompt_tokens([{"role": "user", "content": "Hi"}])
            eng.check_tokens([prompt], "prompts")
            self.assertTrue(eng.stop_ids())
            eng.take_snapshot(1)
            self.assertIsNone(eng._sampler._resolve_lora("current"))
            self.assertIsNone(eng._sampler._resolve_lora("base"))
            self.assertIsNone(eng._sampler._resolve_lora("snapshot:1"))

            ext_dir = self.tmpdir() / "ext_adapter"
            ext_dir.mkdir()
            eng.register_external_adapter("artifact:demo", ext_dir)
            ext_spec = eng._sampler._resolve_lora("artifact:demo")
            self.assertIsNotNone(ext_spec)
            assert ext_spec is not None
            self.assertEqual(ext_spec["path"], str(ext_dir))

            # Run the subprocess protocol before switching to a real CPU forward.
            worker = eng._sampler
            worker._worker_script = _write_fake_worker(self.tmpdir())
            self.addCleanup(eng.close)
            out = eng.sample([prompt], num_samples=1, max_tokens=2, temperature=0, top_p=1.0, seed=7)
            self.assertTrue(out[0][0]["tokens"])
            # Auto mode should restart directly at a recently reduced cache.
            self.assertEqual(worker.max_model_len, 2048)
            worker.close()
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "solo_medium"}):
                worker.ensure_ready()
            self.assertEqual(worker.max_model_len, 1400)
            worker.close()
            worker.ensure_ready()
            self.assertEqual(worker.max_model_len, 1400)
            self.assertEqual(mock_load.call_count, 0)
            proc = worker._proc
            self.assertIsNotNone(proc)
            eng.device = torch.device("cpu")
            lps, _ = eng.forward([Datum(tokens=np.array(prompt))], weights="snapshot:1")
            self.assertEqual(mock_load.call_count, 1)
            self.assertIsNotNone(proc.poll())
            self.assertEqual(eng.sample_batch_tokens, worker._hf_sample_batch_tokens)
            self.assertIsNotNone(eng.model)
            self.assertEqual(len(lps[0]), len(prompt))
            self.assertIsInstance(eng._sampler, HFSampler)
            eng.close()

        # Starting sample_only from an adapter directory resolves directly without loading PyTorch.
        trained_eng = engine()
        art_dir = self.tmpdir() / "init_art"
        trained_eng.export_peft(art_dir)
        with mock.patch.dict(os.environ, {"GRAD_SAMPLER": "auto"}), mock.patch(
            "torch.cuda.get_device_properties", return_value=fake_props
        ), mock.patch("grad_trainer.sampler._vllm_importable", return_value=True), mock.patch(
            "grad_trainer.sampler._cuda_memory_bytes", return_value=(80 * _GiB, 78 * _GiB)
        ), mock.patch("grad_trainer.sampler._available_host_ram_bytes", return_value=200 * _GiB), mock.patch(
            "grad_trainer.backends.torch_common.load_causal_lm", side_effect=fake_load_causal_lm
        ) as mock_load:
            adapted = LoraEngine.load(
                QWEN_ID,
                ADAPTER,
                device=torch.device("cuda", 0),
                seed=3,
                adapter_dir=art_dir,
                resolved=resolved,
                sample_only=True,
            )
            self.assertEqual(mock_load.call_count, 0)
            self.assertIsNone(adapted.model)
            assert isinstance(adapted._sampler, VLLMSampler)
            adapted.take_snapshot(2)
            cur = adapted._sampler._resolve_lora("current")
            ini = adapted._sampler._resolve_lora("initial")
            snp = adapted._sampler._resolve_lora("snapshot:2")
            self.assertIsNotNone(cur)
            assert cur is not None and ini is not None and snp is not None
            self.assertEqual(cur["path"], str(art_dir))
            self.assertEqual(cur["id"], ini["id"])
            self.assertEqual(cur["id"], snp["id"])
            self.assertIsNone(adapted._sampler._resolve_lora("base"))
            # An init failure should fall back once and preserve the starting
            # adapter and its snapshots, even after the subprocess exits.
            adapted._sampler._worker_script = _write_fake_worker(self.tmpdir())
            self.addCleanup(adapted.close)
            adapted.device = torch.device("cpu")
            with mock.patch.dict(os.environ, {"FAKE_VLLM_MODE": "fail_init"}):
                result = adapted.sample(
                    [prompt], num_samples=1, max_tokens=2, temperature=0, top_p=1.0, weights="snapshot:2"
                )
            self.assertTrue(result[0][0]["tokens"])
            self.assertTrue(adapted.params)
            self.assertEqual(set(adapted.snapshots[2]), set(adapted.params))
            self.assertEqual(mock_load.call_count, 1)
            self.assertIsInstance(adapted._sampler._fallback, HFSampler)
            adapted.close()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
