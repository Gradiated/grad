"""client.trainers against a fake trainer server: seqs, futures, retries, errors, tensors and CustomLoss."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import importlib.util
import json
import struct
import threading
import unittest
from typing import Any
from unittest import mock

from _fakes import Reply, Sent, json_reply, make_client, problem, reset

import grad
from grad import Datum, Record, TrainerOpError, losses, optim
from grad import trainers as tr
from grad.recipes import SFTRecipe

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
TID = "trn_0123456789abcdef01234567"


def f32(values: list[float]) -> dict[str, str]:
    return {"dtype": "float32", "b64": base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()}


def i32(values: list[int]) -> dict[str, str]:
    return {"dtype": "int32", "b64": base64.b64encode(struct.pack(f"<{len(values)}i", *values)).decode()}


def unpack(tensor: dict[str, str]) -> list[float]:
    raw = base64.b64decode(tensor["b64"])
    return list(struct.unpack(f"<{len(raw) // 4}{'i' if tensor['dtype'] == 'int32' else 'f'}", raw))


def trainer_json(**over: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": TID,
        "name": "t",
        "model": "test/tiny-qwen3",
        "adapter": {"kind": "lora", "rank": 8, "alpha": 16},
        "status": "ready",
        "step": 0,
        "next_seq": 1,
        "pending_ops": 0,
        "usage": {"tokens": 0, "cost_usd": 0},
        "max_cost_usd": 5,
        "reserved_cost_usd": 0,
        "price_per_million_tokens": 0.5,
        "idle_timeout_s": 300,
        "max_seq_len": 8192,
        "last_checkpoint": None,
        "created_at": "2026-11-29T12:00:00.000Z",
    }
    out.update(over)
    return out


RESULTS: dict[str, Any] = {
    "forward_backward": {"type": "forward_backward", "loss": 1.5, "loss_sum": 3.0, "weight_sum": 2.0, "metrics": {"tokens": 3, "trained_tokens": 2, "token_accuracy": 0.5}},
    "optim_step": {"type": "optim_step", "step": 1, "grad_norm": 0.3, "skipped": False},
    "sample": {"type": "sample", "results": [{"prompt_tokens": i32([5, 6]), "samples": [{"tokens": i32([7, 8]), "logprobs": f32([-0.5, -0.25]), "text": "hi", "finish_reason": "length"}]}]},
    "save_state": {"type": "save_state", "checkpoint": {"id": "ckpt_1", "step": 1}},
    "export": {"type": "export", "artifact": {"id": "art_1", "name": "my-lora", "version": "2026-11-29-1"}},
    "render": {"type": "render", "data": [{"tokens": i32([5, 6, 7]), "weights": f32([0, 0, 1]), "truncated": False}]},
    "snapshot": {"type": "snapshot", "snapshot": {"seq": 1, "step": 0}},
}


class FakeTrainerServer:
    """A grad-server stand-in for one trainer: ops queue on POST and finish when ``finish`` says so."""

    def __init__(self, client_clock: Any, next_seq: int = 1) -> None:
        self.clock = client_clock
        self.next_seq = next_seq
        self.ops: dict[int, dict[str, Any]] = {}
        self.bodies: dict[int, bytes] = {}
        self.status = "ready"
        self.auto = True  # finish every op when polled
        self.finish_on_get = False  # finish an op on its per-op long-poll only
        self.results: dict[str, Any] = dict(RESULTS)
        self.post_faults: list[Any] = []  # replies (or exceptions) for the next op POSTs, before the real answer
        self.forward_logprobs: list[dict[str, str]] = []
        self.storage: dict[str, Any] = {}
        self.lane_ops: dict[str, dict[str, Any]] = {}
        self.lane_bodies: dict[str, dict[str, Any]] = {}
        self.lane_faults: list[Any] = []
        self.released: list[int] = []
        self.waits: list[list[str]] = []
        self.endpoint_tokens: list[dict[str, Any]] = []
        self.session_trajectories: dict[str, list[dict[str, Any]]] = {}
        self.endpoint_base_url: str | None = None
        self._lock = threading.Lock()

    def finish(self, seq: int, *, result: Any = None, error: dict[str, Any] | None = None, result_url: str | None = None) -> None:
        op = self.ops[seq]
        op["status"] = "failed" if error else "done"
        op["error"] = error
        op["result_url"] = result_url
        if not error and result_url is None:
            op["result"] = result if result is not None else self._result(op)

    def _result(self, op: dict[str, Any]) -> Any:
        if op["type"] == "forward":
            return {"type": "forward", "logprobs": self.forward_logprobs, "loss": None, "loss_sum": None, "weight_sum": None, "metrics": None}
        return self.results[op["type"]]

    def lane(self, sent: Sent) -> Reply | None:
        """The snapshot routes and ops/wait (sample-lane ops have an id, no seq)."""
        path = sent.path
        base = f"/v1/trainers/{TID}/snapshots"
        if sent.method == "POST" and path.startswith(base) and path.endswith("/sample"):
            body = sent.json
            key = body["request_key"]
            if self.lane_faults:
                fault = self.lane_faults.pop(0)
                if isinstance(fault, tuple):
                    self._lane_insert(int(path.split("/")[-2]), key, body)
                    return fault[1]
                return fault
            for op in self.lane_ops.values():
                if op["request_key"] == key:
                    return json_reply(op, 200)
            return json_reply(self._lane_insert(int(path.split("/")[-2]), key, body), 202)
        if sent.method == "DELETE" and path.startswith(base + "/"):
            seq = int(path.rsplit("/", 1)[1])
            self.released.append(seq)
            return json_reply({"trainer_id": TID, "seq": seq, "step": 0, "status": "released", "created_at": "t", "last_sample_at": None, "released_at": "t"})
        if sent.method == "GET" and path == base:
            return json_reply({"data": [{"trainer_id": TID, "seq": 3, "step": 2, "status": "live", "created_at": "t", "last_sample_at": None, "released_at": None}]})
        if sent.method == "POST" and path == f"/v1/trainers/{TID}/ops/wait":
            ids = sent.json["ids"]
            self.waits.append(ids)
            by_id = {op["id"]: op for op in [*self.ops.values(), *self.lane_ops.values()]}
            if self.auto:
                for i in ids:
                    op = by_id.get(i)
                    if op is not None and op["status"] == "queued":
                        if op["seq"] is None:
                            op.update(status="done", result=self.lane_result(op))
                        else:
                            self.finish(op["seq"])
            done = [by_id[i] for i in ids if i in by_id and by_id[i]["status"] in ("done", "failed")]
            if not done:
                self.clock.now += float(sent.json["wait_s"])
            return json_reply({"data": done})
        return None

    def _lane_insert(self, snapshot_seq: int, key: str, body: dict[str, Any]) -> dict[str, Any]:
        n = len(self.lane_ops) + 1
        op = {"id": f"op_lane{n:020d}", "trainer_id": TID, "seq": None, "lane": "sample", "snapshot_seq": snapshot_seq, "request_key": key, "type": "sample", "status": "queued", "result_url": None, "error": None, "usage": {"tokens": 9, "cost_usd": 0.002}, "compute_ms": None}
        self.lane_ops[op["id"]] = op
        self.lane_bodies[op["id"]] = body
        return dict(op)

    def lane_result(self, op: dict[str, Any]) -> Any:
        body = self.lane_bodies[op["id"]]
        prompt = body["prompts"][0]
        if "continue" in prompt:
            prompt_tokens = unpack(prompt["continue"]["tokens"]) + [50, 51]
        else:
            prompt_tokens = [5, 6]
        msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": "{}"}}]}
        return {"type": "sample", "results": [{"prompt_tokens": i32(prompt_tokens), "reset": False, "samples": [{"tokens": i32([7, 8]), "logprobs": f32([-0.5, -0.25]), "text": "x", "finish_reason": "stop", "message": msg, "parsed": True}]}]}

    def __call__(self, sent: Sent) -> Reply | BaseException:
        with self._lock:
            return self._handle(sent)

    def _handle(self, sent: Sent) -> Reply | BaseException:
        path = sent.path
        if sent.url.startswith("https://storage.test/"):
            return json_reply(self.storage[sent.url])
        lane = self.lane(sent)
        if lane is not None:
            return lane
        if sent.method == "POST" and path == "/v1/trainers":
            return json_reply(trainer_json(next_seq=self.next_seq, status="queued"), 202)
        if sent.method == "GET" and path == f"/v1/trainers/{TID}":
            return json_reply(trainer_json(next_seq=self.next_seq, status=self.status))
        if sent.method == "POST" and path == f"/v1/trainers/{TID}/close":
            if not (sent.json or {}).get("abort"):
                self.status = "closed"
            return json_reply(trainer_json(next_seq=self.next_seq, status="ready"))
        if sent.method == "GET" and path == f"/v1/trainers/{TID}/ops":
            after = int(sent.query["after_seq"][0])
            if self.auto:
                for seq, op in self.ops.items():
                    if seq > after and op["status"] == "queued":
                        self.finish(seq)
            done = [op for seq, op in sorted(self.ops.items()) if seq > after and op["status"] in ("done", "failed")]
            if not done:
                self.clock.now += float(sent.query["wait"][0])
            return json_reply({"data": done, "next_cursor": None})
        if sent.method == "GET" and path.startswith(f"/v1/trainers/{TID}/ops/"):
            op_id = path.rsplit("/", 1)[1]
            op = next(o for o in self.ops.values() if o["id"] == op_id)
            if (self.auto or self.finish_on_get) and op["status"] == "queued":
                self.finish(op["seq"])
            return json_reply(op)
        if sent.method == "POST" and path == f"/v1/trainers/{TID}/endpoint-tokens":
            body = sent.json or {}
            snap_seq = body.get("snapshot_seq")
            token = f"grad_ep_fake_{len(self.endpoint_tokens) + 1}"
            self.endpoint_tokens.append({"token": token, "body": body})
            origin = (self.endpoint_base_url or "https://api.test").rstrip("/")
            prefix = f"{origin}/v1/trainers/{TID}/snapshots/{snap_seq}" if snap_seq is not None else f"{origin}/v1/trainers/{TID}"
            return json_reply(
                {
                    "token": token,
                    "expires_at": "2026-12-02T00:00:00.000Z",
                    "trainer_id": TID,
                    "snapshot_seq": snap_seq,
                    "openai_base_url": f"{prefix}/openai/v1",
                    "anthropic_base_url": f"{prefix}/anthropic",
                },
                201,
            )
        if sent.method == "GET" and path == f"/v1/trainers/{TID}/sessions":
            items = [t for ts in self.session_trajectories.values() for t in ts]
            return json_reply({"data": items})
        if sent.method == "GET" and path.startswith(f"/v1/trainers/{TID}/sessions/") and path.endswith("/trajectories"):
            sid = path[len(f"/v1/trainers/{TID}/sessions/") : -len("/trajectories")]
            return json_reply({"data": list(self.session_trajectories.get(sid, []))})
        if sent.method == "DELETE" and path == f"/v1/trainers/{TID}/sessions":
            count = sum(len(ts) for ts in self.session_trajectories.values())
            self.session_trajectories.clear()
            return json_reply({"cleared": count})
        if sent.method == "DELETE" and path.startswith(f"/v1/trainers/{TID}/sessions/"):
            sid = path[len(f"/v1/trainers/{TID}/sessions/") :]
            removed = len(self.session_trajectories.pop(sid, []))
            return json_reply({"cleared": removed})
        if sent.method == "POST" and path.startswith(f"/v1/trainers/{TID}/"):
            op_type = path.rsplit("/", 1)[1]
            body = sent.json
            seq = body["seq"]
            if self.post_faults:
                fault = self.post_faults.pop(0)
                if isinstance(fault, tuple):  # ("after", reply): create the op, then answer with the fault
                    self._insert(op_type, seq, sent.body or b"")
                    return fault[1]
                return fault
            if seq in self.ops:
                if self.bodies[seq] != sent.body:
                    return problem(409, "seq_conflict", f"Op seq {seq} already exists with a different body.")
                return json_reply(self.ops[seq], 200)
            if seq != self.next_seq:
                return problem(409, "seq_conflict", f"the next op must carry seq {self.next_seq}.")
            return json_reply(self._insert(op_type, seq, sent.body or b""), 202)
        raise AssertionError(f"unexpected {sent.method} {sent.url}")

    def _insert(self, op_type: str, seq: int, body: bytes) -> dict[str, Any]:
        op = {"id": f"op_{seq:024d}", "trainer_id": TID, "seq": seq, "type": op_type, "status": "queued", "result_url": None, "error": None, "usage": {"tokens": 0, "cost_usd": 0}}
        self.ops[seq] = op
        self.bodies[seq] = body
        self.next_seq = seq + 1
        return dict(op)


def setup(next_seq: int = 1, **kwargs: Any) -> tuple[grad.Trainer, FakeTrainerServer, Any]:
    holder: dict[str, FakeTrainerServer] = {}
    client, sender, clock = make_client(handler=lambda sent: holder["server"](sent), **kwargs)
    server = FakeTrainerServer(clock, next_seq)
    holder["server"] = server
    trainer = client.trainers.create("test/tiny-qwen3", max_cost_usd=5)
    return trainer, server, sender


def op_posts(sender: Any) -> list[Sent]:
    return [s for s in sender.sent if s.method == "POST" and s.path.rsplit("/", 1)[1] in RESULTS | {"forward": 0}]


class EncoderTrainerTests(unittest.TestCase):
    def test_wrong_trainer_kind_does_not_abort_a_replay(self) -> None:
        client = mock.Mock()
        client.wire.create_trainer.return_value = trainer_json()
        with self.assertRaisesRegex(ValueError, "Expected EncoderTrainer"):
            tr.Trainers(client).create_encoder(max_cost_usd=1)
        client.wire.close_trainer.assert_not_called()

    def test_handles_follow_the_task_through_the_whole_lifecycle(self) -> None:
        client = mock.Mock()
        trainers = tr.Trainers(client)
        client._transport.clock.monotonic.return_value = 0.0
        encoder = trainer_json(task="embedding", step=3, usage={"cost_usd": 0.25})
        client.wire.create_trainer.return_value = encoder
        client.wire.get_trainer.return_value = encoder
        client.wire.close_trainer.return_value = {**encoder, "status": "closed"}
        handle = trainers.create_encoder(max_cost_usd=1, total_steps=7, checkpoint_ttl_s=500)
        body = client.wire.create_trainer.call_args.args[0]
        self.assertEqual((body["total_steps"], body["checkpoint_ttl_s"]), (7, 500))
        for t in (handle, trainers.get(TID), trainers.resume_encoder("ckpt_123", max_cost_usd=1)):
            self.assertIsInstance(t, grad.TrainerSession)
            self.assertIsInstance(t, grad.EncoderTrainer)
            self.assertIs(t.refresh().wait_ready(), t)
            self.assertEqual((t.step, t.cost_usd), (3, 0.25))
            self.assertFalse(hasattr(t, "sample"))
        self.assertIsInstance(trainers.close(handle), grad.EncoderTrainer)
        client.wire.close_trainer.assert_called_with(TID, {"abort": False})

    def test_list_dispatches_each_record_and_accepts_older_servers(self) -> None:
        client = mock.Mock()
        client.wire.list_trainers.side_effect = [
            {"data": [trainer_json()], "next_cursor": "more"},
            {"data": [trainer_json(adapter={"kind": "encoder_full"})]},
        ]
        page = tr.Trainers(client).list()
        self.assertIsInstance(page.data[0], grad.Trainer)
        self.assertIsInstance(page.next_page().data[0], grad.EncoderTrainer)

    def test_invalid_encoder_input_does_not_submit(self) -> None:
        client = mock.Mock()
        handle = grad.EncoderTrainer.from_api(trainer_json(), client)
        with self.assertRaises(ValueError):
            handle.embed([" "])
        with self.assertRaises(ValueError):
            handle.forward_backward([{"query": "q"}])
        client.wire.submit_trainer_op.assert_not_called()


class SeqAndFutures(unittest.TestCase):
    def test_seqs_start_at_next_seq_and_one_poll_resolves_every_future(self) -> None:
        trainer, server, sender = setup(next_seq=5)
        server.auto = False
        fb = trainer.forward_backward([Datum(tokens=[1, 2, 3], weights=[0, 1, 1])])
        step = trainer.optim_step(optim.AdamW(lr=5e-4))
        sample = trainer.sample([[5, 6]], max_tokens=4)
        self.assertEqual([s.json["seq"] for s in op_posts(sender)], [5, 6, 7])
        self.assertEqual([fb.seq, step.seq, sample.seq], [5, 6, 7])
        for seq in (5, 6, 7):
            server.finish(seq)
        polls_before = len(sender.sent)
        self.assertEqual(fb.result().loss, 1.5)
        self.assertEqual(len(sender.sent), polls_before + 1)
        poll = sender.sent[-1]
        self.assertEqual(poll.query, {"after_seq": ["4"], "wait": ["30.0"], "limit": ["200"]})
        self.assertTrue(step.done() and sample.done())
        self.assertEqual(len(sender.sent), polls_before + 1)  # resolved by that one poll
        self.assertEqual(step.result().step, 1)
        self.assertEqual(sample.result().samples[0].text, "hi")
        self.assertEqual(repr(step), "Future(optim_step, seq=6, done)")
        self.assertEqual(fb.op_id, "op_000000000000000000000005")

    def test_waiting_on_the_last_of_many_queued_ops_takes_two_requests(self) -> None:
        # One list long-poll returns as soon as the lowest op finishes, so waiting on the last of
        # 20 queued ops took 20 polls (measured on the live stack). It long-polls that op instead,
        # then one list without waiting settles every earlier future.
        trainer, server, sender = setup()
        server.auto = False
        server.finish_on_get = True
        futs = [trainer.forward_backward([Datum(tokens=[1, 2], weights=[0, 1])]) for _ in range(20)]
        before = len(sender.sent)
        for seq in range(1, 20):  # ops finish in seq order: the earlier ones are done by then
            server.finish(seq)
        self.assertEqual(futs[-1].result().loss, 1.5)
        polls = sender.sent[before:]
        self.assertEqual([p.path.rsplit("/", 2)[-2:] for p in polls], [["ops", "op_000000000000000000000020"], [TID, "ops"]])
        self.assertEqual(polls[1].query["wait"], ["0"])
        self.assertTrue(all(f.done() for f in futs))
        self.assertEqual(len(sender.sent), before + 2)

    def test_done_asks_once_without_waiting(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        fut = trainer.save_state("s")
        self.assertFalse(fut.done())
        self.assertEqual(sender.sent[-1].query["wait"], ["0"])
        server.finish(1)
        self.assertTrue(fut.done())
        self.assertEqual(fut.result().checkpoint.id, "ckpt_1")

    def test_a_timeout_raises_and_the_future_stays_usable(self) -> None:
        trainer, server, _ = setup()
        server.auto = False
        fut = trainer.export()
        with self.assertRaises(grad.WaitTimeoutError) as ctx:
            fut.result(timeout=45)
        self.assertIs(ctx.exception.resource, fut)
        self.assertIn("seq 1", str(ctx.exception))
        server.finish(1)
        self.assertEqual(fut.result().artifact.ref, "my-lora@2026-11-29-1")
        self.assertIsNone(fut.exception())

    def test_a_later_op_finished_first_waits_on_the_lowest_by_id(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        first = trainer.forward([Datum(tokens=[1, 2])])
        second = trainer.optim_step(optim.AdamW(lr=1e-4))
        server.finish(2, error={"code": "trainer_closed", "message": "aborted"})
        server.forward_logprobs = [f32([0, -1])]
        server.finish_on_get = True  # the per-op long-poll finishes it
        self.assertEqual(list(first.result().logprobs[0]), [0.0, -1.0])
        self.assertIn(f"GET /v1/trainers/{TID}/ops/op_000000000000000000000001", sender.paths())
        self.assertIsInstance(second.exception(), TrainerOpError)

    def test_an_op_that_was_already_done_on_a_resend_resolves_at_once(self) -> None:
        trainer, server, _ = setup()
        server.post_faults = [json_reply({"id": "op_x", "trainer_id": TID, "seq": 1, "type": "optim_step", "status": "done", "result": RESULTS["optim_step"], "result_url": None, "error": None}, 200)]
        fut = trainer.optim_step(optim.AdamW(lr=1e-4))
        self.assertTrue(fut._done)
        self.assertEqual(fut.result().grad_norm, 0.3)


class AsyncBridge(unittest.TestCase):
    def test_await_and_gather_resolve_through_the_background_poll(self) -> None:
        trainer, server, _ = setup()
        server.auto = False
        fb = trainer.forward_backward([Datum(tokens=[1, 2, 3], weights=[0, 1, 1])])
        step = trainer.optim_step(optim.AdamW(lr=5e-4))
        failed = trainer.export()
        server.finish(1)
        server.finish(2)
        server.finish(3, error={"code": "trainer_closed", "message": "aborted"})

        async def main() -> tuple[Any, Any, BaseException | None]:
            a, b = await asyncio.gather(fb, step)
            try:
                await failed
            except TrainerOpError as exc:
                return a, b, exc
            return a, b, None

        a, b, err = asyncio.run(main())
        self.assertEqual((a.loss, b.step), (1.5, 1))
        self.assertIsInstance(err, TrainerOpError)
        self.assertEqual(err.code, "trainer_closed")  # type: ignore[union-attr]

    def test_future_is_a_concurrent_future_and_one_per_op(self) -> None:
        trainer, server, _ = setup()
        server.auto = False
        futs = [trainer.forward_backward([Datum(tokens=[1, 2], weights=[0, 1])]) for _ in range(3)]
        for seq in (1, 2, 3):
            server.finish(seq)
        cfs = [f.future() for f in futs]
        self.assertIs(futs[0].future(), cfs[0])
        done = list(concurrent.futures.as_completed(cfs, timeout=10))
        self.assertEqual(sorted(id(c) for c in done), sorted(id(c) for c in cfs))
        self.assertEqual([c.result().loss for c in cfs], [1.5, 1.5, 1.5])
        settled = trainer.save_state()
        server.finish(4)
        settled.result()
        self.assertEqual(settled.future().result(timeout=0).checkpoint.id, "ckpt_1")  # already done: no thread

    def test_polls_that_keep_failing_fail_the_bridged_futures_but_not_the_op(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        fut = trainer.save_state()
        real = server.__call__
        broken = {"on": True}

        def handler(sent: Sent) -> Any:
            if broken["on"] and sent.method == "GET" and "/ops" in sent.path:
                return problem(500, "internal", "down")
            return real(sent)

        sender.handler = handler
        with mock.patch.object(tr, "MAX_POLL_FAILURES", 2):
            with self.assertRaises(grad.GradAPIError):
                fut.future().result(timeout=10)
        broken["on"] = False
        server.finish(1)
        self.assertEqual(fut.result().checkpoint.id, "ckpt_1")


class Phase2(unittest.TestCase):
    def test_rl_losses_temperature_and_snapshot_weights_on_the_wire(self) -> None:
        trainer, _, sender = setup()
        d = Datum(tokens=[5, 6, 7], weights=[0, 1, 1], sampling_logprobs=[0, -0.5, -0.25], advantages=[0, 1, 1])
        trainer.forward_backward([d], loss=losses.PPO(clip_low=0.2, clip_high=0.28))
        trainer.forward_backward([d], loss=losses.ImportanceSampling(scale=0.5), temperature=0.7)
        trainer.forward([d], weights="snapshot:3", temperature=0.7)
        trainer.forward_backward([d], loss=losses.CrossEntropy())
        trainer.forward_backward([d], loss=losses.CISPO(clip_low=0.15, clip_high=0.25))
        trainer.forward_backward([d], loss=losses.DRO(beta=0.1), temperature=0.8)
        bodies = [s.json for s in op_posts(sender)]
        self.assertEqual(bodies[0]["data"][0], {"tokens": i32([5, 6, 7]), "weights": f32([0, 1, 1]), "sampling_logprobs": f32([0, -0.5, -0.25]), "advantages": f32([0, 1, 1])})
        self.assertEqual(bodies[0]["loss"], {"type": "ppo", "clip_low": 0.2, "clip_high": 0.28})
        self.assertEqual(bodies[0]["temperature"], 1.0)  # an RL loss always says its temperature
        self.assertEqual((bodies[1]["loss"], bodies[1]["temperature"]), ({"type": "importance_sampling", "scale": 0.5}, 0.7))
        self.assertEqual((bodies[2]["weights"], bodies[2]["temperature"]), ("snapshot:3", 0.7))
        self.assertNotIn("temperature", bodies[3])
        self.assertEqual((bodies[4]["loss"], bodies[4]["temperature"]), ({"type": "cispo", "clip_low": 0.15, "clip_high": 0.25}, 1.0))
        self.assertEqual((bodies[5]["loss"], bodies[5]["temperature"]), ({"type": "dro", "beta": 0.1}, 0.8))
        with self.assertRaises(ValueError):
            losses.PPO(clip_low=1.5)
        with self.assertRaises(ValueError):
            losses.CISPO(clip_high=1.5)
        with self.assertRaises(ValueError):
            losses.DRO(beta=0.0)
        with self.assertRaises(ValueError):
            losses.DRO(beta=11.0)
        with self.assertRaisesRegex(ValueError, "clip_low"):
            trainer.forward_backward([d], loss=losses.CrossEntropy(scale=None).__class__(kind="importance_sampling", clip_low=0.1))

    def test_optim_step_auto_lr_and_uncalibrated_model_error(self) -> None:
        trainer, server, sender = setup()
        step_fut = trainer.optim_step(optim.AdamW(lr="auto", objective="rl"))
        res = step_fut.result()
        self.assertEqual(res.step, 1)
        posts = op_posts(sender)
        self.assertEqual(posts[-1].json["lr"], "auto")
        self.assertEqual(posts[-1].json["objective"], "rl")

        # Server 422 uncalibrated_model surfaces cleanly at .result()
        server.post_faults.append(json_reply({"code": "uncalibrated_model", "detail": "Model 'test/x' has no calibrated lr for 'rl'."}, 422))
        bad = trainer.optim_step(optim.AdamW(lr="auto", objective="rl"))
        with self.assertRaises(grad.GradAPIError) as ctx:
            bad.result()
        self.assertEqual(ctx.exception.code, "uncalibrated_model")

    def test_snapshot_sample_uses_the_lane_and_ops_wait(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        trainer.forward_backward([Datum(tokens=[1, 2], weights=[0, 1])])
        trainer.optim_step(optim.AdamW(lr=1e-4))
        with trainer.snapshot() as snap:
            self.assertEqual(snap.seq, 3)
            self.assertEqual(snap.label, f"{TID}@snapshot:3")
            fut = snap.sample([{"role": "user", "content": "q"}], max_tokens=4, request_key="k1", deadline_s=60)
            self.assertIsNone(fut.seq)
            self.assertIn("sample lane", repr(fut))
            post = [x for x in sender.sent if x.path.endswith("/snapshots/3/sample")][0]
            self.assertEqual(post.json, {"prompts": [{"messages": [{"role": "user", "content": "q"}]}], "num_samples": 1, "max_tokens": 4, "temperature": 1.0, "top_p": 1.0, "request_key": "k1", "deadline_s": 60})
            server.auto = True
            out = fut.result()
            self.assertEqual(server.waits[0][0], fut.op_id)  # the target first, then the train-lane ops
            self.assertEqual(len(server.waits[0]), 4)
            self.assertEqual(out.results[0].samples[0].message["tool_calls"][0]["function"]["name"], "calc")  # type: ignore[index]
            self.assertTrue(out.results[0].samples[0].parsed)
            self.assertFalse(out.results[0].reset)
            self.assertEqual(snap.step, 0)
            self.assertEqual(snap.label, f"{TID}@0")
            self.assertEqual(snap.info(), {"label": f"{TID}@0", "trainer_id": TID, "snapshot_seq": 3, "step": 0})
            self.assertEqual(trainer.snapshots()[0].status, "live")
        self.assertEqual(server.released, [3])
        self.assertIsNone(snap.release())  # idempotent
        with self.assertRaises(grad.GradError):
            snap.sample([[1]], max_tokens=1)

    def test_a_lane_resend_after_a_lost_answer_returns_the_same_op(self) -> None:
        trainer, server, sender = setup()
        snap = trainer.snapshot()
        server.lane_faults = [("after", reset())]  # created, then the connection dropped
        fut = snap.sample([[1, 2]], max_tokens=2)
        self.assertEqual(len(server.lane_ops), 1)
        self.assertEqual(fut.result().results[0].samples[0].text, "x")
        server.lane_faults = [problem(409, "too_many_snapshots", "full")]
        refused = snap.sample([[1, 2]], max_tokens=2)
        self.assertEqual(refused.exception().code, "too_many_snapshots")  # type: ignore[union-attr]

    def test_snapshot_turn_continues_from_the_trajectory_tokens(self) -> None:
        from grad.policies import TurnRequest

        trainer, server, _ = setup()
        snap = trainer.snapshot()
        first = snap.turn(TurnRequest(messages=[{"role": "user", "content": "q"}], tools=[{"type": "function"}], max_tokens=8, temperature=0.7))
        self.assertEqual((first.prompt_tokens, first.tokens, first.logprobs), ([5, 6], [7, 8], [-0.5, -0.25]))
        self.assertEqual(first.usage, {"prompt_tokens": 2, "completion_tokens": 2, "cost_usd": 0.002})
        msgs = [{"role": "user", "content": "q"}, first.message, {"role": "tool", "content": "4", "tool_call_id": "c1"}]
        second = snap.turn(TurnRequest(messages=msgs, tokens=[5, 6, 7, 8], max_tokens=8, temperature=0.7, seed=4))
        body = list(server.lane_bodies.values())[1]
        self.assertEqual(body["prompts"][0]["continue"]["tokens"], i32([5, 6, 7, 8]))
        self.assertEqual(body["prompts"][0]["continue"]["messages"][-1]["role"], "tool")
        self.assertEqual((body["temperature"], body["seed"]), (0.7, 4))
        self.assertEqual(second.prompt_tokens, [5, 6, 7, 8, 50, 51])

        snap.turn(TurnRequest(messages=[{"role": "user", "content": "q"}], max_tokens=8, thinking="off"))
        snap.turn(
            TurnRequest(
                messages=msgs,
                tokens=[5, 6, 7, 8],
                max_tokens=8,
                thinking="on",
                preserve_thinking=True,
                reasoning_effort="low",
            )
        )
        bodies = list(server.lane_bodies.values())
        self.assertEqual(bodies[2]["prompts"][0]["thinking"], "off")
        self.assertEqual(bodies[3]["prompts"][0]["continue"]["thinking"], "on")
        self.assertIs(bodies[3]["prompts"][0]["continue"]["preserve_thinking"], True)
        self.assertEqual(bodies[3]["prompts"][0]["continue"]["reasoning_effort"], "low")

    def test_a_trainer_policy_snapshots_samples_and_releases(self) -> None:
        trainer, server, sender = setup()
        env = grad.environments.Tools([], rubric=grad.Rubric([grad.Scorer("any", fn=lambda t: 1.0)]))
        groups = env.rollout_groups(trainer, [grad.Task(prompt="q", id="t")], group_size=3)
        t = groups[0][0]
        self.assertEqual(t.segments[0].tokens, [5, 6, 7, 8])
        self.assertEqual(t.policy, {"label": f"{TID}@0", "trainer_id": TID, "snapshot_seq": 1, "step": 0})
        self.assertEqual(server.released, [1])
        batch = grad.with_advantages([[t, groups[0][1]]], skip_zero_var=None)
        trainer.optim_step(optim.AdamW(lr=1e-4))  # one step after the snapshot
        fb = trainer.forward_backward(batch, loss=losses.PPO()).result()
        self.assertEqual((fb.metrics.staleness_mean, fb.metrics.staleness_max), (1.0, 1))
        self.assertEqual(op_posts(sender)[-1].json["temperature"], 1.0)
        with self.assertRaisesRegex(ValueError, "temperature 1.0"):
            trainer.forward_backward(batch, loss=losses.PPO(), temperature=0.7)
        before = len(sender.sent)
        empty = trainer.forward_backward(grad.Batch([], temperature=1.0), loss=losses.PPO())
        self.assertEqual((empty.result().metrics.trained_tokens, len(sender.sent)), (0, before))  # no request

    def test_recompute_logprobs_scores_the_batch_on_the_trainer(self) -> None:
        trainer, server, sender = setup()
        batch = grad.Batch([Datum(tokens=[1, 2, 3], weights=[0, 1, 1], sampling_logprobs=[0, -9, -9], advantages=[0, 1, 1])], temperature=0.7)
        server.forward_logprobs = [f32([0, -0.5, -0.25])]
        fresh = grad.recompute_logprobs(trainer, batch)
        self.assertEqual(op_posts(sender)[-1].json["temperature"], 0.7)
        self.assertEqual(fresh[0].sampling_logprobs, [0.0, -0.5, -0.25])
        self.assertEqual(fresh[0].advantages, [0, 1, 1])
        self.assertEqual(fresh.temperature, 0.7)
        self.assertEqual(len(grad.recompute_logprobs(trainer, grad.Batch([]))), 0)


class Retries(unittest.TestCase):
    def test_a_retried_post_carries_the_same_seq_and_body(self) -> None:
        trainer, server, sender = setup()
        server.post_faults = [("after", problem(503, "unavailable"))]
        fut = trainer.forward_backward([Datum(tokens=[1, 2, 3], weights=[0, 1, 1])], loss=losses.CrossEntropy(scale=0.5))
        posts = op_posts(sender)
        self.assertEqual(len(posts), 2)
        self.assertEqual(posts[0].body, posts[1].body)
        self.assertEqual(posts[0].json["seq"], 1)
        self.assertEqual(fut.result().weight_sum, 2.0)
        trainer.optim_step(optim.AdamW(lr=1e-4))
        self.assertEqual(op_posts(sender)[-1].json["seq"], 2)

    def test_a_refused_post_fails_its_future_and_frees_the_seq(self) -> None:
        trainer, server, sender = setup()
        server.post_faults = [problem(409, "budget_exceeded", "over the cap")]
        refused = trainer.sample([[5, 6]], max_tokens=4)
        with self.assertRaises(grad.ConflictError) as ctx:
            refused.result()
        self.assertEqual(ctx.exception.code, "budget_exceeded")
        self.assertTrue(refused.done())
        nxt = trainer.save_state()
        self.assertEqual(op_posts(sender)[-1].json["seq"], 1)
        self.assertEqual(nxt.result().checkpoint.step, 1)

    def test_an_unknown_post_outcome_that_created_the_op_is_resent_and_awaited(self) -> None:
        trainer, server, sender = setup(max_retries=0)
        server.post_faults = [("after", reset())]
        fut = trainer.optim_step(optim.AdamW(lr=1e-4))
        posts = op_posts(sender)
        self.assertEqual([p.json["seq"] for p in posts], [1, 1])
        self.assertEqual(fut.result().step, 1)
        self.assertEqual(trainer.save_state()._trainer._seq, 3)

    def test_an_unknown_post_outcome_that_created_nothing_fails_and_reuses_the_seq(self) -> None:
        trainer, server, sender = setup(max_retries=0)
        server.post_faults = [reset()]
        fut = trainer.optim_step(optim.AdamW(lr=1e-4))
        self.assertIsInstance(fut.exception(), grad.APIConnectionError)
        trainer.optim_step(optim.AdamW(lr=1e-4))
        self.assertEqual([p.json["seq"] for p in op_posts(sender)], [1, 1])

    def test_login_failure_after_submission_returns_future_and_resyncs(self) -> None:
        trainer, server, _ = setup()
        wire = trainer._need_client().wire
        send = wire.trainer_optim_step

        def lost_reply(*args: Any) -> None:
            send(*args)
            raise tr.LoginUnavailable("renewal failed")

        with mock.patch.object(wire, "trainer_optim_step", side_effect=lost_reply):
            lost = trainer.optim_step(optim.AdamW(lr=1e-4))
        self.assertIsInstance(lost.exception(), tr.LoginUnavailable)
        self.assertEqual(server.next_seq, 2)
        self.assertEqual(trainer.save_state().seq, 2)

    def test_when_even_the_trainer_read_fails_the_next_op_resyncs_its_seq(self) -> None:
        trainer, server, sender = setup(max_retries=0)
        calls = {"n": 0}
        real = server.__call__

        def flaky(sent: Sent) -> Any:
            if sent.method == "GET" and sent.path == f"/v1/trainers/{TID}" and calls["n"] == 0:
                calls["n"] += 1
                return reset()
            return real(sent)

        sender.handler = flaky
        server.post_faults = [("after", reset())]
        lost = trainer.optim_step(optim.AdamW(lr=1e-4))
        self.assertIsInstance(lost.exception(), grad.APIConnectionError)
        self.assertIsNone(trainer._seq)
        nxt = trainer.save_state()
        self.assertEqual(nxt.seq, 2)  # the server had made op 1
        self.assertEqual(nxt.result().checkpoint.id, "ckpt_1")

    def test_an_interrupt_after_the_post_reached_the_server_does_not_wedge_the_seq(self) -> None:
        # A KeyboardInterrupt (a notebook interrupt) after the server made the op left the seq
        # behind, so every later op was 409 seq_conflict for good (measured on the live stack).
        trainer, server, sender = setup()
        server.post_faults = [("after", KeyboardInterrupt())]
        with self.assertRaises(KeyboardInterrupt):
            trainer.forward_backward([Datum(tokens=[1, 2], weights=[0, 1])])
        nxt = trainer.optim_step(optim.AdamW(lr=1e-4))
        self.assertEqual(nxt.seq, 2)
        self.assertEqual(nxt.result().step, 1)

    def test_after_a_seq_conflict_the_next_op_takes_the_servers_next_seq(self) -> None:
        trainer, server, _ = setup()
        server.next_seq = 9  # another client sent ops
        self.assertEqual(trainer.save_state().exception().code, "seq_conflict")
        nxt = trainer.save_state()
        self.assertEqual(nxt.seq, 9)
        self.assertEqual(nxt.result().checkpoint.id, "ckpt_1")

    def test_a_seq_conflict_surfaces_on_the_future(self) -> None:
        trainer, server, _ = setup()
        server.next_seq = 9  # another client sent ops
        fut = trainer.save_state()
        with self.assertRaises(grad.ConflictError) as ctx:
            fut.result()
        self.assertEqual(ctx.exception.code, "seq_conflict")


class Results(unittest.TestCase):
    def test_a_large_result_is_fetched_from_its_url_without_the_api_key(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        fut = trainer.render([Record(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])])
        url = "https://storage.test/ws/trainers/ops/1-out.json?X-Amz-Signature=abc"
        server.storage[url] = RESULTS["render"]
        server.finish(1, result_url=url)
        rendered = fut.result()
        fetch = sender.sent[-1]
        self.assertEqual(fetch.url, url)
        self.assertIsNone(fetch.header("authorization"))
        self.assertEqual(tr._values(rendered.data[0].tokens), [5, 6, 7])
        self.assertFalse(rendered.data[0].truncated)
        self.assertEqual(op_posts(sender)[0].json["data"], [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}])

    def test_a_failed_op_raises_a_trainer_op_error_with_its_code(self) -> None:
        trainer, server, _ = setup()
        server.auto = False
        fut = trainer.forward_backward({"messages": [{"role": "user", "content": "x"}], "train_on": "all_assistant"})
        server.finish(1, error={"code": "trainer_lost", "message": "worker lost", "checkpoint_id": "ckpt_9", "step": 3, "last_applied_seq": 0})
        with self.assertRaises(TrainerOpError) as ctx:
            fut.result()
        err = ctx.exception
        self.assertEqual((err.code, err.checkpoint_id, err.step, err.last_applied_seq), ("trainer_lost", "ckpt_9", 3, 0))
        self.assertEqual(err.op["seq"], 1)
        self.assertIn("[trainer_lost] forward_backward op seq 1", str(err))

    def test_every_result_type_decodes(self) -> None:
        trainer, _, _ = setup()
        sample = trainer.sample([5, 6], max_tokens=4, num_samples=1, stop=["\n", 2], seed=1).result()
        prompt = sample.results[0]
        self.assertEqual(tr._values(prompt.prompt_tokens), [5, 6])
        self.assertEqual(tr._values(prompt.samples[0].logprobs), [-0.5, -0.25])
        datum = Datum.from_sample(prompt, prompt.samples[0])
        self.assertEqual((datum.tokens, datum.weights), ([5, 6, 7, 8], [0.0, 0.0, 1.0, 1.0]))
        self.assertEqual(Datum.from_sample([1], {"tokens": [2]}).weights, [0.0, 1.0])
        self.assertEqual(trainer.export("x").result().artifact.name, "my-lora")
        self.assertIn("ForwardBackwardResult(loss=1.5", repr(trainer.forward_backward([Datum(tokens=[1, 2])], loss=losses.Linear()).result()))


class Bodies(unittest.TestCase):
    def test_op_bodies(self) -> None:
        trainer, _, sender = setup()
        trainer.forward_backward([Datum(tokens=[5, 6, 7], weights=[0, 1, 0.5])], loss=losses.CrossEntropy(scale=0.5))
        trainer.forward([{"tokens": [5, 6, 7]}], weights="base")
        trainer.optim_step(optim.AdamW(lr=1e-4, betas=(0.9, 0.99), weight_decay=0.01, grad_clip=0.5))
        trainer.optim_step({"lr": 1e-3})
        trainer.sample([Datum(tokens=[5, 6]), {"messages": [{"role": "user", "content": "q"}], "thinking": "off"}], max_tokens=8)
        trainer.sample([[{"role": "user", "content": "q"}]], max_tokens=2)
        bodies = [s.json for s in op_posts(sender)]
        self.assertEqual(bodies[0], {"seq": 1, "data": [{"tokens": i32([5, 6, 7]), "weights": f32([0, 1, 0.5])}], "loss": {"type": "cross_entropy", "scale": 0.5}})
        self.assertEqual(bodies[1], {"seq": 2, "data": [{"tokens": i32([5, 6, 7])}], "weights": "base"})
        self.assertEqual(bodies[2], {"seq": 3, "lr": 1e-4, "beta1": 0.9, "beta2": 0.99, "eps": 1e-8, "weight_decay": 0.01, "grad_clip_norm": 0.5})
        self.assertEqual(bodies[3], {"seq": 4, "lr": 1e-3})
        self.assertEqual(
            bodies[4],
            {"seq": 5, "prompts": [{"tokens": i32([5, 6])}, {"messages": [{"role": "user", "content": "q"}], "thinking": "off"}], "num_samples": 1, "max_tokens": 8, "temperature": 1.0, "top_p": 1.0},
        )
        self.assertEqual(bodies[5]["prompts"], [{"messages": [{"role": "user", "content": "q"}]}])

    def test_trainer_losses_and_optimizers_refuse_recipe_settings(self) -> None:
        trainer, _, sender = setup()
        with self.assertRaisesRegex(ValueError, "reduction= is a recipe setting"):
            trainer.forward_backward([Datum(tokens=[1])], loss=losses.CrossEntropy(reduction="per_token"))
        with self.assertRaises(grad.NotAvailableInV0Error):
            trainer.forward_backward([Datum(tokens=[1])], loss=losses.DPO())
        with self.assertRaises(TypeError):
            trainer.optim_step(0.1)
        with self.assertRaises(ValueError):
            optim.AdamW(lr="auto", objective="bogus")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            losses.Linear(scale=0)
        with self.assertRaises(ValueError):
            optim.AdamW(lr=1e-4, eps=0)
        with self.assertRaises(grad.NotAvailableInV0Error):
            SFTRecipe(loss=losses.CrossEntropy(scale=0.5))
        with self.assertRaises(grad.NotAvailableInV0Error):
            SFTRecipe(optimizer=optim.AdamW(eps=1e-6))
        self.assertEqual(op_posts(sender), [])

    def test_sample_takes_one_prompt_as_a_token_array_or_a_chat(self) -> None:
        trainer, _, sender = setup()
        chat = [{"role": "user", "content": "hi"}]
        cases: list[tuple[Any, list[Any]]] = [
            ([5, 6], [{"tokens": i32([5, 6])}]),
            ([[5, 6], [7]], [{"tokens": i32([5, 6])}, {"tokens": i32([7])}]),
            (chat, [{"messages": chat}]),
            ([chat, chat], [{"messages": chat}, {"messages": chat}]),
            (Record(messages=chat), [{"messages": chat}]),
        ]
        if HAS_NUMPY:
            import numpy as np

            cases += [(np.array([5, 6]), [{"tokens": i32([5, 6])}]), (np.array([[5, 6]]), [{"tokens": i32([5, 6])}]), ([np.int64(5)], [{"tokens": i32([5])}])]
        if HAS_TORCH:
            import torch

            cases += [(torch.tensor([5, 6]), [{"tokens": i32([5, 6])}]), (torch.tensor([[5, 6]]), [{"tokens": i32([5, 6])}])]
        for prompts, wire in cases:
            with self.subTest(prompts=prompts):
                trainer.sample(prompts, max_tokens=2).result()
                self.assertEqual(op_posts(sender)[-1].json["prompts"], wire)
        with self.assertRaisesRegex(TypeError, "not text"):
            trainer.sample("hello", max_tokens=2)

    def test_messages_or_a_preference_pair_as_datums_say_what_to_pass(self) -> None:
        trainer, _, _ = setup()
        with self.assertRaisesRegex(TypeError, "A chat is one datum"):
            trainer.forward_backward([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])
        with self.assertRaisesRegex(TypeError, "two chats"):
            trainer.forward_backward([grad.PreferencePair(prompt=[{"role": "user", "content": "q"}], chosen="a", rejected="b")])

    def test_a_dataset_record_trains_as_its_chat(self) -> None:
        # dataset.records() yields id/metadata/... with the chat: the trainer refused them (422 unknown_field).
        trainer, _, sender = setup()
        chat = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        trainer.forward_backward([{"id": "r1", "session_id": "s", "metadata": {"k": 1}, "scores": {"x": 1.0}, "messages": chat, "train_on": "all_assistant"}])
        self.assertEqual(op_posts(sender)[-1].json["data"], [{"messages": chat, "train_on": "all_assistant"}])
        trainer.forward_backward([{"messages": chat, "trian_on": "all"}])  # a typo still reaches the server's 422
        self.assertIn("trian_on", op_posts(sender)[-1].json["data"][0])

    def test_trainer_step_follows_optim_step_results(self) -> None:
        trainer, _, _ = setup()
        self.assertEqual(trainer.step, 0)
        trainer.optim_step(optim.AdamW(lr=1e-4)).result()
        self.assertEqual(trainer.step, 1)

    def test_bad_data_raises_before_anything_is_sent(self) -> None:
        trainer, _, sender = setup()
        for bad in ([], [42], [Record(prompt="x")], [Datum(tokens=[1.5])], [{"text": "x"}]):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                trainer.forward_backward(bad)
        self.assertEqual(op_posts(sender), [])


class Lifecycle(unittest.TestCase):
    def test_a_clean_exit_closes_after_the_submitted_ops(self) -> None:
        trainer, server, sender = setup()
        with trainer:
            fut = trainer.optim_step(optim.AdamW(lr=1e-4))
        self.assertTrue(fut.done())
        close = next(s for s in sender.sent if s.path.endswith("/close"))
        self.assertEqual(close.json, {"abort": False})
        self.assertEqual(trainer.status, "closed")
        self.assertEqual(sender.paths()[-1], f"GET /v1/trainers/{TID}")

    def test_an_exception_aborts_and_re_raises(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        with self.assertRaises(KeyError):
            with trainer:
                trainer.save_state()
                raise KeyError("boom")
        close = next(s for s in sender.sent if s.path.endswith("/close"))
        self.assertEqual(close.json, {"abort": True})
        self.assertNotIn("/ops", " ".join(sender.paths()))

    def test_close_times_out_when_the_trainer_never_closes(self) -> None:
        trainer, server, sender = setup()
        server.status = "ready"
        real = server.__call__

        def stuck(sent: Sent) -> Any:
            reply = real(sent)
            server.status = "ready"
            return reply

        sender.handler = stuck
        with self.assertRaises(grad.WaitTimeoutError):
            trainer.close(timeout=3)

    def test_usage_refresh_get_list_and_create_bodies(self) -> None:
        trainer, server, sender = setup()
        self.assertEqual(trainer.usage(), {"tokens": 0, "cost_usd": 0})
        client = trainer._client
        self.assertEqual(client.trainers.get(TID).id, TID)
        sender.handler = lambda sent: json_reply({"data": [trainer_json()], "next_cursor": None}) if sent.path == "/v1/trainers" and sent.method == "GET" else server(sent)
        self.assertEqual([t.id for t in client.trainers.list(search="t", limit=5)], [TID])
        self.assertEqual(sender.sent[-1].query, {"limit": ["5"], "q": ["t"]})
        sender.handler = server
        art = grad.Artifact.from_api({"id": "art_1", "name": "sft", "version": "2026-11-29-1"})
        client.trainers.create(art, max_cost_usd=2, adapter=grad.adapters.LoRA(8, alpha=16), idle_timeout_s=60, autosave_every=5, max_snapshots=6, snapshot_ttl_s=120, name="n", idempotency_key="k")
        create = sender.sent[-1]
        self.assertEqual(create.json, {"from_artifact": "sft@2026-11-29-1", "max_cost_usd": 2, "adapter": {"kind": "lora", "rank": 8, "alpha": 16}, "idle_timeout_s": 60, "autosave_every": 5, "max_snapshots": 6, "snapshot_ttl_s": 120, "name": "n"})
        self.assertEqual(create.header("idempotency-key"), "k")
        client.trainers.create("sft@2026-11-29-1", max_cost_usd=1)
        self.assertEqual(sender.sent[-1].json, {"from_artifact": "sft@2026-11-29-1", "max_cost_usd": 1})
        exported = trainer.export()
        client.trainers.create(exported, max_cost_usd=1)
        self.assertEqual(sender.sent[-1].json["from_artifact"], "my-lora@2026-11-29-1")
        saved = trainer.save_state()
        client.trainers.resume(saved, max_cost_usd=3, name="r")
        self.assertEqual(sender.sent[-1].json, {"from_checkpoint": "ckpt_1", "max_cost_usd": 3, "name": "r"})
        client.trainers.resume("ckpt_2", max_cost_usd=3)
        self.assertEqual(sender.sent[-1].json["from_checkpoint"], "ckpt_2")
        for bad in (lambda: client.trainers.create(3, max_cost_usd=1), lambda: client.trainers.resume(None, max_cost_usd=1)):
            with self.assertRaises(TypeError):
                bad()
        with self.assertRaises(ValueError):
            client.trainers.create("m", max_cost_usd=1, adapter=grad.adapters.LoRA(merge_on_export=True))
        with self.assertRaises(grad.NotAvailableInV0Error):
            client.trainers.create("m", max_cost_usd=1, adapter=grad.adapters.PrefixKV())


class Tensors(unittest.TestCase):
    def test_lists_round_trip_without_numpy(self) -> None:
        with mock.patch.object(tr, "_np", None):
            wire = tr.encode_tensor([1, -2, 2**31 - 1], "int32")
            self.assertEqual(wire, i32([1, -2, 2**31 - 1]))
            self.assertEqual(tr.decode_tensor(wire), [1, -2, 2**31 - 1])
            self.assertEqual(tr.decode_tensor(tr.encode_tensor([0.5, -1], "float32")), [0.5, -1.0])
            import array

            self.assertEqual(tr.encode_tensor(array.array("i", [3]), "int32"), i32([3]))
            with self.assertRaises(TypeError):
                tr.encode_tensor([0.5], "int32")
            with self.assertRaises(OverflowError):
                tr.encode_tensor([2**31], "int32")
        with self.assertRaises(TypeError):
            tr.encode_tensor({"dtype": "int32", "b64": ""}, "float32")
        with self.assertRaises(ValueError):
            tr.decode_tensor({"dtype": "int8", "b64": ""})
        self.assertEqual(tr.encode_tensor(f32([1.0]), "float32"), f32([1.0]))

    @unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
    def test_numpy_round_trip(self) -> None:
        import numpy as np

        out = tr.decode_tensor(tr.encode_tensor(np.array([1, 2, 3], dtype=np.int64), "int32"))
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.tolist(), [1, 2, 3])
        out[0] = 9  # writable
        self.assertEqual(tr.encode_tensor(np.array([0.5, 1.5]), "float32"), f32([0.5, 1.5]))
        with self.assertRaises(TypeError):
            tr.encode_tensor(np.array([0.5]), "int32")
        with self.assertRaises(ValueError):
            tr.encode_tensor(np.zeros((2, 2)), "float32")
        with self.assertRaises(OverflowError):
            tr.encode_tensor(np.array([2**40]), "int32")

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_torch_tensors_encode(self) -> None:
        import torch

        self.assertEqual(tr.encode_tensor(torch.tensor([5, 6]), "int32"), i32([5, 6]))
        self.assertEqual(tr.encode_tensor(torch.tensor([0.25], requires_grad=True), "float32"), f32([0.25]))
        # numpy has no bfloat16: half-precision weights used to fail with "unsupported ScalarType"
        self.assertEqual(tr.encode_tensor(torch.tensor([0.25, 1.0], dtype=torch.bfloat16), "float32"), f32([0.25, 1.0]))
        self.assertEqual(tr.encode_tensor(torch.tensor([0.5], dtype=torch.float16), "float32"), f32([0.5]))
        with self.assertRaisesRegex(TypeError, "integers"):
            tr.encode_tensor(torch.tensor([1.0]), "int32")

    def test_masked_mean(self) -> None:
        class Vec(list):  # a tiny array type with the two operations masked_mean uses
            def __mul__(self, other: Any) -> Vec:
                return Vec(a * b for a, b in zip(self, other))

            def sum(self) -> float:
                return float(sum(self))

        self.assertEqual(grad.masked_mean(Vec([1.0, 3.0, 5.0]), Vec([0.0, 1.0, 1.0])), 4.0)
        self.assertEqual(grad.masked_mean(Vec([1.0]), Vec([0.0])), 0.0)


class SimpleCE(losses.CustomLoss):
    """Cross-entropy over the weights, written as a custom loss."""

    def compute(self, data: Any, out: Any) -> Any:
        import torch

        total = sum(-(lp * out.mask(i)).sum() for i, lp in enumerate(out.logprobs))
        return total / torch.stack([w.sum() for w in out.weights]).sum()


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class CustomLoss(unittest.TestCase):
    def test_the_coefficients_are_the_losss_gradient(self) -> None:
        import torch

        trainer, server, sender = setup()
        server.forward_logprobs = [f32([0.0, -1.0, -2.0]), f32([0.0, -0.5, -0.25, -4.0])]
        server.results["render"] = {"type": "render", "data": [{"tokens": i32([5, 6, 7, 8]), "weights": f32([0, 0, 1, 1]), "truncated": False}]}
        data = [Datum(tokens=[1, 2, 3], weights=[0, 1, 1]), Record(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])]
        fut = trainer.forward_backward(data, loss=SimpleCE())
        posts = op_posts(sender)
        self.assertEqual([p.path.rsplit("/", 1)[1] for p in posts], ["render", "forward", "forward_backward"])
        self.assertEqual([p.json["seq"] for p in posts], [1, 2, 3])
        self.assertEqual(posts[1].json["data"][1], {"tokens": i32([5, 6, 7, 8]), "weights": f32([0, 0, 1, 1])})
        fb = posts[2].json
        self.assertEqual(fb["loss"], {"type": "linear"})
        # d/dlp of -sum(w * lp) / sum(w) is -w / sum(w) = -w / 4
        self.assertEqual([d["tokens"] for d in fb["data"]], [i32([1, 2, 3]), i32([5, 6, 7, 8])])
        self.assertEqual([unpack(d["coefficients"]) for d in fb["data"]], [[0, -0.25, -0.25], [0, 0, -0.25, -0.25]])
        # The reported loss is the custom loss's value: (1 + 2 + 0.25 + 4) / 4.
        self.assertAlmostEqual(fut.result().loss, 7.25 / 4)
        self.assertEqual(fut.result().weight_sum, 2.0)  # the server's other fields stay
        del torch

    def test_a_loss_of_other_tokens_gets_coefficient_zero_and_index_0_is_zeroed(self) -> None:
        class FirstToken(losses.CustomLoss):
            def compute(self, data: Any, out: Any) -> Any:
                return out.logprobs[0][0] * 3 + out.logprobs[0][2] * 2

        trainer, server, sender = setup()
        server.forward_logprobs = [f32([0.0, -1.0, -2.0]), f32([0.0, -1.0])]
        trainer.forward_backward([Datum(tokens=[1, 2, 3]), Datum(tokens=[4, 5])], loss=FirstToken()).result()
        fb = op_posts(sender)[-1].json
        self.assertEqual([unpack(d["coefficients"]) for d in fb["data"]], [[0, 0, 2], [0, 0]])

    def test_a_failed_forward_fails_the_returned_future(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        real = server.__call__

        def fail_forward(sent: Sent) -> Any:
            reply = real(sent)
            if 1 in server.ops and server.ops[1]["status"] == "queued":
                server.finish(1, error={"code": "op_failed", "message": "OOM"})
            return reply

        sender.handler = fail_forward
        fut = trainer.forward_backward([Datum(tokens=[1, 2])], loss=SimpleCE())
        self.assertEqual(fut.exception().code, "op_failed")  # type: ignore[union-attr]
        self.assertEqual([p.path.rsplit("/", 1)[1] for p in op_posts(sender)], ["forward"])

    def test_compute_must_return_a_scalar_of_the_logprobs(self) -> None:
        import torch

        class Bad(losses.CustomLoss):
            def compute(self, data: Any, out: Any) -> Any:
                return torch.tensor(1.0)

        class Other(losses.CustomLoss):
            outputs = ("topk_logprobs",)

        trainer, server, _ = setup()
        server.forward_logprobs = [f32([0.0, -1.0])]
        with self.assertRaises(TypeError):
            trainer.forward_backward([Datum(tokens=[1, 2])], loss=Bad())
        with self.assertRaises(grad.NotAvailableInV0Error):
            trainer.forward_backward([Datum(tokens=[1, 2])], loss=Other())
        with self.assertRaises(NotImplementedError):
            losses.CustomLoss().compute([], None)


class NoTorch(unittest.TestCase):
    def test_custom_loss_without_torch_says_how_to_install_it(self) -> None:
        trainer, _, _ = setup()
        with mock.patch.object(tr, "_optional", lambda name: None):
            with self.assertRaisesRegex(ImportError, r"grad-sdk\[torch\]"):
                trainer.forward_backward([Datum(tokens=[1, 2])], loss=SimpleCE())


class ResultAndPollResilience(unittest.TestCase):
    def test_expired_result_on_done_op_and_presigned_404_raise_result_expired(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        fut = trainer.forward([Datum(tokens=[1, 2])])
        server.ops[1].update(
            status="done",
            result=None,
            result_url=None,
            error={"code": "result_expired", "message": "expired"},
        )
        with self.assertRaises(grad.TrainerOpError) as ctx:
            fut.result()
        self.assertEqual(ctx.exception.code, "result_expired")

        # Missing result with no error raises missing_result (never empty object).
        fut2 = trainer.forward([Datum(tokens=[1, 2])])
        server.ops[2].update(status="done", result=None, result_url=None, error=None)
        with self.assertRaises(grad.GradError) as ctx2:
            fut2.result()
        self.assertEqual(ctx2.exception.code, "missing_result")

        # 404 or 403 on presigned result_url maps to result_expired.
        real = server.__call__

        def gone(sent: Sent) -> Any:
            if sent.url.startswith("https://bucket.test/"):
                return json_reply({"code": "not_found", "message": "gone"}, 404 if "404" in sent.url else 403)
            return real(sent)

        sender.handler = gone
        for code in (404, 403):
            f = trainer.forward([Datum(tokens=[1, 2])])
            server.ops[f.seq].update(status="done", result=None, result_url=f"https://bucket.test/{code}.json", error=None)  # type: ignore[index]
            with self.assertRaises(grad.GradError) as exc:
                f.result()
            self.assertEqual(exc.exception.code, "result_expired")

    def test_wait_retries_transient_poll_errors_and_fails_fast_on_non_transient(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        fut = trainer.optim_step(optim.AdamW(lr=1e-4))
        real = server.__call__
        polls = 0

        def flaky(sent: Sent) -> Any:
            nonlocal polls
            if sent.method == "GET" and sent.path.endswith("/ops"):
                polls += 1
                if polls < 10:
                    return json_reply({"code": "internal_error", "message": "blip"}, 503)
                server.finish(1, result={"type": "optim_step", "step": 1, "grad_norm": 0.1, "skipped": False})
            return real(sent)

        sender.handler = flaky
        self.assertEqual(fut.result().step, 1)
        self.assertEqual(polls, 10)

        # Non-transient 404 fails immediately without retrying 20 times.
        fut2 = trainer.optim_step(optim.AdamW(lr=1e-4))
        polls404 = 0

        def not_found(sent: Sent) -> Any:
            nonlocal polls404
            if sent.method == "GET" and sent.path.endswith("/ops"):
                polls404 += 1
                return json_reply({"code": "not_found", "message": "gone"}, 404)
            return real(sent)

        sender.handler = not_found
        with self.assertRaises(grad.NotFoundError):
            fut2.result()
        self.assertEqual(polls404, 1)

    def test_snapshot_raises_immediately_when_post_is_refused(self) -> None:
        trainer, server, _ = setup()
        server.post_faults = [problem(409, "too_many_snapshots", "4 live snapshots")]
        with self.assertRaises(grad.ConflictError) as ctx:
            trainer.snapshot()
        self.assertEqual(ctx.exception.code, "too_many_snapshots")

    def test_cancelled_await_can_be_awaited_again_and_poll_failure_preserves_op_error(self) -> None:
        trainer, server, sender = setup()
        server.auto = False
        fut = trainer.save_state()
        release = threading.Event()
        base = sender.handler

        def gated(sent: Sent) -> Reply | BaseException:
            if sent.method == "GET" and sent.path.endswith("/ops"):
                release.wait(1.0)
            return base(sent)

        sender.handler = gated

        async def cancel_then_await() -> Any:
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(fut, timeout=0.02)
            server.finish(1)
            release.set()
            return await asyncio.wait_for(fut, timeout=2.0)

        out = asyncio.run(cancel_then_await())
        self.assertEqual(out.checkpoint.id, "ckpt_1")

    def test_concurrent_lane_submissions_and_polls_are_thread_safe(self) -> None:
        trainer, server, _ = setup()
        server.auto = False
        snap = trainer.snapshot()
        server.finish(1)
        server.auto = True
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(15):
                    fut = snap.sample([[1, 2]], max_tokens=2)
                    out = fut.result(timeout=5.0)
                    self.assertEqual(len(out.results), 1)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])

        # Duplicate request_key returning an already-tracked lane op must reuse its Future instead of orphaning the first.
        server.auto = False
        f1 = snap.sample([[1, 2]], max_tokens=2, request_key="dup-key")
        f2 = snap.sample([[1, 2]], max_tokens=2, request_key="dup-key")
        self.assertIs(f1, f2)
        server.auto = True
        self.assertEqual(len(f1.result(timeout=5.0).results), 1)

    def test_trainer_phase2_fields_and_empty_batch_custom_loss(self) -> None:
        trainer, _, sender = setup()
        self.assertFalse(trainer.closing)
        self.assertEqual(trainer.max_snapshots, 4)
        self.assertEqual(trainer.snapshot_ttl_s, 600)
        self.assertIsInstance(trainer.sample_queue, grad.AttrDict)
        self.assertIsInstance(trainer.utilization, grad.AttrDict)
        before = len(sender.sent)
        empty = trainer.forward_backward(grad.Batch([], temperature=1.0), loss=SimpleCE())
        self.assertEqual((empty.result().metrics.trained_tokens, len(sender.sent)), (0, before))

    def test_trainer_op_error_formats_sample_lane_without_seq_none(self) -> None:
        err = grad.TrainerOpError(
            {
                "id": "op_sample_1",
                "trainer_id": "trn_1",
                "lane": "sample",
                "seq": None,
                "snapshot_seq": 3,
                "type": "sample",
                "error": {"code": "invalid_continuation", "message": "bad suffix"},
            }
        )
        self.assertIn("sample lane", str(err))
        self.assertNotIn("seq None", str(err))

    def test_sample_top_k_top_logprobs_and_prompt_logprobs(self) -> None:
        from grad.trainers import encode_tensor

        trainer, server, sender = setup()
        server.auto = False
        fut = trainer.sample([[1, 2, 3]], max_tokens=4, top_k=40, top_logprobs=2, prompt_logprobs=True)
        sent_body = [s for s in sender.sent if s.method == "POST" and s.path.endswith("/sample")][-1].json
        self.assertEqual(sent_body["top_k"], 40)
        self.assertEqual(sent_body["top_logprobs"], 2)
        self.assertTrue(sent_body["prompt_logprobs"])
        server.finish(
            1,
            result={
                "type": "sample",
                "results": [
                    {
                        "prompt_tokens": encode_tensor([1, 2, 3], "int32"),
                        "prompt_logprobs": encode_tensor([0.0, -0.5, -1.0], "float32"),
                        "reset": False,
                        "samples": [
                            {
                                "tokens": encode_tensor([9], "int32"),
                                "logprobs": encode_tensor([-0.2], "float32"),
                                "top_logprobs": [[{"token_id": 9, "logprob": -0.2}, {"token_id": 4, "logprob": -1.5}]],
                                "text": "ok",
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "ok"},
                                "parsed": True,
                            }
                        ],
                    }
                ],
            },
        )
        out = fut.result()
        self.assertEqual(list(out.results[0].prompt_logprobs), [0.0, -0.5, -1.0])
        self.assertEqual(
            out.results[0].samples[0].top_logprobs,
            [[{"token_id": 9, "logprob": -0.2}, {"token_id": 4, "logprob": -1.5}]],
        )
        # top_logprobs=0 is omitted, while negative values are forwarded (not silently dropped).
        trainer.sample([[1, 2, 3]], max_tokens=4, top_logprobs=0)
        self.assertNotIn("top_logprobs", [s for s in sender.sent if s.method == "POST" and s.path.endswith("/sample")][-1].json)
        trainer.sample([[1, 2, 3]], max_tokens=4, top_logprobs=-1)
        self.assertEqual([s for s in sender.sent if s.method == "POST" and s.path.endswith("/sample")][-1].json["top_logprobs"], -1)

    def test_checkpoint_ttl_and_save_state_metadata(self) -> None:
        trainer, server, sender = setup()
        client = trainer._need_client()
        tr = client.trainers.create("test/tiny-qwen3", max_cost_usd=5.0, checkpoint_ttl_s=3600)
        create_body = [s for s in sender.sent if s.method == "POST" and s.path == "/v1/trainers"][-1].json
        self.assertEqual(create_body["checkpoint_ttl_s"], 3600)

        server.auto = False
        fut = tr.save_state("best", ttl_s=600, metadata={"score": 0.95})
        save_body = [s for s in sender.sent if s.method == "POST" and s.path.endswith("/save_state")][-1].json
        self.assertEqual(save_body, {"seq": 1, "name": "best", "ttl_s": 600, "metadata": {"score": 0.95}})
        server.finish(
            1,
            result={
                "type": "save_state",
                "checkpoint": {
                    "id": "ckpt_meta",
                    "step": 5,
                    "expires_at": "2026-11-30T00:00:00Z",
                    "metadata": {"score": 0.95},
                },
            },
        )
        res = fut.result()
        self.assertEqual(res.checkpoint.id, "ckpt_meta")
        self.assertEqual(res.checkpoint.expires_at, "2026-11-30T00:00:00Z")
        self.assertEqual(res.checkpoint.metadata, {"score": 0.95})

    def test_trainers_close_by_id(self) -> None:
        trainer, server, sender = setup()
        client = trainer._need_client()
        closed = client.trainers.close(trainer.id, abort=True)
        self.assertEqual(closed.id, trainer.id)
        last = [s for s in sender.sent if s.method == "POST" and s.path.endswith("/close")][-1]
        self.assertEqual(last.path, f"/v1/trainers/{trainer.id}/close")
        self.assertEqual(last.json, {"abort": True})
        client.trainers.close(trainer)
        self.assertEqual(server.status, "closed")
        self.assertEqual([s for s in sender.sent if s.method == "POST" and s.path.endswith("/close")][-1].json, {"abort": False})

    def test_log_metrics_and_batch_auto_forwarding_and_total_steps(self) -> None:
        trainer, server, sender = setup()
        client = trainer._need_client()
        orig_handler = sender.handler

        logged: list[dict[str, Any]] = []

        def handler(sent: Any) -> Any:
            if sent.method == "POST" and sent.path.endswith("/metrics"):
                logged.append(sent.json)
                return json_reply(
                    {"step": sent.json["step"], "metrics": sent.json["metrics"], "timestamp": "2026-04-01T00:00:00Z"},
                    status=201,
                )
            return orig_handler(sent)

        sender.handler = handler
        tr = client.trainers.create("test/tiny-qwen3", max_cost_usd=5.0, total_steps=50)
        create_body = [s for s in sender.sent if s.method == "POST" and s.path == "/v1/trainers"][-1].json
        self.assertEqual(create_body["total_steps"], 50)

        res = tr.log_metrics({"mean_reward": 0.75, "mean_turns": 2.0}, step=3)
        self.assertEqual(res.step, 3)
        self.assertEqual(res.metrics["mean_reward"], 0.75)

        # Default step uses trainer.step (0 initially)
        res_default = tr.log_metrics({"mean_reward": 0.5})
        self.assertEqual(res_default.step, 0)

        with self.assertRaises(ValueError):
            tr.log_metrics({"a": 1.0}, step=-1)
        with self.assertRaises(ValueError):
            tr.log_metrics({"a": float("nan")}, step=1)
        with self.assertRaises(ValueError):
            tr.log_metrics({}, step=1)
        with self.assertRaises(TypeError):
            tr.log_metrics(1, step=1)  # type: ignore[arg-type]

        # Batch.metrics finite scalars auto-forward on forward_backward at the upcoming step (1, not 0).
        batch = grad.Batch(
            [Datum(tokens=[1, 2, 3], weights=[0, 1, 1], sampling_logprobs=[0, -0.5, -0.5], advantages=[0, 1.0, 1.0])],
            temperature=1.0,
            metrics={"mean_reward": 0.85, "mean_turns": 1.5, "bad_nan": float("nan")},
        )
        tr.forward_backward(batch, loss=losses.PPO()).result()
        self.assertEqual(len(logged), 3)

        # SaveStateResult exposes id, checkpoint_id, and step shorthand properties.
        ss = tr.save_state().result()
        self.assertEqual(ss.id, ss.checkpoint.id)
        self.assertEqual(ss.checkpoint_id, ss.checkpoint.id)
        self.assertEqual(ss.step, ss.checkpoint.step)

        # SampleResult exposes .text/.texts shorthands and Sample.message supports attribute access.
        sr = grad.SampleResult.from_api(
            {
                "results": [
                    {
                        "prompt_tokens": i32([1, 2]),
                        "samples": [
                            {"tokens": i32([3]), "logprobs": f32([-0.1]), "text": "hello", "message": {"role": "assistant", "content": "hello"}},
                            {"tokens": i32([4]), "logprobs": f32([-0.2]), "text": "world", "message": {"role": "assistant", "content": "world"}},
                        ],
                    }
                ]
            }
        )
        self.assertEqual(sr.text, "hello")
        self.assertEqual(sr.texts, ["hello", "world"])
        self.assertIsInstance(sr.samples[0].message, grad.AttrDict)
        assert sr.samples[0].message is not None
        self.assertEqual(sr.samples[0].message.content, "hello")
        self.assertEqual(grad.SampleResult().text, "")

        # sample_stream forwards thinking= and reasoning_effort= into chat prompts (parity with sample()).
        with tr.sample_stream(
            [{"role": "user", "content": "hi"}],
            max_tokens=4,
            thinking="off",
            reasoning_effort="low",
        ):
            pass
        sample_req = [s for s in sender.sent if s.method == "POST" and s.path.endswith("/sample")][-1].json
        self.assertEqual(sample_req["prompts"][0]["thinking"], "off")
        self.assertEqual(sample_req["prompts"][0]["reasoning_effort"], "low")
        self.assertTrue(sample_req["stream"])
        self.assertEqual(logged[-1]["step"], 1)
        self.assertEqual(logged[-1]["metrics"], {"mean_reward": 0.85, "mean_turns": 1.5})

        # Next optim_step lands on step 1, so the following forward_backward logs at step 2.
        tr.optim_step(optim.AdamW(lr=1e-4)).result()
        tr.forward_backward(batch, loss=losses.PPO()).result()
        self.assertEqual(logged[-1]["step"], 2)

        # Failed /metrics auto-logging warns instead of silently suppressing.
        def failing_metrics(sent: Any) -> Any:
            if sent.method == "POST" and sent.path.endswith("/metrics"):
                return json_reply({"detail": "unavailable", "code": "unavailable"}, status=503)
            return orig_handler(sent)

        sender.handler = failing_metrics
        with self.assertWarns(RuntimeWarning):
            tr.forward_backward(batch, loss=losses.PPO()).result()

    def test_wait_ready_export_result_props_and_sampler_policy_defaults(self) -> None:
        from grad._errors import GradError, WaitTimeoutError
        from grad._models import Artifact
        from grad.trainers import ExportResult

        trainer, server, sender = setup()
        client = trainer._need_client()

        # ExportResult.id and .ref delegate to self.artifact.
        exp = ExportResult(artifact=Artifact(id="my-rl@2026-12-01-1", name="my-rl", version="2026-12-01-1"))
        self.assertEqual(exp.id, "my-rl@2026-12-01-1")
        self.assertEqual(exp.ref, "my-rl@2026-12-01-1")
        with self.assertRaises(ValueError):
            _ = ExportResult(artifact=None).id

        # wait_ready() polls until ready.
        statuses = iter(["queued", "loading", "ready"])
        orig_handler = sender.handler

        def status_handler(sent: Any) -> Any:
            if sent.method == "GET" and sent.path == f"/v1/trainers/{trainer.id}":
                reply = orig_handler(sent)
                body = dict(reply.body) if isinstance(reply.body, dict) else json.loads(reply.body)
                body["status"] = next(statuses, "ready")
                return json_reply(body)
            return orig_handler(sent)

        sender.handler = status_handler
        trainer.status = "queued"
        self.assertIs(trainer.wait_ready(timeout_s=5.0, poll_interval=0.001), trainer)
        self.assertEqual(trainer.status, "ready")

        # wait_ready() raises on terminal failure and on timeout.
        trainer.status = "failed"
        trainer.error = "gpu crashed"
        with self.assertRaises(GradError) as ctx:
            trainer.wait_ready(timeout_s=1.0, poll_interval=0.001)
        self.assertEqual(ctx.exception.code, "trainer_failed")

        trainer.status = "loading"
        statuses = iter(["loading"] * 100)
        with self.assertRaises(WaitTimeoutError):
            trainer.wait_ready(timeout_s=0.002, poll_interval=0.005)

        # sampler.policy("base") defaults label to "base" and auto-prefixes "artifact:" on name@version.
        sender.handler = orig_handler
        sampler = client.open_sampler(model="test/tiny-qwen3", max_cost_usd=5.0)
        base_pol = sampler.policy("base")
        self.assertEqual(base_pol.label, "base")
        self.assertEqual(base_pol.weights, "base")
        art_pol = sampler.policy("my-rl@2026-12-01-1")
        self.assertEqual(art_pol.weights, "artifact:my-rl@2026-12-01-1")
        prefixed_pol = sampler.policy("artifact:my-rl@2026-12-01-1")
        self.assertEqual(prefixed_pol.weights, "artifact:my-rl@2026-12-01-1")


if __name__ == "__main__":
    unittest.main()
