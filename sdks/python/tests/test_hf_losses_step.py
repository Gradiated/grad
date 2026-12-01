"""Tests for expanded HF column mapping, promoted losses, CustomLoss(include_ref_logprobs=True),
and Trainer.train_step / train_step_async."""

from __future__ import annotations

import asyncio
import importlib.util
import unittest
from typing import Any
from unittest import mock

from _fakes import json_reply, make_client, reset
from test_trainers import FakeTrainerServer, f32, i32, op_posts, setup, unpack

import grad
from grad import Datum, Record, StepResult, losses, optim
from grad import trainers as tr

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeTensor:
    """Minimal torch-like tensor so CustomLoss(include_ref_logprobs=True) is covered even without torch."""

    def __init__(self, data: list[float], *, requires_grad: bool = False) -> None:
        self._data = list(data)
        self.requires_grad = requires_grad
        self.grad: _FakeTensor | None = None
        self._parents: list[tuple[_FakeTensor, list[float]]] = []

    def __len__(self) -> int:
        return len(self._data)

    def __setitem__(self, idx: int, val: float) -> None:
        self._data[idx] = float(val)

    def numel(self) -> int:
        return len(self._data)

    def detach(self) -> _FakeTensor:
        return _FakeTensor(self._data, requires_grad=False)

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self._data, requires_grad=False)

    def cpu(self) -> _FakeTensor:
        return self

    def is_floating_point(self) -> bool:
        return True

    def float(self) -> _FakeTensor:
        return self

    def tolist(self) -> list[float]:
        return list(self._data)

    def numpy(self) -> Any:
        import numpy as np

        return np.asarray(self._data, dtype=np.float32)

    def __float__(self) -> float:
        return float(self._data[0])

    def backward(self) -> None:
        for parent, g in self._parents:
            parent.grad = _FakeTensor(g)


class _FakeTorch:
    int64 = "int64"
    float32 = "float32"

    @staticmethod
    def tensor(values: Any, dtype: Any = None, requires_grad: bool = False) -> _FakeTensor:
        return _FakeTensor([float(v) for v in values], requires_grad=requires_grad)

    @staticmethod
    def ones(n: int, dtype: Any = None) -> _FakeTensor:
        return _FakeTensor([1.0] * n)

    @staticmethod
    def zeros_like(t: _FakeTensor) -> _FakeTensor:
        return _FakeTensor([0.0] * len(t))

    @staticmethod
    def is_tensor(x: Any) -> bool:
        return isinstance(x, _FakeTensor)


class PromotedLossesSpecsAndWireTests(unittest.TestCase):
    def test_loss_specs_defaults_custom_and_validation(self) -> None:
        self.assertEqual(losses.SimPO().to_dict(), {"kind": "simpo", "beta": 2.0, "gamma": 0.5})
        self.assertEqual(losses.SimPO(beta=1.5, gamma=0.25, scale=0.5).to_dict(), {"kind": "simpo", "beta": 1.5, "gamma": 0.25, "scale": 0.5})
        self.assertEqual(losses.ORPO().to_dict(), {"kind": "orpo", "beta": 0.1})
        self.assertEqual(losses.ORPO(beta=0.2, scale=0.5).to_dict(), {"kind": "orpo", "beta": 0.2, "scale": 0.5})
        self.assertEqual(losses.KTO().to_dict(), {"kind": "kto", "beta": 0.1, "desirable_weight": 1.0, "undesirable_weight": 1.0})
        self.assertEqual(
            losses.KTO(beta=0.2, desirable_weight=1.5, undesirable_weight=0.8, scale=0.25).to_dict(),
            {"kind": "kto", "beta": 0.2, "desirable_weight": 1.5, "undesirable_weight": 0.8, "scale": 0.25},
        )
        self.assertEqual(losses.NPO().to_dict(), {"kind": "npo", "beta": 0.1})
        self.assertEqual(losses.NPO(beta=0.3, scale=0.5).to_dict(), {"kind": "npo", "beta": 0.3, "scale": 0.5})
        self.assertEqual(losses.KLAnchor().to_dict(), {"kind": "kl_anchor", "beta": 0.1, "mode": "k3"})
        self.assertEqual(losses.KLAnchor(beta=0.0, mode="mse", scale=0.5).to_dict(), {"kind": "kl_anchor", "beta": 0.0, "mode": "mse", "scale": 0.5})

        for bad in (
            lambda: losses.SimPO(beta=0.0),
            lambda: losses.SimPO(gamma=-1.0),
            lambda: losses.ORPO(beta=0.0),
            lambda: losses.KTO(beta=0.0),
            lambda: losses.KTO(desirable_weight=0.0),
            lambda: losses.KTO(undesirable_weight=-0.5),
            lambda: losses.NPO(beta=0.0),
            lambda: losses.KLAnchor(beta=-0.1),
            lambda: losses.KLAnchor(mode="l1"),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                bad()

    def test_wire_payloads_and_ref_logprobs_datum(self) -> None:
        trainer, _, sender = setup()
        d = Datum(
            tokens=[1, 2, 3],
            weights=[0.0, 1.0, 1.0],
            ref_logprobs=[0.0, -0.5, -0.25],
            advantages=[0.0, 1.0, 1.0],
        )
        self.assertIn("ref_logprobs", repr(d))
        wire_d = d.to_dict()
        self.assertEqual(unpack(wire_d["ref_logprobs"]), [0.0, -0.5, -0.25])

        trainer.forward_backward([d, d], loss=losses.SimPO(beta=2.5, gamma=0.4)).result()
        trainer.forward_backward([d, d], loss=losses.ORPO(beta=0.15)).result()
        trainer.forward_backward([d], loss=losses.KTO(beta=0.1, desirable_weight=1.2, undesirable_weight=0.9)).result()
        trainer.forward_backward([d], loss=losses.NPO(beta=0.2)).result()
        trainer.forward_backward([d], loss=losses.KLAnchor(beta=0.3, mode="mse")).result()

        posts = op_posts(sender)
        self.assertEqual(posts[0].json["loss"], {"type": "simpo", "beta": 2.5, "gamma": 0.4})
        self.assertEqual(posts[1].json["loss"], {"type": "orpo", "beta": 0.15})
        self.assertEqual(posts[2].json["loss"], {"type": "kto", "beta": 0.1, "desirable_weight": 1.2, "undesirable_weight": 0.9})
        self.assertEqual(posts[3].json["loss"], {"type": "npo", "beta": 0.2})
        self.assertEqual(posts[4].json["loss"], {"type": "kl_anchor", "beta": 0.3, "mode": "mse"})
        self.assertIn("ref_logprobs", posts[2].json["data"][0])


class CustomLossRefLogprobsTests(unittest.TestCase):
    def test_include_ref_logprobs_true_and_false_with_fake_torch(self) -> None:
        seen_ref: list[Any] = []

        class RefAwareLoss(losses.CustomLoss):
            def compute(self, data: Any, out: Any) -> Any:
                seen_ref.append(out.ref_logprobs)
                val = _FakeTensor([1.25], requires_grad=True)
                for lp in out.logprobs:
                    val._parents.append((lp, [0.0, -0.5, -0.5]))
                return val

        # 1. Default include_ref_logprobs=False -> NO extra forward call, out.ref_logprobs is None
        trainer, server, sender = setup()
        server.forward_logprobs = [f32([0.0, -1.0, -2.0])]
        with mock.patch.object(tr, "_torch", lambda: _FakeTorch):
            res = trainer.forward_backward([Datum(tokens=[1, 2, 3], weights=[0, 1, 1])], loss=RefAwareLoss()).result()
        self.assertAlmostEqual(res.loss, 1.25)
        self.assertIsNone(seen_ref[-1])
        posts = op_posts(sender)
        self.assertEqual([p.path.rsplit("/", 1)[1] for p in posts], ["forward", "forward_backward"])

        # 2. include_ref_logprobs=True (instance kwarg) -> fetches weights="initial"
        trainer2, server2, sender2 = setup()
        base_handler = server2.__call__

        def custom_handler(sent: Any) -> Any:
            reply = base_handler(sent)
            if sent.method == "POST" and sent.path.endswith("/forward"):
                seq = int(sent.json["seq"])
                lps = [f32([0.0, -0.5, -1.5])] if sent.json.get("weights") == "initial" else [f32([0.0, -1.0, -2.0])]
                server2.finish(
                    seq,
                    result={"type": "forward", "logprobs": lps, "loss": None, "loss_sum": None, "weight_sum": None, "metrics": None},
                )
            return reply

        sender2.handler = custom_handler
        with mock.patch.object(tr, "_torch", lambda: _FakeTorch):
            res2 = trainer2.forward_backward(
                [Datum(tokens=[1, 2, 3], weights=[0, 1, 1])],
                loss=RefAwareLoss(include_ref_logprobs=True),
            ).result()
        self.assertAlmostEqual(res2.loss, 1.25)
        self.assertIsNotNone(seen_ref[-1])
        self.assertFalse(seen_ref[-1][0].requires_grad)
        self.assertEqual(seen_ref[-1][0].tolist(), [0.0, -0.5, -1.5])
        posts2 = op_posts(sender2)
        self.assertEqual([p.path.rsplit("/", 1)[1] for p in posts2], ["forward", "forward", "forward_backward"])
        self.assertEqual(posts2[0].json["weights"], "current")
        self.assertEqual(posts2[1].json["weights"], "initial")

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_include_ref_logprobs_true_with_real_torch_and_chats(self) -> None:
        import torch

        class KLRegLoss(losses.CustomLoss):
            include_ref_logprobs = True

            def compute(self, data: Any, out: Any) -> Any:
                assert out.ref_logprobs is not None
                assert not out.ref_logprobs[0].requires_grad
                assert out.ref_logprobs[0].dtype == torch.float32
                assert out.ref_logprobs[0].shape == out.logprobs[0].shape
                diff = out.logprobs[0] - out.ref_logprobs[0]
                return (out.mask(0) * (-out.logprobs[0] + 0.5 * diff * diff)).sum()

        trainer, server, sender = setup()
        server.results["render"] = {
            "type": "render",
            "data": [{"tokens": i32([10, 20, 30]), "weights": f32([0.0, 1.0, 1.0]), "truncated": False}],
        }
        orig_handler = server.__call__

        def dispatch(sent: Any) -> Any:
            reply = orig_handler(sent)
            if sent.method == "POST" and sent.path.endswith("/forward"):
                seq = int(sent.json["seq"])
                lps = [f32([0.0, -0.5, -1.0])] if sent.json.get("weights") == "initial" else [f32([0.0, -1.5, -2.0])]
                server.finish(
                    seq,
                    result={"type": "forward", "logprobs": lps, "loss": None, "loss_sum": None, "weight_sum": None, "metrics": None},
                )
            return reply

        sender.handler = dispatch
        chat = Record(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])
        res = trainer.forward_backward([chat], loss=KLRegLoss()).result()
        posts = op_posts(sender)
        self.assertEqual([p.path.rsplit("/", 1)[1] for p in posts], ["render", "forward", "forward", "forward_backward"])
        self.assertEqual(posts[2].json["weights"], "initial")
        # diff = [0, -1, -1]; loss = (1.5 + 0.5*1) + (2.0 + 0.5*1) = 4.5
        self.assertAlmostEqual(res.loss, 4.5, places=5)
        # d/dlp = -1 + diff = -2 on tokens 1 and 2
        self.assertEqual(unpack(posts[3].json["data"][0]["coefficients"]), [0.0, -2.0, -2.0])


class TrainerStepHelperTests(unittest.TestCase):
    def test_train_step_pipelines_logs_and_returns_step_result(self) -> None:
        trainer, server, sender = setup()
        metrics_calls: list[dict[str, Any]] = []
        step_counter = 0
        orig = server.__call__

        def handler(sent: Any) -> Any:
            nonlocal step_counter
            if sent.method == "POST" and sent.path.endswith("/metrics"):
                metrics_calls.append(sent.json)
                return json_reply({"step": sent.json["step"], "metrics": sent.json["metrics"], "timestamp": "2026-12-01T00:00:00Z"}, 201)
            if sent.method == "POST" and sent.path.endswith("/optim_step"):
                step_counter += 1
                server.results["optim_step"] = {"type": "optim_step", "step": step_counter, "grad_norm": 0.3, "skipped": False}
            return orig(sent)

        sender.handler = handler
        batch = [Datum(tokens=[1, 2, 3], weights=[0.0, 1.0, 1.0])]
        res = trainer.train_step(
            batch,
            loss=losses.CrossEntropy(),
            optim=optim.AdamW(lr=1e-4),
            metrics={"mean_reward": 0.75},
        )
        self.assertIsInstance(res, StepResult)
        self.assertEqual(res.step, 1)
        self.assertEqual(trainer.step, 1)  # trainer.step int attribute remains intact
        self.assertAlmostEqual(res.loss, 1.5)
        self.assertAlmostEqual(res.grad_norm or 0.0, 0.3)
        self.assertEqual(res.forward_backward.loss, 1.5)
        self.assertEqual(res.optim_step.step, 1)
        self.assertEqual(len(metrics_calls), 1)
        self.assertEqual(metrics_calls[0], {"step": 1, "metrics": {"loss": 1.5, "mean_reward": 0.75}})

        # log=False skips /metrics and loss defaults to CrossEntropy()
        res2 = trainer.train_step(
            batch,
            optim=optim.AdamW(lr=1e-4),
            log=False,
        )
        self.assertEqual(res2.step, 2)
        self.assertEqual(len(metrics_calls), 1)

        # Async counterpart (also with default loss)
        res3 = asyncio.run(
            trainer.train_step_async(
                batch,
                optim=optim.AdamW(lr=1e-4),
                metrics={"acc": 0.9},
            )
        )
        self.assertEqual(res3.step, 3)
        self.assertEqual(metrics_calls[-1], {"step": 3, "metrics": {"loss": 1.5, "acc": 0.9}})

        # Transient /metrics failure never crashes a completed step
        def flaky_metrics(sent: Any) -> Any:
            if sent.method == "POST" and sent.path.endswith("/metrics"):
                return json_reply({"detail": "unavailable"}, 503)
            return handler(sent)

        sender.handler = flaky_metrics
        res4 = trainer.train_step(batch, optim=optim.AdamW(lr=1e-4))
        self.assertEqual(res4.step, 4)

        # Empty RL Batch fails cleanly before submitting optim_step
        empty_batch = grad._rl.Batch([], temperature=1.0)
        with self.assertRaisesRegex(ValueError, "empty Batch"):
            trainer.train_step(empty_batch, optim=optim.AdamW(lr=1e-4))
        with self.assertRaisesRegex(ValueError, "empty Batch"):
            asyncio.run(trainer.train_step_async(empty_batch, optim=optim.AdamW(lr=1e-4)))


class ExpandedHfColumnsClientTests(unittest.TestCase):
    def test_from_hf_sends_expanded_columns_and_validates_dotted_paths(self) -> None:
        reset()
        seen: list[dict[str, Any]] = []

        def handler(sent: Any) -> Any:
            if sent.method == "POST" and sent.path.endswith("/imports"):
                seen.append(sent.json)
                return json_reply(
                    {
                        "id": "imp_1",
                        "workspace_id": "ws_1",
                        "dataset": "custom-ds",
                        "status": "completed",
                        "source": sent.json["source"],
                        "connector": "auto",
                        "attempt": 1,
                        "imported_count": 2,
                        "dropped_count": 0,
                        "detected_scores": [],
                        "drop_reasons": [],
                        "dataset_version": 1,
                        "error": None,
                        "created_at": "2026-12-01T00:00:00Z",
                        "updated_at": "2026-12-01T00:00:00Z",
                    },
                    202,
                )
            return json_reply(
                {
                    "id": "ds_1",
                    "workspace_id": "ws_1",
                    "name": "custom-ds",
                    "version": 1,
                    "record_count": 2,
                    "metadata": {},
                    "created_at": "2026-12-01T00:00:00Z",
                    "updated_at": "2026-12-01T00:00:00Z",
                },
                200,
            )

        client, _, _ = make_client(handler=handler)
        client.datasets.from_hf(
            "org/custom",
            name="custom-ds",
            prompt="data.question",
            columns={
                "system": "data.sys",
                "input": "data.ctx",
                "output": "data.out",
                "expected_output": "data.gold",
                "tools": "meta.tools",
                "negatives": "ret.negs",
                "scores": "rm.scores",
                "label": "rm.label",
                "id": "meta.id",
                "group_id": "meta.gid",
                "session_id": "meta.sid",
            },
            wait=False,
        )
        cols = seen[0]["source"]["columns"]
        self.assertEqual(cols["system"], "data.sys")
        self.assertEqual(cols["prompt"], "data.question")
        self.assertEqual(cols["expected_output"], "data.gold")
        self.assertEqual(cols["label"], "rm.label")
        self.assertEqual(cols["group_id"], "meta.gid")

        with self.assertRaisesRegex(ValueError, "Invalid column path"):
            client.datasets.from_hf("org/custom", prompt="data..question", wait=False)
