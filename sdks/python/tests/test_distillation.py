"""Unit tests for On-Policy Distillation (OPD), Prompt Distillation, and Self-Distillation (SDFT)."""

from __future__ import annotations

import asyncio
import json
import math
import unittest
from typing import Any

import httpx

import _fakes  # noqa: F401

import grad
from grad import (
    Datum,
    GradError,
    OnPolicyDistiller,
    OpenAITeacher,
    PromptDistiller,
    SelfDistiller,
    Snapshot,
    SnapshotTeacher,
    Task,
    TeacherScorer,
    TokenSegment,
    TrainerTeacher,
    Trajectory,
    advantages,
    distillation_advantages,
    distillation_advantages_async,
    losses,
    optim,
)
from grad.trainers import (
    ForwardBackwardResult,
    ForwardResult,
    Future,
    OptimStepResult,
    RenderedDatum,
    RenderResult,
    Sample,
    SampledPrompt,
    SampleResult,
    SnapshotInfo,
)


class _Resolved:
    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self, timeout: float | None = None) -> Any:
        return self._value

    def __await__(self) -> Any:
        async def _inner() -> Any:
            return self._value

        return _inner().__await__()


class _FakeTrainer:
    def __init__(self, trainer_id: str = "trn_student") -> None:
        self.id = trainer_id
        self.step = 0
        self.forward_calls: list[dict[str, Any]] = []
        self.render_calls: list[Any] = []
        self.sample_calls: list[dict[str, Any]] = []
        self.fb_calls: list[dict[str, Any]] = []
        self.optim_calls: list[Any] = []
        self.teacher_lp_fn: Any = None

    def forward(self, data: Any, weights: str | Snapshot = "current", *, temperature: float | None = None) -> _Resolved:
        self.forward_calls.append({"data": list(data), "weights": weights, "temperature": temperature})
        lps = []
        for d in data:
            toks = list(d.tokens)
            if self.teacher_lp_fn is not None:
                lps.append(self.teacher_lp_fn(toks, weights, temperature))
            else:
                # Deterministic logprob distinct per token value and prefix length
                lps.append([0.0] + [-0.1 * ((tok % 5) + 1) for tok in toks[1:]])
        return _Resolved(ForwardResult(logprobs=lps))

    def render(self, data: Any) -> _Resolved:
        self.render_calls.append(data)
        out = []
        for item in data:
            # Encode each message role/content length into distinct prefix tokens so tests verify exact prefix substitution
            msgs = item["messages"][:-1]  # drop placeholder assistant '.'
            prefix = [900 + i for i in range(max(2, len(msgs) + 2))]
            if msgs and msgs[0].get("role") == "system":
                prefix = [999, len(str(msgs[0].get("content", "")))] + prefix
            out.append(RenderedDatum(tokens=[*prefix, 777], weights=[0.0] * len(prefix) + [1.0]))
        return _Resolved(RenderResult(data=out))

    def sample(self, prompts: Any, **kwargs: Any) -> _Resolved:
        self.sample_calls.append({"prompts": prompts, **kwargs})
        num_samples = int(kwargs.get("num_samples", 1))
        results = []
        for i, _p in enumerate(prompts):
            samples = [
                Sample(
                    tokens=[10 + s, 11 + s, 12 + s],
                    logprobs=[-0.5, -0.4, -0.3],
                    text=f"reply-{i}-{s}",
                    finish_reason="stop",
                    message={"role": "assistant", "content": f"reply-{i}-{s}"},
                )
                for s in range(num_samples)
            ]
            results.append(SampledPrompt(prompt_tokens=[1, 2, 3 + i], samples=samples))
        return _Resolved(SampleResult(results=results))

    def forward_backward(self, data: Any, loss: Any = None, *, temperature: float | None = None) -> _Resolved:
        self.fb_calls.append({"data": data, "loss": loss, "temperature": temperature})
        return _Resolved(ForwardBackwardResult(loss=0.25, weight_sum=float(sum(sum(d.weights) for d in data))))

    def optim_step(self, opt: Any) -> _Resolved:
        self.optim_calls.append(opt)
        self.step += 1
        return _Resolved(OptimStepResult(step=self.step, grad_norm=0.5, lr=4e-5))


class _FakeSnapshot:
    def __init__(self, trainer: Any, seq: int = 7, *, omit_prompt_logprobs: bool = False) -> None:
        self.trainer = trainer
        self.seq = seq
        self.omit_prompt_logprobs = omit_prompt_logprobs
        self.calls: list[dict[str, Any]] = []

    def sample(self, prompts: Any, **kwargs: Any) -> _Resolved:
        self.calls.append({"prompts": prompts, **kwargs})
        results = []
        for p in prompts:
            lp = None if self.omit_prompt_logprobs else [0.0] + [-0.2] * (len(p) - 1)
            results.append(
                SampledPrompt(
                    prompt_tokens=list(p),
                    prompt_logprobs=lp,
                    samples=[Sample(tokens=[99], logprobs=[-0.1], text="")],
                )
            )
        return _Resolved(SampleResult(results=results))


def _make_traj(
    prompt: list[int],
    completion: list[int],
    student_lps: list[float],
    *,
    reward: float | None = None,
    temp: float = 1.0,
    top_p: float = 1.0,
    top_k: int | None = None,
    messages: list[dict[str, Any]] | None = None,
    failed: bool = False,
) -> Trajectory:
    seg = TokenSegment()
    seg.add(prompt)
    seg.add(completion, turn=0, logprobs=student_lps)
    sampling: dict[str, Any] = {"temperature": temp, "top_p": top_p, "max_tokens": 64}
    if top_k is not None:
        sampling["top_k"] = top_k
    return Trajectory(
        messages=messages or [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        segments=[seg],
        reward=reward,
        finish_reason="error" if failed else "done",
        sampling=sampling,
        policy={"trainer_id": "trn_student", "snapshot_seq": 3},
        turns=1,
        rollout_id="ro_test",
    )


class DistillationTests(unittest.TestCase):
    def test_distillation_modes_closed_form_and_clip_and_discount(self) -> None:
        traj = _make_traj([1, 2], [10, 11], [-1.0, -0.5])

        class _ConstTeacher:
            def score_logprobs(self, pairs: Any) -> list[list[float]]:
                self.last_pairs = pairs
                return [[-0.2, -0.8] for _ in pairs]

        teacher = _ConstTeacher()
        self.assertIsInstance(teacher, TeacherScorer)

        # reverse_kl: kl_coef * (teacher_lp - student_lp)
        b_rev = distillation_advantages([traj], teacher, kl_coef=2.0, mode="reverse_kl")
        self.assertEqual(len(b_rev), 1)
        self.assertEqual(b_rev[0].advantages[:2], [0.0, 0.0])
        self.assertAlmostEqual(b_rev[0].advantages[2], 2.0 * (-0.2 - (-1.0)), places=6)
        self.assertAlmostEqual(b_rev[0].advantages[3], 2.0 * (-0.8 - (-0.5)), places=6)
        # reverse KL metric = mean(student_lp - teacher_lp)
        self.assertAlmostEqual(b_rev.metrics["distill_kl_reverse"], ((-1.0 - -0.2) + (-0.5 - -0.8)) / 2.0, places=6)
        self.assertGreater(b_rev.metrics["distill_kl_v2"], 0.0)

        # reverse_kl with clip_kl and backward discount
        b_disc = distillation_advantages([traj], teacher, kl_coef=1.0, mode="reverse_kl", clip_kl=0.5, discount=0.5)
        # raw clipped: [0.5, -0.3]; backward: t3 = -0.3, t2 = 0.5 + 0.5*(-0.3) = 0.35
        self.assertAlmostEqual(b_disc[0].advantages[3], -0.3, places=6)
        self.assertAlmostEqual(b_disc[0].advantages[2], 0.35, places=6)

        # forward_kl: exp(teacher - student) - 1, safely clamped for extreme values
        b_fwd = distillation_advantages([traj], teacher, kl_coef=1.0, mode="forward_kl")
        self.assertAlmostEqual(b_fwd[0].advantages[2], math.exp(0.8) - 1.0, places=6)
        self.assertAlmostEqual(b_fwd[0].advantages[3], math.exp(-0.3) - 1.0, places=6)

        # Extreme diff does not overflow in forward_kl or jsd
        extreme = _make_traj([1, 2], [10, 11], [-100.0, 0.0])

        class _ExtremeTeacher:
            def score_logprobs(self, pairs: Any) -> list[list[float]]:
                return [[0.0, -100.0] for _ in pairs]

        b_ext_fwd = distillation_advantages([extreme], _ExtremeTeacher(), mode="forward_kl")
        self.assertTrue(all(math.isfinite(x) for x in b_ext_fwd[0].advantages))

        # jsd: exact score-function gradient of -D_JS(p || q) = 0.5 * (log(1 + exp(teacher_lp - student_lp)) - log(2))
        b_jsd = distillation_advantages([traj], teacher, kl_coef=1.0, mode="jsd")
        expected_2 = 0.5 * (math.log1p(math.exp(-0.2 - (-1.0))) - math.log(2.0))
        expected_3 = 0.5 * (math.log1p(math.exp(-0.8 - (-0.5))) - math.log(2.0))
        self.assertAlmostEqual(b_jsd[0].advantages[2], expected_2, places=6)
        self.assertAlmostEqual(b_jsd[0].advantages[3], expected_3, places=6)
        b_ext_jsd = distillation_advantages([extreme], _ExtremeTeacher(), mode="jsd")
        self.assertTrue(all(math.isfinite(x) for x in b_ext_jsd[0].advantages))
        # teacher=0, student=-100 => diff=+100 => 0.5*(100 - log 2); teacher=-100, student=0 => diff=-100 => -0.5*log 2
        self.assertAlmostEqual(b_ext_jsd[0].advantages[2], 0.5 * (100.0 - math.log(2.0)), places=6)
        self.assertAlmostEqual(b_ext_jsd[0].advantages[3], -0.5 * math.log(2.0), places=6)

    def test_distillation_exact_policy_gradients_against_finite_differences(self) -> None:
        # Verify E_{y~p}[grad_theta log p(y) * A(y)] == grad_theta(-D(p || q)) on an asymmetric 3-class distribution.
        logits = [0.7, -0.4, 0.1]
        q_probs = [0.15, 0.55, 0.30]

        def softmax(zs: list[float]) -> list[float]:
            m = max(zs)
            exps = [math.exp(z - m) for z in zs]
            s = sum(exps)
            return [e / s for e in exps]

        def divergence(mode: str, ps: list[float]) -> float:
            if mode == "reverse_kl":
                return sum(p * math.log(p / q) for p, q in zip(ps, q_probs))
            if mode == "forward_kl":
                return sum(q * math.log(q / p) for p, q in zip(ps, q_probs))
            ms = [0.5 * (p + q) for p, q in zip(ps, q_probs)]
            return 0.5 * sum(p * math.log(p / m) + q * math.log(q / m) for p, q, m in zip(ps, q_probs, ms))

        p_probs = softmax(logits)
        p_lps = [math.log(p) for p in p_probs]
        q_lps = [math.log(q) for q in q_probs]

        class _ExactTeacher:
            def score_logprobs(self, pairs: Any) -> list[list[float]]:
                return [[q_lps[c[0]]] for _p, c in pairs]

        trajs = [_make_traj([1], [k], [p_lps[k]]) for k in range(3)]
        eps = 1e-6
        for mode in ("reverse_kl", "forward_kl", "jsd"):
            batch = distillation_advantages(trajs, _ExactTeacher(), mode=mode)
            advs = [batch[k].advantages[1] for k in range(3)]
            # Policy gradient wrt logit j: sum_k p_k * (delta_{kj} - p_j) * A_k
            for j in range(3):
                pg_j = sum(p_probs[k] * ((1.0 if k == j else 0.0) - p_probs[j]) * advs[k] for k in range(3))
                z_plus = list(logits)
                z_minus = list(logits)
                z_plus[j] += eps
                z_minus[j] -= eps
                fd_j = (-divergence(mode, softmax(z_plus)) - (-divergence(mode, softmax(z_minus)))) / (2 * eps)
                self.assertAlmostEqual(pg_j, fd_j, places=6, msg=f"mode={mode}, logit={j}")

    def test_thinking_on_render_placeholder_student_sample_and_media_propagation(self) -> None:
        from grad.media import MediaItem

        trainer: Any = _FakeTrainer()
        pd = PromptDistiller(trainer, system_prompt="Think carefully.", thinking="on")
        pd.step(["Solve 3+4"], sample={"max_tokens": 32}, optim=optim.AdamW(lr=5e-5))
        # Student sample received per-prompt thinking="on"
        self.assertEqual(trainer.sample_calls[-1]["prompts"][0]["thinking"], "on")
        # Teacher render placeholder includes reasoning_content so thinking="on" templates do not 422
        render_item = trainer.render_calls[-1][0]
        self.assertEqual(render_item["thinking"], "on")
        self.assertEqual(render_item["messages"][-1].get("reasoning_content"), ".")

        # Default thinking=None and thinking="auto" also enable thinking in sample(), so the
        # teacher placeholder must include reasoning_content (whereas thinking="off" omits it).
        for mode_val, expect_reasoning in ((None, True), ("auto", True), ("off", False)):
            t_mode: Any = _FakeTrainer()
            PromptDistiller(t_mode, system_prompt="Be concise.", thinking=mode_val).step(
                ["Solve 3+4"], sample={"max_tokens": 16}, optim=optim.AdamW(lr=5e-5)
            )
            r_item = t_mode.render_calls[-1][0]
            self.assertEqual("reasoning_content" in r_item["messages"][-1], expect_reasoning, f"thinking={mode_val!r}")

        # Per-step sample={"thinking": "off"} override propagates to teacher prefix rendering too.
        t_override: Any = _FakeTrainer()
        PromptDistiller(t_override, system_prompt="Be concise.").step(
            ["Solve 3+4"], sample={"max_tokens": 16, "thinking": "off"}, optim=optim.AdamW(lr=5e-5)
        )
        self.assertEqual(t_override.sample_calls[-1]["prompts"][0]["thinking"], "off")
        self.assertEqual(t_override.render_calls[-1][0].get("thinking"), "off")
        self.assertNotIn("reasoning_content", t_override.render_calls[-1][0]["messages"][-1])

        # Media attached to TokenSegment or SampledPrompt is preserved onto output Datums
        media_item = MediaItem(kind="image", mime="image/png", data="AAAA")
        traj = _make_traj([1, 2], [10, 11], [-0.5, -0.5])
        traj.segments[0].media = [media_item]
        batch = distillation_advantages([traj], TrainerTeacher(trainer, weights="base"))
        self.assertEqual(batch[0].media, [media_item])

        class _MediaSampleTrainer(_FakeTrainer):
            def sample(self, prompts: Any, **kwargs: Any) -> _Resolved:
                res = super().sample(prompts, **kwargs).result()
                for sp in res.results:
                    sp.media = [media_item]
                return _Resolved(res)

        mt: Any = _MediaSampleTrainer()
        opd_res = OnPolicyDistiller(mt, TrainerTeacher(mt, weights="base")).step(["describe"], optim=optim.AdamW(lr=5e-5))
        self.assertEqual(opd_res.trajectories[0].segments[0].media, [media_item])
        self.assertEqual(opd_res.batch[0].media, [media_item])

    def test_reward_blending_grouped_and_flat(self) -> None:
        t1 = _make_traj([1, 2], [10, 11], [-0.5, -0.5], reward=1.0)
        t2 = _make_traj([1, 2], [10, 11], [-0.5, -0.5], reward=0.0)
        failed = _make_traj([1, 2], [10, 11], [-0.5, -0.5], reward=0.0, failed=True)

        class _ZeroKLTeacher:
            def score_logprobs(self, pairs: Any) -> list[list[float]]:
                return [[-0.5, -0.5] for _ in pairs]

        # Grouped: GroupStd produces [+1.0, -1.0]
        bg = distillation_advantages([[t1, t2, failed]], _ZeroKLTeacher(), kl_coef=1.0, reward_weight=0.5)
        self.assertEqual(len(bg), 2)
        self.assertAlmostEqual(bg[0].advantages[2], 0.5, places=6)
        self.assertAlmostEqual(bg[1].advantages[2], -0.5, places=6)

        # Flat without estimator: uses raw reward directly
        bf = distillation_advantages([t1, t2], _ZeroKLTeacher(), kl_coef=1.0, reward_weight=0.25)
        self.assertAlmostEqual(bf[0].advantages[2], 0.25, places=6)
        self.assertAlmostEqual(bf[1].advantages[2], 0.0, places=6)

        # Flat with explicit estimator
        bfe = distillation_advantages([t1, t2], _ZeroKLTeacher(), kl_coef=1.0, reward_weight=1.0, advantage_estimator=advantages.GroupMean())
        self.assertAlmostEqual(bfe[0].advantages[2], 0.5, places=6)
        self.assertAlmostEqual(bfe[1].advantages[2], -0.5, places=6)

    def test_multi_turn_prefix_alignment_with_teacher_tokens_fn_and_messages_fn(self) -> None:
        # 2-turn trajectory inside one TokenSegment: prompt(2) + turn0(2) + env(2) + turn1(2)
        seg = TokenSegment()
        seg.add([1, 2])
        seg.add([10, 11], turn=0, logprobs=[-0.6, -0.4])
        seg.add([20, 21])  # tool output (weight 0)
        seg.add([30, 31], turn=1, logprobs=[-0.7, -0.3])
        traj = Trajectory(
            messages=[
                {"role": "user", "content": "solve"},
                {"role": "assistant", "content": "call tool"},
                {"role": "tool", "content": "42"},
                {"role": "assistant", "content": "answer is 42"},
            ],
            segments=[seg],
            finish_reason="done",
            sampling={"temperature": 1.0, "top_p": 1.0, "max_tokens": 64},
            turns=2,
        )

        # Teacher prefix has 5 tokens; completion_span has 6 tokens [10, 11, 20, 21, 30, 31]
        seen_pairs: list[tuple[list[int], list[int]]] = []

        class _TrackingTeacher:
            def score_logprobs(self, pairs: Any) -> list[list[float]]:
                for p, c in pairs:
                    seen_pairs.append((list(p), list(c)))
                # Return distinct logprobs per position in completion_span
                return [[-0.1 * (j + 1) for j in range(len(c))] for _p, c in pairs]

        batch = distillation_advantages(
            [traj],
            _TrackingTeacher(),
            teacher_tokens_fn=lambda _t: [50, 51, 52, 53, 54],
        )
        self.assertEqual(seen_pairs, [([50, 51, 52, 53, 54], [10, 11, 20, 21, 30, 31])])
        # Positions 2, 3 (turn 0) align to indices 0, 1 (-0.1, -0.2); positions 4, 5 (env) stay 0.0;
        # positions 6, 7 (turn 1) align to indices 4, 5 (-0.5, -0.6)!
        advs = batch[0].advantages
        self.assertEqual(advs[0], 0.0)
        self.assertEqual(advs[1], 0.0)
        self.assertAlmostEqual(advs[2], -0.1 - (-0.6), places=6)
        self.assertAlmostEqual(advs[3], -0.2 - (-0.4), places=6)
        self.assertEqual(advs[4], 0.0)
        self.assertEqual(advs[5], 0.0)
        self.assertAlmostEqual(advs[6], -0.5 - (-0.7), places=6)
        self.assertAlmostEqual(advs[7], -0.6 - (-0.3), places=6)

        # Multi-segment trajectory with 2-arg teacher_messages_fn renders exact prefix per segment
        seg2 = TokenSegment()
        seg2.add([80, 81])
        seg2.add([40, 41], turn=1, logprobs=[-0.5, -0.5])
        multi_seg_traj = Trajectory(messages=traj.messages, segments=[seg, seg2], finish_reason="done", sampling={"temperature": 1.0, "top_p": 1.0}, turns=2)
        trainer: Any = _FakeTrainer()
        tt = TrainerTeacher(trainer, weights="base")
        seen_prefixes: list[list[dict[str, Any]]] = []

        def msg_fn(prefix_msgs: list[dict[str, Any]], _t: Trajectory) -> list[dict[str, Any]]:
            seen_prefixes.append(prefix_msgs)
            return [{"role": "system", "content": "long prompt"}, *prefix_msgs]

        batch2 = distillation_advantages([multi_seg_traj], tt, teacher_messages_fn=msg_fn, thinking="off")
        self.assertEqual(len(batch2), 2)
        # Segment 0 starts at turn 0 -> prefix_msgs = [user]; Segment 1 starts at turn 1 -> [user, asst0, tool]
        self.assertEqual(len(seen_prefixes[0]), 1)
        self.assertEqual(len(seen_prefixes[1]), 3)
        # Single batched render call!
        self.assertEqual(len(trainer.render_calls), 1)
        self.assertEqual(len(trainer.render_calls[0]), 2)

    def test_trainer_teacher_snapshot_ownership_and_async(self) -> None:
        t1: Any = _FakeTrainer("trn_1")
        t2: Any = _FakeTrainer("trn_2")
        fut1: Future[SnapshotInfo] = Future(t1, 5, "snapshot", lambda x: x)
        snap1 = Snapshot(t1, fut1)
        fut2: Future[SnapshotInfo] = Future(t2, 9, "snapshot", lambda x: x)
        snap2 = Snapshot(t2, fut2)

        tt = TrainerTeacher(t1, weights=snap1)
        self.assertEqual(tt.weights, "snapshot:5")
        out = tt.score_logprobs([([1, 2], [10, 11]), ([1, 2], [])])
        self.assertEqual(len(out[0]), 2)
        self.assertEqual(out[1], [])
        self.assertEqual(t1.forward_calls[-1]["weights"], "snapshot:5")

        # Snapshot belonging to another trainer is rejected (matching grad.KL)
        with self.assertRaises(ValueError):
            TrainerTeacher(t1, weights=snap2)
        with self.assertRaises(ValueError):
            TrainerTeacher(t1, weights="invalid_weights")
        with self.assertRaises(TypeError):
            TrainerTeacher(t1, weights=123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TrainerTeacher("not_a_trainer")  # type: ignore[arg-type]

        # Async distillation_advantages_async works end-to-end
        traj = _make_traj([1, 2], [10, 11], [-0.5, -0.5])
        batch_async = asyncio.run(
            distillation_advantages_async(
                [traj],
                tt,
                teacher_messages_fn=lambda t: [{"role": "system", "content": "sys"}, *t.input.messages],
            )
        )
        self.assertEqual(len(batch_async), 1)
        self.assertEqual(len(batch_async[0].advantages), 4)

    def test_snapshot_teacher_sync_async_and_errors(self) -> None:
        trainer: Any = _FakeTrainer()
        snap: Any = _FakeSnapshot(trainer, seq=4)
        st = SnapshotTeacher(snap)
        res = st.score_logprobs([([1, 2], [10, 11, 12]), ([1], [])])
        self.assertEqual(res[0], [-0.2, -0.2, -0.2])
        self.assertEqual(res[1], [])
        self.assertTrue(snap.calls[0]["prompt_logprobs"])
        self.assertEqual(snap.calls[0]["max_tokens"], 1)

        res_async = asyncio.run(st.score_logprobs_async([([1, 2], [10, 11])]))
        self.assertEqual(res_async, [[-0.2, -0.2]])

        bad_snap: Any = _FakeSnapshot(trainer, seq=4, omit_prompt_logprobs=True)
        with self.assertRaises(ValueError) as ctx:
            SnapshotTeacher(bad_snap).score_logprobs([([1, 2], [10])])
        self.assertIn("prompt_logprobs", str(ctx.exception))
        with self.assertRaises(TypeError):
            SnapshotTeacher("not_a_snapshot")  # type: ignore[arg-type]

    def test_openai_teacher_with_mock_httpx_and_errors(self) -> None:
        seen_bodies: list[dict[str, Any]] = []

        def ok_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            self.assertEqual(request.headers.get("authorization"), "Bearer sk-test")
            prompts = body["prompt"]
            # Return choices out of order to verify index sorting
            choices = [
                {
                    "index": idx,
                    "logprobs": {"token_logprobs": [None] + [-0.15 * (j + 1) for j in range(len(p) - 1)]},
                }
                for idx, p in enumerate(prompts)
            ]
            choices.reverse()
            return httpx.Response(200, json={"choices": choices})

        with httpx.Client(transport=httpx.MockTransport(ok_handler)) as hc:
            with OpenAITeacher("http://vllm.local/v1", "qwen/qwen3-32b", api_key="sk-test", client=hc) as teacher:
                # Non-1.0 temperature must fail fast because OpenAI /v1/completions echo returns T=1.0 logprobs
                with self.assertRaises(ValueError) as temp_ctx:
                    teacher.score_logprobs([([1, 2], [10, 11])], temperature=0.8)
                self.assertIn("temperature=0.8", str(temp_ctx.exception))

                lps = teacher.score_logprobs([([1, 2], [10, 11]), ([1], [20, 21, 22]), ([5], [])], temperature=1.0)
                self.assertEqual(len(lps), 3)
                for got, exp in zip(lps[0], [-0.3, -0.45]):
                    self.assertAlmostEqual(got, exp, places=6)
                for got, exp in zip(lps[1], [-0.15, -0.3, -0.45]):
                    self.assertAlmostEqual(got, exp, places=6)
                self.assertEqual(lps[2], [])
                self.assertEqual(seen_bodies[0]["echo"], True)
                self.assertEqual(seen_bodies[0]["max_tokens"], 0)
                self.assertEqual(seen_bodies[0]["logprobs"], 1)
                self.assertNotIn("temperature", seen_bodies[0])

                # Async wrapper works cleanly
                lps_async = asyncio.run(teacher.score_logprobs_async([([1, 2], [10])]))
                self.assertEqual(len(lps_async[0]), 1)

        # Missing logprobs -> clear ValueError
        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"choices": [{"index": 0}]}))) as hc:
            with self.assertRaises(ValueError) as ctx:
                OpenAITeacher("http://vllm.local", "m", client=hc).score_logprobs([([1, 2], [10])])
            self.assertIn("token_logprobs", str(ctx.exception))

        # Length mismatch (tokenizer mismatch) -> clear ValueError
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"choices": [{"index": 0, "logprobs": {"token_logprobs": [None, -0.1]}}]})
            )
        ) as hc:
            with self.assertRaises(ValueError) as ctx:
                OpenAITeacher("http://vllm.local/v1/completions", "m", client=hc).score_logprobs([([1, 2], [10, 11])])
            self.assertIn("mismatch", str(ctx.exception))

        # Null logprob on a completion position -> clear ValueError
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"choices": [{"index": 0, "logprobs": {"token_logprobs": [None, -0.1, None]}}]})
            )
        ) as hc:
            with self.assertRaises(ValueError) as ctx:
                OpenAITeacher("http://vllm.local", "m", client=hc).score_logprobs([([1, 2], [10])])
            self.assertIn("null logprob", str(ctx.exception))

        # HTTP 500 -> GradError
        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="boom"))) as hc:
            with self.assertRaises(GradError):
                OpenAITeacher("http://vllm.local", "m", client=hc).score_logprobs([([1, 2], [10])])

    def test_high_level_distillers_opd_prompt_and_sdft(self) -> None:
        trainer: Any = _FakeTrainer()

        # 1. OnPolicyDistiller.step with Task + str + chat prompts
        opd = OnPolicyDistiller(trainer, TrainerTeacher(trainer, weights="base"), loss=losses.PPO())
        res = opd.step(
            ["Prompt one", Task(prompt="Prompt two"), [{"role": "user", "content": "Prompt three"}]],
            sample={"max_tokens": 32, "num_samples": 1, "temperature": 1.0},
            optim=optim.AdamW(lr=5e-5),
        )
        self.assertEqual(len(res.batch), 3)
        self.assertEqual(res.optim_step.step, 1)
        self.assertIn("loss", res.metrics)
        self.assertIn("distill_kl_reverse", res.metrics)

        # 2. PromptDistiller strips long system prompt on student, prepends it on teacher
        pd = PromptDistiller(
            trainer,
            system_prompt="You are an expert SQL reviewer.",
            student_system_prompt="Be concise.",
            teacher_weights="base",
        )
        pd_res = pd.step(["Write a SELECT query."], sample={"max_tokens": 32}, optim=optim.AdamW(lr=5e-5))
        self.assertEqual(len(pd_res.batch), 1)
        # Student rollout saw student_system_prompt
        student_msgs = trainer.sample_calls[-1]["prompts"][0]
        self.assertEqual(student_msgs[0], {"role": "system", "content": "Be concise."})
        # Teacher render saw full system_prompt
        teacher_msgs = trainer.render_calls[-1][0]["messages"]
        self.assertEqual(teacher_msgs[0], {"role": "system", "content": "You are an expert SQL reviewer."})

        # PromptDistiller without student_system_prompt sends bare user message to student
        pd_bare = PromptDistiller(trainer, system_prompt="Full rubric.")
        pd_bare.step([{"messages": [{"role": "system", "content": "ignored"}, {"role": "user", "content": "hi"}]}])
        self.assertEqual(trainer.sample_calls[-1]["prompts"][0], [{"role": "user", "content": "hi"}])

        # 3. SelfDistiller (SDFT) with system hint, user_prefix hint, and custom message list hint
        sdft_sys = SelfDistiller(trainer, hint_fn=lambda p: f"Solution hint for: {p}", teacher_weights="initial")
        sdft_res = sdft_sys.step(["What is 2+2?"], optim=optim.AdamW(lr=5e-5))
        self.assertEqual(len(sdft_res.batch), 1)
        self.assertIn("Solution hint for: What is 2+2?", trainer.render_calls[-1][0]["messages"][0]["content"])

        sdft_user = SelfDistiller(trainer, hint_fn=lambda p: "Hint: 4", hint_placement="user_prefix")
        sdft_user.step(["What is 2+2?"], optim=optim.AdamW(lr=5e-5))
        self.assertIn("Hint: 4", trainer.render_calls[-1][0]["messages"][0]["content"])

        sdft_msgs = SelfDistiller(trainer, hint_fn=lambda _p: [{"role": "system", "content": "demo"}, {"role": "user", "content": "q"}])
        sdft_msgs.step(["What is 2+2?"], optim=optim.AdamW(lr=5e-5))
        self.assertEqual(trainer.render_calls[-1][0]["messages"][0]["content"], "demo")

        # Passing pre-rolled trajectories directly to .step() skips student.sample
        calls_before = len(trainer.sample_calls)
        pre_traj = _make_traj([1, 2], [10, 11], [-0.5, -0.5])
        opd.step([pre_traj], optim=optim.AdamW(lr=5e-5))
        self.assertEqual(len(trainer.sample_calls), calls_before)

    def test_validation_errors(self) -> None:
        class _Dummy:
            def score_logprobs(self, pairs: Any) -> list[list[float]]:
                return [[0.0] * len(c) for _p, c in pairs]

        t = _make_traj([1, 2], [10, 11], [-0.5, -0.5])
        with self.assertRaises(ValueError):
            distillation_advantages([t], _Dummy(), kl_coef=-1.0)
        with self.assertRaises(ValueError):
            distillation_advantages([t], _Dummy(), mode="bogus")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            distillation_advantages([t], _Dummy(), discount=1.0)
        with self.assertRaises(ValueError):
            distillation_advantages([t], _Dummy(), clip_kl=0.0)
        with self.assertRaises(ValueError):
            distillation_advantages([t], _Dummy(), teacher_tokens_fn=lambda _: [1], teacher_messages_fn=lambda _: [])
        with self.assertRaises(ValueError):
            distillation_advantages([t], _Dummy(), teacher_messages_fn=lambda _: [{"role": "user", "content": "x"}])
        with self.assertRaises(ValueError):
            distillation_advantages([_make_traj([1, 2], [10], [-0.5], top_p=0.9)], _Dummy())
        with self.assertRaises(ValueError):
            distillation_advantages([_make_traj([1, 2], [10], [-0.5], top_k=50)], _Dummy())
        with self.assertRaises(ValueError):
            distillation_advantages([_make_traj([1, 2], [10], [-0.5], temp=0.0)], _Dummy())
        with self.assertRaises(ValueError):
            distillation_advantages(
                [_make_traj([1, 2], [10], [-0.5], temp=0.7), _make_traj([1, 2], [10], [-0.5], temp=1.0)],
                _Dummy(),
            )
        with self.assertRaises(ValueError):
            distillation_advantages([Trajectory(messages=[{"role": "user", "content": "q"}])], _Dummy())
        with self.assertRaises(ValueError):
            PromptDistiller(_FakeTrainer(), system_prompt="   ")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SelfDistiller(_FakeTrainer(), hint_fn="not_callable")  # type: ignore[arg-type, arg-type]
        with self.assertRaises(ValueError):
            SelfDistiller(_FakeTrainer(), hint_fn=lambda x: str(x), hint_placement="bad")  # type: ignore[arg-type]
        # Empty input returns empty Batch
        empty = distillation_advantages([], _Dummy())
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.metrics["datums"], 0.0)
        empty_async = asyncio.run(distillation_advantages_async([], _Dummy()))
        self.assertEqual(len(empty_async), 0)

    def test_edge_cases_and_error_branches(self) -> None:
        # Empty pairs short-circuit across all 3 teachers (sync and async)
        trainer: Any = _FakeTrainer()
        tt = TrainerTeacher(trainer, weights="base")
        self.assertEqual(tt.score_logprobs([([1], [])]), [[]])
        self.assertEqual(asyncio.run(tt.score_logprobs_async([([1], [])])), [[]])
        self.assertEqual(tt.score_logprobs([([], [10, 11])])[0][0], 0.0)

        snap: Any = _FakeSnapshot(trainer)
        st = SnapshotTeacher(snap)
        self.assertEqual(st.score_logprobs([([1], [])]), [[]])
        self.assertEqual(asyncio.run(st.score_logprobs_async([([1], [])])), [[]])

        with OpenAITeacher("http://vllm.local", "m") as ot_owned:
            self.assertEqual(ot_owned.score_logprobs([([1], [])]), [[]])

        # OpenAITeacher validation & edge errors
        with self.assertRaises(ValueError):
            OpenAITeacher("", "m")
        with self.assertRaises(ValueError):
            OpenAITeacher("http://vllm.local", "")
        with self.assertRaises(ValueError):
            OpenAITeacher("http://vllm.local", "m", timeout_s=0)

        # Empty prompt with None at pos 0 -> 0.0
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"choices": [{"index": 0, "logprobs": {"token_logprobs": [None, -0.2]}}]})
            )
        ) as hc:
            res = OpenAITeacher("http://vllm.local", "m", client=hc).score_logprobs([([], [10, 11])])
            self.assertEqual(res, [[0.0, -0.2]])

        # Non-JSON, wrong choice count, non-finite logprob, transport error
        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="not json"))) as hc:
            with self.assertRaises(ValueError):
                OpenAITeacher("http://vllm.local", "m", client=hc).score_logprobs([([1], [2])])
        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"choices": []}))) as hc:
            with self.assertRaises(ValueError):
                OpenAITeacher("http://vllm.local", "m", client=hc).score_logprobs([([1], [2])])
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"choices": [{"index": 0, "logprobs": {"token_logprobs": [None, float("nan")]}}]})
            )
        ) as hc:
            with self.assertRaises(ValueError):
                OpenAITeacher("http://vllm.local", "m", client=hc).score_logprobs([([1], [2])])

        def conn_err(_r: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        with httpx.Client(transport=httpx.MockTransport(conn_err)) as hc:
            with self.assertRaises(GradError):
                OpenAITeacher("http://vllm.local", "m", client=hc).score_logprobs([([1], [2])])

        # TrainerTeacher & SnapshotTeacher row/length mismatches
        class _BadForwardTrainer(_FakeTrainer):
            def forward(self, data: Any, weights: str | Snapshot = "current", *, temperature: float | None = None) -> _Resolved:
                return _Resolved(ForwardResult(logprobs=[]))

        with self.assertRaises(ValueError):
            TrainerTeacher(_BadForwardTrainer()).score_logprobs([([1], [2])])  # type: ignore[arg-type]

        class _ShortForwardTrainer(_FakeTrainer):
            def forward(self, data: Any, weights: str | Snapshot = "current", *, temperature: float | None = None) -> _Resolved:
                return _Resolved(ForwardResult(logprobs=[[0.0]]))

        with self.assertRaises(ValueError):
            TrainerTeacher(_ShortForwardTrainer()).score_logprobs([([1], [2])])  # type: ignore[arg-type]

        class _BadSnap(_FakeSnapshot):
            def sample(self, prompts: Any, **kwargs: Any) -> _Resolved:
                return _Resolved(SampleResult(results=[]))

        with self.assertRaises(ValueError):
            SnapshotTeacher(_BadSnap(trainer)).score_logprobs([([1], [2])])  # type: ignore[arg-type]

        class _ShortSnap(_FakeSnapshot):
            def sample(self, prompts: Any, **kwargs: Any) -> _Resolved:
                return _Resolved(SampleResult(results=[SampledPrompt(prompt_tokens=[1, 2], prompt_logprobs=[0.0], samples=[])]))

        with self.assertRaises(ValueError):
            SnapshotTeacher(_ShortSnap(trainer)).score_logprobs([([1], [2])])  # type: ignore[arg-type]

        # Distillation input & scorer mismatch errors
        traj = _make_traj([1, 2], [10, 11], [-0.5, -0.5])
        with self.assertRaises(TypeError):
            distillation_advantages([traj, "bad"], tt)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            distillation_advantages([[traj], traj], tt)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            distillation_advantages([[traj, "bad"]], tt)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            distillation_advantages([_make_traj([1, 2], [10], [-0.5], reward=float("nan"))], tt, reward_weight=1.0)
        with self.assertRaises(ValueError):
            distillation_advantages([[traj, traj]], tt, reward_weight=1.0, advantage_estimator=lambda _r: [0.0])

        class _BadRowsTeacher:
            def score_logprobs(self, _pairs: Any) -> list[list[float]]:
                return []

        with self.assertRaises(ValueError):
            distillation_advantages([traj], _BadRowsTeacher())

        class _ShortSpanTeacher:
            def score_logprobs(self, _pairs: Any) -> list[list[float]]:
                return [[0.0]]

        with self.assertRaises(ValueError):
            distillation_advantages([traj], _ShortSpanTeacher())

        class _NanTeacher:
            def score_logprobs(self, _pairs: Any) -> list[list[float]]:
                return [[float("nan"), -0.1]]

        with self.assertRaises(ValueError):
            distillation_advantages([traj], _NanTeacher())

        # Async with sync-only teacher + 2-arg teacher_tokens_fn
        class _SyncOnlyTeacher:
            def score_logprobs(self, pairs: Any) -> list[list[float]]:
                return [[-0.2] * len(c) for _p, c in pairs]

        b_sync_bridge = asyncio.run(
            distillation_advantages_async(
                [traj],
                _SyncOnlyTeacher(),
                teacher_tokens_fn=lambda _t, seg_idx: [100 + seg_idx, 101],
            )
        )
        self.assertEqual(len(b_sync_bridge), 1)

        # Prompt normalization, empty step(), and SelfDistiller edge cases
        opd = OnPolicyDistiller(trainer, tt)
        with self.assertRaises(ValueError):
            opd.step([])
        with self.assertRaises(TypeError):
            opd.step([12345])
        opd.step([{"prompt": "dict prompt"}], optim=optim.AdamW(lr=5e-5))

        # SelfDistiller: empty hint, existing system prompt append, user_prefix with no user msg, bad return type
        t_with_sys = _make_traj(
            [1, 2],
            [10, 11],
            [-0.5, -0.5],
            messages=[{"role": "system", "content": "base sys"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        )
        SelfDistiller(trainer, hint_fn=lambda _p: "").prepare_datums([t_with_sys])
        SelfDistiller(trainer, hint_fn=lambda _p: "extra hint").prepare_datums([t_with_sys])
        self.assertIn("base sys", trainer.render_calls[-1][0]["messages"][0]["content"])
        self.assertIn("extra hint", trainer.render_calls[-1][0]["messages"][0]["content"])

        t_no_user = _make_traj(
            [1, 2],
            [10, 11],
            [-0.5, -0.5],
            messages=[{"role": "system", "content": "only sys"}, {"role": "assistant", "content": "a"}],
        )
        SelfDistiller(trainer, hint_fn=lambda _p: "u-hint", hint_placement="user_prefix").prepare_datums([t_no_user])
        self.assertEqual(trainer.render_calls[-1][0]["messages"][0], {"role": "user", "content": "u-hint"})

        with self.assertRaises(TypeError):
            SelfDistiller(trainer, hint_fn=lambda _p: 42).prepare_datums([t_with_sys])  # type: ignore[arg-type, return-value]


if __name__ == "__main__":
    unittest.main()
