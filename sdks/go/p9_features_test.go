package grad_test

import (
	"context"
	"net/http"
	"testing"

	grad "github.com/Gradiated/grad/sdks/go"
)

func TestP9BenchmarksValidatorsAndLosses(t *testing.T) {
	if grad.BenchmarkMATH500 != "math500" || grad.BenchmarkIFEval != "ifeval" {
		t.Fatalf("unexpected benchmarks: %q, %q", grad.BenchmarkMATH500, grad.BenchmarkIFEval)
	}
	if grad.ValidatorMathEquivalence != "math_equivalence" || grad.ValidatorIFEval != "ifeval" || grad.ValidatorJSONFenced != "json_fenced" {
		t.Fatalf("unexpected validators: %q, %q, %q", grad.ValidatorMathEquivalence, grad.ValidatorIFEval, grad.ValidatorJSONFenced)
	}

	ctx := context.Background()
	trBody := map[string]any{
		"id": "trn_sr", "name": "sr", "model": "qwen/qwen3-8b", "mode": "train",
		"adapter": map[string]any{"kind": "lora", "rank": 32, "alpha": 32},
		"status":  "ready", "step": 0, "next_seq": 1, "pending_ops": 0, "closing": false,
		"max_cost_usd": 1.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
		"idle_timeout_s": 300, "max_seq_len": 4096,
		"console_url": "https://console.test/trainers/trn_sr",
	}
	f := newFake(t, map[string]route{
		"POST /v1/trainers": jsonValue(http.StatusAccepted, trBody),
		"POST /v1/trainers/trn_sr/forward_backward": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_1", "seq": 1, "type": "forward_backward", "status": "done",
			"result": map[string]any{
				"type": "forward_backward", "loss": -0.25, "loss_sum": -0.75, "weight_sum": 3.0,
				"metrics": map[string]any{
					"tokens": 4, "trained_tokens": 3, "token_accuracy": 0.8,
					"entropy": 1.18, "clip_fraction": 0.14,
				},
			},
		}),
	})
	c, _ := f.client()
	tr, err := c.Trainers.Create(ctx, grad.TrainerParams{Model: "qwen/qwen3-8b", MaxCostUSD: 1})
	if err != nil {
		t.Fatal(err)
	}
	if tr.ConsoleURL == nil || *tr.ConsoleURL != "https://console.test/trainers/trn_sr" {
		t.Fatalf("unexpected console_url: %v", tr.ConsoleURL)
	}
	res, err := tr.ForwardBackward(ctx, []grad.Datum{{
		Tokens: []int32{1, 2, 3, 4}, Weights: []float32{0, 1, 1, 1},
		SamplingLogprobs: []float32{0, -1, -1, -1}, Advantages: []float32{0, 0.5, 0.5, 0.5},
	}}, grad.StableReinforce{ClipLow: grad.Float(0.15), ClipHigh: grad.Float(0.3), KLCoef: grad.Float(0.05), Scale: 0.5}).Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if res.Metrics.Entropy == nil || *res.Metrics.Entropy != 1.18 {
		t.Fatalf("expected entropy=1.18, got %v", res.Metrics.Entropy)
	}
	if res.Metrics.ClipFraction == nil || *res.Metrics.ClipFraction != 0.14 {
		t.Fatalf("expected clip_fraction=0.14, got %v", res.Metrics.ClipFraction)
	}
	fb := f.reqs[1].JSON(t)
	lossMap := fb["loss"].(map[string]any)
	if lossMap["type"] != "stable_reinforce" || lossMap["kl_coef"] != 0.05 {
		t.Fatalf("unexpected wire loss: %#v", lossMap)
	}
	if fb["temperature"] != 1.0 {
		t.Fatalf("expected RL temperature default 1.0, got %v", fb["temperature"])
	}
}

func TestP9SamplingClientAndCheckpointUpdate(t *testing.T) {
	ctx := context.Background()
	tok := grad.Int32Tensor([]int32{1, 2, 3})
	lp := grad.Float32Tensor([]float32{0, -0.5, -0.4})
	trBody := map[string]any{
		"id": "trn_smp", "name": "qwen3-32b-sampler", "model": "qwen/qwen3-32b", "mode": "sample",
		"adapter": map[string]any{"kind": "lora", "rank": 32, "alpha": 32},
		"status":  "ready", "step": 0, "next_seq": 1, "pending_ops": 0, "closing": false,
		"max_cost_usd": 2.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
		"idle_timeout_s": 300, "max_seq_len": 4096,
		"usage": map[string]any{"tokens": 10, "prompt_tokens": 4, "sampled_tokens": 6, "cost_usd": 1e-5},
	}
	f := newFake(t, map[string]route{
		"POST /v1/trainers":        jsonValue(http.StatusAccepted, trBody),
		"GET /v1/trainers/trn_smp": jsonValue(http.StatusOK, trBody),
		"POST /v1/trainers/trn_smp/sample": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_1", "seq": 1, "type": "sample", "status": "done",
			"result": map[string]any{"type": "sample", "results": []any{map[string]any{
				"prompt_tokens": tok, "reset": false,
				"samples": []any{map[string]any{"tokens": tok, "logprobs": lp, "text": "hi", "finish_reason": "stop"}},
			}}},
		}),
		"POST /v1/trainers/trn_smp/forward": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_2", "seq": 2, "type": "forward", "status": "done",
			"result": map[string]any{"type": "forward", "logprobs": []any{lp}},
		}),
		"POST /v1/trainers/trn_smp/render": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_3", "seq": 3, "type": "render", "status": "done",
			"result": map[string]any{"type": "render", "data": []any{map[string]any{"tokens": tok, "weights": lp, "truncated": false}}},
		}),
		"POST /v1/trainers/trn_smp/snapshot": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_4", "seq": 4, "type": "snapshot", "status": "done",
			"result": map[string]any{"type": "snapshot", "snapshot": map[string]any{"seq": 4, "step": 0, "status": "live"}},
		}),
		"GET /v1/trainers/trn_smp/snapshots": jsonValue(http.StatusOK, map[string]any{
			"data": []any{map[string]any{"seq": 4, "step": 0, "status": "live"}},
		}),
		"POST /v1/trainers/trn_smp/close": jsonValue(http.StatusOK, map[string]any{
			"id": "trn_smp", "name": "qwen3-32b-sampler", "model": "qwen/qwen3-32b", "mode": "sample",
			"adapter": map[string]any{"kind": "lora", "rank": 32, "alpha": 32},
			"status":  "closed", "step": 0, "next_seq": 5, "pending_ops": 0, "closing": false,
			"max_cost_usd": 2.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
			"idle_timeout_s": 300, "max_seq_len": 4096,
		}),
		"PATCH /v1/checkpoints/ckpt_1": jsonValue(http.StatusOK, map[string]any{
			"id": "ckpt_1", "run_id": "run_1", "step": 5, "expires_at": nil,
			"metadata":    map[string]any{"stage": "kept"},
			"console_url": "https://console.test/artifacts?checkpoint=ckpt_1",
		}),
	})
	c, _ := f.client()

	if _, err := c.OpenSampler(ctx, grad.SamplerParams{MaxCostUSD: 1}); err == nil {
		t.Fatal("expected error when neither Model nor Checkpoint set")
	}
	if _, err := c.Trainers.Create(ctx, grad.TrainerParams{Model: "qwen/qwen3-8b", Mode: "bad", MaxCostUSD: 1}); err == nil {
		t.Fatal("expected error for invalid Mode")
	}

	sampler, err := c.OpenSampler(ctx, grad.SamplerParams{Model: "qwen/qwen3-32b", MaxCostUSD: 2})
	if err != nil {
		t.Fatal(err)
	}
	if sampler.Trainer.Mode != grad.TrainerModeSample {
		t.Fatalf("expected sample mode, got %q", sampler.Trainer.Mode)
	}
	if err := sampler.Refresh(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := sampler.Sample(ctx, []grad.Prompt{{Tokens: []int32{1, 2, 3}}}, grad.SampleOptions{MaxTokens: 4}).Result(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := sampler.Forward(ctx, []grad.Datum{{Tokens: []int32{1, 2, 3}}}, "current").Result(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := sampler.Render(ctx, []grad.Datum{{Messages: []grad.Message{{Role: "user", Content: "hi"}}}}).Result(ctx); err != nil {
		t.Fatal(err)
	}
	snap := sampler.Snapshot(ctx)
	if _, err := snap.Step(ctx); err != nil {
		t.Fatal(err)
	}
	snaps, err := sampler.Snapshots(ctx)
	if err != nil || len(snaps) != 1 {
		t.Fatalf("snapshots: %v, %v", snaps, err)
	}
	if err := sampler.Close(ctx, false); err != nil {
		t.Fatal(err)
	}

	// OpenSampler from checkpoint
	if _, err := c.OpenSampler(ctx, grad.SamplerParams{Checkpoint: "ckpt_1", MaxCostUSD: 1}); err != nil {
		t.Fatal(err)
	}

	// Checkpoints.Update validation and PATCH
	if _, err := c.Checkpoints.Update(ctx, "ckpt_1", grad.CheckpointUpdate{}); err == nil {
		t.Fatal("expected error on empty CheckpointUpdate")
	}
	if _, err := c.Checkpoints.Update(ctx, "ckpt_1", grad.CheckpointUpdate{Permanent: true, TTLS: grad.Int(600)}); err == nil {
		t.Fatal("expected error when both Permanent and TTLS are set")
	}
	ck, err := c.Checkpoints.Update(ctx, "ckpt_1", grad.CheckpointUpdate{Permanent: true, Metadata: map[string]any{"stage": "kept"}})
	if err != nil {
		t.Fatal(err)
	}
	if ck.ConsoleURL == nil || *ck.ConsoleURL != "https://console.test/artifacts?checkpoint=ckpt_1" {
		t.Fatalf("unexpected console_url: %v", ck.ConsoleURL)
	}
	if err := ck.Update(ctx, grad.CheckpointUpdate{TTLS: grad.Int(3600)}); err != nil {
		t.Fatal(err)
	}
}
