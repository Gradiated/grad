package grad_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"

	grad "github.com/Gradiated/grad/sdks/go"
)

func TestP11MediaUploadGetAndRefs(t *testing.T) {
	ctx := context.Background()
	imgID := "med_" + strings.Repeat("a", 24)
	audID := "med_" + strings.Repeat("b", 24)
	f := newFake(t, map[string]route{
		"POST /v1/media": func(w http.ResponseWriter, r *http.Request, raw []byte) {
			var body map[string]any
			if err := json.Unmarshal(raw, &body); err != nil {
				t.Fatal(err)
			}
			id := imgID
			if body["kind"] == "audio" {
				id = audID
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id":         id,
				"kind":       body["kind"],
				"mime":       body["mime"],
				"size_bytes": 16,
				"sha256":     strings.Repeat("0", 64),
				"created_at": "2026-01-01T00:00:00Z",
			})
		},
		"GET /v1/media/" + imgID: jsonValue(http.StatusOK, map[string]any{
			"id":         imgID,
			"kind":       "image",
			"mime":       "image/png",
			"size_bytes": 10,
			"sha256":     strings.Repeat("0", 64),
			"created_at": "2026-01-01T00:00:00Z",
		}),
	})

	c, _ := f.client()
	imgObj, err := c.Media.UploadBytes(ctx, testPNG, "")
	if err != nil {
		t.Fatal(err)
	}
	if imgObj.ID != imgID || imgObj.Kind != "image" {
		t.Fatalf("unexpected image media object: %#v", imgObj)
	}
	audObj, err := c.Media.UploadBytes(ctx, testWAV, "")
	if err != nil {
		t.Fatal(err)
	}
	if audObj.ID != audID || audObj.Kind != "audio" {
		t.Fatalf("unexpected audio media object: %#v", audObj)
	}
	got, err := c.Media.Get(ctx, imgID)
	if err != nil || got.ID != imgID {
		t.Fatalf("Get media failed: got=%#v err=%v", got, err)
	}
	if _, err := c.Media.UploadBytes(ctx, nil, ""); err == nil {
		t.Fatal("expected error for empty bytes")
	}
	if _, err := c.Media.UploadBytes(ctx, []byte("notwav"), "audio/wav"); err == nil {
		t.Fatal("expected error for invalid wav bytes")
	}
	if _, err := c.Media.UploadBytes(ctx, []byte{1, 2, 3}, ""); err == nil {
		t.Fatal("expected error for unknown magic bytes")
	}

	items := grad.ExtractMedia([]grad.Message{{
		Role: "user",
		Content: []any{
			grad.MediaImagePart(imgID),
			grad.MediaAudioPart(audID),
		},
	}})
	if len(items) != 2 || items[0].MediaID == nil || *items[0].MediaID != imgID || items[1].MediaID == nil || *items[1].MediaID != audID {
		t.Fatalf("unexpected extracted media refs: %#v", items)
	}
}

func TestP11SampleStreamAndHotSwapWeights(t *testing.T) {
	ctx := context.Background()
	finalOp := map[string]any{
		"id": "op_stream1", "seq": 1, "type": "sample", "status": "done",
		"result": map[string]any{
			"type": "sample",
			"results": []any{map[string]any{
				"prompt_tokens": grad.Int32Tensor([]int32{1, 2}),
				"reset":         false,
				"samples": []any{map[string]any{
					"tokens":        grad.Int32Tensor([]int32{10, 11}),
					"logprobs":      grad.Float32Tensor([]float32{-0.1, -0.2}),
					"text":          "Hello",
					"finish_reason": "stop",
				}},
			}},
		},
		"usage": map[string]any{"tokens": 4, "cost_usd": 0.001},
	}

	var sampleBody map[string]any
	f := newFake(t, map[string]route{
		"POST /v1/trainers": jsonValue(http.StatusAccepted, map[string]any{
			"id": "trn_stream1", "name": "sampler", "model": "test/tiny-qwen3", "mode": "sample",
			"modalities": []string{"text"},
			"adapter":    map[string]any{"kind": "lora", "rank": 32, "alpha": 32},
			"status":     "ready", "step": 0, "next_seq": 1, "pending_ops": 0, "closing": false,
			"max_cost_usd": 5.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
			"idle_timeout_s": 300, "max_seq_len": 32768,
		}),
		"POST /v1/trainers/trn_stream1/sample": func(w http.ResponseWriter, r *http.Request, raw []byte) {
			if err := json.Unmarshal(raw, &sampleBody); err != nil {
				t.Fatal(err)
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": "op_stream1", "seq": 1, "type": "sample", "status": "queued",
				"usage": map[string]any{"tokens": 0, "cost_usd": 0.0},
			})
		},
		"GET /v1/trainers/trn_stream1/ops/op_stream1/stream": func(w http.ResponseWriter, r *http.Request, _ []byte) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(strings.Join([]string{
				"id: 1732971234567-0",
				"event: delta",
				`data: {"index":0,"delta_tokens":[10],"delta_text":"Hel","delta_logprobs":[-0.1]}`,
				"",
				"id: 1732971234567-0",
				"event: delta",
				`data: {"index":0,"delta_tokens":[10],"delta_text":"Hel","delta_logprobs":[-0.1]}`,
				"",
				"id: 1732971234567-1",
				"event: delta",
				`data: {"index":0,"delta_tokens":[11],"delta_text":"lo","delta_logprobs":[-0.2],"done":true}`,
				"",
				"event: done",
				`data: {"id":"op_stream1","status":"done"}`,
				"",
				"",
			}, "\n")))
		},
		"GET /v1/trainers/trn_stream1/ops": jsonValue(http.StatusOK, map[string]any{
			"data": []any{finalOp},
		}),
	})

	c, _ := f.client()
	sampler, err := c.OpenSampler(ctx, grad.SamplerParams{Model: "test/tiny-qwen3", MaxCostUSD: 5})
	if err != nil {
		t.Fatal(err)
	}
	stream := sampler.SampleStream(ctx, []grad.Prompt{{Tokens: []int32{1, 2}}}, grad.SampleOptions{
		MaxTokens: 8,
		Weights:   "checkpoint:ckpt_1",
	})
	var text strings.Builder
	var count int
	for d, err := range stream.Deltas(ctx) {
		if err != nil {
			t.Fatal(err)
		}
		text.WriteString(d.Text)
		count++
	}
	res, err := stream.Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if count != 2 || text.String() != "Hello" {
		t.Fatalf("unexpected deltas: count=%d text=%q", count, text.String())
	}
	if res.Results[0].Samples[0].Text != "Hello" {
		t.Fatalf("unexpected final sample text: %q", res.Results[0].Samples[0].Text)
	}
	if sampleBody["weights"] != "checkpoint:ckpt_1" || sampleBody["stream"] != true {
		t.Fatalf("expected weights & stream in request body, got %#v", sampleBody)
	}
}

func TestSampleStreamPropagatesSSEErrorEvent(t *testing.T) {
	ctx := context.Background()
	f := newFake(t, map[string]route{
		"POST /v1/trainers": jsonValue(http.StatusAccepted, map[string]any{
			"id": "trn_err1", "name": "sampler", "model": "test/tiny-qwen3", "mode": "sample",
			"modalities": []string{"text"},
			"adapter":    map[string]any{"kind": "lora", "rank": 32, "alpha": 32},
			"status":     "ready", "step": 0, "next_seq": 1, "pending_ops": 0, "closing": false,
			"max_cost_usd": 5.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
			"idle_timeout_s": 300, "max_seq_len": 32768,
		}),
		"POST /v1/trainers/trn_err1/sample": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_err1", "seq": 1, "type": "sample", "status": "queued",
			"usage": map[string]any{"tokens": 0, "cost_usd": 0.0},
		}),
		"GET /v1/trainers/trn_err1/ops/op_err1/stream": func(w http.ResponseWriter, r *http.Request, _ []byte) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(strings.Join([]string{
				"id: 1",
				"event: delta",
				`data: {"index":0,"delta_tokens":[10],"delta_text":"Hi"}`,
				"",
				"event: error",
				`data: {"code":"invalid_continuation","message":"prefix mismatch"}`,
				"",
				"",
			}, "\n")))
		},
		"GET /v1/trainers/trn_err1/ops": jsonValue(http.StatusOK, map[string]any{"data": []any{}}),
	})

	c, _ := f.client()
	sampler, err := c.OpenSampler(ctx, grad.SamplerParams{Model: "test/tiny-qwen3", MaxCostUSD: 5})
	if err != nil {
		t.Fatal(err)
	}
	stream := sampler.SampleStream(ctx, []grad.Prompt{{Tokens: []int32{1, 2}}}, grad.SampleOptions{MaxTokens: 8})
	var gotDeltas int
	var gotErr error
	for _, err := range stream.Deltas(ctx) {
		if err != nil {
			gotErr = err
			break
		}
		gotDeltas++
	}
	if gotDeltas != 1 {
		t.Fatalf("expected 1 delta before error, got %d", gotDeltas)
	}
	if gotErr == nil {
		t.Fatal("expected SSE error event to be propagated, got nil")
	}
	var opErr *grad.TrainerOpError
	if !errors.As(gotErr, &opErr) {
		t.Fatalf("expected *grad.TrainerOpError, got %T (%v)", gotErr, gotErr)
	}
	if opErr.Code != "invalid_continuation" || !strings.Contains(opErr.Message, "prefix mismatch") {
		t.Fatalf("unexpected TrainerOpError: code=%q message=%q", opErr.Code, opErr.Message)
	}
}

func TestP11TrainMultimodalProjector(t *testing.T) {
	ctx := context.Background()
	spec, err := (grad.DPORecipe{
		Common: grad.Common{
			Model:   "qwen/qwen3.5-4b",
			Adapter: grad.LoRA{Rank: 16, Alpha: 32, TrainMultimodalProjector: true},
		},
	}).RecipeSpec()
	if err != nil {
		t.Fatal(err)
	}
	if spec.Adapter == nil || spec.Adapter.TrainMultimodalProjector == nil || !*spec.Adapter.TrainMultimodalProjector {
		t.Fatalf("expected train_multimodal_projector=true on recipe adapter, got %#v", spec.Adapter)
	}

	var createBody map[string]any
	f := newFake(t, map[string]route{
		"POST /v1/trainers": func(w http.ResponseWriter, r *http.Request, raw []byte) {
			if err := json.Unmarshal(raw, &createBody); err != nil {
				t.Fatal(err)
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": "trn_proj1", "name": "mm-proj", "model": "qwen/qwen3.5-4b", "mode": "train",
				"modalities": []string{"text", "image"},
				"adapter":    map[string]any{"kind": "lora", "rank": 16, "alpha": 32, "train_multimodal_projector": true},
				"status":     "ready", "step": 0, "next_seq": 1, "pending_ops": 0, "closing": false,
				"max_cost_usd": 5.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
				"idle_timeout_s": 300, "max_seq_len": 32768,
			})
		},
	})
	c, _ := f.client()
	trn, err := c.Trainers.Create(ctx, grad.TrainerParams{
		Model:      "qwen/qwen3.5-4b",
		MaxCostUSD: 5,
		Adapter:    &grad.LoRA{Rank: 16, Alpha: 32, TrainMultimodalProjector: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	adapter, _ := createBody["adapter"].(map[string]any)
	if adapter["train_multimodal_projector"] != true {
		t.Fatalf("expected train_multimodal_projector=true in POST /v1/trainers, got %#v", createBody)
	}
	if trn.Adapter.TrainMultimodalProjector == nil || !*trn.Adapter.TrainMultimodalProjector {
		t.Fatalf("expected TrainMultimodalProjector=true in trainer adapter, got %#v", trn.Adapter)
	}
}

func TestTrainerEndpointAndSessions(t *testing.T) {
	ctx := context.Background()
	const tid = "trn_ep_go"
	var tokenBody map[string]any

	f := newFake(t, map[string]route{
		"POST /v1/trainers": func(w http.ResponseWriter, r *http.Request, raw []byte) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": tid, "name": "ep", "model": "test/tiny-qwen3", "mode": "train",
				"modalities": []string{"text"}, "adapter": map[string]any{"kind": "lora", "rank": 32, "alpha": 32},
				"status": "ready", "step": 0, "next_seq": 1, "pending_ops": 0, "closing": false,
				"max_cost_usd": 5.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
				"idle_timeout_s": 300, "max_seq_len": 32768,
			})
		},
		"POST /v1/trainers/" + tid + "/endpoint-tokens": func(w http.ResponseWriter, r *http.Request, raw []byte) {
			if err := json.Unmarshal(raw, &tokenBody); err != nil {
				t.Fatal(err)
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"token":              "grad_ep_go_token",
				"expires_at":         "2026-12-02T00:00:00Z",
				"trainer_id":         tid,
				"snapshot_seq":       nil,
				"openai_base_url":    "/v1/trainers/" + tid + "/openai/v1",
				"anthropic_base_url": "/v1/trainers/" + tid + "/anthropic",
			})
		},
		"GET /v1/trainers/" + tid + "/sessions/ep-1/trajectories": func(w http.ResponseWriter, r *http.Request, raw []byte) {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{
					{
						"rollout_id": "ep-1",
						"session_id": "ep-1",
						"messages":   []map[string]any{{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}},
						"segments": []map[string]any{
							{
								"tokens":            grad.Int32Tensor([]int32{1, 2, 10}),
								"weights":           grad.Float32Tensor([]float32{0, 0, 1}),
								"sampling_logprobs": grad.Float32Tensor([]float32{0, 0, -0.25}),
								"turn_ids":          grad.Int32Tensor([]int32{-1, -1, 0}),
							},
						},
						"turns":         1,
						"finish_reason": "done",
						"policy":        map[string]any{"trainer_id": tid},
						"sampling":      map[string]any{"temperature": 0.7},
						"usage":         map[string]any{"prompt_tokens": 2, "completion_tokens": 1, "cost_usd": 0.001},
						"metrics":       map[string]float64{"resets": 0},
					},
				},
			})
		},
		"DELETE /v1/trainers/" + tid + "/sessions/ep-1": func(w http.ResponseWriter, r *http.Request, raw []byte) {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"cleared": 1})
		},
	})
	c, _ := f.client()
	trn, err := c.Trainers.Create(ctx, grad.TrainerParams{Model: "test/tiny-qwen3", MaxCostUSD: 5})
	if err != nil {
		t.Fatal(err)
	}
	ttl := 900
	preserve := true
	ep, err := trn.Endpoint(ctx, grad.EndpointOptions{TTLS: &ttl, Thinking: "on", PreserveThinking: &preserve})
	if err != nil {
		t.Fatal(err)
	}
	if ep.APIKey != "grad_ep_go_token" {
		t.Fatalf("unexpected api key %q", ep.APIKey)
	}
	if tokenBody["thinking"] != "on" || tokenBody["preserve_thinking"] != true {
		t.Fatalf("unexpected endpoint token body: %#v", tokenBody)
	}
	if !strings.HasSuffix(ep.OpenAIBaseURL, "/v1/trainers/"+tid+"/openai/v1") {
		t.Fatalf("unexpected openai base url %q", ep.OpenAIBaseURL)
	}
	trajs, err := ep.Trajectories(ctx, "ep-1")
	if err != nil {
		t.Fatal(err)
	}
	if len(trajs) != 1 || len(trajs[0].Segments) != 1 || len(trajs[0].Segments[0].Tokens) != 3 {
		t.Fatalf("unexpected decoded trajectories: %#v", trajs)
	}
	cleared, err := ep.ClearSessions(ctx, "ep-1")
	if err != nil || cleared != 1 {
		t.Fatalf("expected cleared=1, got %d, err=%v", cleared, err)
	}
}
