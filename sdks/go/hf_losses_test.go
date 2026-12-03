package grad_test

import (
	"context"
	"net/http"
	"testing"

	grad "github.com/Gradiated/grad/sdks/go"
)

func TestExpandedHFColumnsAndPromotedLosses(t *testing.T) {
	ctx := context.Background()
	dsBody := map[string]any{
		"id": "ds_1", "workspace_id": "ws_1", "name": "hf-cols", "version": 1, "ready_version": 1, "record_count": 2,
		"metadata": map[string]any{}, "created_at": "2026-12-01T00:00:00Z", "updated_at": "2026-12-01T00:00:00Z",
	}
	impBody := map[string]any{
		"id": "imp_1", "workspace_id": "ws_1", "dataset": "hf-cols", "status": "completed",
		"source": map[string]any{"kind": "hf", "repo": "org/nested"}, "connector": "auto",
		"attempt": 1, "imported_count": 2, "dropped_count": 0, "detected_scores": []string{},
		"drop_reasons": []string{}, "dataset_version": 1, "error": nil,
		"created_at": "2026-12-01T00:00:00Z", "updated_at": "2026-12-01T00:00:00Z",
	}
	trBody := map[string]any{
		"id": "trn_p", "name": "p", "model": "qwen/qwen3-8b", "mode": "train",
		"adapter": map[string]any{"kind": "lora", "rank": 32, "alpha": 32},
		"status":  "ready", "step": 0, "next_seq": 1, "pending_ops": 0, "closing": false,
		"max_cost_usd": 5.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
		"idle_timeout_s": 300, "max_seq_len": 4096,
	}
	seq := 0
	f := newFake(t, map[string]route{
		"POST /v1/datasets":                 jsonValue(http.StatusCreated, dsBody),
		"POST /v1/datasets/hf-cols/imports": jsonValue(http.StatusAccepted, impBody),
		"GET /v1/imports/imp_1":             jsonValue(http.StatusOK, impBody),
		"GET /v1/datasets/hf-cols":          jsonValue(http.StatusOK, dsBody),
		"POST /v1/trainers":                 jsonValue(http.StatusAccepted, trBody),
		"POST /v1/trainers/trn_p/forward_backward": func(w http.ResponseWriter, r *http.Request, body []byte) {
			seq++
			jsonValue(http.StatusAccepted, map[string]any{
				"id": "op_fb", "seq": seq, "type": "forward_backward", "status": "done",
				"result": map[string]any{
					"type": "forward_backward", "loss": 0.4, "loss_sum": 0.8, "weight_sum": 2.0,
					"metrics": map[string]any{
						"tokens": 6, "trained_tokens": 4, "token_accuracy": 0.75,
						"preference_accuracy": 1.0, "kl_ref": 0.05,
					},
				},
			})(w, r, body)
		},
	})
	c, _ := f.client()

	if _, err := c.Datasets.FromHF(ctx, "org/nested", grad.HFOptions{
		Name: "hf-cols", System: "data.sys", Prompt: "data.q", Input: "data.in", Output: "data.out",
		ExpectedOutput: "data.gold", Tools: "meta.tools", Negatives: "ret.negs", Scores: "rm.scores",
		Label: "rm.label", ID: "meta.id", GroupID: "meta.gid", SessionID: "meta.sid",
	}); err != nil {
		t.Fatal(err)
	}
	impReq := f.reqs[1].JSON(t)
	cols := impReq["source"].(map[string]any)["columns"].(map[string]any)
	if cols["system"] != "data.sys" || cols["expected_output"] != "data.gold" || cols["label"] != "rm.label" || cols["group_id"] != "meta.gid" {
		t.Fatalf("unexpected hf columns: %#v", cols)
	}

	tr, err := c.Trainers.Create(ctx, grad.TrainerParams{Model: "qwen/qwen3-8b", MaxCostUSD: 5})
	if err != nil {
		t.Fatal(err)
	}
	d := grad.Datum{
		Tokens:      []int32{1, 2, 3},
		Weights:     []float32{0, 1, 1},
		RefLogprobs: []float32{0, -0.5, -1.0},
		Advantages:  []float32{0, 1, 1},
	}
	cases := []struct {
		loss grad.Loss
		kind string
	}{
		{grad.SimPO{Beta: grad.Float(2.0), Gamma: grad.Float(0.5)}, "simpo"},
		{grad.ORPO{Beta: grad.Float(0.1)}, "orpo"},
		{grad.KTO{Beta: grad.Float(0.1), DesirableWeight: grad.Float(1.2), UndesirableWeight: grad.Float(0.8)}, "kto"},
		{grad.NPO{Beta: grad.Float(0.15)}, "npo"},
		{grad.KLAnchor{Beta: grad.Float(0.2), Mode: "mse"}, "kl_anchor"},
	}
	for _, tc := range cases {
		res, err := tr.ForwardBackward(ctx, []grad.Datum{d, d}, tc.loss).Result(ctx)
		if err != nil {
			t.Fatalf("%s: %v", tc.kind, err)
		}
		if res.Metrics.PreferenceAccuracy == nil || *res.Metrics.PreferenceAccuracy != 1.0 {
			t.Fatalf("%s: expected preference_accuracy=1.0", tc.kind)
		}
		fb := f.reqs[len(f.reqs)-1].JSON(t)
		lossMap := fb["loss"].(map[string]any)
		if lossMap["type"] != tc.kind {
			t.Fatalf("expected loss type %q, got %#v", tc.kind, lossMap)
		}
		firstDatum := fb["data"].([]any)[0].(map[string]any)
		if _, ok := firstDatum["ref_logprobs"]; !ok {
			t.Fatalf("%s: expected ref_logprobs on wire datum", tc.kind)
		}
	}
}
