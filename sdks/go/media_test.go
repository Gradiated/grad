package grad_test

import (
	"context"
	"encoding/base64"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	grad "github.com/Gradiated/grad/sdks/go"
)

var (
	testPNG  = []byte{0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00}
	testJPEG = []byte{0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10}
	testWebP = []byte{'R', 'I', 'F', 'F', 0x10, 0, 0, 0, 'W', 'E', 'B', 'P'}
	testWAV  = []byte{'R', 'I', 'F', 'F', 0x24, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' '}
)

func TestMediaPartBuildersAndExtract(t *testing.T) {
	pngPart, err := grad.ImagePart(testPNG, "")
	if err != nil {
		t.Fatal(err)
	}
	imgObj := pngPart["image_url"].(map[string]any)
	if !strings.HasPrefix(imgObj["url"].(string), "data:image/png;base64,") {
		t.Fatalf("expected png data URI, got %v", imgObj["url"])
	}

	jpgPart, err := grad.ImagePart(testJPEG, "")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(jpgPart["image_url"].(map[string]any)["url"].(string), "data:image/jpeg;base64,") {
		t.Fatalf("expected jpeg data URI")
	}

	webpPart, err := grad.ImagePart(testWebP, "")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(webpPart["image_url"].(map[string]any)["url"].(string), "data:image/webp;base64,") {
		t.Fatalf("expected webp data URI")
	}

	if _, err := grad.ImagePart(testJPEG, "image/jpg"); err != nil {
		t.Fatalf("expected image/jpg normalization, got %v", err)
	}
	if _, err := grad.ImagePart(nil, ""); err == nil {
		t.Fatal("expected error for empty image bytes")
	}
	if _, err := grad.ImagePart([]byte{1, 2, 3}, ""); err == nil {
		t.Fatal("expected error for unknown image magic bytes")
	}
	if _, err := grad.ImagePart(testPNG, "image/gif"); err == nil {
		t.Fatal("expected error for unsupported MIME")
	}

	audPart, err := grad.AudioPart(testWAV)
	if err != nil {
		t.Fatal(err)
	}
	audObj := audPart["input_audio"].(map[string]any)
	if audObj["format"] != "wav" || audObj["data"] != base64.StdEncoding.EncodeToString(testWAV) {
		t.Fatalf("unexpected audio part: %#v", audPart)
	}
	if _, err := grad.AudioPart([]byte("ID3notwav")); err == nil {
		t.Fatal("expected error for non-WAV audio")
	}

	dir := t.TempDir()
	pngFile := filepath.Join(dir, "tiny.png")
	wavFile := filepath.Join(dir, "tiny.wav")
	if err := os.WriteFile(pngFile, testPNG, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(wavFile, testWAV, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := grad.ImagePartFromFile(pngFile); err != nil {
		t.Fatal(err)
	}
	if _, err := grad.ImagePartFromFile(filepath.Join(dir, "missing.png")); err == nil {
		t.Fatal("expected error for missing image file")
	}
	if _, err := grad.AudioPartFromFile(wavFile); err != nil {
		t.Fatal(err)
	}
	if _, err := grad.AudioPartFromFile(filepath.Join(dir, "missing.wav")); err == nil {
		t.Fatal("expected error for missing audio file")
	}

	msgs := []grad.Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: []any{map[string]any{"type": "text", "text": "hi"}, pngPart, audPart}},
		{Role: "user", Content: []map[string]any{jpgPart}},
	}
	items := grad.ExtractMedia(msgs)
	if len(items) != 3 {
		t.Fatalf("expected 3 media items, got %d", len(items))
	}
	if items[0].Kind != grad.MediaItemKindImage || items[0].Mime != grad.MediaItemMimeImagePng {
		t.Fatalf("unexpected item[0]: %#v", items[0])
	}
	if items[1].Kind != grad.MediaItemKindAudio || items[1].Mime != grad.MediaItemMimeAudioWav {
		t.Fatalf("unexpected item[1]: %#v", items[1])
	}
	if items[2].Kind != grad.MediaItemKindImage || items[2].Mime != grad.MediaItemMimeImageJpeg {
		t.Fatalf("unexpected item[2]: %#v", items[2])
	}
}

func TestMultimodalTrainerPlumbing(t *testing.T) {
	ctx := context.Background()
	pngPart, err := grad.ImagePart(testPNG, "")
	if err != nil {
		t.Fatal(err)
	}
	wantData := base64.StdEncoding.EncodeToString(testPNG)
	wantMedia := grad.MediaItem{
		Kind: grad.MediaItemKindImage,
		Mime: grad.MediaItemMimeImagePng,
		Data: &wantData,
	}
	mediaEqual := func(a, b grad.MediaItem) bool {
		if a.Kind != b.Kind || a.Mime != b.Mime {
			return false
		}
		if (a.Data == nil) != (b.Data == nil) || (a.Data != nil && *a.Data != *b.Data) {
			return false
		}
		if (a.MediaID == nil) != (b.MediaID == nil) || (a.MediaID != nil && *a.MediaID != *b.MediaID) {
			return false
		}
		return true
	}

	trBody := map[string]any{
		"id": "trn_mm", "name": "mm", "model": "qwen/qwen3.5-2b", "mode": "train",
		"modalities": []string{"text", "image"},
		"adapter":    map[string]any{"kind": "lora", "rank": 32, "alpha": 32},
		"status":     "ready", "step": 0, "next_seq": 1, "pending_ops": 0, "closing": false,
		"max_cost_usd": 5.0, "reserved_cost_usd": 0.0, "price_per_million_tokens": 1.0,
		"idle_timeout_s": 300, "max_seq_len": 4096,
	}
	f := newFake(t, map[string]route{
		"POST /v1/trainers": jsonValue(http.StatusAccepted, trBody),
		"POST /v1/trainers/trn_mm/render": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_1", "seq": 1, "type": "render", "status": "done",
			"result": map[string]any{
				"type": "render",
				"data": []any{map[string]any{
					"tokens":    grad.Int32Tensor([]int32{1, 2, 3}),
					"weights":   grad.Float32Tensor([]float32{0, 0, 1}),
					"truncated": false,
					"media":     []any{wantMedia},
				}},
			},
		}),
		"POST /v1/trainers/trn_mm/sample": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_2", "seq": 2, "type": "sample", "status": "done",
			"result": map[string]any{
				"type": "sample",
				"results": []any{map[string]any{
					"prompt_tokens": grad.Int32Tensor([]int32{1, 2}),
					"reset":         false,
					"samples": []any{map[string]any{
						"tokens":        grad.Int32Tensor([]int32{3, 4}),
						"logprobs":      grad.Float32Tensor([]float32{-0.1, -0.2}),
						"text":          "cat",
						"finish_reason": "stop",
					}},
				}},
			},
		}),
		"POST /v1/trainers/trn_mm/forward_backward": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_3", "seq": 3, "type": "forward_backward", "status": "done",
			"result": map[string]any{
				"type": "forward_backward", "loss": 0.5, "loss_sum": 1.0, "weight_sum": 2.0,
				"metrics": map[string]any{"tokens": 4, "trained_tokens": 2, "token_accuracy": 1.0},
			},
		}),
		"POST /v1/trainers/trn_mm/snapshot": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_4", "seq": 4, "type": "snapshot", "status": "done",
			"result": map[string]any{"type": "snapshot", "snapshot": map[string]any{"seq": 4, "step": 0}},
		}),
		"POST /v1/trainers/trn_mm/snapshots/4/sample": jsonValue(http.StatusAccepted, map[string]any{
			"id": "op_lane", "seq": nil, "type": "sample", "status": "done",
			"result": map[string]any{
				"type": "sample",
				"results": []any{map[string]any{
					"prompt_tokens": grad.Int32Tensor([]int32{10, 11}),
					"reset":         false,
					"samples": []any{map[string]any{
						"tokens":        grad.Int32Tensor([]int32{12}),
						"logprobs":      grad.Float32Tensor([]float32{-0.2}),
						"text":          "ok",
						"finish_reason": "stop",
					}},
				}},
			},
		}),
	})

	c, _ := f.client()
	tr, err := c.Trainers.Create(ctx, grad.TrainerParams{Model: "qwen/qwen3.5-2b", MaxCostUSD: 5})
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Modalities) != 2 || tr.Modalities[1] != grad.ModalityImage {
		t.Fatalf("unexpected trainer modalities: %#v", tr.Modalities)
	}

	rendered, err := tr.Render(ctx, []grad.Datum{{
		Messages: []grad.Message{
			{Role: "user", Content: []any{pngPart}},
			{Role: "assistant", Content: "cat"},
		},
	}}).Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(rendered.Data[0].Media) != 1 || !mediaEqual(rendered.Data[0].Media[0], wantMedia) {
		t.Fatalf("expected rendered media, got %#v", rendered.Data[0].Media)
	}

	sampled, err := tr.Sample(ctx, []grad.Prompt{{
		Messages: []grad.Message{{Role: "user", Content: []any{pngPart}}},
	}}, grad.SampleOptions{MaxTokens: 16}).Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	group := sampled.Results[0]
	if len(group.Media) != 1 || !mediaEqual(group.Media[0], wantMedia) {
		t.Fatalf("expected client-attached sample media, got %#v", group.Media)
	}

	datum := grad.DatumFromSampleGroup(group, group.Samples[0])
	if len(datum.Media) != 1 || !mediaEqual(datum.Media[0], wantMedia) {
		t.Fatalf("expected datum media from SampleGroup, got %#v", datum.Media)
	}
	if _, err := tr.ForwardBackward(ctx, []grad.Datum{datum}, nil).Result(ctx); err != nil {
		t.Fatal(err)
	}
	fbBody := f.reqs[3].JSON(t)
	wireData := fbBody["data"].([]any)[0].(map[string]any)
	wireMedia := wireData["media"].([]any)
	if len(wireMedia) != 1 {
		t.Fatalf("expected wire media on forward_backward, got %#v", wireData)
	}

	snap := tr.Snapshot(ctx)
	laneRes, err := snap.Sample(ctx, []grad.Prompt{{Tokens: []int32{10, 11}, Media: []grad.MediaItem{wantMedia}}}, grad.SnapshotSampleOptions{
		SampleOptions: grad.SampleOptions{MaxTokens: 8},
	}).Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(laneRes.Results[0].Media) != 1 || !mediaEqual(laneRes.Results[0].Media[0], wantMedia) {
		t.Fatalf("expected snapshot sample media, got %#v", laneRes.Results[0].Media)
	}
}
