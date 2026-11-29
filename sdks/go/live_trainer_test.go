package grad_test

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

// TestLiveTrainer drives a trainer through a real grad-server and the torch trainer worker on
// the tiny CPU Qwen3: forward_backward -> optim_step -> sample -> train the sample ->
// save_state -> export -> close.
func TestLiveTrainer(t *testing.T) {
	if torchPython() == "" {
		t.Skip("skipping: set GRAD_TRAINER_PYTHON to a Python with torch, transformers and peft")
	}
	stack := startStack(t, "--worker", "torch")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	client := grad.NewClient(grad.WithBaseURL(stack.BaseURL), grad.WithAPIKey(stack.APIKey))

	tr := must(client.Trainers.Create(ctx, grad.TrainerParams{Model: "test/tiny-qwen3", MaxCostUSD: 1, Adapter: &grad.LoRA{Rank: 8, Alpha: 16}}))(t)
	defer func() { _ = tr.Close(context.Background(), false) }()
	var chats []grad.Datum
	for i := 0; i < 4; i++ {
		chats = append(chats, grad.Datum{Messages: []grad.Message{
			{Role: "user", Content: fmt.Sprintf("What is %d plus %d?", i, i)},
			{Role: "assistant", Content: fmt.Sprintf("It is %d.", 2*i)},
		}})
	}
	// Queued before the worker has loaded the model.
	fb := tr.ForwardBackward(ctx, chats, nil)
	step := tr.OptimStep(ctx, grad.AdamW{LR: 1e-3})
	smp := tr.Sample(ctx, []grad.Prompt{{Messages: chats[0].Messages[:1]}}, grad.SampleOptions{MaxTokens: 4, NumSamples: 2, Seed: grad.Int(1)})

	loss := must(fb.Result(ctx))(t)
	if loss.Loss <= 0 || loss.Metrics.TrainedTokens == 0 {
		t.Fatalf("forward_backward %+v", loss)
	}
	if s := must(step.Result(ctx))(t); s.Step != 1 || s.Skipped {
		t.Fatalf("optim_step %+v", s)
	}
	group := must(smp.Result(ctx))(t).Results[0]
	if len(group.Samples) != 2 || len(group.Samples[0].Tokens) == 0 || len(group.Samples[0].Tokens) > 4 ||
		len(group.Samples[0].Logprobs) != len(group.Samples[0].Tokens) {
		t.Fatalf("sample %+v", group)
	}
	datum := grad.DatumFromSample(group.PromptTokens, group.Samples[0])
	scored := tr.Forward(ctx, []grad.Datum{datum}, "")
	trained := tr.ForwardBackward(ctx, []grad.Datum{datum}, grad.CrossEntropy{})
	if lp := must(scored.Result(ctx))(t).Logprobs[0]; len(lp) != len(datum.Tokens) || lp[0] != 0 {
		t.Fatalf("forward logprobs %v", lp)
	}
	if r := must(trained.Result(ctx))(t); r.WeightSum != float64(len(group.Samples[0].Tokens)) {
		t.Fatalf("trained the sample with weight sum %v", r.WeightSum)
	}

	// Phase 2: snapshot + sample lane + PPO loss at temperature=0.7.
	snap := tr.Snapshot(ctx)
	defer func() { _, _ = snap.Release(context.Background()) }()
	laneOut := must(snap.Sample(ctx, []grad.Prompt{{Messages: chats[0].Messages[:1]}}, grad.SnapshotSampleOptions{
		SampleOptions: grad.SampleOptions{MaxTokens: 4, Temperature: grad.Float(0.7), Seed: grad.Int(2)},
	}).Result(ctx))(t)
	sRow := laneOut.Results[0]
	sp := sRow.Samples[0]
	pLen := len(sRow.PromptTokens)
	tLen := pLen + len(sp.Tokens)
	toks := append(append(make([]int32, 0, tLen), sRow.PromptTokens...), sp.Tokens...)
	weights := make([]float32, tLen)
	slp := make([]float32, tLen)
	adv := make([]float32, tLen)
	for i := range sp.Tokens {
		weights[pLen+i] = 1
		slp[pLen+i] = sp.Logprobs[i]
		adv[pLen+i] = 1
	}
	ppo := must(tr.ForwardBackward(ctx, []grad.Datum{{Tokens: toks, Weights: weights, SamplingLogprobs: slp, Advantages: adv}},
		grad.PPO{ClipLow: grad.Float(0.2), ClipHigh: grad.Float(0.28)}, grad.OpOptions{Temperature: 0.7}).Result(ctx))(t)
	if ppo.Metrics.KLSampleTrain == nil || *ppo.Metrics.KLSampleTrain > 1e-4 || *ppo.Metrics.KLSampleTrain < -1e-4 {
		t.Fatalf("ppo kl_sample_train = %v", ppo.Metrics.KLSampleTrain)
	}
	must(snap.Release(ctx))(t)

	// A bad datum fails its own future; the trainer keeps going.
	_, err := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}, Weights: []float32{1, 1}}}, nil).Result(ctx)
	var gerr *grad.GradError
	if !errors.As(err, &gerr) || gerr.Code != "invalid_datum" {
		t.Fatalf("bad datum: %v", err)
	}
	saved := must(tr.SaveState(ctx, "go-live").Result(ctx))(t)
	if saved.Checkpoint.ID == "" || saved.Checkpoint.Step != 1 {
		t.Fatalf("save_state %+v", saved)
	}
	exported := must(tr.Export(ctx, "go-live-lora").Result(ctx))(t)
	if exported.Artifact.Format != "peft_lora" || exported.Artifact.Name != "go-live-lora" {
		t.Fatalf("export %+v", exported.Artifact)
	}
	if err := tr.Refresh(ctx); err != nil || tr.Step != 1 || tr.Usage.Tokens == 0 {
		t.Fatalf("refresh: step %d usage %+v err %v", tr.Step, tr.Usage, err)
	}
	if err := tr.Close(ctx, false); err != nil {
		t.Fatal(err)
	}
	_, err = tr.OptimStep(ctx, grad.AdamW{LR: 1e-3}).Result(ctx)
	if !errors.As(err, &gerr) || gerr.Code != "trainer_closed" {
		t.Fatalf("an op after close: %v", err)
	}
}
