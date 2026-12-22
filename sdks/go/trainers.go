package grad

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// Trainer wire types re-exported for convenience.
type (
	// TrainerOp is one op of a trainer as the server reports it.
	TrainerOp = generated.TrainerOp
	// TrainerMode is a trainer's operating mode ("train" or "sample").
	TrainerMode = generated.TrainerMode
	// TrainerStatus is a trainer's lifecycle state.
	TrainerStatus = generated.TrainerStatus
	// Tensor is a wire per-token array: dtype and little-endian bytes in base64.
	Tensor = generated.Tensor
	// TrainerLossMetrics are a loss result's token counts and accuracy (and the RL diagnostics).
	TrainerLossMetrics = generated.TrainerLossMetrics
	// TrainerMetricPoint is a client-logged scalar metrics snapshot at a training step.
	TrainerMetricPoint = generated.TrainerMetricPoint
	// SnapshotInfo is a snapshot as the server has it (seq, step, status, timestamps).
	SnapshotInfo = generated.Snapshot
	// SampledMessage is a sample parsed as an assistant message (content, reasoning, tool calls).
	SampledMessage = generated.SampledAssistantMessage
)

// ---------------------------------------------------------------- tensors

// Int32Tensor encodes token ids as a little-endian int32 tensor.
func Int32Tensor(values []int32) Tensor {
	buf := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(buf[4*i:], uint32(v))
	}
	return Tensor{Dtype: generated.TensorDtypeInt32, B64: base64.StdEncoding.EncodeToString(buf)}
}

// Float32Tensor encodes per-token weights, coefficients or log-probs as a little-endian float32 tensor.
func Float32Tensor(values []float32) Tensor {
	buf := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
	}
	return Tensor{Dtype: generated.TensorDtypeFloat32, B64: base64.StdEncoding.EncodeToString(buf)}
}

func tensorBytes(t Tensor, want generated.TensorDtype) ([]byte, error) {
	if t.Dtype != want {
		return nil, newError("invalid_tensor", "a %s tensor where %s was expected", t.Dtype, want)
	}
	raw, err := base64.StdEncoding.DecodeString(t.B64)
	if err != nil {
		return nil, newError("invalid_tensor", "tensor base64: %v", err)
	}
	if len(raw)%4 != 0 {
		return nil, newError("invalid_tensor", "a %s tensor has %d bytes, not a multiple of 4", t.Dtype, len(raw))
	}
	return raw, nil
}

// DecodeInt32 decodes an int32 tensor.
func DecodeInt32(t Tensor) ([]int32, error) {
	raw, err := tensorBytes(t, generated.TensorDtypeInt32)
	if err != nil {
		return nil, err
	}
	out := make([]int32, len(raw)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out, nil
}

// DecodeFloat32 decodes a float32 tensor.
func DecodeFloat32(t Tensor) ([]float32, error) {
	raw, err := tensorBytes(t, generated.TensorDtypeFloat32)
	if err != nil {
		return nil, err
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out, nil
}

// ---------------------------------------------------------------- data

// Datum is one example: token ids with per-token Weights (cross-entropy; the RL losses' mask),
// Coefficients (linear), SamplingLogprobs and Advantages (the RL losses), index 0 of each 0; or
// a chat (Messages, rendered on the worker with the base's chat template, weight 1 on the
// trained assistant turns).
type Datum struct {
	Tokens           []int32
	Weights          []float32
	Coefficients     []float32
	SamplingLogprobs []float32
	Advantages       []float32
	RefLogprobs      []float32
	// Media holds inline multimodal payloads aligned with placeholder tokens in Tokens.
	Media []MediaItem

	Messages []Message
	Tools    []map[string]any
	// TrainOn is "last" (the default) or "all_assistant".
	TrainOn string
	// Thinking is "auto" (the default), "on" or "off".
	Thinking string
	// ReasoningEffort is "low", "medium" or "xhigh" (empty uses the template default).
	ReasoningEffort string
}

// DatumFromSample is the datum that trains a sample exactly as it was generated:
// promptTokens + the sample's tokens, weight 0 on the prompt and 1 on the sample.
func DatumFromSample(promptTokens []int32, s Sample) Datum {
	tokens := append(append(make([]int32, 0, len(promptTokens)+len(s.Tokens)), promptTokens...), s.Tokens...)
	weights := make([]float32, len(tokens))
	for i := len(promptTokens); i < len(weights); i++ {
		weights[i] = 1
	}
	return Datum{Tokens: tokens, Weights: weights}
}

// DatumFromSampleGroup is DatumFromSample for a SampleGroup, preserving client-attached Media.
func DatumFromSampleGroup(group SampleGroup, s Sample) Datum {
	d := DatumFromSample(group.PromptTokens, s)
	if len(group.Media) > 0 {
		d.Media = append([]MediaItem(nil), group.Media...)
	}
	return d
}

// Prompt is what Sample continues: token ids (with optional Media), a chat (rendered with its
// generation header) or the Continue of a multi-turn rollout.
type Prompt struct {
	Tokens          []int32
	Media           []MediaItem
	Messages        []Message
	Tools           []map[string]any
	Thinking        string
	ReasoningEffort string
	Continue        *Continuation
}

// Continuation is the next turn of a multi-turn rollout: the trajectory's Tokens so far (ending
// with the last sampled turn) and the whole conversation, ending with the environment's new tool
// or user messages. The result's PromptTokens are Tokens plus the rendered new turns (or a fresh
// render with Reset), so sampled tokens are never re-tokenized.
type Continuation struct {
	Tokens           []int32
	Messages         []Message
	Tools            []map[string]any
	Thinking         string
	PreserveThinking bool
	ReasoningEffort  string
}

func (d Datum) wire(i int) (generated.Datum, error) {
	if len(d.Messages) > 0 {
		if d.Tokens != nil || d.Weights != nil || d.Coefficients != nil || d.SamplingLogprobs != nil || d.Advantages != nil || d.RefLogprobs != nil {
			return generated.Datum{}, newError("invalid_datum", "data[%d] has both messages and tokens", i)
		}
		w := generated.Datum{Messages: d.Messages, Tools: d.Tools}
		if d.TrainOn != "" {
			w.TrainOn = ptr(generated.DatumTrainOn(d.TrainOn))
		}
		if d.Thinking != "" {
			w.Thinking = ptr(generated.DatumThinking(d.Thinking))
		}
		if d.ReasoningEffort != "" {
			w.ReasoningEffort = ptr(generated.ReasoningEffort(d.ReasoningEffort))
		}
		return w, nil
	}
	if d.Tokens == nil {
		return generated.Datum{}, newError("invalid_datum", "data[%d] needs Tokens or Messages", i)
	}
	w := generated.Datum{Tokens: ptr(Int32Tensor(d.Tokens))}
	if d.Weights != nil {
		w.Weights = ptr(Float32Tensor(d.Weights))
	}
	if d.Coefficients != nil {
		w.Coefficients = ptr(Float32Tensor(d.Coefficients))
	}
	if d.SamplingLogprobs != nil {
		w.SamplingLogprobs = ptr(Float32Tensor(d.SamplingLogprobs))
	}
	if d.Advantages != nil {
		w.Advantages = ptr(Float32Tensor(d.Advantages))
	}
	if d.RefLogprobs != nil {
		w.RefLogprobs = ptr(Float32Tensor(d.RefLogprobs))
	}
	if len(d.Media) > 0 {
		w.Media = append([]MediaItem(nil), d.Media...)
	}
	return w, nil
}

func wireData(data []Datum) ([]generated.Datum, error) {
	out := make([]generated.Datum, len(data))
	for i, d := range data {
		w, err := d.wire(i)
		if err != nil {
			return nil, err
		}
		out[i] = w
	}
	return out, nil
}

// ---------------------------------------------------------------- losses and options

// Trainer modes.
const (
	TrainerModeTrain  = generated.TrainerModeTrain
	TrainerModeSample = generated.TrainerModeSample
)

// Loss is a forward_backward loss: CrossEntropy, Linear, ImportanceSampling, PPO, CISPO, DRO or StableReinforce.
type Loss interface{ trainerLoss() generated.TrainerLoss }

// ImportanceSampling (RL) is Scale * sum(w * -ratio * advantage), ratio = exp(logprob -
// sampling_logprob), over token datums' Weights, SamplingLogprobs and Advantages (Scale 0: 1/sum(w)).
type ImportanceSampling struct{ Scale float64 }

// PPO (RL) is the clipped surrogate over the same fields; nil clips are the server's 0.2.
type PPO struct {
	ClipLow, ClipHigh *float64
	Scale             float64
}

// CISPO (RL) is clipped importance-sampling policy optimization over the same fields;
// nil clips are the server's 0.2. Prefer PPO for async/stale rollouts.
type CISPO struct {
	ClipLow, ClipHigh *float64
	Scale             float64
}

// DRO (RL) is direct reward optimization with quadratic log-prob regularization
// strictly masked by Weights; nil Beta is the server's 0.05.
type DRO struct {
	Beta  *float64
	Scale float64
}

// StableReinforce (RL) is asymmetric clipped REINFORCE (ClipLow 0.2, ClipHigh 0.28)
// with an optional non-negative k3 KL penalty (KLCoef 0.0).
type StableReinforce struct {
	ClipLow, ClipHigh, KLCoef *float64
	Scale                     float64
}

// SimPO is Simple Preference Optimization over paired [chosen_0, rejected_0, ...] datums
// (Beta 2.0, Gamma 0.5).
type SimPO struct {
	Beta, Gamma *float64
	Scale       float64
}

// ORPO is Odds-Ratio Preference Optimization over paired [chosen_0, rejected_0, ...] datums
// (Beta 0.1).
type ORPO struct {
	Beta  *float64
	Scale float64
}

// KTO is Kahneman-Tversky Optimization on unpaired datums with RefLogprobs and +1/-1 Advantages
// (Beta 0.1, DesirableWeight 1.0, UndesirableWeight 1.0).
type KTO struct {
	Beta, DesirableWeight, UndesirableWeight *float64
	Scale                                    float64
}

// NPO is Negative Preference Optimization on forget datums with RefLogprobs (Beta 0.1).
type NPO struct {
	Beta  *float64
	Scale float64
}

// KLAnchor is KL-anchored SFT/retain loss (Beta 0.1, Mode "k3" or "mse") with RefLogprobs.
type KLAnchor struct {
	Beta  *float64
	Mode  string
	Scale float64
}

func (l ImportanceSampling) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "importance_sampling", Scale: optFloat(l.Scale)}
}

func (l PPO) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "ppo", Scale: optFloat(l.Scale), ClipLow: l.ClipLow, ClipHigh: l.ClipHigh}
}

func (l CISPO) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "cispo", Scale: optFloat(l.Scale), ClipLow: l.ClipLow, ClipHigh: l.ClipHigh}
}

func (l DRO) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "dro", Scale: optFloat(l.Scale), Beta: l.Beta}
}

func (l StableReinforce) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "stable_reinforce", Scale: optFloat(l.Scale), ClipLow: l.ClipLow, ClipHigh: l.ClipHigh, KLCoef: l.KLCoef}
}

func (l SimPO) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "simpo", Scale: optFloat(l.Scale), Beta: l.Beta, Gamma: l.Gamma}
}

func (l ORPO) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "orpo", Scale: optFloat(l.Scale), Beta: l.Beta}
}

func (l KTO) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "kto", Scale: optFloat(l.Scale), Beta: l.Beta, DesirableWeight: l.DesirableWeight, UndesirableWeight: l.UndesirableWeight}
}

func (l NPO) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "npo", Scale: optFloat(l.Scale), Beta: l.Beta}
}

func (l KLAnchor) trainerLoss() generated.TrainerLoss {
	var mode *generated.TrainerLossMode
	if l.Mode != "" {
		m := generated.TrainerLossMode(l.Mode)
		mode = &m
	}
	return generated.TrainerLoss{Type: "kl_anchor", Scale: optFloat(l.Scale), Beta: l.Beta, Mode: mode}
}

// OpOptions are ForwardBackward's and Forward's optional settings.
type OpOptions struct {
	// Temperature divides the logits before the log-softmax (0: unset, the server's 1). The RL
	// losses need the sampling temperature; they send 1 when it is unset.
	Temperature float64
}

func temperature(opts []OpOptions, rl bool) *float64 {
	for _, o := range opts {
		if o.Temperature != 0 {
			return ptr(o.Temperature)
		}
	}
	if rl {
		return ptr(1.0)
	}
	return nil
}

// CrossEntropy is Scale * sum(weights * -logprob); Scale 0 means 1 / the call's weight sum
// (the mean over trained tokens). To split one batch over calls, pass the whole batch's 1/sum.
type CrossEntropy struct{ Scale float64 }

// Linear is Scale * sum(coefficients * logprob) over token datums' Coefficients (Scale 0 means 1).
type Linear struct{ Scale float64 }

func (l CrossEntropy) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "cross_entropy", Scale: optFloat(l.Scale)}
}

func (l Linear) trainerLoss() generated.TrainerLoss {
	return generated.TrainerLoss{Type: "linear", Scale: optFloat(l.Scale)}
}

func (o AdamW) optimStep(seq int) (*generated.OptimStepRequest, error) {
	var lr any
	var objective *generated.OptimStepObjective
	if o.AutoLR {
		if o.LR != 0 {
			return nil, newError("invalid_optimizer", "OptimStep AdamW cannot set both AutoLR and LR")
		}
		lr = "auto"
	} else {
		if o.LR <= 0 {
			return nil, newError("invalid_optimizer", "OptimStep needs AdamW{LR: ...} with LR > 0 or AutoLR: true")
		}
		lr = o.LR
	}
	if o.Objective != "" {
		objective = ptr(generated.OptimStepObjective(o.Objective))
	}
	betas := o.Betas
	if betas == [2]float64{} {
		betas = [2]float64{0.9, 0.95}
	}
	eps := o.Eps
	if eps == 0 {
		eps = 1e-8
	}
	clip := 1.0
	if o.GradClip != nil {
		clip = *o.GradClip
	}
	return &generated.OptimStepRequest{Seq: seq, LR: lr, Objective: objective, Beta1: ptr(betas[0]), Beta2: ptr(betas[1]), Eps: ptr(eps),
		WeightDecay: ptr(o.WeightDecay), GradClipNorm: ptr(clip)}, nil
}

// SampleOptions configure Trainer.Sample. MaxTokens is required.
type SampleOptions struct {
	MaxTokens int
	// NumSamples per prompt (default 1).
	NumSamples int
	// Temperature (default 1; grad.Float(0) is greedy), TopP (default 1), and optional TopK (1..1000).
	Temperature *float64
	TopP        *float64
	TopK        *int
	// TopLogprobs (0..20) returns per-token top-K (token_id, logprob) pairs from the processed distribution.
	TopLogprobs *int
	// PromptLogprobs requests per-prompt-token log-probs (float32, index 0 is 0.0).
	PromptLogprobs bool
	// Stop strings and token ids (they replace the base's stop tokens; []any{} runs to MaxTokens).
	Stop []any
	Seed *int
	// Weights selects the weights to sample with ("current", "base", "initial", or on mode="sample"
	// sessions "checkpoint:<id>" / "artifact:<id>").
	Weights string
	// Stream emits token deltas over GET /v1/trainers/{id}/ops/{op_id}/stream (SSE).
	Stream bool
}

// SampleDelta is one streamed token delta from SampleStream.
type SampleDelta struct {
	Index    int
	Tokens   []int32
	Text     string
	Logprobs []float32
	Done     bool
	Seq      int
}

// SampleStream streams incremental token deltas for a sample op while exposing the final SampleResult.
type SampleStream struct {
	Future  *OpFuture[SampleResult]
	trainer *Trainer
}

// Deltas iterates over incremental token deltas until the op finishes or ctx is cancelled.
func (s *SampleStream) Deltas(ctx context.Context) iter.Seq2[SampleDelta, error] {
	return func(yield func(SampleDelta, error) bool) {
		op, err := s.Future.waitTracked(ctx)
		if err != nil {
			yield(SampleDelta{}, err)
			return
		}
		api, err := s.trainer.c.api()
		if err != nil {
			yield(SampleDelta{}, err)
			return
		}
		stream, err := api.StreamTrainerOp(ctx, s.trainer.ID, op.ID)
		if err != nil {
			yield(SampleDelta{}, err)
			return
		}
		defer func() { _ = stream.Close() }()
		lastSeq := 0
		var lastEventID string
		var hasStreamID bool
		var lastStreamMS, lastStreamSub int64
		for stream.Next() {
			ev := stream.Event()
			if ev.Data == "" {
				continue
			}
			eventName := ev.Event
			if eventName == "" {
				eventName = "delta"
			}
			if eventName == "done" {
				return
			}
			if eventName == "error" {
				var errPayload map[string]any
				_ = json.Unmarshal([]byte(ev.Data), &errPayload)
				code, _ := errPayload["code"].(string)
				msg, _ := errPayload["message"].(string)
				if code == "" {
					code = "op_failed"
				}
				if msg == "" {
					msg = ev.Data
				}
				details := map[string]any{}
				for k, v := range errPayload {
					if k != "code" && k != "message" {
						details[k] = v
					}
				}
				opCopy := *op
				opCopy.Status = generated.TrainerOpStatusFailed
				opCopy.Error = &generated.TrainerOpError{
					Code:                 code,
					Message:              msg,
					AdditionalProperties: details,
				}
				opErr := newTrainerOpError(&opCopy)
				s.Future.fail(opErr)
				yield(SampleDelta{}, opErr)
				return
			}
			if eventName != "delta" {
				continue
			}
			var wire struct {
				Index         int       `json:"index"`
				DeltaTokens   []int32   `json:"delta_tokens"`
				DeltaText     string    `json:"delta_text"`
				DeltaLogprobs []float32 `json:"delta_logprobs"`
				Done          bool      `json:"done"`
			}
			if err := json.Unmarshal([]byte(ev.Data), &wire); err != nil {
				yield(SampleDelta{}, newError("invalid_stream_event", "malformed sample delta: %v", err))
				return
			}
			seq := lastSeq + 1
			rawID := strings.TrimSpace(ev.ID)
			if rawID != "" {
				if left, right, ok := strings.Cut(rawID, "-"); ok {
					ms, err1 := strconv.ParseInt(left, 10, 64)
					sub, err2 := strconv.ParseInt(right, 10, 64)
					if err1 == nil && err2 == nil {
						if hasStreamID && (ms < lastStreamMS || (ms == lastStreamMS && sub <= lastStreamSub)) {
							continue
						}
						hasStreamID = true
						lastStreamMS, lastStreamSub = ms, sub
						lastEventID = rawID
					} else {
						if rawID == lastEventID {
							continue
						}
						lastEventID = rawID
					}
				} else if parsed, perr := strconv.Atoi(rawID); perr == nil {
					if parsed <= lastSeq {
						continue
					}
					seq = parsed
					lastEventID = rawID
				} else {
					if rawID == lastEventID {
						continue
					}
					lastEventID = rawID
				}
			}
			lastSeq = seq
			if !yield(SampleDelta{
				Index:    wire.Index,
				Tokens:   wire.DeltaTokens,
				Text:     wire.DeltaText,
				Logprobs: wire.DeltaLogprobs,
				Done:     wire.Done,
				Seq:      seq,
			}, nil) {
				return
			}
		}
		if err := stream.Err(); err != nil {
			yield(SampleDelta{}, err)
		}
	}
}

// Result waits for and returns the exact final SampleResult for this stream.
func (s *SampleStream) Result(ctx context.Context) (SampleResult, error) {
	return s.Future.Result(ctx)
}

// ---------------------------------------------------------------- results

// ForwardBackwardResult is a forward_backward op's loss and metrics.
type ForwardBackwardResult = generated.ForwardBackwardResult

// OptimStepResult is an optim_step op's step, gradient norm and whether it skipped (no gradients).
type OptimStepResult = generated.OptimStepResult

// SaveStateResult is a save_state op's checkpoint (Checkpoint.ID resumes it).
type SaveStateResult = generated.SaveStateResult

// ForwardResult holds per-datum log-probs (Logprobs[d][i] predicts token i; [0] is 0), and the
// cross-entropy loss fields when every datum has weights.
type ForwardResult struct {
	Logprobs  [][]float32
	Loss      *float64
	LossSum   *float64
	WeightSum *float64
	Metrics   *TrainerLossMetrics
}

// TopLogprob is one (token_id, logprob) entry returned when SampleOptions.TopLogprobs > 0.
type TopLogprob = generated.TopLogprob

// Sample is one generated continuation: its tokens and log-probs, optional TopLogprobs, Text,
// FinishReason (stop, length or context_full) and the parsed assistant Message (Parsed false:
// a malformed tool call, the raw text in Message.Content).
type Sample struct {
	Tokens       []int32
	Logprobs     []float32
	TopLogprobs  [][]TopLogprob
	Text         string
	FinishReason string
	Message      SampledMessage
	Parsed       bool
}

// SampleGroup is one prompt's tokens (as rendered; train on them), optional PromptLogprobs
// (when requested), and its samples. Reset: a Continue whose template rewrote history, so
// PromptTokens are a fresh render.
type SampleGroup struct {
	PromptTokens   []int32
	PromptLogprobs []float32
	// Media holds client-attached multimodal payloads extracted from the input prompt (not echoed by the server).
	Media   []MediaItem
	Reset   bool
	Samples []Sample
}

// SampleResult holds one SampleGroup per prompt.
type SampleResult struct{ Results []SampleGroup }

// ExportResult is the exported peft_lora artifact.
type ExportResult struct{ Artifact *Artifact }

// RenderedDatum is exactly what a chat datum trains.
type RenderedDatum struct {
	Tokens    []int32
	Weights   []float32
	Truncated bool
	Media     []MediaItem
}

// TrainerRenderResult holds one RenderedDatum per chat.
type TrainerRenderResult struct{ Data []RenderedDatum }

// TrainerOpError is a trainer op that finished failed. Code is the op error's (trainer_lost,
// invalid_datum, op_failed, trainer_closed, ...); Details holds its other fields.
type TrainerOpError struct {
	*GradError
	Op      *TrainerOp
	Details map[string]any
}

// Unwrap exposes the embedded *GradError.
func (e *TrainerOpError) Unwrap() error { return e.GradError }

func newTrainerOpError(op *TrainerOp) *TrainerOpError {
	code, msg, details := "op_failed", "the op failed", map[string]any{}
	if op.Error != nil {
		code, msg, details = op.Error.Code, op.Error.Message, op.Error.AdditionalProperties
	}
	where := "sample lane"
	if op.Seq != nil {
		where = fmt.Sprintf("seq %d", *op.Seq)
	}
	return &TrainerOpError{
		GradError: &GradError{Code: code, Message: fmt.Sprintf("grad: trainer op %s (%s, %s) failed: %s: %s", op.ID, op.Type, where, code, msg)},
		Op:        op, Details: details,
	}
}

// OpFuture is a queued trainer op. Result waits for it; Done reports whether it finished.
// Every outstanding op of a trainer resolves through one long-poll.
type OpFuture[T any] struct {
	done        chan struct{}
	tracked     chan struct{}
	trackedOnce sync.Once
	waited      atomic.Bool
	mu          sync.Mutex
	op          *TrainerOp
	value       T
	err         error
	decode      func(raw json.RawMessage) (T, error)
}

// Result waits for the op and returns its result, a *TrainerOpError when it failed, or the
// request error when it was never queued (an *APIError such as budget_exceeded).
func (f *OpFuture[T]) Result(ctx context.Context) (T, error) {
	f.waited.Store(true)
	select {
	case <-f.done:
		return f.value, f.err
	case <-ctx.Done():
		var zero T
		return zero, &GradError{Code: "aborted", Message: "grad: stopped waiting for the trainer op: " + ctx.Err().Error(), Cause: ctx.Err()}
	}
}

// Done reports whether the op has finished (or could not be queued).
func (f *OpFuture[T]) Done() bool {
	select {
	case <-f.done:
		return true
	default:
		return false
	}
}

// Op is the op as the server last returned it (nil until its POST is answered).
func (f *OpFuture[T]) Op() *TrainerOp {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.op
}

// awaited: someone waits in Result, so the long-poll waits on this op, not the next to finish.
func (f *OpFuture[T]) awaited() bool { return f.waited.Load() }

func (f *OpFuture[T]) track(op *TrainerOp) {
	f.mu.Lock()
	f.op = op
	f.mu.Unlock()
	if f.tracked != nil {
		f.trackedOnce.Do(func() { close(f.tracked) })
	}
}

func (f *OpFuture[T]) waitTracked(ctx context.Context) (*TrainerOp, error) {
	if f.tracked != nil {
		select {
		case <-f.tracked:
		case <-f.done:
		case <-ctx.Done():
			return nil, &GradError{Code: "aborted", Message: "grad: stopped waiting for the trainer op: " + ctx.Err().Error(), Cause: ctx.Err()}
		}
	}
	if op := f.Op(); op != nil {
		return op, nil
	}
	if _, err := f.Result(ctx); err != nil {
		return nil, err
	}
	return nil, newError("missing_op", "the trainer op has no id; this is a server bug")
}

func (f *OpFuture[T]) fail(err error) {
	if f.Done() {
		return
	}
	f.err = err
	if f.tracked != nil {
		f.trackedOnce.Do(func() { close(f.tracked) })
	}
	close(f.done)
}

func (f *OpFuture[T]) resolve(raw json.RawMessage) {
	if f.Done() {
		return
	}
	f.value, f.err = f.decode(raw)
	close(f.done)
}

// settler is the type-erased side of an OpFuture.
type settler interface {
	awaited() bool
	track(op *TrainerOp)
	Op() *TrainerOp
	fail(err error)
	resolve(raw json.RawMessage)
}

// ---------------------------------------------------------------- trainer

// Trainer is a LoRA on one GPU worker that you drive op by op. Each op method returns an
// *OpFuture at once; the SDK sends the POSTs one at a time in seq order (ctx bounds waiting for
// the op's turn; once sent, its POST finishes regardless) and resolves the futures with one
// long-poll. Always Close it (defer): that runs the ops already sent, saves the final state
// and releases the GPU.
type Trainer struct {
	generated.Trainer
	c *Client

	mu          sync.Mutex
	nextSeq     int
	resync      bool
	queue       []func()
	sending     bool
	idle        *sync.Cond
	outstanding map[int]settler
	lane        map[string]settler // snapshot samples by op id (they have no seq)
	polling     bool
}

func (c *Client) trainer(t *generated.Trainer) *Trainer {
	tr := &Trainer{Trainer: *t, c: c, nextSeq: t.NextSeq, outstanding: map[int]settler{}, lane: map[string]settler{}}
	tr.idle = sync.NewCond(&tr.mu)
	return tr
}

// Refresh re-reads the trainer (status, step, usage, ...).
func (t *Trainer) Refresh(ctx context.Context) error {
	api, err := t.c.api()
	if err != nil {
		return err
	}
	fresh, err := api.GetTrainer(ctx, t.ID)
	if err != nil {
		return err
	}
	t.mu.Lock()
	t.Trainer = *fresh
	t.mu.Unlock()
	return nil
}

// LogMetrics logs client-side scalar metrics (e.g. mean_reward, mean_turns) for step.
func (t *Trainer) LogMetrics(ctx context.Context, step int, metrics map[string]float64) (*TrainerMetricPoint, error) {
	api, err := t.c.api()
	if err != nil {
		return nil, err
	}
	return api.LogTrainerMetrics(ctx, t.ID, &generated.LogTrainerMetricsRequest{
		Step:    step,
		Metrics: metrics,
	})
}

// ForwardBackward adds the gradient of loss over data to the pending gradients (loss nil:
// CrossEntropy{}, the mean over trained tokens). OpOptions.Temperature divides the logits first.
func (t *Trainer) ForwardBackward(ctx context.Context, data []Datum, loss Loss, opts ...OpOptions) *OpFuture[ForwardBackwardResult] {
	if loss == nil {
		loss = CrossEntropy{}
	}
	return submit(ctx, t, "forward_backward", func(seq int) (any, error) {
		w, err := wireData(data)
		l := loss.trainerLoss()
		rl := l.Type == "importance_sampling" || l.Type == "ppo" || l.Type == "cispo" || l.Type == "dro" || l.Type == "stable_reinforce"
		return &generated.ForwardBackwardRequest{Seq: seq, Data: w, Loss: l, Temperature: temperature(opts, rl)}, err
	}, decodeAs[ForwardBackwardResult])
}

// Forward returns per-token log-probs under weights "current" (""), "base", "initial" or a live
// snapshot ("snapshot:<seq>", see Snapshot.Weights); nothing is trained.
func (t *Trainer) Forward(ctx context.Context, data []Datum, weights string, opts ...OpOptions) *OpFuture[ForwardResult] {
	if weights == "" {
		weights = "current"
	}
	return submit(ctx, t, "forward", func(seq int) (any, error) {
		w, err := wireData(data)
		return &generated.ForwardRequest{Seq: seq, Data: w, Weights: ptr(weights), Temperature: temperature(opts, false)}, err
	}, func(raw json.RawMessage) (ForwardResult, error) {
		r, err := decodeAs[generated.ForwardResult](raw)
		if err != nil {
			return ForwardResult{}, err
		}
		out := ForwardResult{Loss: r.Loss, LossSum: r.LossSum, WeightSum: r.WeightSum, Metrics: r.Metrics, Logprobs: make([][]float32, len(r.Logprobs))}
		for i, lp := range r.Logprobs {
			if out.Logprobs[i], err = DecodeFloat32(lp); err != nil {
				return ForwardResult{}, err
			}
		}
		return out, nil
	})
}

// OptimStep takes one AdamW step on the pending gradients. Zero fields are the defaults
// (betas 0.9/0.95, Eps 1e-8, WeightDecay 0, GradClip 1; grad.Float(0) disables clipping).
func (t *Trainer) OptimStep(ctx context.Context, o AdamW) *OpFuture[OptimStepResult] {
	return submit(ctx, t, "optim_step", func(seq int) (any, error) { return o.optimStep(seq) }, decodeAs[OptimStepResult])
}

// Sample generates from the current weights, in op order. Train a sample with DatumFromSample or DatumFromSampleGroup.
func (t *Trainer) Sample(ctx context.Context, prompts []Prompt, o SampleOptions) *OpFuture[SampleResult] {
	media := promptMediaList(prompts)
	return submit(ctx, t, "sample", func(seq int) (any, error) {
		req, err := sampleRequest(prompts, o)
		if err != nil {
			return nil, err
		}
		var weights *string
		if o.Weights != "" {
			weights = ptr(o.Weights)
		}
		return &generated.SampleRequest{Seq: seq, Prompts: req.Prompts, NumSamples: req.NumSamples, MaxTokens: req.MaxTokens, Temperature: req.Temperature, TopP: req.TopP, TopK: req.TopK, TopLogprobs: req.TopLogprobs, PromptLogprobs: req.PromptLogprobs, Stop: req.Stop, Seed: req.Seed, Stream: req.Stream, Weights: weights}, nil
	}, decodeSampleWithMedia(media))
}

// SampleStream streams token-by-token deltas for a sample op (SSE) while exposing the exact final SampleResult.
func (t *Trainer) SampleStream(ctx context.Context, prompts []Prompt, o SampleOptions) *SampleStream {
	o.Stream = true
	return &SampleStream{Future: t.Sample(ctx, prompts, o), trainer: t}
}

func sampleRequest(prompts []Prompt, o SampleOptions) (*generated.SnapshotSampleRequest, error) {
	if o.MaxTokens <= 0 {
		return nil, newError("invalid_request", "Sample needs SampleOptions.MaxTokens")
	}
	n := o.NumSamples
	if n == 0 {
		n = 1
	}
	temp, topP := 1.0, 1.0
	if o.Temperature != nil {
		temp = *o.Temperature
	}
	if o.TopP != nil {
		topP = *o.TopP
	}
	var promptLP *bool
	if o.PromptLogprobs {
		promptLP = ptr(true)
	}
	var streamFlag *bool
	if o.Stream {
		streamFlag = ptr(true)
	}
	req := &generated.SnapshotSampleRequest{NumSamples: &n, MaxTokens: o.MaxTokens, Temperature: &temp, TopP: &topP, TopK: o.TopK, TopLogprobs: o.TopLogprobs, PromptLogprobs: promptLP, Stop: o.Stop, Seed: o.Seed, Stream: streamFlag}
	for i, p := range prompts {
		switch {
		case p.Continue != nil:
			c := p.Continue
			w := &generated.SampleContinuation{Tokens: Int32Tensor(c.Tokens), Messages: c.Messages, Tools: c.Tools}
			if c.Thinking != "" {
				w.Thinking = ptr(generated.SampleContinuationThinking(c.Thinking))
			}
			if c.PreserveThinking {
				w.PreserveThinking = ptr(true)
			}
			if c.ReasoningEffort != "" {
				w.ReasoningEffort = ptr(generated.ReasoningEffort(c.ReasoningEffort))
			}
			req.Prompts = append(req.Prompts, generated.SamplePrompt{Continue: w})
		case len(p.Messages) > 0:
			w := generated.SamplePrompt{Messages: p.Messages, Tools: p.Tools}
			if p.Thinking != "" {
				w.Thinking = ptr(generated.SamplePromptThinking(p.Thinking))
			}
			if p.ReasoningEffort != "" {
				w.ReasoningEffort = ptr(generated.ReasoningEffort(p.ReasoningEffort))
			}
			req.Prompts = append(req.Prompts, w)
		case p.Tokens != nil:
			w := generated.SamplePrompt{Tokens: ptr(Int32Tensor(p.Tokens))}
			if len(p.Media) > 0 {
				w.Media = append([]MediaItem(nil), p.Media...)
			}
			req.Prompts = append(req.Prompts, w)
		default:
			return nil, newError("invalid_request", "prompts[%d] needs Tokens, Messages or Continue", i)
		}
	}
	return req, nil
}

func decodeSampleWithMedia(promptMedia [][]MediaItem) func(json.RawMessage) (SampleResult, error) {
	return func(raw json.RawMessage) (SampleResult, error) {
		r, err := decodeAs[generated.SampleResult](raw)
		if err != nil {
			return SampleResult{}, err
		}
		out := SampleResult{Results: make([]SampleGroup, len(r.Results))}
		for i, g := range r.Results {
			if out.Results[i].PromptTokens, err = DecodeInt32(g.PromptTokens); err != nil {
				return SampleResult{}, err
			}
			if g.PromptLogprobs != nil {
				if out.Results[i].PromptLogprobs, err = DecodeFloat32(*g.PromptLogprobs); err != nil {
					return SampleResult{}, err
				}
			}
			if i < len(promptMedia) && len(promptMedia[i]) > 0 {
				out.Results[i].Media = append([]MediaItem(nil), promptMedia[i]...)
			}
			out.Results[i].Reset = g.Reset
			for _, s := range g.Samples {
				tokens, err := DecodeInt32(s.Tokens)
				if err != nil {
					return SampleResult{}, err
				}
				logprobs, err := DecodeFloat32(s.Logprobs)
				if err != nil {
					return SampleResult{}, err
				}
				out.Results[i].Samples = append(out.Results[i].Samples, Sample{Tokens: tokens, Logprobs: logprobs, TopLogprobs: s.TopLogprobs, Text: s.Text, FinishReason: string(s.FinishReason), Message: s.Message, Parsed: s.Parsed})
			}
		}
		return out, nil
	}
}

// Snapshot freezes the adapter as it is after the ops sent so far: frozen weights to sample from
// while training goes on (its samples queue until it is applied). Release it when done; a trainer
// holds MaxSnapshots (4) at most, and the server releases one unused for SnapshotTTLS.
func (t *Trainer) Snapshot(ctx context.Context) *Snapshot {
	snap := &Snapshot{trainer: t, posted: make(chan struct{})}
	snap.op = submitWith(ctx, t, "snapshot", func(seq int) (any, error) {
		return &generated.SnapshotRequest{Seq: seq}, nil
	}, decodeAs[generated.SnapshotResult], func() { close(snap.posted) })
	return snap
}

// Snapshots lists the trainer's pending and live snapshots.
func (t *Trainer) Snapshots(ctx context.Context) ([]SnapshotInfo, error) {
	api, err := t.c.api()
	if err != nil {
		return nil, err
	}
	out, err := api.ListTrainerSnapshots(ctx, t.ID)
	if err != nil {
		return nil, err
	}
	return out.Data, nil
}

// Snapshot is frozen weights of a trainer: an exact copy of the adapter after the ops before it.
// Sample runs on the trainer's sample lane (no seq; batched with other rollouts' turns, between
// training ops); multi-turn rollouts send Prompt{Continue: ...}. Release it when done.
type Snapshot struct {
	trainer  *Trainer
	op       *OpFuture[generated.SnapshotResult]
	posted   chan struct{}
	mu       sync.Mutex
	released bool
}

// SnapshotSampleOptions are SampleOptions plus the sample lane's RequestKey (default: random; a
// resend with it returns the same op) and DeadlineS (default 900: queued longer, the sample fails
// deadline_exceeded, unrun and unbilled).
type SnapshotSampleOptions struct {
	SampleOptions
	RequestKey string
	DeadlineS  int
}

// Ready waits until the snapshot op is accepted and returns its seq (its id in the trainer).
func (s *Snapshot) Ready(ctx context.Context) (int, error) {
	select {
	case <-s.posted:
	case <-ctx.Done():
		return 0, &GradError{Code: "aborted", Message: "grad: stopped waiting for the snapshot: " + ctx.Err().Error(), Cause: ctx.Err()}
	}
	if op := s.op.Op(); op != nil && op.Seq != nil {
		return *op.Seq, nil
	}
	if _, err := s.op.Result(ctx); err != nil {
		return 0, err
	}
	return 0, newError("missing_seq", "the snapshot op has no seq; this is a server bug")
}

// Weights is the snapshot as Forward's weights ("snapshot:<seq>").
func (s *Snapshot) Weights(ctx context.Context) (string, error) {
	seq, err := s.Ready(ctx)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("snapshot:%d", seq), nil
}

// Step waits until the snapshot is applied and returns the optimizer step it froze.
func (s *Snapshot) Step(ctx context.Context) (int, error) {
	r, err := s.op.Result(ctx)
	return r.Snapshot.Step, err
}

// Sample samples from the snapshot on the sample lane.
func (s *Snapshot) Sample(ctx context.Context, prompts []Prompt, o SnapshotSampleOptions) *OpFuture[SampleResult] {
	f := &OpFuture[SampleResult]{done: make(chan struct{}), tracked: make(chan struct{}), decode: decodeSampleWithMedia(promptMediaList(prompts))}
	s.mu.Lock()
	released := s.released
	s.mu.Unlock()
	if released {
		f.fail(newError("snapshot_released", "this snapshot was released"))
		return f
	}
	req, err := sampleRequest(prompts, o.SampleOptions)
	if err != nil {
		f.fail(err)
		return f
	}
	req.RequestKey = o.RequestKey
	if req.RequestKey == "" {
		req.RequestKey = randomKey()
	}
	deadline := o.DeadlineS
	if deadline == 0 {
		deadline = sampleDeadlineS
	}
	req.DeadlineS = &deadline
	go s.trainer.postLane(ctx, s, req, f)
	return f
}

// SampleStream streams token-by-token deltas from this snapshot (SSE).
func (s *Snapshot) SampleStream(ctx context.Context, prompts []Prompt, o SnapshotSampleOptions) *SampleStream {
	o.Stream = true
	return &SampleStream{Future: s.Sample(ctx, prompts, o), trainer: s.trainer}
}

// EndpointOptions configure Trainer.Endpoint / Snapshot.Endpoint.
type EndpointOptions struct {
	// SnapshotSeq binds the token to a specific snapshot (nil samples the trainer's live lane).
	SnapshotSeq *int
	// TTLS sets the scoped token lifetime in seconds (60..86400; nil uses server default 3600).
	TTLS *int
	// Thinking sets the default thinking mode ("auto", "on", or "off").
	Thinking string
	// PreserveThinking enables preserving prior-turn thinking on multi-turn continuations.
	PreserveThinking *bool
	// ReasoningEffort sets the default reasoning effort ("low", "medium", or "xhigh").
	ReasoningEffort string
}

// DecodedSessionSegment is one contiguous token segment captured on the trainer endpoint.
type DecodedSessionSegment struct {
	Tokens           []int32
	Weights          []float32
	SamplingLogprobs []float32
	TurnIDs          []int32
	Media            []MediaItem
}

// DecodedSessionTrajectory is a token-aligned trajectory captured on the trainer endpoint.
type DecodedSessionTrajectory struct {
	RolloutID    string
	SessionID    string
	Messages     []map[string]any
	Tools        []map[string]any
	Segments     []DecodedSessionSegment
	Turns        int
	FinishReason string
	Policy       map[string]any
	Sampling     map[string]any
	Usage        generated.TrainerSessionTrajectoryUsage
	Metrics      map[string]float64
}

// TrainerEndpoint is a scoped server-side OpenAI + Anthropic sampling endpoint bound to a trainer or snapshot.
type TrainerEndpoint struct {
	TrainerID        string
	SnapshotSeq      *int
	OpenAIBaseURL    string
	AnthropicBaseURL string
	APIKey           string
	ExpiresAt        string
	trainer          *Trainer
}

// Trajectories fetches recorded token-aligned trajectories for this endpoint's trainer (all sessions if sessionID == "").
func (e *TrainerEndpoint) Trajectories(ctx context.Context, sessionID string) ([]DecodedSessionTrajectory, error) {
	return e.trainer.Trajectories(ctx, sessionID)
}

// ClearSessions clears recorded endpoint session trajectories (all sessions if sessionID == "").
func (e *TrainerEndpoint) ClearSessions(ctx context.Context, sessionID string) (int, error) {
	return e.trainer.ClearSessions(ctx, sessionID)
}

func resolveEndpointURL(baseURL, raw string) string {
	if strings.HasPrefix(raw, "http://") || strings.HasPrefix(raw, "https://") {
		return raw
	}
	return strings.TrimRight(baseURL, "/") + raw
}

func decodeSessionTrajectory(raw generated.TrainerSessionTrajectory) (DecodedSessionTrajectory, error) {
	segs := make([]DecodedSessionSegment, len(raw.Segments))
	for i, s := range raw.Segments {
		toks, err := DecodeInt32(s.Tokens)
		if err != nil {
			return DecodedSessionTrajectory{}, err
		}
		wts, err := DecodeFloat32(s.Weights)
		if err != nil {
			return DecodedSessionTrajectory{}, err
		}
		lps, err := DecodeFloat32(s.SamplingLogprobs)
		if err != nil {
			return DecodedSessionTrajectory{}, err
		}
		tids, err := DecodeInt32(s.TurnIDs)
		if err != nil {
			return DecodedSessionTrajectory{}, err
		}
		segs[i] = DecodedSessionSegment{
			Tokens:           toks,
			Weights:          wts,
			SamplingLogprobs: lps,
			TurnIDs:          tids,
			Media:            append([]MediaItem(nil), s.Media...),
		}
	}
	return DecodedSessionTrajectory{
		RolloutID:    raw.RolloutID,
		SessionID:    raw.SessionID,
		Messages:     raw.Messages,
		Tools:        raw.Tools,
		Segments:     segs,
		Turns:        raw.Turns,
		FinishReason: raw.FinishReason,
		Policy:       raw.Policy,
		Sampling:     raw.Sampling,
		Usage:        raw.Usage,
		Metrics:      raw.Metrics,
	}, nil
}

// Endpoint mints a scoped server-side OpenAI + Anthropic sampling endpoint bound to this trainer (or snapshot).
func (t *Trainer) Endpoint(ctx context.Context, opts ...EndpointOptions) (*TrainerEndpoint, error) {
	api, err := t.c.api()
	if err != nil {
		return nil, err
	}
	req := &generated.CreateTrainerEndpointTokenRequest{}
	for _, o := range opts {
		if o.SnapshotSeq != nil {
			req.SnapshotSeq = o.SnapshotSeq
		}
		if o.TTLS != nil {
			req.TTLS = o.TTLS
		}
		if o.Thinking != "" {
			v := generated.CreateTrainerEndpointTokenRequestThinking(o.Thinking)
			req.Thinking = &v
		}
		if o.PreserveThinking != nil {
			req.PreserveThinking = o.PreserveThinking
		}
		if o.ReasoningEffort != "" {
			v := generated.ReasoningEffort(o.ReasoningEffort)
			req.ReasoningEffort = &v
		}
	}
	resp, err := api.CreateTrainerEndpointToken(ctx, t.ID, req)
	if err != nil {
		return nil, err
	}
	return &TrainerEndpoint{
		TrainerID:        resp.TrainerID,
		SnapshotSeq:      resp.SnapshotSeq,
		OpenAIBaseURL:    resolveEndpointURL(t.c.BaseURL(), resp.OpenaiBaseURL),
		AnthropicBaseURL: resolveEndpointURL(t.c.BaseURL(), resp.AnthropicBaseURL),
		APIKey:           resp.Token,
		ExpiresAt:        resp.ExpiresAt,
		trainer:          t,
	}, nil
}

// Trajectories fetches recorded token-aligned trajectories captured on this trainer's server-side endpoint.
// Pass sessionID == "" to fetch all sessions.
func (t *Trainer) Trajectories(ctx context.Context, sessionID string) ([]DecodedSessionTrajectory, error) {
	api, err := t.c.api()
	if err != nil {
		return nil, err
	}
	var resp *generated.TrainerSessionsResponse
	if sessionID != "" {
		resp, err = api.GetTrainerSessionTrajectories(ctx, t.ID, sessionID)
	} else {
		resp, err = api.ListTrainerSessionTrajectories(ctx, t.ID, nil)
	}
	if err != nil {
		return nil, err
	}
	out := make([]DecodedSessionTrajectory, len(resp.Data))
	for i, item := range resp.Data {
		decoded, err := decodeSessionTrajectory(item)
		if err != nil {
			return nil, err
		}
		out[i] = decoded
	}
	return out, nil
}

// ClearSessions clears recorded endpoint session trajectories (all sessions if sessionID == "").
func (t *Trainer) ClearSessions(ctx context.Context, sessionID string) (int, error) {
	api, err := t.c.api()
	if err != nil {
		return 0, err
	}
	var resp *generated.ClearTrainerSessionsResponse
	if sessionID != "" {
		resp, err = api.DeleteTrainerSession(ctx, t.ID, sessionID)
	} else {
		resp, err = api.ClearTrainerSessions(ctx, t.ID, nil)
	}
	if err != nil {
		return 0, err
	}
	return resp.Cleared, nil
}

// Endpoint mints a scoped server-side OpenAI + Anthropic sampling endpoint bound to this snapshot.
func (s *Snapshot) Endpoint(ctx context.Context, opts ...EndpointOptions) (*TrainerEndpoint, error) {
	seq, err := s.Ready(ctx)
	if err != nil {
		return nil, err
	}
	merged := make([]EndpointOptions, 0, len(opts)+1)
	merged = append(merged, opts...)
	merged = append(merged, EndpointOptions{SnapshotSeq: &seq})
	return s.trainer.Endpoint(ctx, merged...)
}

// Trajectories fetches recorded token-aligned trajectories for this snapshot's trainer.
func (s *Snapshot) Trajectories(ctx context.Context, sessionID string) ([]DecodedSessionTrajectory, error) {
	return s.trainer.Trajectories(ctx, sessionID)
}

// ClearSessions clears recorded endpoint session trajectories on this snapshot's trainer.
func (s *Snapshot) ClearSessions(ctx context.Context, sessionID string) (int, error) {
	return s.trainer.ClearSessions(ctx, sessionID)
}

// Release releases the snapshot (idempotent): its queued samples fail snapshot_released.
func (s *Snapshot) Release(ctx context.Context) (*SnapshotInfo, error) {
	s.mu.Lock()
	if s.released {
		s.mu.Unlock()
		return nil, nil
	}
	s.mu.Unlock()
	seq, err := s.Ready(ctx)
	if err != nil {
		s.mu.Lock()
		s.released = true // never created
		s.mu.Unlock()
		return nil, nil
	}
	api, err := s.trainer.c.api()
	if err != nil {
		return nil, err
	}
	out, err := api.ReleaseTrainerSnapshot(ctx, s.trainer.ID, seq)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	s.released = true
	s.mu.Unlock()
	return out, nil
}

func randomKey() string {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// postLane POSTs a snapshot sample (no seq; a resend after a lost answer carries the same
// RequestKey, so it returns the op it created) and tracks it for ops/wait.
func (t *Trainer) postLane(ctx context.Context, s *Snapshot, req *generated.SnapshotSampleRequest, f *OpFuture[SampleResult]) {
	seq, err := s.Ready(ctx)
	if err != nil {
		f.fail(err)
		return
	}
	api, err := t.c.api()
	if err != nil {
		f.fail(err)
		return
	}
	sendCtx := context.WithoutCancel(ctx)
	op, err := api.SampleTrainerSnapshot(sendCtx, t.ID, seq, req)
	if err != nil && !definite(err) {
		op, err = api.SampleTrainerSnapshot(sendCtx, t.ID, seq, req)
	}
	if err != nil {
		f.fail(err)
		return
	}
	f.track(op)
	if finished(op) {
		t.settle(f, op)
		return
	}
	t.mu.Lock()
	t.lane[op.ID] = f
	start := !t.polling
	t.polling = true
	t.mu.Unlock()
	if start {
		go t.poll()
	}
}

// SaveStateOptions configure optional TTL and user metadata for Trainer.SaveState.
type SaveStateOptions struct {
	// TTLS sets checkpoint expiry in seconds (300 to 7776000); nil keeps the checkpoint permanent.
	TTLS *int
	// Metadata is an optional user JSON object (at most 16 KiB serialized UTF-8).
	Metadata map[string]any
}

// SaveState saves the full state (weights, AdamW state, pending gradients, step) as a
// checkpoint to resume from with Trainers.Resume; name may be "".
func (t *Trainer) SaveState(ctx context.Context, name string, opts ...SaveStateOptions) *OpFuture[SaveStateResult] {
	return submit(ctx, t, "save_state", func(seq int) (any, error) {
		req := &generated.SaveStateRequest{Seq: seq, Name: optString(name)}
		for _, o := range opts {
			if o.TTLS != nil {
				req.TTLS = o.TTLS
			}
			if o.Metadata != nil {
				req.Metadata = o.Metadata
			}
		}
		return req, nil
	}, decodeAs[SaveStateResult])
}

// Export writes the current adapter as a peft_lora artifact (name "": the trainer's).
func (t *Trainer) Export(ctx context.Context, name string) *OpFuture[ExportResult] {
	return submit(ctx, t, "export", func(seq int) (any, error) {
		return &generated.TrainerExportRequest{Seq: seq, Name: optString(name)}, nil
	}, func(raw json.RawMessage) (ExportResult, error) {
		r, err := decodeAs[generated.ExportResult](raw)
		if err != nil {
			return ExportResult{}, err
		}
		return ExportResult{Artifact: t.c.artifact(&r.Artifact)}, nil
	})
}

// Render returns exactly the tokens and weights the worker trains for these chats (Messages,
// Tools, TrainOn, Thinking of each Datum).
func (t *Trainer) Render(ctx context.Context, chats []Datum) *OpFuture[TrainerRenderResult] {
	return submit(ctx, t, "render", func(seq int) (any, error) {
		req := &generated.TrainerRenderRequest{Seq: seq}
		for i, d := range chats {
			if len(d.Messages) == 0 || d.Tokens != nil {
				return nil, newError("invalid_datum", "render data[%d] must be a chat (Messages)", i)
			}
			item := generated.TrainerRenderRequestDataItem{Messages: d.Messages, Tools: d.Tools}
			if d.TrainOn != "" {
				item.TrainOn = ptr(generated.TrainerRenderRequestDataItemTrainOn(d.TrainOn))
			}
			if d.Thinking != "" {
				item.Thinking = ptr(generated.TrainerRenderRequestDataItemThinking(d.Thinking))
			}
			if d.ReasoningEffort != "" {
				item.ReasoningEffort = ptr(generated.ReasoningEffort(d.ReasoningEffort))
			}
			req.Data = append(req.Data, item)
		}
		return req, nil
	}, func(raw json.RawMessage) (TrainerRenderResult, error) {
		r, err := decodeAs[generated.RenderResult](raw)
		if err != nil {
			return TrainerRenderResult{}, err
		}
		out := TrainerRenderResult{Data: make([]RenderedDatum, len(r.Data))}
		for i, d := range r.Data {
			if out.Data[i].Tokens, err = DecodeInt32(d.Tokens); err != nil {
				return TrainerRenderResult{}, err
			}
			if out.Data[i].Weights, err = DecodeFloat32(d.Weights); err != nil {
				return TrainerRenderResult{}, err
			}
			out.Data[i].Truncated = d.Truncated
			if len(d.Media) > 0 {
				out.Data[i].Media = append([]MediaItem(nil), d.Media...)
			}
		}
		return out, nil
	})
}

// Close closes the trainer once every op method called so far has been sent: the server runs
// them, saves the final state (LastCheckpoint) and releases the GPU, and Close waits until it
// has (Status closed or failed; ctx stops the wait, not the close). abort fails the ops the
// worker has not taken yet instead and returns at once (the ones it took finish). Idempotent; outstanding futures still resolve.
func (t *Trainer) Close(ctx context.Context, abort bool) error {
	t.mu.Lock()
	for t.sending {
		t.idle.Wait()
	}
	t.mu.Unlock()
	api, err := t.c.api()
	if err != nil {
		return err
	}
	closed, err := api.CloseTrainer(ctx, t.ID, &generated.CloseTrainerRequest{Abort: &abort})
	if err != nil {
		return err
	}
	t.mu.Lock()
	t.Trainer = *closed
	t.mu.Unlock()
	for !abort && closed.Status != generated.TrainerStatusClosed && closed.Status != generated.TrainerStatusFailed {
		if err := t.c.sleep(ctx, closePoll); err != nil {
			return err
		}
		if closed, err = api.GetTrainer(ctx, t.ID); err != nil {
			return err
		}
		t.mu.Lock()
		t.Trainer = *closed
		t.mu.Unlock()
	}
	return nil
}

func decodeAs[T any](raw json.RawMessage) (T, error) {
	var out T
	if err := json.Unmarshal(raw, &out); err != nil {
		return out, &DecodeError{GradError: &GradError{Code: "invalid_json", Message: "grad: decoding a trainer op result: " + err.Error(), Cause: err}}
	}
	return out, nil
}

// submit queues one op: its body is built (with its seq) when its turn comes.
func submit[T any](ctx context.Context, t *Trainer, typ string, body func(seq int) (any, error), decode func(json.RawMessage) (T, error)) *OpFuture[T] {
	return submitWith(ctx, t, typ, body, decode, nil)
}

// submitWith queues one op and runs after (when non-nil) immediately after its POST attempt finishes.
func submitWith[T any](ctx context.Context, t *Trainer, typ string, body func(seq int) (any, error), decode func(json.RawMessage) (T, error), after func()) *OpFuture[T] {
	f := &OpFuture[T]{done: make(chan struct{}), tracked: make(chan struct{}), decode: decode}
	t.mu.Lock()
	t.queue = append(t.queue, func() {
		if after != nil {
			defer after()
		}
		t.post(ctx, typ, body, f)
	})
	if !t.sending {
		t.sending = true
		go t.send()
	}
	t.mu.Unlock()
	return f
}

// send runs the queued POSTs one at a time, in order.
func (t *Trainer) send() {
	for {
		t.mu.Lock()
		if len(t.queue) == 0 {
			t.sending = false
			t.idle.Broadcast()
			t.mu.Unlock()
			return
		}
		next := t.queue[0]
		t.queue = t.queue[1:]
		t.mu.Unlock()
		next()
	}
}

// definite reports a refusal the server answered (4xx other than 408/429): the op was not
// created and its seq is still free.
func definite(err error) bool {
	// Renewal failed before sending the op, so its sequence is still free.
	if errors.Is(err, errTemporaryLogin) {
		return true
	}
	var api *APIError
	if errors.As(err, &api) {
		return api.Status >= 400 && api.Status < 500 && api.Status != http.StatusRequestTimeout && api.Status != http.StatusTooManyRequests
	}
	var gerr *GradError
	return errors.As(err, &gerr) && gerr.Status == 0 && !isTransient(err) && gerr.Code != "aborted"
}

func (t *Trainer) post(ctx context.Context, typ string, body func(seq int) (any, error), f settler) {
	if err := ctx.Err(); err != nil {
		f.fail(&GradError{Code: "aborted", Message: "grad: trainer op not sent: " + err.Error(), Cause: err})
		return
	}
	api, err := t.c.api()
	if err != nil {
		f.fail(err)
		return
	}
	// Once sent, a POST runs to its end: cancelling ctx mid-flight would leave the op's fate unknown.
	sendCtx := context.WithoutCancel(ctx)
	if t.resync {
		fresh, err := api.GetTrainer(sendCtx, t.ID)
		if err != nil {
			f.fail(err)
			return
		}
		t.nextSeq, t.resync = fresh.NextSeq, false
	}
	seq := t.nextSeq
	req, err := body(seq)
	if err != nil {
		f.fail(err)
		return
	}
	op, err := t.postOp(sendCtx, api, typ, req)
	if err == nil {
		t.nextSeq = seq + 1
		t.track(seq, f, op)
		return
	}
	if definite(err) {
		// Another sender took this seq: the next op re-reads next_seq instead of conflicting forever.
		var apiErr *APIError
		if errors.As(err, &apiErr) && apiErr.Code == "seq_conflict" {
			t.resync = true
		}
		f.fail(err)
		return
	}
	// No answer: the op may exist. If next_seq moved past it, a resend of the same body returns
	// it (another sender's op at this seq is a 409 instead, never mistaken for ours).
	fresh, gerr := api.GetTrainer(sendCtx, t.ID)
	if gerr != nil {
		t.resync = true
	} else if fresh.NextSeq > seq {
		if op, rerr := t.postOp(sendCtx, api, typ, req); rerr == nil {
			t.nextSeq = seq + 1
			t.track(seq, f, op)
			return
		}
		t.resync = true
	}
	f.fail(err)
}

func (t *Trainer) postOp(ctx context.Context, api *generated.Client, typ string, req any) (*TrainerOp, error) {
	switch r := req.(type) {
	case *generated.ForwardBackwardRequest:
		return api.TrainerForwardBackward(ctx, t.ID, r)
	case *generated.ForwardRequest:
		return api.TrainerForward(ctx, t.ID, r)
	case *generated.OptimStepRequest:
		return api.TrainerOptimStep(ctx, t.ID, r)
	case *generated.SampleRequest:
		return api.TrainerSample(ctx, t.ID, r)
	case *generated.SaveStateRequest:
		return api.TrainerSaveState(ctx, t.ID, r)
	case *generated.TrainerExportRequest:
		return api.TrainerExport(ctx, t.ID, r)
	case *generated.TrainerRenderRequest:
		return api.TrainerRender(ctx, t.ID, r)
	case *generated.SnapshotRequest:
		return api.TrainerSnapshot(ctx, t.ID, r)
	}
	return nil, newError("invalid_request", "unknown trainer op %s", typ)
}

func finished(op *TrainerOp) bool {
	return op.Status == generated.TrainerOpStatusDone || op.Status == generated.TrainerOpStatusFailed
}

func (t *Trainer) track(seq int, f settler, op *TrainerOp) {
	if op != nil {
		f.track(op)
		if finished(op) {
			t.settle(f, op)
			return
		}
	}
	t.mu.Lock()
	t.outstanding[seq] = f
	start := !t.polling
	t.polling = true
	t.mu.Unlock()
	if start {
		go t.poll()
	}
}

func (t *Trainer) settle(f settler, op *TrainerOp) {
	f.track(op)
	if op.Status == generated.TrainerOpStatusFailed || op.Error != nil {
		f.fail(newTrainerOpError(op))
		return
	}
	var raw json.RawMessage
	switch {
	case op.Result != nil:
		b, err := json.Marshal(op.Result)
		if err != nil {
			f.fail(err)
			return
		}
		raw = b
	case op.ResultURL != nil:
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
		if err := t.c.API.T.GetPresignedJSON(ctx, *op.ResultURL, &raw); err != nil {
			var api *APIError
			if errors.As(err, &api) && (api.Status == http.StatusNotFound || api.Status == http.StatusForbidden) {
				err = &GradError{Code: "result_expired", Message: fmt.Sprintf("grad: trainer op %s's result is gone (large results are kept 24 h)", op.ID), Cause: err}
			}
			f.fail(err)
			return
		}
	default:
		f.fail(newError("missing_result", "trainer op %s is done without a result; this is a server bug", op.ID))
		return
	}
	if op.Type == generated.TrainerOpTypeOptimStep {
		// Keep t.Step current without a Refresh.
		var r struct{ Step int }
		if json.Unmarshal(raw, &r) == nil {
			t.mu.Lock()
			t.Step = max(t.Step, r.Step)
			t.mu.Unlock()
		}
	}
	f.resolve(raw)
}

const (
	longPollS = 30.0
	// closePoll is how often Close re-reads the trainer while the server finishes and saves it.
	closePoll = time.Second
	// maxPollFailures failed long-polls in a row (each already retried) fail the futures: about 3 minutes.
	maxPollFailures = 20
	// lanePollS is the ops/wait long-poll while snapshot samples are outstanding: short, because
	// it covers only the ops known when it starts. waitIDsMax is what one ops/wait takes.
	lanePollS  = 2.0
	waitIDsMax = 1024
	// sampleDeadlineS is a snapshot sample's default server deadline.
	sampleDeadlineS = 900
)

// poll resolves every outstanding future with one long-poll at a time, until none is left.
func (t *Trainer) poll() {
	ctx := context.Background()
	backoff, failures := 500*time.Millisecond, 0
	for {
		t.mu.Lock()
		if len(t.outstanding) == 0 && len(t.lane) == 0 {
			t.polling = false
			t.mu.Unlock()
			return
		}
		lowest := math.MaxInt
		for seq := range t.outstanding {
			lowest = min(lowest, seq)
		}
		laneWork := len(t.lane) > 0
		t.mu.Unlock()

		var err error
		if laneWork {
			err = t.waitOps(ctx)
		} else {
			err = t.pollOnce(ctx, lowest)
		}
		if err == nil {
			backoff, failures = 500*time.Millisecond, 0
			continue
		}
		failures++
		if !isTransient(err) || failures >= maxPollFailures {
			t.mu.Lock()
			pending := t.outstanding
			lane := t.lane
			t.outstanding, t.lane = map[int]settler{}, map[string]settler{}
			t.polling = false
			t.mu.Unlock()
			for _, f := range pending {
				f.fail(err)
			}
			for _, f := range lane {
				f.fail(err)
			}
			return
		}
		_ = t.c.sleep(ctx, backoff)
		backoff = min(2*backoff, 10*time.Second)
	}
}

// waitOps is one ops/wait over every outstanding op of both lanes: it answers as soon as one finished.
func (t *Trainer) waitOps(ctx context.Context) error {
	t.mu.Lock()
	ids := make([]string, 0, len(t.outstanding)+len(t.lane))
	for _, f := range t.outstanding {
		if op := f.Op(); op != nil {
			ids = append(ids, op.ID)
		}
	}
	for id := range t.lane {
		ids = append(ids, id)
	}
	t.mu.Unlock()
	if len(ids) == 0 {
		return nil
	}
	if len(ids) > waitIDsMax {
		ids = ids[:waitIDsMax]
	}
	page, err := t.c.API.WaitTrainerOps(ctx, t.ID, &generated.WaitTrainerOpsRequest{IDs: ids, WaitS: ptr(lanePollS)})
	if err != nil {
		return err
	}
	for i := range page.Data {
		op := &page.Data[i]
		if !finished(op) {
			continue
		}
		var f settler
		t.mu.Lock()
		if op.Seq == nil {
			f = t.lane[op.ID]
			delete(t.lane, op.ID)
		} else {
			f = t.outstanding[*op.Seq]
			delete(t.outstanding, *op.Seq)
		}
		t.mu.Unlock()
		if f != nil {
			t.settle(f, op)
		}
	}
	return nil
}

func (t *Trainer) take(seq int) settler {
	t.mu.Lock()
	defer t.mu.Unlock()
	f := t.outstanding[seq]
	delete(t.outstanding, seq)
	return f
}

func (t *Trainer) pollOnce(ctx context.Context, lowest int) error {
	if done, err := t.pollAwaited(ctx, lowest); done || err != nil {
		return err
	}
	page, err := t.c.API.ListTrainerOps(ctx, t.ID, &generated.ListTrainerOpsParams{AfterSeq: ptr(lowest - 1), Wait: ptr(longPollS), Limit: ptr(200)})
	if err != nil {
		return err
	}
	for i := range page.Data {
		op := &page.Data[i]
		if !finished(op) {
			continue
		}
		if op.Seq == nil {
			continue
		}
		if f := t.take(*op.Seq); f != nil {
			t.settle(f, op)
		}
	}
	if len(page.Data) == 0 {
		// A long-poll that answered empty at once (a proxy, an old server) must not spin.
		return t.c.sleep(ctx, 250*time.Millisecond)
	}
	t.mu.Lock()
	f := t.outstanding[lowest]
	t.mu.Unlock()
	if f == nil {
		return nil
	}
	// Finished ops after a still-running one (an abort fails the queued ones first): the
	// listing would answer at once from now on, so wait on the lowest op itself.
	known := f.Op()
	if known == nil {
		return t.c.sleep(ctx, time.Second)
	}
	op, err := t.c.API.GetTrainerOp(ctx, t.ID, known.ID, &generated.GetTrainerOpParams{Wait: ptr(longPollS)})
	if err != nil {
		return err
	}
	if finished(op) && t.take(lowest) != nil {
		t.settle(f, op)
	}
	return nil
}

// pollAwaited waits on the lowest awaited op when an earlier one is still outstanding: its own
// long-poll, then one listing (no wait) settles every op before it (they run in seq order).
// Waiting on the listing instead would cost one request per op that finishes first. It reports
// false when there is no such op.
func (t *Trainer) pollAwaited(ctx context.Context, lowest int) (bool, error) {
	t.mu.Lock()
	target, f := math.MaxInt, settler(nil)
	for seq, s := range t.outstanding {
		if s.awaited() && seq < target {
			target, f = seq, s
		}
	}
	t.mu.Unlock()
	if f == nil || target == lowest || f.Op() == nil {
		return false, nil
	}
	op, err := t.c.API.GetTrainerOp(ctx, t.ID, f.Op().ID, &generated.GetTrainerOpParams{Wait: ptr(longPollS)})
	if err != nil || !finished(op) {
		return true, err
	}
	page, err := t.c.API.ListTrainerOps(ctx, t.ID, &generated.ListTrainerOpsParams{AfterSeq: ptr(lowest - 1), Limit: ptr(200)})
	if err != nil {
		return true, err
	}
	for _, done := range append(page.Data, *op) {
		if finished(&done) {
			if done.Seq == nil {
				continue
			}
			if s := t.take(*done.Seq); s != nil {
				t.settle(s, &done)
			}
		}
	}
	return true, nil
}

// ---------------------------------------------------------------- service

// TrainerParams describe a new trainer. Zero values are left to the server's defaults.
type TrainerParams struct {
	Project string
	// Model is a catalog id ("qwen/qwen3-8b"), or a peft_lora artifact ("name@version",
	// Artifact.Ref()) to keep training with a fresh optimizer.
	Model string
	// Mode is "train" (default) or "sample" (sample-only session with no optimizer/grad buffers).
	Mode TrainerMode
	// MaxCostUSD is a hard cap (required): an op that could pass it is refused before it runs.
	MaxCostUSD float64
	// Adapter is a LoRA (the server's default: rank 32, alpha 32); MergeOnExport is a recipe option.
	Adapter *LoRA
	// IdleTimeoutS parks the trainer after this long with no op (default 300; 30 to 900).
	IdleTimeoutS int
	// AutosaveEvery saves the state every N optimizer steps.
	AutosaveEvery int
	// MaxSnapshots caps concurrent pending or live snapshots (1 to 8; default 4).
	MaxSnapshots int
	// SnapshotTTLS releases an idle snapshot after this many seconds without a sample (30 to 86400; default 600).
	SnapshotTTLS int
	// CheckpointTTLS sets the TTL in seconds (300 to 7776000) for automatic autosave and park checkpoints.
	CheckpointTTLS int
	// TotalSteps optionally sets a target optimizer step count for console/TUI progress indicators.
	TotalSteps int
	Name       string
	// IdempotencyKey makes a retried Create (even from another process) return the same trainer.
	IdempotencyKey string
}

func (p TrainerParams) wire(withAdapter bool) (*generated.CreateTrainerRequest, error) {
	if p.MaxCostUSD <= 0 {
		return nil, newError("invalid_request", "TrainerParams.MaxCostUSD is required")
	}
	req := &generated.CreateTrainerRequest{MaxCostUSD: p.MaxCostUSD, IdleTimeoutS: optInt(p.IdleTimeoutS),
		AutosaveEvery: optInt(p.AutosaveEvery), MaxSnapshots: optInt(p.MaxSnapshots),
		SnapshotTTLS: optInt(p.SnapshotTTLS), CheckpointTTLS: optInt(p.CheckpointTTLS), TotalSteps: optInt(p.TotalSteps), Name: optString(p.Name), Project: optString(p.Project)}
	if p.Mode != "" {
		if p.Mode != TrainerModeTrain && p.Mode != TrainerModeSample {
			return nil, newError("invalid_request", "TrainerParams.Mode must be %q or %q, got %q", TrainerModeTrain, TrainerModeSample, p.Mode)
		}
		m := p.Mode
		req.Mode = &m
	}
	if p.Adapter != nil {
		if !withAdapter {
			return nil, newError("invalid_request", "a resumed trainer keeps its checkpoint's adapter; Adapter is refused")
		}
		if p.Adapter.MergeOnExport {
			return nil, newError("invalid_request", "LoRA.MergeOnExport is a recipe option; a trainer exports its adapter")
		}
		adapter := &generated.TrainerAdapter{Kind: ptr(generated.TrainerAdapterKind("lora")), Rank: optInt(p.Adapter.Rank), Alpha: optInt(p.Adapter.Alpha)}
		if p.Adapter.TrainMultimodalProjector {
			adapter.TrainMultimodalProjector = ptr(true)
		}
		req.Adapter = adapter
	}
	return req, nil
}

// SamplerParams configures a decoupled sample-only client (mode "sample").
// Set exactly one of Model or Checkpoint.
type SamplerParams struct {
	Project        string
	Model          string
	Checkpoint     string
	MaxCostUSD     float64
	IdleTimeoutS   int
	MaxSnapshots   int
	SnapshotTTLS   int
	Name           string
	IdempotencyKey string
}

// SamplingClient wraps a mode="sample" Trainer and exposes sampling, forward log-probs,
// chat rendering, snapshots, and Close (pair with defer sampler.Close(ctx)).
type SamplingClient struct {
	Trainer *Trainer
}

// Refresh reloads the underlying sample-only trainer from the server.
func (s *SamplingClient) Refresh(ctx context.Context) error { return s.Trainer.Refresh(ctx) }

// Sample samples completions from the loaded weights.
func (s *SamplingClient) Sample(ctx context.Context, prompts []Prompt, o SampleOptions) *OpFuture[SampleResult] {
	return s.Trainer.Sample(ctx, prompts, o)
}

// SampleStream streams token-by-token deltas from the loaded (or hot-swapped) weights.
func (s *SamplingClient) SampleStream(ctx context.Context, prompts []Prompt, o SampleOptions) *SampleStream {
	return s.Trainer.SampleStream(ctx, prompts, o)
}

// Forward scores per-token log-probs without allocating gradients.
func (s *SamplingClient) Forward(ctx context.Context, data []Datum, weights string, opts ...OpOptions) *OpFuture[ForwardResult] {
	return s.Trainer.Forward(ctx, data, weights, opts...)
}

// Render renders chats with the base model's chat template.
func (s *SamplingClient) Render(ctx context.Context, data []Datum) *OpFuture[TrainerRenderResult] {
	return s.Trainer.Render(ctx, data)
}

// Snapshot freezes a snapshot for concurrent sample-lane rollouts.
func (s *SamplingClient) Snapshot(ctx context.Context) *Snapshot {
	return s.Trainer.Snapshot(ctx)
}

// Snapshots lists pending and live snapshots.
func (s *SamplingClient) Snapshots(ctx context.Context) ([]SnapshotInfo, error) {
	return s.Trainer.Snapshots(ctx)
}

// Endpoint mints a scoped server-side OpenAI + Anthropic sampling endpoint for this sampler.
func (s *SamplingClient) Endpoint(ctx context.Context, opts ...EndpointOptions) (*TrainerEndpoint, error) {
	return s.Trainer.Endpoint(ctx, opts...)
}

// Trajectories fetches recorded token-aligned trajectories captured on this sampler's endpoint.
func (s *SamplingClient) Trajectories(ctx context.Context, sessionID string) ([]DecodedSessionTrajectory, error) {
	return s.Trainer.Trajectories(ctx, sessionID)
}

// ClearSessions clears recorded endpoint session trajectories on this sampler.
func (s *SamplingClient) ClearSessions(ctx context.Context, sessionID string) (int, error) {
	return s.Trainer.ClearSessions(ctx, sessionID)
}

// Close closes the sample-only trainer and releases its GPU.
func (s *SamplingClient) Close(ctx context.Context, abort bool) error {
	return s.Trainer.Close(ctx, abort)
}

// TrainersService starts and reads trainers.
type TrainersService struct{ c *Client }

// Create starts a trainer (queued until a GPU worker loads it; ops can be sent at once).
func (s *TrainersService) Create(ctx context.Context, p TrainerParams) (*Trainer, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	if p.Model == "" {
		return nil, newError("invalid_request", "TrainerParams.Model is required")
	}
	req, err := p.wire(true)
	if err != nil {
		return nil, err
	}
	if strings.Contains(p.Model, "@") {
		req.FromArtifact = &p.Model
	} else {
		req.Model = &p.Model
	}
	t, err := api.CreateTrainer(ctx, req, idempotency(p.IdempotencyKey)...)
	if err != nil {
		return nil, err
	}
	return s.c.trainer(t), nil
}

// Resume starts a new trainer from a saved state (SaveState, an autosave, or a lost trainer's
// checkpoint): weights, AdamW state, pending gradients and step. p.Model and p.Adapter must be empty.
func (s *TrainersService) Resume(ctx context.Context, checkpoint string, p TrainerParams) (*Trainer, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	if p.Model != "" {
		return nil, newError("invalid_request", "Resume takes its model from the checkpoint; leave TrainerParams.Model empty")
	}
	req, err := p.wire(false)
	if err != nil {
		return nil, err
	}
	req.FromCheckpoint = &checkpoint
	t, err := api.CreateTrainer(ctx, req, idempotency(p.IdempotencyKey)...)
	if err != nil {
		return nil, err
	}
	return s.c.trainer(t), nil
}

// OpenSampler starts a decoupled sample-only client (mode "sample") on a model, artifact or checkpoint.
func (s *TrainersService) OpenSampler(ctx context.Context, p SamplerParams) (*SamplingClient, error) {
	if (p.Model == "") == (p.Checkpoint == "") {
		return nil, newError("invalid_request", "SamplerParams needs exactly one of Model or Checkpoint")
	}
	tp := TrainerParams{
		Mode:           TrainerModeSample,
		Project:        p.Project,
		MaxCostUSD:     p.MaxCostUSD,
		IdleTimeoutS:   p.IdleTimeoutS,
		MaxSnapshots:   p.MaxSnapshots,
		SnapshotTTLS:   p.SnapshotTTLS,
		Name:           p.Name,
		IdempotencyKey: p.IdempotencyKey,
	}
	var (
		t   *Trainer
		err error
	)
	if p.Checkpoint != "" {
		t, err = s.Resume(ctx, p.Checkpoint, tp)
	} else {
		tp.Model = p.Model
		t, err = s.Create(ctx, tp)
	}
	if err != nil {
		return nil, err
	}
	return &SamplingClient{Trainer: t}, nil
}

// Get fetches a trainer.
func (s *TrainersService) Get(ctx context.Context, id string) (*Trainer, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	t, err := api.GetTrainer(ctx, id)
	if err != nil {
		return nil, err
	}
	return s.c.trainer(t), nil
}

// TrainerListOptions filter Trainers.List.
type TrainerListOptions struct {
	// Search keeps trainers whose name contains it (any case) or whose id is exactly it.
	Search string
	// Limit is the page size (default 50, at most 200).
	Limit int
}

// List iterates over trainers, newest first.
func (s *TrainersService) List(ctx context.Context, o TrainerListOptions) iter.Seq2[*Trainer, error] {
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*Trainer, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListTrainers(ctx, &generated.ListTrainersParams{Cursor: cursor, Q: optString(o.Search), Limit: optInt(o.Limit)})
		if err != nil {
			return nil, nil, err
		}
		out := make([]*Trainer, len(page.Data))
		for i := range page.Data {
			out[i] = s.c.trainer(&page.Data[i])
		}
		return out, page.NextCursor, nil
	})
}

// Close closes a trainer by id (see Trainer.Close).
func (s *TrainersService) Close(ctx context.Context, id string, abort bool) (*Trainer, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	t, err := api.CloseTrainer(ctx, id, &generated.CloseTrainerRequest{Abort: &abort})
	if err != nil {
		return nil, err
	}
	return s.c.trainer(t), nil
}
