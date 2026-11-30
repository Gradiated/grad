package grad_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

type trainerFixture struct {
	Trainer  map[string]any `json:"trainer"`
	Requests []struct {
		Case           string            `json:"case"`
		Method         string            `json:"method"`
		Path           string            `json:"path"`
		IdempotencyKey *string           `json:"idempotency_key"`
		Body           any               `json:"body"`
		Query          map[string]string `json:"query"`
	} `json:"requests"`
	Session []struct {
		Case string `json:"case"`
		Path string `json:"path"`
		Body any    `json:"body"`
	} `json:"session"`
	Ops    map[string]map[string]any `json:"ops"`
	Expect map[string]any            `json:"expect"`
}

func loadTrainerFixture(t *testing.T) trainerFixture {
	t.Helper()
	var f trainerFixture
	if err := json.Unmarshal(wire(t, "trainer-parity.json"), &f); err != nil {
		t.Fatal(err)
	}
	return f
}

// fakeTrainer is a trainer on a fake server: op POSTs check seq like grad-server (same seq and
// body: 200 with the kept op; any other: 409 seq_conflict), ops finish when finish says so
// (default: at once), and the after_seq listing returns the finished ones.
type fakeTrainer struct {
	fx       trainerFixture
	base     string
	mu       sync.Mutex
	nextSeq  int
	ops      []map[string]any
	bodies   map[int]string
	inject   []route
	inFlight int
	maxIn    int
	finish   func(seq int) bool
	f        *fake
}

func newFakeTrainer(t *testing.T) *fakeTrainer {
	fx := loadTrainerFixture(t)
	ft := &fakeTrainer{fx: fx, nextSeq: 1, bodies: map[int]string{}, finish: func(int) bool { return true }}
	ft.base = "/v1/trainers/" + fx.Trainer["id"].(string)
	routes := map[string]route{
		"POST /v1/trainers": jsonValue(202, fx.Trainer),
		"GET " + ft.base:    ft.get,
		"POST " + ft.base + "/close": func(w http.ResponseWriter, r *http.Request, body []byte) {
			out := map[string]any{}
			for k, v := range fx.Trainer {
				out[k] = v
			}
			out["status"] = "closed"
			jsonValue(200, out)(w, r, body)
		},
		"GET " + ft.base + "/ops":   ft.list,
		"GET " + ft.base + "/ops/*": ft.getOp,
	}
	for _, typ := range []string{"forward_backward", "forward", "optim_step", "sample", "save_state", "export", "render"} {
		typ := typ
		routes["POST "+ft.base+"/"+typ] = func(w http.ResponseWriter, r *http.Request, body []byte) { ft.post(typ, w, r, body) }
	}
	ft.f = newFake(t, routes)
	return ft
}

func (ft *fakeTrainer) client(t *testing.T, opts ...grad.Option) *grad.Client {
	// Real (1 ms) sleeps: the fake answers long-polls at once.
	c, _ := ft.f.client(append([]grad.Option{grad.WithSleep(func(ctx context.Context, _ time.Duration) error {
		time.Sleep(time.Millisecond)
		return ctx.Err()
	})}, opts...)...)
	return c
}

func (ft *fakeTrainer) settled(op map[string]any) bool {
	if op["status"] == "queued" && ft.finish(int(op["seq"].(float64))) {
		op["status"] = "done"
	}
	return op["status"] == "done" || op["status"] == "failed"
}

func (ft *fakeTrainer) wireOp(op map[string]any) map[string]any {
	out := map[string]any{}
	for k, v := range op {
		if k == "result" && op["status"] != "done" {
			continue
		}
		out[k] = v
	}
	return out
}

func (ft *fakeTrainer) get(w http.ResponseWriter, r *http.Request, body []byte) {
	ft.mu.Lock()
	out := map[string]any{}
	for k, v := range ft.fx.Trainer {
		out[k] = v
	}
	out["next_seq"] = ft.nextSeq
	ft.mu.Unlock()
	jsonValue(200, out)(w, r, body)
}

func (ft *fakeTrainer) list(w http.ResponseWriter, r *http.Request, body []byte) {
	after, _ := strconv.Atoi(r.URL.Query().Get("after_seq"))
	ft.mu.Lock()
	data := []any{}
	for _, op := range ft.ops {
		if int(op["seq"].(float64)) > after && ft.settled(op) {
			data = append(data, ft.wireOp(op))
		}
	}
	ft.mu.Unlock()
	jsonValue(200, map[string]any{"data": data, "next_cursor": nil})(w, r, body)
}

func (ft *fakeTrainer) getOp(w http.ResponseWriter, r *http.Request, body []byte) {
	id := r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:]
	ft.mu.Lock()
	defer ft.mu.Unlock()
	for _, op := range ft.ops {
		if op["id"] == id {
			ft.settled(op)
			jsonValue(200, ft.wireOp(op))(w, r, body)
			return
		}
	}
	problem(404, "not_found")(w, r, body)
}

func (ft *fakeTrainer) post(typ string, w http.ResponseWriter, r *http.Request, body []byte) {
	ft.mu.Lock()
	ft.inFlight++
	ft.maxIn = max(ft.maxIn, ft.inFlight)
	ft.mu.Unlock()
	time.Sleep(time.Millisecond)
	ft.mu.Lock()
	defer ft.mu.Unlock()
	ft.inFlight--
	if len(ft.inject) > 0 {
		next := ft.inject[0]
		ft.inject = ft.inject[1:]
		next(w, r, body)
		return
	}
	var req struct{ Seq int }
	_ = json.Unmarshal(body, &req)
	if kept, ok := ft.bodies[req.Seq]; ok && kept == string(body) {
		jsonValue(200, ft.wireOp(ft.ops[req.Seq-1]))(w, r, body)
		return
	}
	if req.Seq != ft.nextSeq {
		problem(409, "seq_conflict")(w, r, body)
		return
	}
	ft.nextSeq++
	op := map[string]any{}
	for k, v := range ft.fx.Ops[typ] {
		op[k] = v
	}
	op["id"] = fmt.Sprintf("op_%024d", req.Seq)
	op["seq"], op["type"], op["status"], op["result_url"] = float64(req.Seq), typ, "queued", nil
	ft.ops = append(ft.ops, op)
	ft.bodies[req.Seq] = string(body)
	jsonValue(202, ft.wireOp(op))(w, r, body)
}

func (ft *fakeTrainer) postSeqs() []int {
	var out []int
	for _, r := range ft.f.requests() {
		if r.Method == "POST" && strings.HasPrefix(r.Path, ft.base+"/") && !strings.HasSuffix(r.Path, "/close") {
			var req struct{ Seq int }
			_ = json.Unmarshal(r.Body, &req)
			out = append(out, req.Seq)
		}
	}
	return out
}

func createTrainer(t *testing.T, c *grad.Client) *grad.Trainer {
	t.Helper()
	tr, err := c.Trainers.Create(context.Background(), grad.TrainerParams{Model: "test/tiny-qwen3", MaxCostUSD: 5})
	if err != nil {
		t.Fatal(err)
	}
	return tr
}

func TestTensorsRoundTrip(t *testing.T) {
	ints := []int32{0, 1, -1, 151645, 2147483647, -2147483648}
	got, err := grad.DecodeInt32(grad.Int32Tensor(ints))
	if err != nil || fmt.Sprint(got) != fmt.Sprint(ints) {
		t.Fatalf("int32 round trip: %v %v", got, err)
	}
	floats := []float32{0, 1, 0.5, -2.25}
	gotF, err := grad.DecodeFloat32(grad.Float32Tensor(floats))
	if err != nil || fmt.Sprint(gotF) != fmt.Sprint(floats) {
		t.Fatalf("float32 round trip: %v %v", gotF, err)
	}
	if b := grad.Int32Tensor([]int32{1}).B64; b != "AQAAAA==" {
		t.Fatalf("int32 1 is %s, want little-endian AQAAAA==", b)
	}
	if b := grad.Float32Tensor([]float32{1}).B64; b != "AACAPw==" {
		t.Fatalf("float32 1 is %s, want AACAPw==", b)
	}
	if _, err := grad.DecodeInt32(grad.Float32Tensor(floats)); err == nil {
		t.Fatal("decoding a float32 tensor as int32 should fail")
	}
	d := grad.DatumFromSample([]int32{5, 6}, grad.Sample{Tokens: []int32{7, 8, 9}})
	if fmt.Sprint(d.Tokens, d.Weights) != "[5 6 7 8 9] [0 0 1 1 1]" {
		t.Fatalf("DatumFromSample: %v %v", d.Tokens, d.Weights)
	}
}

func TestTrainerSeqOrderAndFutures(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	fb := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{5, 6, 7}, Weights: []float32{0, 1, 1}}}, nil)
	step := tr.OptimStep(ctx, grad.AdamW{LR: 1e-4})
	fwd := tr.Forward(ctx, []grad.Datum{{Tokens: []int32{5, 6, 7}}}, "initial")
	smp := tr.Sample(ctx, []grad.Prompt{{Tokens: []int32{5, 6}}}, grad.SampleOptions{MaxTokens: 4})
	save := tr.SaveState(ctx, "")
	exp := tr.Export(ctx, "x")
	ren := tr.Render(ctx, []grad.Datum{{Messages: []grad.Message{{Role: "user", Content: "hi"}}}})

	loss, err := fb.Result(ctx)
	if err != nil || loss.Loss != 1.25 || loss.LossSum != 1.875 || loss.Metrics.TrainedTokens != 3 {
		t.Fatalf("forward_backward: %+v %v", loss, err)
	}
	if s, err := step.Result(ctx); err != nil || s.Step != 1 || *s.GradNorm != 0.75 {
		t.Fatalf("optim_step: %+v %v", s, err)
	}
	if f, err := fwd.Result(ctx); err != nil || fmt.Sprint(f.Logprobs) != "[[0 -1.5 -0.25]]" || f.Loss != nil {
		t.Fatalf("forward: %+v %v", f, err)
	}
	s, err := smp.Result(ctx)
	if err != nil || fmt.Sprint(s.Results[0].PromptTokens, s.Results[0].Samples[0].Tokens) != "[5 6] [7 8 9]" || s.Results[0].Samples[0].FinishReason != "length" {
		t.Fatalf("sample: %+v %v", s, err)
	}
	if c, err := save.Result(ctx); err != nil || c.Checkpoint.ID != "ckpt_0123456789abcdef01234567" {
		t.Fatalf("save_state: %+v %v", c, err)
	}
	if a, err := exp.Result(ctx); err != nil || a.Artifact.Name != "my-lora" {
		t.Fatalf("export: %+v %v", a, err)
	}
	if r, err := ren.Result(ctx); err != nil || fmt.Sprint(r.Data[0].Weights) != "[0 0 1 1]" {
		t.Fatalf("render: %+v %v", r, err)
	}
	if !fb.Done() || fb.Op() == nil || fb.Op().Seq == nil || *fb.Op().Seq != 1 {
		t.Fatalf("future state: done %v op %+v", fb.Done(), fb.Op())
	}
	if got := fmt.Sprint(ft.postSeqs()); got != "[1 2 3 4 5 6 7]" {
		t.Fatalf("POST seqs %s", got)
	}
	if ft.maxIn != 1 {
		t.Fatalf("%d op POSTs in flight at once, want 1", ft.maxIn)
	}
	for _, r := range ft.f.requests() {
		if r.Method == "GET" && strings.HasPrefix(r.Path, ft.base+"/ops/") {
			t.Fatalf("a per-op GET %s; the listing resolves in-order ops", r.Path)
		}
		if r.Method == "GET" && r.Path == ft.base+"/ops" {
			q, _ := url.ParseQuery(r.Query)
			if q.Get("wait") != "30" || q.Get("limit") != "200" || q.Get("after_seq") == "" {
				t.Fatalf("long-poll query %s", r.Query)
			}
		}
	}
}

func TestTrainerRetriesWithTheSameSeqAndBody(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	ft.inject = []route{problem(503, "unavailable")}
	fb := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	step := tr.OptimStep(ctx, grad.AdamW{LR: 1e-4})
	if _, err := step.Result(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := fb.Result(ctx); err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(ft.postSeqs()); got != "[1 1 2]" {
		t.Fatalf("POST seqs %s", got)
	}
	var keys []string
	for _, r := range ft.f.requests() {
		if r.Path == ft.base+"/forward_backward" {
			keys = append(keys, r.Header.Get("Idempotency-Key"))
		}
	}
	if len(keys) != 2 || keys[0] != keys[1] || keys[0] == "" {
		t.Fatalf("Idempotency-Keys %v", keys)
	}
}

func TestTrainerRefusedPostFreesItsSeq(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	ft.inject = []route{problem(409, "budget_exceeded")}
	bad := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	good := tr.OptimStep(ctx, grad.AdamW{LR: 1e-4})
	_, err := bad.Result(ctx)
	var conflict *grad.ConflictError
	if !errors.As(err, &conflict) || conflict.Code != "budget_exceeded" {
		t.Fatalf("want ConflictError budget_exceeded, got %v", err)
	}
	if _, err := good.Result(ctx); err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(ft.postSeqs()); got != "[1 1]" {
		t.Fatalf("POST seqs %s", got)
	}
}

func TestTrainerLostAnswerReadsNextSeq(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t, grad.WithMaxRetries(0)))
	// The op is created but its answer is lost; next_seq (2) says it exists.
	lost := func(w http.ResponseWriter, r *http.Request, body []byte) {
		ft.inject = nil
		ft.mu.Unlock()
		ft.post("forward_backward", httptestRecorder{}, r, body)
		ft.mu.Lock()
		problem(502, "bad_gateway")(w, r, body)
	}
	ft.inject = []route{lost}
	created := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	next := tr.OptimStep(ctx, grad.AdamW{LR: 1e-4})
	if r, err := created.Result(ctx); err != nil || r.Loss != 1.25 {
		t.Fatalf("created op: %+v %v", r, err)
	}
	if _, err := next.Result(ctx); err != nil {
		t.Fatal(err)
	}
	if len(ft.ops) != 2 {
		t.Fatalf("%d ops on the server, want 2", len(ft.ops))
	}
}

// httptestRecorder discards a response (the lost answer).
type httptestRecorder struct{}

func (httptestRecorder) Header() http.Header         { return http.Header{} }
func (httptestRecorder) Write(b []byte) (int, error) { return len(b), nil }
func (httptestRecorder) WriteHeader(int)             {}

func TestTrainerSeqConflictIsTheFuturesError(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	ft.nextSeq = 4
	_, err := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil).Result(ctx)
	var conflict *grad.ConflictError
	if !errors.As(err, &conflict) || conflict.Code != "seq_conflict" {
		t.Fatalf("want seq_conflict, got %v", err)
	}
}

func TestTrainerFailedOpAndOutOfOrderFinishes(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	// Op 1 finishes only once the client waits on it by id (the listing returns op 2 first).
	waited := false
	ft.finish = func(seq int) bool { return seq != 1 || waited }
	ft.f.routes["GET "+ft.base+"/ops/*"] = func(w http.ResponseWriter, r *http.Request, body []byte) {
		ft.mu.Lock()
		waited = true
		ft.ops[0]["status"], ft.ops[0]["error"] = "failed", ft.fx.Ops["failed"]["error"]
		ft.mu.Unlock()
		ft.getOp(w, r, body)
	}
	tr := createTrainer(t, ft.client(t))
	a := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	b := tr.OptimStep(ctx, grad.AdamW{LR: 1e-4})
	if _, err := b.Result(ctx); err != nil {
		t.Fatal(err)
	}
	_, err := a.Result(ctx)
	var opErr *grad.TrainerOpError
	if !errors.As(err, &opErr) || opErr.Code != "trainer_lost" || opErr.Details["checkpoint_id"] != "ckpt_0123456789abcdef01234567" || opErr.Op.Seq == nil || *opErr.Op.Seq != 1 {
		t.Fatalf("want TrainerOpError trainer_lost, got %v", err)
	}
	var gerr *grad.GradError
	if !errors.As(err, &gerr) {
		t.Fatal("TrainerOpError must unwrap to *GradError")
	}
}

func TestTrainerResultURLWithoutAPIKey(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	fx := ft.fx
	op := map[string]any{}
	for k, v := range fx.Ops["forward"] {
		if k != "result" {
			op[k] = v
		}
	}
	op["seq"], op["result_url"] = 1, ft.f.srv.URL+"/bucket/ops/1.json?X-Amz-Signature=abc"
	var opMu sync.Mutex
	ft.f.routes["POST "+ft.base+"/forward"] = func(w http.ResponseWriter, r *http.Request, body []byte) {
		opMu.Lock()
		defer opMu.Unlock()
		jsonValue(202, op)(w, r, body)
	}
	ft.f.routes["GET /bucket/ops/1.json"] = jsonValue(200, fx.Ops["forward"]["result"])
	ft.f.routes["GET /bucket/gone.json"] = problem(404, "NoSuchKey")
	tr := createTrainer(t, ft.client(t))
	out, err := tr.Forward(ctx, []grad.Datum{{Tokens: []int32{1, 2, 3}}}, "").Result(ctx)
	if err != nil || fmt.Sprint(out.Logprobs) != "[[0 -1.5 -0.25]]" {
		t.Fatalf("result_url: %+v %v", out, err)
	}
	if got := ft.f.last("GET", "/bucket/ops/1.json").Header.Get("Authorization"); got != "" {
		t.Fatalf("the presigned GET sent Authorization %q", got)
	}
	opMu.Lock()
	op["result_url"] = "/bucket/gone.json"
	opMu.Unlock()
	_, err = tr.Forward(ctx, []grad.Datum{{Tokens: []int32{1, 2, 3}}}, "").Result(ctx)
	var gerr *grad.GradError
	if !errors.As(err, &gerr) || gerr.Code != "result_expired" {
		t.Fatalf("want result_expired, got %v", err)
	}
}

func TestTrainerResultURLOctetStreamAndMissingContentType(t *testing.T) {
	ctx := context.Background()
	for _, ct := range []string{"application/octet-stream", ""} {
		ft := newFakeTrainer(t)
		fx := ft.fx
		op := map[string]any{}
		for k, v := range fx.Ops["forward"] {
			if k != "result" {
				op[k] = v
			}
		}
		op["seq"], op["result_url"] = 1, ft.f.srv.URL+"/bucket/ops/octet.json?X-Amz-Signature=abc"
		ft.f.routes["POST "+ft.base+"/forward"] = jsonValue(202, op)
		payload, err := json.Marshal(fx.Ops["forward"]["result"])
		if err != nil {
			t.Fatal(err)
		}
		ft.f.routes["GET /bucket/ops/octet.json"] = func(w http.ResponseWriter, r *http.Request, _ []byte) {
			if ct != "" {
				w.Header().Set("Content-Type", ct)
			} else {
				// Prevent net/http from sniffing a Content-Type header.
				w.Header()["Content-Type"] = nil
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(payload)
		}
		tr := createTrainer(t, ft.client(t))
		out, err := tr.Forward(ctx, []grad.Datum{{Tokens: []int32{1, 2, 3}}}, "").Result(ctx)
		if err != nil || fmt.Sprint(out.Logprobs) != "[[0 -1.5 -0.25]]" {
			t.Fatalf("content-type %q: result_url decode failed: %+v %v", ct, out, err)
		}
	}
}

func TestTrainerPollErrorFailsOutstandingFutures(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	ft.finish = func(int) bool { return false }
	ft.f.routes["GET "+ft.base+"/ops"] = problem(404, "not_found")
	delete(ft.f.routes, "GET "+ft.base+"/ops/*")
	tr := createTrainer(t, ft.client(t))
	a := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	b := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	for _, f := range []*grad.OpFuture[grad.ForwardBackwardResult]{a, b} {
		if _, err := f.Result(ctx); !grad.IsNotFound(err) {
			t.Fatalf("want not_found, got %v", err)
		}
	}
}

func TestTrainerArgumentErrorsAndClose(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	c := ft.client(t)
	tr := createTrainer(t, c)
	if _, err := tr.OptimStep(ctx, grad.AdamW{}).Result(ctx); err == nil || !strings.Contains(err.Error(), "LR") {
		t.Fatalf("AdamW without LR: %v", err)
	}
	if _, err := tr.Sample(ctx, []grad.Prompt{{Tokens: []int32{1}}}, grad.SampleOptions{}).Result(ctx); err == nil {
		t.Fatal("Sample without MaxTokens should fail")
	}
	if _, err := c.Trainers.Create(ctx, grad.TrainerParams{Model: "m", MaxCostUSD: 1, Adapter: &grad.LoRA{MergeOnExport: true}}); err == nil {
		t.Fatal("MergeOnExport should be refused")
	}
	if _, err := (grad.SFTRecipe{Common: grad.Common{Optimizer: &grad.AdamW{Eps: 1e-6}}}).RecipeSpec(); err == nil {
		t.Fatal("a recipe should refuse AdamW.Eps")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := tr.ForwardBackward(cancelled, []grad.Datum{{Tokens: []int32{1}}}, nil).Result(ctx); err == nil {
		t.Fatal("an op whose ctx ended before its turn should fail")
	}
	tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	tr.OptimStep(ctx, grad.AdamW{LR: 1e-4})
	if err := tr.Close(ctx, true); err != nil {
		t.Fatal(err)
	}
	var paths []string
	for _, r := range ft.f.requests() {
		if r.Method == "POST" {
			paths = append(paths, r.Path[strings.LastIndex(r.Path, "/")+1:])
		}
	}
	if got := strings.Join(paths, ","); got != "trainers,forward_backward,optim_step,close" {
		t.Fatalf("POSTs %s: close must come after the ops already called", got)
	}
	if body := string(ft.f.last("POST", ft.base+"/close").Body); body != `{"abort":true}` {
		t.Fatalf("close body %s", body)
	}
	if tr.Status != "closed" {
		t.Fatalf("status %s", tr.Status)
	}
}

func TestTrainerSeqConflictResyncsTheNextOp(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	ft.nextSeq = 4 // another sender (or a POST whose caller gave up after it landed) took 1..3
	if _, err := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil).Result(ctx); err == nil {
		t.Fatal("want seq_conflict")
	}
	if _, err := tr.OptimStep(ctx, grad.AdamW{LR: 1e-4}).Result(ctx); err != nil {
		t.Fatalf("the op after a seq_conflict: %v", err)
	}
	if got := fmt.Sprint(ft.postSeqs()); got != "[1 4]" {
		t.Fatalf("POST seqs %s, want [1 4]", got)
	}
}

func TestTrainerLostAnswerAtAnotherSendersSeqFails(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t, grad.WithMaxRetries(0)))
	// Another sender's op lands at seq 1 and this POST's answer is lost.
	other := func(w http.ResponseWriter, r *http.Request, body []byte) {
		ft.inject = nil
		ft.mu.Unlock()
		ft.post("forward_backward", httptestRecorder{}, r, []byte(`{"seq":1,"data":[],"loss":{"type":"linear"}}`))
		ft.mu.Lock()
		problem(502, "bad_gateway")(w, r, body)
	}
	ft.inject = []route{other}
	mine := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	next := tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil)
	if _, err := mine.Result(ctx); err == nil {
		t.Fatal("an op whose seq another sender took must fail, not resolve with the other op")
	}
	if _, err := next.Result(ctx); err != nil {
		t.Fatalf("the op after: %v", err)
	}
	if len(ft.ops) != 2 {
		t.Fatalf("%d ops on the server, want 2", len(ft.ops))
	}
}

func TestTrainerAwaitingTheLastOpLongPollsIt(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	const n = 10
	// Ops finish one per waiting listing (it answers when the next op is done), or up to the op a
	// waiting by-id GET names; nothing finishes until all n are queued.
	gate := -1
	waited := func() []string {
		var out []string
		for _, r := range ft.f.requests()[gate:] {
			if q, _ := url.ParseQuery(r.Query); r.Method == "GET" && strings.HasPrefix(r.Path, ft.base+"/ops") && q.Get("wait") != "" {
				out = append(out, r.Path)
			}
		}
		return out
	}
	ft.finish = func(seq int) bool {
		if gate < 0 && len(ft.ops) == n {
			gate = len(ft.f.requests())
		}
		if gate < 0 {
			return false
		}
		upTo := 0
		for _, p := range waited() {
			if p == ft.base+"/ops" {
				upTo++
			} else if id, err := strconv.Atoi(p[strings.LastIndex(p, "_")+1:]); err == nil {
				upTo = max(upTo, id)
			}
		}
		return seq <= upTo
	}
	var futures []*grad.OpFuture[grad.ForwardBackwardResult]
	for range n {
		futures = append(futures, tr.ForwardBackward(ctx, []grad.Datum{{Tokens: []int32{1, 2}}}, nil))
	}
	if _, err := futures[n-1].Result(ctx); err != nil {
		t.Fatal(err)
	}
	gets := 0
	for _, r := range ft.f.requests()[gate:] {
		if r.Method == "GET" && strings.HasPrefix(r.Path, ft.base+"/ops") {
			gets++
		}
	}
	if gets > 3 {
		t.Fatalf("%d op GETs to read the last of %d ops, want at most 3", gets, n)
	}
	for _, f := range futures {
		if !f.Done() {
			t.Fatal("every earlier future settles with the last")
		}
	}
}

func TestTrainerCloseWaitsUntilClosedAndStepFollowsOptimStep(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	if r, err := tr.OptimStep(ctx, grad.AdamW{LR: 1e-4}).Result(ctx); err != nil || tr.Step != r.Step || r.Step == 0 {
		t.Fatalf("Step %d after optim_step %+v %v", tr.Step, r, err)
	}
	reads := 0
	ft.f.routes["POST "+ft.base+"/close"] = jsonValue(200, ft.fx.Trainer) // still running its ops
	ft.f.routes["GET "+ft.base] = func(w http.ResponseWriter, r *http.Request, body []byte) {
		out := map[string]any{}
		for k, v := range ft.fx.Trainer {
			out[k] = v
		}
		reads++
		if reads >= 2 {
			out["status"], out["last_checkpoint"] = "closed", "ckpt_final"
		}
		jsonValue(200, out)(w, r, body)
	}
	if err := tr.Close(ctx, false); err != nil {
		t.Fatal(err)
	}
	if tr.Status != "closed" || tr.LastCheckpoint == nil || *tr.LastCheckpoint != "ckpt_final" || reads != 2 {
		t.Fatalf("after Close: %s %v (%d reads)", tr.Status, tr.LastCheckpoint, reads)
	}
}

// addLane gives the fake trainer a snapshot route (seq-ordered, done at once, step 2), a sample
// lane for snapshot 1 (deduplicated by request_key) and ops/wait, which finishes the samples it is asked about.
func (ft *fakeTrainer) addLane() (samples *[]map[string]any, waits *[][]string) {
	samples, waits = &[]map[string]any{}, &[][]string{}
	ft.f.routes["POST "+ft.base+"/snapshot"] = func(w http.ResponseWriter, r *http.Request, body []byte) {
		var req struct{ Seq int }
		_ = json.Unmarshal(body, &req)
		ft.mu.Lock()
		ft.nextSeq = req.Seq + 1
		ft.mu.Unlock()
		jsonValue(202, map[string]any{"id": fmt.Sprintf("op_%024d", req.Seq), "trainer_id": ft.fx.Trainer["id"], "seq": req.Seq, "type": "snapshot", "status": "done",
			"result": map[string]any{"type": "snapshot", "snapshot": map[string]any{"seq": req.Seq, "step": 2}}, "result_url": nil, "error": nil})(w, r, body)
	}
	laneOp := func(s map[string]any) map[string]any {
		return map[string]any{"id": s["id"], "trainer_id": ft.fx.Trainer["id"], "seq": nil, "lane": "sample", "snapshot_seq": 1, "type": "sample", "status": s["status"], "result_url": nil, "error": nil, "result": s["result"]}
	}
	ft.f.routes["POST "+ft.base+"/snapshots/1/sample"] = func(w http.ResponseWriter, r *http.Request, body []byte) {
		var req map[string]any
		_ = json.Unmarshal(body, &req)
		ft.mu.Lock()
		defer ft.mu.Unlock()
		for _, s := range *samples {
			if s["body"].(map[string]any)["request_key"] == req["request_key"] {
				jsonValue(200, laneOp(s))(w, r, body)
				return
			}
		}
		s := map[string]any{"id": fmt.Sprintf("op_lane%d", len(*samples)), "body": req, "status": "queued"}
		*samples = append(*samples, s)
		jsonValue(202, laneOp(s))(w, r, body)
	}
	ft.f.routes["POST "+ft.base+"/ops/wait"] = func(w http.ResponseWriter, r *http.Request, body []byte) {
		var req struct{ IDs []string }
		_ = json.Unmarshal(body, &req)
		ft.mu.Lock()
		defer ft.mu.Unlock()
		*waits = append(*waits, req.IDs)
		data := []any{}
		for _, s := range *samples {
			for _, id := range req.IDs {
				if s["id"] == id {
					s["status"] = "done"
					s["result"] = map[string]any{"type": "sample", "results": []any{map[string]any{"prompt_tokens": grad.Int32Tensor([]int32{5, 6}), "reset": true, "samples": []any{map[string]any{
						"tokens": grad.Int32Tensor([]int32{7}), "logprobs": grad.Float32Tensor([]float32{-0.5}), "text": "", "finish_reason": "stop", "parsed": true,
						"message": map[string]any{"role": "assistant", "content": "", "tool_calls": []any{map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "calc", "arguments": "{}"}}}},
					}}}}}
					data = append(data, laneOp(s))
				}
			}
		}
		jsonValue(200, map[string]any{"data": data})(w, r, body)
	}
	ft.f.routes["DELETE "+ft.base+"/snapshots/1"] = jsonValue(200, map[string]any{"trainer_id": ft.fx.Trainer["id"], "seq": 1, "step": 2, "status": "released", "created_at": "t", "last_sample_at": nil, "released_at": "t"})
	ft.f.routes["GET "+ft.base+"/snapshots"] = jsonValue(200, map[string]any{"data": []any{map[string]any{"trainer_id": ft.fx.Trainer["id"], "seq": 1, "step": 2, "status": "live", "created_at": "t", "last_sample_at": nil, "released_at": nil}}})
	return samples, waits
}

func TestTrainerRLLossesDatumFieldsAndTemperature(t *testing.T) {
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	ctx := context.Background()
	d := grad.Datum{Tokens: []int32{5, 6, 7}, Weights: []float32{0, 1, 1}, SamplingLogprobs: []float32{0, -0.5, -0.25}, Advantages: []float32{0, 1, 1}}
	futs := []interface{ Done() bool }{
		tr.ForwardBackward(ctx, []grad.Datum{d}, grad.PPO{ClipLow: grad.Float(0.2), ClipHigh: grad.Float(0.28)}),
		tr.ForwardBackward(ctx, []grad.Datum{d}, grad.ImportanceSampling{Scale: 0.5}, grad.OpOptions{Temperature: 0.7}),
		tr.Forward(ctx, []grad.Datum{d}, "snapshot:3", grad.OpOptions{Temperature: 0.7}),
		tr.ForwardBackward(ctx, []grad.Datum{d}, nil),
		tr.ForwardBackward(ctx, []grad.Datum{d}, grad.CISPO{ClipLow: grad.Float(0.15), ClipHigh: grad.Float(0.25)}),
		tr.ForwardBackward(ctx, []grad.Datum{d}, grad.DRO{Beta: grad.Float(0.1)}, grad.OpOptions{Temperature: 0.8}),
	}
	if err := tr.Close(ctx, false); err != nil {
		t.Fatal(err)
	}
	_ = futs
	var bodies []map[string]any
	for _, r := range ft.f.requests() {
		if r.Method == "POST" && (strings.HasSuffix(r.Path, "/forward_backward") || strings.HasSuffix(r.Path, "/forward")) {
			var b map[string]any
			_ = json.Unmarshal(r.Body, &b)
			bodies = append(bodies, b)
		}
	}
	if len(bodies) != 6 {
		t.Fatalf("bodies = %d", len(bodies))
	}
	cispo := bodies[4]["loss"].(map[string]any)
	if cispo["type"] != "cispo" || cispo["clip_low"] != 0.15 || cispo["clip_high"] != 0.25 || bodies[4]["temperature"] != 1.0 {
		t.Fatalf("cispo body = %v", bodies[4])
	}
	dro := bodies[5]["loss"].(map[string]any)
	if dro["type"] != "dro" || dro["beta"] != 0.1 || bodies[5]["temperature"] != 0.8 {
		t.Fatalf("dro body = %v", bodies[5])
	}
	loss := bodies[0]["loss"].(map[string]any)
	if loss["type"] != "ppo" || loss["clip_low"] != 0.2 || loss["clip_high"] != 0.28 || bodies[0]["temperature"] != 1.0 {
		t.Fatalf("ppo body = %v", bodies[0])
	}
	datum := bodies[0]["data"].([]any)[0].(map[string]any)
	if datum["sampling_logprobs"].(map[string]any)["b64"] != grad.Float32Tensor([]float32{0, -0.5, -0.25}).B64 || datum["advantages"] == nil {
		t.Fatalf("datum = %v", datum)
	}
	if bodies[1]["loss"].(map[string]any)["type"] != "importance_sampling" || bodies[1]["temperature"] != 0.7 {
		t.Fatalf("is body = %v", bodies[1])
	}
	if bodies[2]["weights"] != "snapshot:3" || bodies[2]["temperature"] != 0.7 {
		t.Fatalf("forward body = %v", bodies[2])
	}
	if _, ok := bodies[3]["temperature"]; ok {
		t.Fatalf("cross-entropy sent a temperature: %v", bodies[3])
	}
}

func TestTrainerOptimStepAutoLR(t *testing.T) {
	ft := newFakeTrainer(t)
	tr := createTrainer(t, ft.client(t))
	ctx := context.Background()
	if _, err := tr.OptimStep(ctx, grad.AdamW{AutoLR: true, Objective: "rl"}).Result(ctx); err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	for _, r := range ft.f.requests() {
		if r.Method == "POST" && strings.HasSuffix(r.Path, "/optim_step") {
			_ = json.Unmarshal(r.Body, &body)
		}
	}
	if body["lr"] != "auto" || body["objective"] != "rl" {
		t.Fatalf("optim_step body = %v", body)
	}
	if _, err := tr.OptimStep(ctx, grad.AdamW{AutoLR: true, LR: 1e-4}).Result(ctx); err == nil {
		t.Fatal("expected error when both AutoLR and LR are set")
	}
}

func TestTrainerSnapshotSamplesOnTheLane(t *testing.T) {
	ft := newFakeTrainer(t)
	samples, waits := ft.addLane()
	tr := createTrainer(t, ft.client(t))
	ctx := context.Background()
	snap := tr.Snapshot(ctx)
	callID := "c1"
	first := snap.Sample(ctx, []grad.Prompt{{Messages: []grad.Message{{Role: "user", Content: "q"}}}}, grad.SnapshotSampleOptions{SampleOptions: grad.SampleOptions{MaxTokens: 4}, RequestKey: "k1", DeadlineS: 60})
	second := snap.Sample(ctx, []grad.Prompt{{Continue: &grad.Continuation{Tokens: []int32{5, 6, 7}, Messages: []grad.Message{{Role: "user", Content: "q"}, {Role: "assistant", Content: ""}, {Role: "tool", Content: "4", ToolCallID: &callID}}}}},
		grad.SnapshotSampleOptions{SampleOptions: grad.SampleOptions{MaxTokens: 4, Temperature: grad.Float(0.7)}})
	a, err := first.Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := second.Result(ctx); err != nil {
		t.Fatal(err)
	}
	if seq, _ := snap.Ready(ctx); seq != 1 {
		t.Fatalf("seq = %d", seq)
	}
	if step, _ := snap.Step(ctx); step != 2 {
		t.Fatalf("step = %d", step)
	}
	if w, _ := snap.Weights(ctx); w != "snapshot:1" {
		t.Fatalf("weights = %s", w)
	}
	g := a.Results[0]
	if !g.Reset || len(g.PromptTokens) != 2 || !g.Samples[0].Parsed || g.Samples[0].FinishReason != "stop" || g.Samples[0].Message.ToolCalls[0].Function.Name != "calc" {
		t.Fatalf("result = %+v", a)
	}
	// The two lane POSTs race: tell them apart by request key.
	body, body2 := (*samples)[0]["body"].(map[string]any), (*samples)[1]["body"].(map[string]any)
	if body["request_key"] != "k1" {
		body, body2 = body2, body
	}
	if body["request_key"] != "k1" || body["deadline_s"] != 60.0 || body["max_tokens"] != 4.0 {
		t.Fatalf("first body = %v", body)
	}
	cont := body2["prompts"].([]any)[0].(map[string]any)["continue"].(map[string]any)
	if cont["tokens"].(map[string]any)["b64"] != grad.Int32Tensor([]int32{5, 6, 7}).B64 || len(body2["request_key"].(string)) != 32 || body2["deadline_s"] != 900.0 || body2["temperature"] != 0.7 {
		t.Fatalf("continue body = %v", body2)
	}
	if len(*waits) == 0 {
		t.Fatal("no ops/wait")
	}
	infos, err := tr.Snapshots(ctx)
	if err != nil || infos[0].Status != "live" {
		t.Fatalf("snapshots = %v, %v", infos, err)
	}
	if info, err := snap.Release(ctx); err != nil || info.Status != "released" {
		t.Fatalf("release = %v, %v", info, err)
	}
	if info, err := snap.Release(ctx); err != nil || info != nil {
		t.Fatalf("second release = %v, %v", info, err)
	}
	if _, err := snap.Sample(ctx, []grad.Prompt{{Tokens: []int32{1}}}, grad.SnapshotSampleOptions{SampleOptions: grad.SampleOptions{MaxTokens: 1}}).Result(ctx); err == nil || !strings.Contains(err.Error(), "released") {
		t.Fatalf("sample after release: %v", err)
	}
	if n := ft.f.count("DELETE", ft.base+"/snapshots/1"); n != 1 {
		t.Fatalf("DELETE count = %d", n)
	}
}

func TestTrainerRefusedSnapshotFailsItsSamples(t *testing.T) {
	ft := newFakeTrainer(t)
	ft.f.routes["POST "+ft.base+"/snapshot"] = problem(409, "too_many_snapshots")
	tr := createTrainer(t, ft.client(t))
	ctx := context.Background()
	snap := tr.Snapshot(ctx)
	if _, err := snap.Ready(ctx); err == nil {
		t.Fatal("Ready of a refused snapshot succeeded")
	}
	var api *grad.APIError
	if _, err := snap.Sample(ctx, []grad.Prompt{{Tokens: []int32{1}}}, grad.SnapshotSampleOptions{SampleOptions: grad.SampleOptions{MaxTokens: 1}}).Result(ctx); !errors.As(err, &api) || api.Code != "too_many_snapshots" {
		t.Fatalf("sample error = %v", err)
	}
	if info, err := snap.Release(ctx); info != nil || err != nil {
		t.Fatalf("release = %v, %v", info, err)
	}
	if _, err := snap.Sample(ctx, nil, grad.SnapshotSampleOptions{}).Result(ctx); err == nil {
		t.Fatal("a sample without MaxTokens was sent")
	}
}

func TestTrainerSnapshotReadyNoDeadlockUnderRapidCreation(t *testing.T) {
	ft := newFakeTrainer(t)
	ft.addLane()
	tr := createTrainer(t, ft.client(t))
	for i := 0; i < 50; i++ {
		canceled, cancelNow := context.WithCancel(context.Background())
		cancelNow()
		snap := tr.Snapshot(canceled)
		waitCtx, waitCancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
		_, err := snap.Ready(waitCtx)
		waitCancel()
		if err == nil || !strings.Contains(err.Error(), "not sent") {
			t.Fatalf("cancelled iteration %d: Ready err = %v (want 'not sent', not deadlock timeout)", i, err)
		}
	}
	for i := 0; i < 50; i++ {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		snap := tr.Snapshot(ctx)
		seq, err := snap.Ready(ctx)
		cancel()
		if err != nil {
			t.Fatalf("iteration %d: Ready failed: %v", i, err)
		}
		if seq <= 0 {
			t.Fatalf("iteration %d: seq = %d", i, seq)
		}
	}
}

func TestTrainerSampleTopKTopLogprobsAndPromptLogprobs(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	ft.f.routes["POST "+ft.base+"/sample"] = jsonValue(202, map[string]any{
		"id":         "op_000000000000000000000001",
		"trainer_id": ft.fx.Trainer["id"],
		"seq":        1,
		"type":       "sample",
		"status":     "done",
		"result_url": nil,
		"error":      nil,
		"result": map[string]any{
			"type": "sample",
			"results": []any{map[string]any{
				"prompt_tokens":   grad.Int32Tensor([]int32{1, 2, 3}),
				"prompt_logprobs": grad.Float32Tensor([]float32{0, -0.5, -1.0}),
				"reset":           false,
				"samples": []any{map[string]any{
					"tokens":        grad.Int32Tensor([]int32{9}),
					"logprobs":      grad.Float32Tensor([]float32{-0.2}),
					"top_logprobs":  []any{[]any{map[string]any{"token_id": 9, "logprob": -0.2}, map[string]any{"token_id": 4, "logprob": -1.5}}},
					"text":          "ok",
					"finish_reason": "stop",
					"message":       map[string]any{"role": "assistant", "content": "ok"},
					"parsed":        true,
				}},
			}},
		},
	})
	tr := createTrainer(t, ft.client(t))
	out, err := tr.Sample(ctx, []grad.Prompt{{Tokens: []int32{1, 2, 3}}}, grad.SampleOptions{
		MaxTokens:      4,
		TopK:           grad.Int(40),
		TopLogprobs:    grad.Int(2),
		PromptLogprobs: true,
	}).Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	_ = json.Unmarshal(ft.f.last("POST", ft.base+"/sample").Body, &body)
	if body["top_k"] != 40.0 || body["top_logprobs"] != 2.0 || body["prompt_logprobs"] != true {
		t.Fatalf("sample body = %v", body)
	}
	if len(out.Results[0].PromptLogprobs) != 3 || out.Results[0].PromptLogprobs[1] != -0.5 {
		t.Fatalf("prompt_logprobs = %v", out.Results[0].PromptLogprobs)
	}
	if len(out.Results[0].Samples[0].TopLogprobs) != 1 || out.Results[0].Samples[0].TopLogprobs[0][0].TokenID != 9 {
		t.Fatalf("top_logprobs = %+v", out.Results[0].Samples[0].TopLogprobs)
	}
}

func TestTrainerCheckpointTTLAndSaveStateMetadata(t *testing.T) {
	ctx := context.Background()
	ft := newFakeTrainer(t)
	ft.f.routes["POST "+ft.base+"/save_state"] = jsonValue(202, map[string]any{
		"id":         "op_000000000000000000000001",
		"trainer_id": ft.fx.Trainer["id"],
		"seq":        1,
		"type":       "save_state",
		"status":     "done",
		"result_url": nil,
		"error":      nil,
		"result": map[string]any{
			"type": "save_state",
			"checkpoint": map[string]any{
				"id":         "ckpt_meta",
				"step":       2,
				"expires_at": "2026-11-30T00:00:00Z",
				"metadata":   map[string]any{"score": 0.95},
			},
		},
	})
	tr, err := ft.client(t).Trainers.Create(ctx, grad.TrainerParams{
		Model:          "test/tiny-qwen3",
		MaxCostUSD:     5,
		CheckpointTTLS: 3600,
	})
	if err != nil {
		t.Fatal(err)
	}
	var createBody map[string]any
	_ = json.Unmarshal(ft.f.last("POST", "/v1/trainers").Body, &createBody)
	if createBody["checkpoint_ttl_s"] != 3600.0 {
		t.Fatalf("create body = %v", createBody)
	}
	res, err := tr.SaveState(ctx, "best", grad.SaveStateOptions{
		TTLS:     grad.Int(600),
		Metadata: map[string]any{"score": 0.95},
	}).Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	var saveBody map[string]any
	_ = json.Unmarshal(ft.f.last("POST", ft.base+"/save_state").Body, &saveBody)
	if saveBody["ttl_s"] != 600.0 || saveBody["metadata"].(map[string]any)["score"] != 0.95 {
		t.Fatalf("save_state body = %v", saveBody)
	}
	if res.Checkpoint.ID != "ckpt_meta" || res.Checkpoint.ExpiresAt == nil || *res.Checkpoint.ExpiresAt != "2026-11-30T00:00:00Z" {
		t.Fatalf("checkpoint = %+v", res.Checkpoint)
	}
}
