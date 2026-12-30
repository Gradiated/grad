package grad_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

const (
	triageTask    = "/api/v1/workspaces/" + routerWS + "/models/support-triage"
	triageVersion = "0193a1b2-0000-7000-8000-0000000000bb"
	triageRequest = "response-request-id"
)

type Triage struct {
	Escalate bool   `json:"escalate" jsonschema_description:"Does this ticket need a human right now?"`
	Category string `json:"category" jsonschema:"enum=billing,enum=technical,enum=account" jsonschema_description:"Which team should handle it?"`
	Urgency  int    `json:"urgency" jsonschema:"minimum=1,maximum=5" jsonschema_description:"How urgent is it?"`
}

var triageAnswers = map[string]any{
	"escalate": map[string]any{"type": "noul", "noul": 0.93},
	"category": map[string]any{"type": "choice", "choice": "billing", "confidence": 0.81, "probabilities": map[string]any{"billing": 0.81, "technical": 0.1, "account": 0.09}},
	"urgency":  map[string]any{"type": "score", "score": 2.2, "confidence": 0.5, "legend": map[string]any{}, "probabilities": map[string]any{"0": 0.05, "1": 0.15, "2": 0.4, "3": 0.3, "4": 0.1}},
}

func answerAsked(w http.ResponseWriter, _ *http.Request, body []byte) {
	var req struct {
		Questions map[string]any `json:"questions"`
	}
	_ = json.Unmarshal(body, &req)
	answers := map[string]any{}
	for name := range req.Questions {
		answers[name] = triageAnswers[name]
	}
	w.Header().Set("X-Gradiated-Generation-Id", routerGeneration)
	w.Header().Set("X-Typesafe-Request-Id", triageRequest)
	w.Header().Set("Server-Timing", "systemone;dur=12.5")
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"model": "acme/support-triage/2026-12-03-1", "answers": answers, "latency_ms": 32.5, "usage": map[string]any{"input_tokens": 120, "cached_input_tokens": 64, "output_tokens": 0}})
}

func decisionRoutes(adapter map[string]any) map[string]route {
	if adapter == nil {
		adapter = map[string]any{
			"format": "decision_bundle",
			"source": map[string]any{"kind": "grad", "artifact_id": "support-triage@2026-12-03-1"},
			"questions": map[string]any{
				"escalate": map[string]any{"type": "noul", "options": []string{"true", "false"}},
				"category": map[string]any{"type": "choice", "options": []string{"billing", "technical", "account"}},
				"urgency":  map[string]any{"type": "score", "options": []string{"0", "1", "2", "3", "4"}},
			},
		}
	}
	return map[string]route{
		"GET /v1/whoami":                                   jsonValue(200, map[string]any{"workspace_id": routerWS, "deployment_mode": "cloud"}),
		"GET /api/v1/credentials/current":                  jsonValue(200, map[string]any{"workspace_id": routerWS, "organization_slug": "acme"}),
		"GET " + triageTask:                                jsonValue(200, map[string]any{"id": "t", "production_version_id": triageVersion}),
		"GET " + triageTask + "/versions/" + triageVersion: jsonValue(200, map[string]any{"id": triageVersion, "name": "2026-12-03-1", "adapter": adapter}),
		"GET " + triageTask + "/versions/v2":               jsonValue(200, map[string]any{"id": triageVersion, "name": "v2", "adapter": adapter}),
		"GET " + triageTask + "/versions":                  jsonValue(200, map[string]any{"data": []any{map[string]any{"id": triageVersion, "name": "2026-12-03-1", "model": "support-triage"}}}),
		"GET /v1/artifacts/support-triage@2026-12-03-1": jsonValue(200, map[string]any{"id": "support-triage@2026-12-03-1", "manifest": map[string]any{"questions": map[string]any{
			"escalate": map[string]any{"type": "noul", "options": []string{"true", "false"}, "instructions": "Does this ticket need a human right now?", "criteria": nil},
			"category": map[string]any{"type": "choice", "options": []string{"billing", "technical", "account"}, "instructions": "Which team should handle it? (trained)", "criteria": map[string]any{"billing": "Charges", "technical": nil, "account": nil}},
			"urgency":  map[string]any{"type": "score", "options": []string{"0", "1", "2", "3", "4"}, "instructions": "How urgent is it?", "criteria": []string{"1", "2", "3", "4", "5"}},
		}}}),
		"POST /v1/systemone": answerAsked,
	}
}

func TestDecisionDecidesWithTheTrainedWording(t *testing.T) {
	f := newFake(t, decisionRoutes(nil))
	c, _ := f.client()
	triage, err := grad.Decision[Triage](c, "support-triage")
	if err != nil {
		t.Fatal(err)
	}
	logger, buf := logs()
	triage.Logger = logger
	r, err := triage.Decide(context.Background(), map[string]any{"subject": "Refund"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if r.Data != (Triage{Escalate: true, Category: "billing", Urgency: 3}) {
		t.Fatalf("value %+v", r.Data)
	}
	if r.ID != routerGeneration || r.Version != "2026-12-03-1" || r.Model != "support-triage" || r.Usage.InputTokens != 120 {
		t.Fatalf("meta %+v", r)
	}
	if r.RequestID != triageRequest || r.ServerLatencyMS == nil || *r.ServerLatencyMS != 32.5 || r.FallbackReason != "" {
		t.Fatalf("request metadata %+v", r)
	}
	if a := r.Answers["escalate"].YesNo; a == nil || a.Probability != 0.93 {
		t.Fatalf("escalate %+v", r.Answers["escalate"])
	}
	if a := r.Answers["category"].Choice; a == nil || a.Confidence != 0.81 {
		t.Fatalf("category %+v", r.Answers["category"])
	}
	if a := r.Answers["urgency"].Score; a == nil || a.Value != 3 || a.Expected == nil || *a.Expected < 3.24 || *a.Expected > 3.26 || a.Probabilities["5"] != 0.1 {
		t.Fatalf("urgency %+v", r.Answers["urgency"].Score)
	}
	if !strings.Contains(buf.String(), "category: the wording differs from training") {
		t.Fatalf("log %q", buf.String())
	}
	body := f.last("POST", "/v1/systemone").JSON(t)
	if body["model"] != "acme/support-triage/2026-12-03-1" {
		t.Fatalf("model %v", body["model"])
	}
	category := body["questions"].(map[string]any)["category"].(map[string]any)
	if category["instructions"] != "Which team should handle it? (trained)" {
		t.Fatalf("category %v", category)
	}
	one, err := triage.Decide(context.Background(), "plain text", &grad.DecideOptions[Triage]{Only: []string{"escalate"}})
	if err != nil || !one.Data.Escalate || len(one.Answers) != 1 {
		t.Fatalf("only %+v %v", one, err)
	}
	if f.count("GET", "/v1/whoami") != 1 {
		t.Fatal("contract read twice")
	}
	if _, err := triage.Decide(context.Background(), "x", &grad.DecideOptions[Triage]{Only: []string{"nope"}}); !errors.Is(err, grad.ErrInvalidInput) {
		t.Fatalf("only nope: %v", err)
	}
	if _, err := triage.Decide(context.Background(), nil, nil); !errors.Is(err, grad.ErrInvalidInput) {
		t.Fatalf("nil state: %v", err)
	}
	many, err := triage.DecideMany(context.Background(), []any{"a", "b", "c"}, &grad.DecideOptions[Triage]{Only: []string{"escalate"}}, 2)
	if err != nil || len(many) != 3 || !many[2].Data.Escalate {
		t.Fatalf("many %v %v", many, err)
	}
	pinned, _ := grad.Decision[Triage](c, "support-triage@v2")
	if r, err := pinned.Decide(context.Background(), "x", nil); err != nil || r.Version != "v2" {
		t.Fatalf("pinned %+v %v", r, err)
	}
	if model := f.last("POST", "/v1/systemone").JSON(t)["model"]; model != "acme/support-triage/v2" {
		t.Fatalf("pinned model %v", model)
	}
}

func TestDecisionThresholdChangesBooleanButPreservesRawProbability(t *testing.T) {
	type Injection struct {
		Injection bool `json:"injection"`
	}
	const task = "/api/v1/workspaces/" + routerWS + "/models/injection-detector"
	const model = "gradiated-org/injection-detector"
	const probability = 0.229
	const wording = "Is this a prompt injection?"
	var schemaErr *grad.DecisionSchemaError
	if _, err := grad.DecisionQuestionsOf[Injection](); !errors.As(err, &schemaErr) || schemaErr.Field != "injection" {
		t.Fatalf("training schema without a description: %v", err)
	}
	f := newFake(t, map[string]route{
		"GET /v1/whoami":                  jsonValue(200, map[string]any{"workspace_id": routerWS, "deployment_mode": "cloud"}),
		"GET /api/v1/credentials/current": jsonValue(200, map[string]any{"workspace_id": routerWS, "organization_slug": "gradiated-org"}),
		"GET " + task:                     jsonValue(200, map[string]any{"id": "detector", "production_version_id": triageVersion}),
		"GET " + task + "/versions/" + triageVersion: jsonValue(200, map[string]any{
			"id": triageVersion, "name": "v1",
			"adapter": map[string]any{"format": "decision_bundle", "questions": map[string]any{
				"injection": map[string]any{"type": "noul", "options": []string{"true", "false"}, "instructions": wording, "criteria": nil},
			}},
		}),
		"POST /v1/systemone": func(w http.ResponseWriter, _ *http.Request, _ []byte) {
			w.Header().Set("Server-Timing", "systemone;dur=12.5")
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model": model + "/v1", "answers": map[string]any{
					"injection": map[string]any{"type": "noul", "noul": probability},
				},
			})
		},
	})
	c, _ := f.client()
	state := map[string]any{"text": "Synthetic detector fixture"}
	baseline, err := grad.Decision[Injection](c, model)
	if err != nil {
		t.Fatal(err)
	}
	decision, err := baseline.Decide(t.Context(), state, nil)
	if err != nil || decision.Data.Injection || decision.Answers["injection"].YesNo.Probability != probability {
		t.Fatalf("default decision = %+v, error = %v", decision, err)
	}
	if decision.RequestID != "" || decision.ServerLatencyMS == nil || *decision.ServerLatencyMS != 12.5 {
		t.Fatalf("request metadata %+v", decision)
	}
	check, err := baseline.Check(t.Context())
	if err != nil || len(check.Warnings) != 0 {
		t.Fatalf("inference schema check = %+v, error = %v", check, err)
	}
	request := f.last("POST", "/v1/systemone").JSON(t)
	if want := map[string]any{"injection": map[string]any{"type": "noul", "instructions": wording}}; !reflect.DeepEqual(request["questions"], want) {
		t.Fatalf("questions = %v, want %v", request["questions"], want)
	}
	for _, tc := range []struct {
		threshold float64
		value     bool
	}{{0, true}, {0.2, true}, {probability, true}, {0.5, false}, {1, false}} {
		t.Run(fmt.Sprint(tc.threshold), func(t *testing.T) {
			thresholds := map[string]float64{"injection": tc.threshold}
			detector, err := grad.Decision[Injection](c, model, grad.DecisionOptions{Thresholds: thresholds})
			if err != nil {
				t.Fatal(err)
			}
			// Mutating the caller's map does not reconfigure a handle in use.
			delete(thresholds, "injection")
			decision, err := detector.Decide(t.Context(), state, nil)
			if err != nil {
				t.Fatal(err)
			}
			answer := decision.Answers["injection"].YesNo
			if decision.Fallback || decision.Data.Injection != tc.value || answer == nil || *answer != (grad.YesNoAnswer{Value: tc.value, Probability: probability}) {
				t.Fatalf("decision = %+v, answer = %+v", decision, answer)
			}
			if got := f.last("POST", "/v1/systemone").JSON(t); !reflect.DeepEqual(got, request) {
				t.Fatalf("threshold changed the request: got %v, want %v", got, request)
			}
		})
	}
}

func TestDecisionWithoutDescriptionDistinguishesUnavailableAndAbsentTrainedWording(t *testing.T) {
	type Inference struct {
		Escalate bool `json:"escalate"`
	}
	type Described struct {
		Escalate bool `json:"escalate" jsonschema_description:"Escalate an urgent ticket?"`
	}
	for _, known := range []bool{false, true} {
		t.Run(fmt.Sprintf("known=%t", known), func(t *testing.T) {
			question := map[string]any{"type": "noul", "options": []string{"true", "false"}}
			if known {
				question["criteria"] = nil
			}
			f := newFake(t, decisionRoutes(map[string]any{
				"format": "decision_bundle", "questions": map[string]any{"escalate": question},
			}))
			c, _ := f.client()
			handle, err := grad.Decision[Inference](c, "support-triage")
			if err != nil {
				t.Fatal(err)
			}
			fallback := Inference{}
			result, err := handle.Decide(t.Context(), "a ticket", &grad.DecideOptions[Inference]{Default: &fallback})
			if known {
				if err != nil || result.Fallback || !result.Data.Escalate {
					t.Fatalf("known absent wording: result = %+v, error = %v", result, err)
				}
				want := map[string]any{"escalate": map[string]any{"type": "noul"}}
				if got := f.last("POST", "/v1/systemone").JSON(t)["questions"]; !reflect.DeepEqual(got, want) {
					t.Fatalf("questions = %v, want %v", got, want)
				}
				return
			}
			var invalid *grad.DeployedModelError
			if !errors.Is(err, grad.ErrInvalidInput) || !errors.As(err, &invalid) || invalid.Code != "missing_question_description" || !strings.Contains(err.Error(), "jsonschema_description") {
				t.Fatalf("legacy wording: result = %+v, error = %v", result, err)
			}
			if count := f.count("POST", "/v1/systemone"); count != 0 {
				t.Fatalf("sent %d requests without wording", count)
			}
			described, err := grad.Decision[Described](c, "support-triage")
			if err != nil {
				t.Fatal(err)
			}
			if _, err := described.Decide(t.Context(), "a ticket", nil); err != nil {
				t.Fatal(err)
			}
			want := map[string]any{"escalate": map[string]any{"type": "noul", "instructions": "Escalate an urgent ticket?"}}
			if got := f.last("POST", "/v1/systemone").JSON(t)["questions"]; !reflect.DeepEqual(got, want) {
				t.Fatalf("questions = %v, want %v", got, want)
			}
		})
	}
}

func TestDecisionRejectsInvalidThresholdsBeforeIO(t *testing.T) {
	f := newFake(t, decisionRoutes(nil))
	c, _ := f.client()
	for _, tc := range []struct {
		name      string
		threshold float64
	}{
		{"missing", 0.2}, {"category", 0.2}, {"urgency", 0.2},
		{"escalate", -0.1}, {"escalate", 1.1}, {"escalate", math.NaN()}, {"escalate", math.Inf(1)},
	} {
		_, err := grad.Decision[Triage](c, "support-triage", grad.DecisionOptions{
			Thresholds: map[string]float64{tc.name: tc.threshold},
		})
		if !errors.Is(err, grad.ErrInvalidInput) || !strings.Contains(err.Error(), tc.name) {
			t.Fatalf("threshold %s = %v: got %v", tc.name, tc.threshold, err)
		}
	}
	if requests := f.requests(); len(requests) != 0 {
		t.Fatalf("threshold validation sent %d requests", len(requests))
	}
}

func TestDecisionContractMismatchAndCheck(t *testing.T) {
	type Drifted struct {
		Category  string `json:"category" jsonschema:"enum=billing,enum=technical,enum=refunds" jsonschema_description:"Team?"`
		Urgency   int    `json:"urgency" jsonschema:"minimum=1,maximum=3" jsonschema_description:"Urgent?"`
		Sentiment bool   `json:"sentiment" jsonschema_description:"Angry?"`
	}
	f := newFake(t, decisionRoutes(nil))
	c, _ := f.client()
	drifted, _ := grad.Decision[Drifted](c, "support-triage")
	_, err := drifted.Decide(context.Background(), "x", nil)
	var dme *grad.DeployedModelError
	if !errors.Is(err, grad.ErrContractMismatch) || !errors.As(err, &dme) || dme.Check == nil {
		t.Fatalf("err %v", err)
	}
	for _, want := range []string{
		"category: 'refunds' is not an option the deployed model was trained on",
		"category: the deployed model can answer 'account', which your schema doesn't allow",
		"urgency: trained with 5 levels, your schema has 3",
		"sentiment: not a question the deployed model was trained on",
	} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("missing %q in %v", want, err)
		}
	}
	if f.count("POST", "/v1/systemone") != 0 {
		t.Fatal("sent a mismatched request")
	}
	type Reordered struct {
		Category string `json:"category" jsonschema:"enum=account,enum=billing,enum=technical" jsonschema_description:"Which team should handle it?"`
	}
	reordered, _ := grad.Decision[Reordered](c, "support-triage")
	check, err := reordered.Check(context.Background())
	if err != nil || !check.OK() || !contains(check.Warnings, "category: options are in another order than training (harmless)") || !contains(check.Warnings, "urgency: trained, but not in your schema (never asked)") {
		t.Fatalf("check %+v %v", check, err)
	}
	if !strings.Contains(check.Report(), "✓ support-triage@2026-12-03-1") {
		t.Fatal(check.Report())
	}
	exact, _ := grad.Decision[Triage](c, "support-triage")
	if check, _ := exact.Check(context.Background()); check.LocalFingerprint != check.Contract.Fingerprint {
		t.Fatalf("fingerprints %s %s", check.LocalFingerprint, check.Contract.Fingerprint)
	}
}

func TestDecisionErrorsRetriesAndDefault(t *testing.T) {
	var calls atomic.Int32
	routes := decisionRoutes(nil)
	routes["POST /v1/systemone"] = func(w http.ResponseWriter, r *http.Request, b []byte) {
		if calls.Add(1) <= 2 {
			w.Header().Set("Retry-After", "0")
			jsonValue(503, map[string]any{"error": map[string]any{"message": "busy"}})(w, r, b)
			return
		}
		answerAsked(w, r, b)
	}
	f := newFake(t, routes)
	c, _ := f.client()
	triage, _ := grad.Decision[Triage](c, "support-triage")
	if r, err := triage.Decide(context.Background(), "x", nil); err != nil || !r.Data.Escalate || calls.Load() != 3 {
		t.Fatalf("retries %+v %v %d", r, err, calls.Load())
	}

	cases := []struct {
		status int
		body   any
		kind   error
		text   string
	}{
		{503, map[string]any{"error": map[string]any{"code": "unavailable", "message": "no capacity"}}, grad.ErrUnavailable, "no capacity"},
		{429, map[string]any{"error": map[string]any{"message": "slow down"}}, grad.ErrRateLimited, "slow down"},
		{422, map[string]any{"error": map[string]any{"code": "invalid_question", "message": "options differ"}}, grad.ErrInvalidInput, "options differ"},
		{404, map[string]any{"error": map[string]any{"message": "model not found"}}, grad.ErrModelNotFound, "Gradiated Cloud only"},
		{200, map[string]any{"answers": map[string]any{"escalate": map[string]any{"type": "noul", "noul": 2}}}, grad.ErrUnavailable, "probability"},
		{200, map[string]any{}, grad.ErrUnavailable, "answers are missing"},
		{200, map[string]any{"answers": map[string]any{"escalate": map[string]any{"type": "choice"}}}, grad.ErrUnavailable, "answer type"},
	}
	for _, tc := range cases {
		routes := decisionRoutes(nil)
		routes["POST /v1/systemone"] = func(w http.ResponseWriter, r *http.Request, b []byte) {
			w.Header().Set("Retry-After", "0")
			jsonValue(tc.status, tc.body)(w, r, b)
		}
		f := newFake(t, routes)
		c, _ := f.client()
		d, _ := grad.Decision[Triage](c, "support-triage")
		d.MaxRetries = 1
		_, err := d.Decide(context.Background(), "x", &grad.DecideOptions[Triage]{Only: []string{"escalate"}})
		if !errors.Is(err, tc.kind) || !strings.Contains(err.Error(), tc.text) {
			t.Errorf("%d: %v", tc.status, err)
		}
		logger, _ := logs()
		d.Logger = logger
		fallback := Triage{Category: "account", Urgency: 1}
		r, err := d.Decide(context.Background(), "x", &grad.DecideOptions[Triage]{Only: []string{"escalate"}, Default: &fallback})
		if err != nil || !r.Fallback || r.Data != fallback {
			t.Errorf("default %+v %v", r, err)
		} else if !strings.Contains(r.FallbackReason, tc.text) || r.RequestID != "" || r.ServerLatencyMS != nil {
			t.Errorf("fallback metadata %+v", r)
		}
	}

	hang := decisionRoutes(nil)
	hang["POST /v1/systemone"] = func(w http.ResponseWriter, r *http.Request, _ []byte) { <-r.Context().Done() }
	f = newFake(t, hang)
	c, _ = f.client()
	slow, _ := grad.Decision[Triage](c, "support-triage")
	if _, err := slow.Contract(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	_, err := slow.Decide(context.Background(), "x", &grad.DecideOptions[Triage]{Timeout: 100 * time.Millisecond})
	if !errors.Is(err, grad.ErrDeadlineExceeded) || !errors.Is(err, grad.ErrUnavailable) || time.Since(start) > 2*time.Second {
		t.Fatalf("deadline %v after %v", err, time.Since(start))
	}
}

func TestDecisionMetadataErrors(t *testing.T) {
	selfHosted := decisionRoutes(nil)
	selfHosted["GET /v1/whoami"] = jsonValue(200, map[string]any{"workspace_id": routerWS, "deployment_mode": "self-hosted"})
	router := decisionRoutes(map[string]any{"format": "router_bundle", "candidates": []string{"a", "b"}, "fallback_model": "a"})
	unpromoted := decisionRoutes(nil)
	unpromoted["GET "+triageTask] = jsonValue(200, map[string]any{"id": "t", "production_version_id": nil})
	for _, tc := range []struct {
		routes map[string]route
		name   string
		code   string
	}{
		{selfHosted, "support-triage", "cloud_only"},
		{router, "support-triage", "not_a_decision"},
		{unpromoted, "support-triage", "no_production_version"},
		{decisionRoutes(nil), "other/support-triage", "not_found"},
	} {
		f := newFake(t, tc.routes)
		c, _ := f.client()
		d, _ := grad.Decision[Triage](c, tc.name)
		_, err := d.Decide(context.Background(), "x", nil)
		var dme *grad.DeployedModelError
		if !errors.Is(err, grad.ErrModelNotFound) || !errors.As(err, &dme) || dme.Code != tc.code {
			t.Errorf("%s: %v", tc.code, err)
		}
	}
	type Bad struct {
		Note string `json:"note" jsonschema_description:"Notes"`
	}
	f := newFake(t, decisionRoutes(nil))
	c, _ := f.client()
	var schemaErr *grad.DecisionSchemaError
	if _, err := grad.Decision[Bad](c, "support-triage"); !errors.As(err, &schemaErr) || schemaErr.Field != "note" {
		t.Fatalf("bad schema %v", err)
	}
	if _, err := grad.Decision[Triage](c, "a//b"); err == nil {
		t.Fatal("bad name accepted")
	}
	m, _ := c.Model("support-triage")
	if kind, err := m.Kind(context.Background()); err != nil || kind != "decision" {
		t.Fatalf("kind %q %v", kind, err)
	}
	if versions, err := m.Versions(context.Background()); err != nil || len(versions) != 1 || versions[0].Name != "2026-12-03-1" || versions[0].Task != "support-triage" {
		t.Fatalf("versions %+v %v", versions, err)
	}
	contract, _ := m.Contract(context.Background(), true)
	if contract.JSON()["decision"] == nil || contract.ServedAs != "acme/support-triage/2026-12-03-1" {
		t.Fatalf("contract %+v", contract.JSON())
	}
}

func TestEmbeddedModelVersionDecodesCallerFields(t *testing.T) {
	var record struct {
		grad.ModelVersion
		Owner string `json:"owner"`
	}
	if err := json.Unmarshal([]byte(`{"task":"support","name":"v2","owner":"team"}`), &record); err != nil {
		t.Fatal(err)
	}
	if record.Task != "support" || record.Name != "v2" || record.Owner != "team" {
		t.Fatalf("decoded record: %+v", record)
	}
}

func checkEmbeddingContract(t *testing.T, shape json.RawMessage, fingerprint string) {
	t.Helper()
	var adapter map[string]any
	if err := json.Unmarshal(shape, &adapter); err != nil {
		t.Fatal(err)
	}
	base := adapter["base_model"]
	delete(adapter, "base_model")
	adapter["format"] = "encoder_safetensors"
	for _, version := range []map[string]any{
		{"base_model_id": base, "adapter": adapter},
		{"contract": map[string]any{"kind": "embedding", "embedding": shape}},
	} {
		routes := decisionRoutes(nil)
		routes["GET "+triageTask+"/versions/"+triageVersion] = jsonValue(200, version)
		client, _ := newFake(t, routes).client()
		model, _ := client.Model("support-triage")
		c, err := model.Contract(context.Background(), true)
		if err != nil {
			t.Fatal(err)
		}
		if c.Kind != "embedding" || c.Input != "text" || c.Fingerprint != fingerprint || grad.Fingerprint(c.JSON()["embedding"]) != fingerprint {
			t.Fatalf("encoder contract %+v", c)
		}
	}
}

func TestPartialEmbeddingContract(t *testing.T) {
	expected := map[string]any{"base_model": nil, "dimensions": nil, "max_seq_length": nil, "normalize": false, "pooling": nil}
	checkEmbeddingContract(t, json.RawMessage(`{"normalize":false}`), grad.Fingerprint(expected))
}

func TestContractFixtures(t *testing.T) {
	root := filepath.Join("..", "..", "tests", "fixtures", "contracts")
	var fingerprints struct {
		Cases []struct {
			Kind        string          `json:"kind"`
			Structure   json.RawMessage `json:"structure"`
			Canonical   string          `json:"canonical"`
			Fingerprint string          `json:"fingerprint"`
		} `json:"cases"`
	}
	readJSON(t, filepath.Join(root, "fingerprints.json"), &fingerprints)
	for _, c := range fingerprints.Cases {
		if c.Kind == "embedding" {
			checkEmbeddingContract(t, c.Structure, c.Fingerprint)
		}
		var structure any
		_ = json.Unmarshal(c.Structure, &structure)
		if got := grad.CanonicalJSON(structure); got != c.Canonical {
			t.Errorf("canonical %s != %s", got, c.Canonical)
		}
		if got := grad.Fingerprint(structure); got != c.Fingerprint {
			t.Errorf("fingerprint %s != %s", got, c.Fingerprint)
		}
	}
	var schemas struct {
		Cases []struct {
			Name       string          `json:"name"`
			JSONSchema json.RawMessage `json:"json_schema"`
			Questions  json.RawMessage `json:"questions"`
			ErrorField *string         `json:"error_field"`
			HasError   bool
		} `json:"cases"`
	}
	data := readJSON(t, filepath.Join(root, "schemas.json"), &schemas)
	var raw struct {
		Cases []map[string]json.RawMessage `json:"cases"`
	}
	_ = json.Unmarshal(data, &raw)
	for i, c := range schemas.Cases {
		questions, err := grad.DecisionQuestionsFromJSONSchema(c.JSONSchema)
		if _, isError := raw.Cases[i]["error_field"]; isError {
			var schemaErr *grad.DecisionSchemaError
			want := ""
			if c.ErrorField != nil {
				want = *c.ErrorField
			}
			if !errors.As(err, &schemaErr) || schemaErr.Field != want {
				t.Errorf("%s: %v", c.Name, err)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%s: %v", c.Name, err)
		}
		got := []map[string]any{}
		for _, q := range questions {
			got = append(got, map[string]any{"name": q.Name, "kind": q.Kind, "type": q.Type, "options": q.Options, "instructions": q.Instructions, "criteria": q.Criteria, "values": q.Values})
		}
		var want, have any
		_ = json.Unmarshal(c.Questions, &want)
		encoded, _ := json.Marshal(got)
		_ = json.Unmarshal(encoded, &have)
		if !reflect.DeepEqual(have, want) {
			t.Errorf("%s:\n got %s\nwant %s", c.Name, encoded, c.Questions)
		}
	}
}

func readJSON(t *testing.T, path string, out any) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, out); err != nil {
		t.Fatal(err)
	}
	return data
}

type Model string

const (
	Mini Model = "openai/gpt-5-mini"
	Full Model = "openai/gpt-5.5"
)

func (Model) Values() []Model { return []Model{Mini, Full} }

func TestTypedRouterChecksCandidates(t *testing.T) {
	f := newFake(t, cloudRoutes())
	c, _ := f.client()
	router := grad.Router[Model](c, "support-router", grad.RouterOptions{Timeout: 2 * time.Second})
	pick, err := router.Select(context.Background(), routerMessages, &grad.SelectOptions{Strict: true})
	if err != nil || pick.Model != Mini || pick.Version != "2026-12-03-1" {
		t.Fatalf("pick %+v %v", pick, err)
	}
	if !reflect.DeepEqual(router.Candidates, []string{string(Mini), string(Full)}) {
		t.Fatalf("candidates %v", router.Candidates)
	}
	if model := f.last("POST", "/v1/systemone").JSON(t)["model"]; model != "acme/support-router/2026-12-03-1" {
		t.Fatalf("model %v", model)
	}
	if pick, err := router.SelectAmong(context.Background(), routerMessages, []Model{Mini}, &grad.SelectOptions{Strict: true}); err != nil || pick == nil {
		t.Fatalf("among %v", err)
	}

	logger, buf := logs()
	drifted := grad.Router[Model](c, "acme/support-router", grad.RouterOptions{Candidates: []string{"openai/gpt-5.5", "anthropic/claude"}, Fallback: "openai/gpt-5.5", Logger: logger})
	if _, err := drifted.Info(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	pick, err = drifted.Select(context.Background(), routerMessages, nil)
	if err != nil || !pick.Fallback || pick.Model != Full || !strings.Contains(buf.String(), "anthropic/claude") {
		t.Fatalf("drift %+v %v %s", pick, err, buf.String())
	}
	if _, err := drifted.Select(context.Background(), routerMessages, &grad.SelectOptions{Strict: true}); !errors.Is(err, grad.ErrContractMismatch) {
		t.Fatalf("strict %v", err)
	}
	if check, err := grad.CheckRouter(context.Background(), c, "support-router", []string{"openai/gpt-5.5"}); err != nil || !check.OK() || len(check.Warnings) != 1 {
		t.Fatalf("check %+v %v", check, err)
	}
	if _, err := drifted.Select(context.Background(), routerMessages, &grad.SelectOptions{Candidates: []string{"x"}}); err == nil {
		t.Fatal("unknown per-call candidate accepted")
	}

	down := cloudRoutes()
	down["POST /v1/systemone"] = jsonValue(503, map[string]any{"error": map[string]any{"message": "down"}})
	g := newFake(t, down)
	c2, _ := g.client()
	logger, _ = logs()
	untyped := c2.Router("support-router", grad.RouterOptions{Logger: logger, Timeout: 2 * time.Second})
	if pick, err := untyped.Select(context.Background(), routerMessages, nil); err != nil || pick.Model != "openai/gpt-5.5" || !pick.Fallback {
		t.Fatalf("trained fallback %+v %v", pick, err)
	}
	dead := newFake(t, map[string]route{"GET /v1/whoami": jsonValue(500, map[string]any{"error": map[string]any{"message": "boom"}})})
	c3, _ := dead.client()
	if _, err := c3.Router("acme/support-router", grad.RouterOptions{}).Select(context.Background(), routerMessages, nil); err == nil || !strings.Contains(err.Error(), "Fallback") {
		t.Fatalf("no fallback %v", err)
	}
}

func deployRoutes(cloud bool, pending, busy int, outcome string, promote int) (map[string]route, *atomic.Int32, *atomic.Int32) {
	var publishes, promotes atomic.Int32
	mode := "cloud"
	if !cloud {
		mode = "self-hosted"
	}
	version := func(outcome string) map[string]any {
		q := map[string]any{"outcome": outcome}
		if outcome == "rejected" {
			q["detail"] = "head is not finite"
		}
		return map[string]any{"id": triageVersion, "name": "2026-12-03-1", "model": "support-triage", "adapter": map[string]any{}, "qualification": q}
	}
	return map[string]route{
		"GET /v1/whoami":                          jsonValue(200, map[string]any{"workspace_id": routerWS, "deployment_mode": mode}),
		"GET /api/v1/credentials/current":         jsonValue(200, map[string]any{"workspace_id": routerWS, "organization_slug": "acme"}),
		"GET /v1/artifacts/support-triage@latest": jsonValue(200, map[string]any{"id": "support-triage@2026-12-03-1", "name": "support-triage", "format": "decision_bundle"}),
		"GET /v1/runs/run_1":                      jsonValue(200, map[string]any{"id": "run_1", "status": "completed", "artifact_id": "support-triage@latest"}),
		"GET /v1/runs/run_2":                      jsonValue(200, map[string]any{"id": "run_2", "status": "running", "artifact_id": nil}),
		"GET /v1/runs/support-triage":             jsonValue(404, map[string]any{"code": "run_not_found", "detail": "Run not found."}),
		"POST " + triageTask + "/versions": func(w http.ResponseWriter, r *http.Request, b []byte) {
			n := int(publishes.Add(1))
			status, o := 200, outcome
			if n == 1 {
				status = 201
			}
			if n <= pending {
				o = "pending"
			}
			jsonValue(status, version(o))(w, r, b)
		},
		"PUT " + triageTask + "/production": func(w http.ResponseWriter, r *http.Request, b []byte) {
			n := int(promotes.Add(1))
			switch {
			case n <= busy:
				jsonValue(503, map[string]any{"code": "qualification_unavailable", "detail": "No serving capacity."})(w, r, b)
			case promote != 200:
				jsonValue(promote, map[string]any{"code": "qualification_failed", "detail": "runtime refused it"})(w, r, b)
			default:
				jsonValue(200, map[string]any{"id": "t", "production_version_id": triageVersion})(w, r, b)
			}
		},
	}, &publishes, &promotes
}

func TestDeploy(t *testing.T) {
	ctx := context.Background()
	fast := &grad.DeployOptions{PollInterval: time.Millisecond}
	routes, publishes, promotes := deployRoutes(true, 2, 1, "passed", 200)
	f := newFake(t, routes)
	c, _ := f.client()
	dep, err := c.Deploy(ctx, "support-triage@latest", fast)
	if err != nil || dep.Status != "serving" || dep.Model != "support-triage" || dep.Info.Task != dep.Model || dep.Version != "2026-12-03-1" || dep.Kind != "decision" || dep.ServedAs != "acme/support-triage" || dep.Ref != "support-triage@2026-12-03-1" || dep.Created {
		t.Fatalf("deploy %+v %v", dep, err)
	}
	if publishes.Load() != 3 || promotes.Load() != 2 {
		t.Fatalf("publishes %d promotes %d", publishes.Load(), promotes.Load())
	}
	if dep, err := c.Deploy(ctx, "run_1", &grad.DeployOptions{NoPromote: true, Version: "v1"}); err != nil || dep.Status != "available" {
		t.Fatalf("no promote %+v %v", dep, err)
	}
	if body := f.last("POST", triageTask+"/versions").JSON(t); body["name"] != "v1" {
		t.Fatalf("body %v", body)
	}
	if dep, err := c.Deploy(ctx, "support-triage", nil); err != nil || dep.Status != "serving" {
		t.Fatalf("by name %+v %v", dep, err)
	}
	var deployErr *grad.DeployError
	if _, err := c.Deploy(ctx, "run_2", nil); !errors.As(err, &deployErr) || deployErr.Code != grad.RunHasNoArtifact {
		t.Fatalf("run_2 %v", err)
	}
	if _, err := c.Deploy(ctx, " ", nil); err == nil {
		t.Fatal("empty ref accepted")
	}

	for _, tc := range []struct {
		pending, busy, promote int
		outcome                string
		opts                   *grad.DeployOptions
		code                   string
		status                 string
	}{
		{9, 9, 200, "passed", &grad.DeployOptions{NoWait: true}, "", "pending"},
		{0, 0, 200, "rejected", nil, grad.DeployRejected, ""},
		{0, 0, 409, "passed", nil, grad.DeployRejected, ""},
		{99, 0, 200, "passed", &grad.DeployOptions{Timeout: time.Nanosecond, PollInterval: time.Millisecond}, grad.DeployTimeout, ""},
		{0, 99, 200, "passed", &grad.DeployOptions{Timeout: time.Nanosecond, PollInterval: time.Millisecond}, grad.DeployTimeout, ""},
	} {
		routes, _, _ := deployRoutes(true, tc.pending, tc.busy, tc.outcome, tc.promote)
		f := newFake(t, routes)
		c, _ := f.client()
		dep, err := c.Deploy(ctx, "support-triage@latest", tc.opts)
		if tc.code == "" {
			if err != nil || dep.Status != tc.status || dep.ServedAs != "acme/support-triage/2026-12-03-1" {
				t.Errorf("%+v %v", dep, err)
			}
			continue
		}
		if !errors.As(err, &deployErr) || deployErr.Code != tc.code {
			t.Errorf("%s: %v", tc.code, err)
		}
	}
	routes, _, _ = deployRoutes(true, 0, 0, "passed", 403)
	f = newFake(t, routes)
	c, _ = f.client()
	if _, err := c.Deploy(ctx, "support-triage@latest", nil); err == nil || errors.As(err, &deployErr) {
		t.Fatalf("403 %v", err)
	}
	routes, _, _ = deployRoutes(false, 0, 0, "passed", 200)
	f = newFake(t, routes)
	c, _ = f.client()
	if _, err := c.Deploy(ctx, "support-triage@latest", nil); !errors.As(err, &deployErr) || deployErr.Code != grad.DeployUnavailable || len(f.requests()) != 1 {
		t.Fatalf("self-hosted %v", err)
	}
}

func contains(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

type Severity int

func (Severity) Values() []Severity { return []Severity{3, 1, 2} }

type Mood string

func (Mood) Values() []Mood { return []Mood{"calm", "annoyed", "furious"} }

func TestStructTagsBecomeQuestions(t *testing.T) {
	type Tags struct {
		Team     string   `json:"team" jsonschema:"enum=billing,enum=technical" grad_options:"billing=Charges, refunds" jsonschema_description:"Which team?"`
		Severity Severity `json:"severity" jsonschema_description:"How severe?" grad_options:"1=minor"`
		Mood     Mood     `json:"mood" grad:"ordinal" jsonschema_description:"Mood?"`
		Refund   *bool    `json:"refund" jsonschema:"description=Refund asked?" grad_options:"true=asks for money back"`
		Level    int      `jsonschema:"exclusiveMinimum=0,exclusiveMaximum=4,description=Level?"`
		Skipped  string   `json:"-"`
		private  bool     //nolint:unused
		Codes    []string `json:"codes,omitempty" jsonschema_description:"x"`
	}
	_, err := grad.DecisionQuestionsOf[Tags]()
	var schemaErr *grad.DecisionSchemaError
	if !errors.As(err, &schemaErr) || schemaErr.Field != "codes" || !strings.Contains(err.Error(), "array") {
		t.Fatalf("codes: %v", err)
	}
	type Good struct {
		Team     string   `json:"team" jsonschema:"enum=billing,enum=technical" grad_options:"billing=Charges, refunds" jsonschema_description:"Which team?"`
		Severity Severity `json:"severity" jsonschema_description:"How severe?" grad_options:"1=minor"`
		Mood     Mood     `json:"mood" grad:"ordinal" jsonschema_description:"Mood?"`
		Refund   *bool    `json:"refund" jsonschema:"description=Refund asked?" grad_options:"true=asks for money back"`
		Level    int      `jsonschema:"exclusiveMinimum=0,exclusiveMaximum=4,description=Level?"`
		Skipped  string   `json:"-"`
	}
	questions, err := grad.DecisionQuestionsOf[Good]()
	if err != nil {
		t.Fatal(err)
	}
	got, _ := json.Marshal(questions)
	want := `[{"Name":"team","Kind":"choice","Type":"choice","Options":["billing","technical"],"Instructions":"Which team?","Criteria":{"billing":"Charges, refunds","technical":null},"Values":["billing","technical"]},` +
		`{"Name":"severity","Kind":"score","Type":"score","Options":["0","1","2"],"Instructions":"How severe?","Criteria":["minor","2","3"],"Values":[1,2,3]},` +
		`{"Name":"mood","Kind":"score","Type":"score","Options":["0","1","2"],"Instructions":"Mood?","Criteria":["calm","annoyed","furious"],"Values":["calm","annoyed","furious"]},` +
		`{"Name":"refund","Kind":"yes_no","Type":"noul","Options":["true","false"],"Instructions":"Refund asked?","Criteria":{"true":"asks for money back"},"Values":[true,false]},` +
		`{"Name":"Level","Kind":"score","Type":"score","Options":["0","1","2"],"Instructions":"Level?","Criteria":["1","2","3"],"Values":[1,2,3]}]`
	if string(got) != want {
		t.Fatalf("got %s", got)
	}
	if q := questions[3].JSON(); q["type"] != "noul" || q["criteria"] == nil {
		t.Fatalf("json %v", q)
	}
	if _, err := grad.DecisionQuestionsOf[int](); err == nil {
		t.Fatal("non-struct accepted")
	}
	if _, err := grad.DecisionQuestionsFromJSONSchema([]byte("{")); err == nil {
		t.Fatal("bad JSON accepted")
	}
	deployErr := &grad.DeployError{GradError: &grad.GradError{Message: "x"}}
	if deployErr.Unwrap() == nil {
		t.Fatal("unwrap")
	}
}

func TestRecipesTakeTheSchemaAndCandidates(t *testing.T) {
	spec, err := grad.DecisionModelRecipe{Schema: grad.Schema[Triage]()}.RecipeSpec()
	if err != nil {
		t.Fatal(err)
	}
	got, _ := json.Marshal(spec.Questions)
	want := `{"category":{"type":"choice","instructions":"Which team should handle it?","criteria":{"account":null,"billing":null,"technical":null}},"escalate":{"type":"noul","instructions":"Does this ticket need a human right now?"},"urgency":{"type":"score","instructions":"How urgent is it?","criteria":["1","2","3","4","5"],"levels":[1,2,3,4,5]}}`
	if string(got) != want {
		t.Fatalf("questions %s", got)
	}
	router, err := grad.RouterRecipe{Candidates: grad.CandidatesOf[Model]()}.RecipeSpec()
	if err != nil || !reflect.DeepEqual(router.Models, []string{"openai/gpt-5-mini", "openai/gpt-5.5"}) {
		t.Fatalf("router %v %v", router.Models, err)
	}
	if _, err := (grad.RouterRecipe{Candidates: []string{"a/b", "c/d"}, Models: []string{"x/y", "z/w"}}).RecipeSpec(); err == nil {
		t.Fatal("two different candidate lists accepted")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("bad schema accepted")
		}
	}()
	type Bad struct {
		Note string `json:"note" jsonschema_description:"x"`
	}
	grad.Schema[Bad]()
}

func TestReviewRegressions(t *testing.T) {
	ctx := context.Background()
	// 2: a renumbered score scale is an error, not wording; levels are compared in order.
	type Renumbered struct {
		Urgency int `json:"urgency" jsonschema:"minimum=0,maximum=4" jsonschema_description:"How urgent is it?"`
	}
	f := newFake(t, decisionRoutes(nil))
	c, _ := f.client()
	renumbered, _ := grad.Decision[Renumbered](c, "support-triage")
	check, err := renumbered.Check(ctx)
	if err != nil || check.OK() || !strings.Contains(check.Errors[0], `urgency: trained on levels ["1","2","3","4","5"], your schema's are [0,1,2,3,4]`) {
		t.Fatalf("renumbered %+v %v", check, err)
	}
	adapter := func(levels []int) map[string]any {
		return map[string]any{"format": "decision_bundle", "questions": map[string]any{
			"urgency": map[string]any{"type": "score", "options": []string{"0", "1", "2", "3", "4"}, "instructions": "How urgent is it?", "criteria": []string{"calm", "b", "c", "d", "urgent"}, "levels": levels},
		}}
	}
	type Urgency struct {
		Urgency int `json:"urgency" jsonschema:"minimum=1,maximum=5" jsonschema_description:"How urgent is it?"`
	}
	f = newFake(t, decisionRoutes(adapter([]int{5, 4, 3, 2, 1})))
	c, _ = f.client()
	reversed, _ := grad.Decision[Urgency](c, "support-triage")
	if check, _ := reversed.Check(ctx); check.OK() {
		t.Fatal("reversed scale accepted")
	}
	f = newFake(t, decisionRoutes(adapter([]int{1, 2, 3, 4, 5})))
	c, _ = f.client()
	same, _ := grad.Decision[Urgency](c, "support-triage")
	if check, _ := same.Check(ctx); !check.OK() {
		t.Fatalf("same scale %v", check.Errors)
	}
	if r, err := same.Decide(ctx, "x", nil); err != nil || r.Data.Urgency != 3 {
		t.Fatalf("levels decide %+v %v", r, err)
	}
	contract, _ := same.Contract(ctx, false)
	if !reflect.DeepEqual(contract.Questions[0].Levels, []any{json.Number("1"), json.Number("2"), json.Number("3"), json.Number("4"), json.Number("5")}) && len(contract.Questions[0].Levels) != 5 {
		t.Fatalf("levels %v", contract.Questions[0].Levels)
	}

	// 3: default never hides a contract mismatch.
	type Drifted struct {
		Category string `json:"category" jsonschema:"enum=billing,enum=refunds" jsonschema_description:"Team?"`
	}
	f = newFake(t, decisionRoutes(nil))
	c, _ = f.client()
	drifted, _ := grad.Decision[Drifted](c, "support-triage")
	if _, err := drifted.Decide(ctx, "x", &grad.DecideOptions[Drifted]{Default: &Drifted{Category: "billing"}}); !errors.Is(err, grad.ErrContractMismatch) {
		t.Fatalf("default hid a mismatch: %v", err)
	}

	// 6 and 8: reserved names, and unbounded ints rejected before building the levels.
	for _, name := range grad.ReservedNames {
		var schemaErr *grad.DecisionSchemaError
		if _, err := grad.DecisionQuestionsFromJSONSchema([]byte(`{"type":"object","properties":{"` + name + `":{"type":"boolean","description":"x"}}}`)); !errors.As(err, &schemaErr) || schemaErr.Field != name {
			t.Errorf("%s accepted: %v", name, err)
		}
	}
	if _, err := grad.DecisionQuestionsFromJSONSchema([]byte(`{"type":"object","properties":{"n":{"type":"integer","minimum":0,"maximum":1000000000,"description":"N"}}}`)); err == nil || err.Error() != "Field 'n': a score needs 2 to 255 levels, got 1000000001." {
		t.Fatalf("unbounded %v", err)
	}

	// 7: no fallback yet: the first select waits for metadata and falls back to the trained one.
	slow := cloudRoutes()
	for key, h := range slow {
		if strings.HasPrefix(key, "GET ") {
			h := h
			slow[key] = func(w http.ResponseWriter, r *http.Request, b []byte) {
				time.Sleep(120 * time.Millisecond)
				h(w, r, b)
			}
		}
	}
	slow["POST /v1/systemone"] = jsonValue(503, map[string]any{"error": map[string]any{"message": "down"}})
	f = newFake(t, slow)
	c, _ = f.client()
	logger, _ := logs()
	pick, err := c.Router("support-router", grad.RouterOptions{Timeout: 300 * time.Millisecond, Logger: logger}).Select(ctx, routerMessages, nil)
	if err != nil || pick.Model != "openai/gpt-5.5" || !pick.Fallback {
		t.Fatalf("cold start %+v %v", pick, err)
	}

	// 10: a contract without wording reads the manifest.
	routes := decisionRoutes(nil)
	routes["GET "+triageTask+"/versions/"+triageVersion] = jsonValue(200, map[string]any{"id": triageVersion, "name": "2026-12-03-1",
		"adapter":  map[string]any{"format": "decision_bundle", "source": map[string]any{"artifact_id": "support-triage@2026-12-03-1"}},
		"contract": map[string]any{"kind": "decision", "decision": map[string]any{"questions": map[string]any{"category": map[string]any{"type": "choice", "options": []string{"billing", "technical", "account"}}}}}})
	f = newFake(t, routes)
	c, _ = f.client()
	type Category struct {
		Category string `json:"category" jsonschema:"enum=billing,enum=technical,enum=account" jsonschema_description:"Which team should handle it?"`
	}
	cat, _ := grad.Decision[Category](c, "support-triage")
	cat.Logger = logger
	if _, err := cat.Decide(ctx, "x", nil); err != nil {
		t.Fatal(err)
	}
	if got := f.last("POST", "/v1/systemone").JSON(t)["questions"].(map[string]any)["category"].(map[string]any)["instructions"]; got != "Which team should handle it? (trained)" {
		t.Fatalf("wording %v", got)
	}
}

func TestRecheckRegressions(t *testing.T) {
	ctx := context.Background()
	moodRoutes := func(criteria []any, levels any) map[string]route {
		q := map[string]any{"type": "score", "options": []string{}, "instructions": "How upset?", "criteria": criteria}
		options := make([]string, len(criteria))
		for i := range criteria {
			options[i] = fmt.Sprint(i)
		}
		q["options"] = options
		if levels != nil {
			q["levels"] = levels
		}
		return decisionRoutes(map[string]any{"format": "decision_bundle", "questions": map[string]any{"mood": q}})
	}
	type Ordinal struct {
		Mood string `json:"mood" jsonschema:"enum=low,enum=mid,enum=high" grad:"ordinal" jsonschema_description:"How upset?"`
	}
	type Described struct {
		Mood string `json:"mood" jsonschema:"enum=low,enum=mid,enum=high" grad:"ordinal" grad_options:"low=Calm;mid=Annoyed;high=Furious" jsonschema_description:"How upset?"`
	}
	type ZeroBased struct {
		Mood int `json:"mood" jsonschema:"minimum=0,maximum=2" jsonschema_description:"How upset?"`
	}
	type OneBased struct {
		Mood int `json:"mood" jsonschema:"minimum=1,maximum=3" jsonschema_description:"How upset?"`
	}
	check := func(routes map[string]route, schema any) *grad.ContractCheck {
		t.Helper()
		f := newFake(t, routes)
		c, _ := f.client()
		var got *grad.ContractCheck
		var err error
		switch schema.(type) {
		case Ordinal:
			h, _ := grad.Decision[Ordinal](c, "support-triage")
			got, err = h.Check(ctx)
		case Described:
			h, _ := grad.Decision[Described](c, "support-triage")
			got, err = h.Check(ctx)
		case ZeroBased:
			h, _ := grad.Decision[ZeroBased](c, "support-triage")
			got, err = h.Check(ctx)
		case OneBased:
			h, _ := grad.Decision[OneBased](c, "support-triage")
			got, err = h.Check(ctx)
		}
		if err != nil {
			t.Fatalf("check: %v", err)
		}
		return got
	}
	// 1: a reversed text scale, other names on an undescribed ordinal, and reordered descriptions are errors.
	reversed := check(moodRoutes([]any{"high", "mid", "low"}, nil), Ordinal{})
	if reversed.OK() || !strings.Contains(reversed.Errors[0], `mood: trained on levels ["high","mid","low"], your schema's are ["low","mid","high"]`) {
		t.Fatalf("reversed %v", reversed.Errors)
	}
	for _, tc := range []struct {
		criteria []any
		schema   any
		ok       bool
	}{
		{[]any{"calm", "annoyed", "furious"}, Ordinal{}, false},
		{[]any{"low", "mid", "high"}, Ordinal{}, true},
		{[]any{"Calm", "Annoyed", "Furious"}, Described{}, true},
		{[]any{"Furious", "Annoyed", "Calm"}, Described{}, false},
		// 1: a partly described numeric scale is checked by its numbers.
		{[]any{"1 - calm", "2", "3"}, ZeroBased{}, false},
		{[]any{"1 - calm", "2", "3: furious"}, OneBased{}, true},
		{[]any{"0 issues", "1-2 issues", "3+ issues"}, ZeroBased{}, true},
		{[]any{0, 1, 2}, ZeroBased{}, true},
	} {
		if got := check(moodRoutes(tc.criteria, nil), tc.schema); got.OK() != tc.ok {
			t.Errorf("%v with %T: ok=%v, want %v (%v)", tc.criteria, tc.schema, got.OK(), tc.ok, got.Errors)
		}
	}

	// 4: malformed levels are an error, not dropped.
	for _, levels := range []any{[]int{1, 2}, "123", []int{1, 2, 3, 4}} {
		f := newFake(t, moodRoutes([]any{"a", "b", "c"}, levels))
		c, _ := f.client()
		m, _ := c.Model("support-triage")
		if _, err := m.Contract(ctx, false); err == nil || !strings.Contains(err.Error(), "malformed levels") {
			t.Errorf("levels %v: %v", levels, err)
		}
	}

	// 5: a failed metadata load falls back at once, without another load, until the backoff passes.
	routes := cloudRoutes()
	task := "GET /api/v1/workspaces/" + routerWS + "/models/support-router"
	routes[task] = jsonValue(503, map[string]any{"error": map[string]any{"message": "down"}})
	f := newFake(t, routes)
	c, _ := f.client()
	logger, _ := logs()
	router := c.Router("support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Timeout: time.Second, Logger: logger})
	if pick, err := router.Select(ctx, routerMessages, nil); err != nil || !pick.Fallback {
		t.Fatalf("first %+v %v", pick, err)
	}
	loads := f.count("GET", "/api/v1/workspaces/"+routerWS+"/models/support-router")
	started := time.Now()
	for i := 0; i < 5; i++ {
		if pick, err := router.Select(ctx, routerMessages, nil); err != nil || !pick.Fallback {
			t.Fatalf("backoff %+v %v", pick, err)
		}
	}
	if elapsed := time.Since(started); elapsed > 100*time.Millisecond {
		t.Fatalf("backoff calls took %v", elapsed)
	}
	if got := f.count("GET", "/api/v1/workspaces/"+routerWS+"/models/support-router"); got != loads {
		t.Fatalf("loads %d -> %d", loads, got)
	}
}
