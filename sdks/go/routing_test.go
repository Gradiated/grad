package grad_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

const (
	routerWS         = "0193a1b2-0000-7000-8000-000000000001"
	routerVersion    = "0193a1b2-0000-7000-8000-0000000000aa"
	routerGeneration = "0193a1b2-0000-7000-8000-0000000000ff"
)

var (
	routerMessages   = []map[string]any{{"role": "system", "content": "Be brief."}, {"role": "user", "content": "I was charged twice."}}
	routerCandidates = []string{"openai/gpt-5-mini", "openai/gpt-5.5"}
)

func routerAnswer(choice string, probs map[string]float64) route {
	return func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		w.Header().Set("X-Gradiated-Generation-Id", routerGeneration)
		w.Header().Set("X-Typesafe-Request-Id", "router-request")
		w.Header().Set("Server-Timing", "systemone;dur=12.5")
		jsonValue(200, map[string]any{
			"model":   "acme/support-router/2026-12-03-1",
			"answers": map[string]any{"model": map[string]any{"type": "choice", "choice": choice, "confidence": probs[choice], "probabilities": probs}},
			"usage":   map[string]any{"input_tokens": 31, "cached_input_tokens": 0, "output_tokens": 0},
		})(w, nil, nil)
	}
}

func cloudRoutes() map[string]route {
	return map[string]route{
		"GET /v1/whoami":                  jsonValue(200, map[string]any{"workspace_id": routerWS, "auth_kind": "api_key", "deployment_mode": "cloud", "capabilities": map[string]any{}}),
		"GET /api/v1/credentials/current": jsonValue(200, map[string]any{"workspace_id": routerWS, "organization_slug": "acme"}),
		"GET /api/v1/workspaces/" + routerWS + "/tasks/support-router": jsonValue(200, map[string]any{"id": "t", "name": "support-router", "production_version_id": routerVersion}),
		"GET /api/v1/workspaces/" + routerWS + "/tasks/support-router/versions/" + routerVersion: jsonValue(200, map[string]any{
			"id": routerVersion, "name": "2026-12-03-1",
			"adapter": map[string]any{"format": "router_bundle", "candidates": routerCandidates, "fallback_model": "openai/gpt-5.5"},
		}),
		"POST /v1/systemone": routerAnswer("openai/gpt-5-mini", map[string]float64{"openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97}),
	}
}

func logs() (*slog.Logger, *bytes.Buffer) {
	var buf bytes.Buffer
	return slog.New(slog.NewTextHandler(&buf, nil)), &buf
}

func TestRouterSelectSendsAChoiceQuestionAndReturnsTheDecision(t *testing.T) {
	f := newFake(t, cloudRoutes())
	c, _ := f.client()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Candidates: routerCandidates})
	pick, err := router.Select(context.Background(), routerMessages, nil)
	if err != nil {
		t.Fatal(err)
	}
	conf := 0.91
	serverMS := 12.5
	want := &grad.RouterSelection[string]{
		Model: "openai/gpt-5-mini", Confidence: &conf,
		Probabilities: map[string]float64{"openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97},
		ID:            routerGeneration, Version: "2026-12-03-1",
		DecisionID: routerGeneration, RouterVersion: "acme/support-router/2026-12-03-1",
		RequestID: "req_ok", Usage: &grad.ModelUsage{InputTokens: 31}, ServerLatencyMS: &serverMS,
	}
	if !reflect.DeepEqual(pick, want) {
		t.Fatalf("got %+v, want %+v", pick, want)
	}
	if n := f.count("POST", "/v1/systemone"); n != 1 {
		t.Fatalf("%d router requests, want 1", n)
	}
	req := f.last("POST", "/v1/systemone")
	if req.Header.Get("Authorization") != "Bearer grad_test_key" {
		t.Fatalf("authorization %q", req.Header.Get("Authorization"))
	}
	body := req.JSON(t)
	wantBody := map[string]any{
		"model":     "acme/support-router",
		"state":     []any{map[string]any{"role": "system", "content": "Be brief."}, map[string]any{"role": "user", "content": "I was charged twice."}},
		"questions": map[string]any{"model": map[string]any{"type": "choice", "criteria": []any{"openai/gpt-5-mini", "openai/gpt-5.5"}}},
	}
	if !reflect.DeepEqual(body, wantBody) {
		t.Fatalf("body %v", body)
	}
}

func TestRouterSelectNormalizesProviderRequests(t *testing.T) {
	data, err := os.ReadFile("../../spec/fixtures/router_inputs.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixture map[string]any
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	for _, provider := range []string{"openai_chat", "openai_responses", "anthropic", "gemini"} {
		t.Run(provider, func(t *testing.T) {
			f := newFake(t, cloudRoutes())
			c, _ := f.client()
			router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Candidates: routerCandidates})
			pick, err := router.Select(context.Background(), fixture[provider], &grad.SelectOptions{Strict: true, Candidates: routerCandidates[:1]})
			if err != nil || pick.Fallback {
				t.Fatalf("pick: %v, error: %v", pick, err)
			}
			body := f.last("POST", "/v1/systemone").JSON(t)
			if !reflect.DeepEqual(body["state"], fixture["state"]) {
				t.Fatalf("state = %v, want %v", body["state"], fixture["state"])
			}
		})
	}
}

func TestRouterSelectRejectsOpaqueProviderItemsBeforeFallback(t *testing.T) {
	f := newFake(t, cloudRoutes())
	c, _ := f.client()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Candidates: routerCandidates})
	_, err := router.Select(context.Background(), grad.ResponsesInput([]map[string]any{{"type": "item_reference", "id": "opaque"}}, ""), nil)
	if err == nil || !strings.Contains(err.Error(), "unsupported Responses input item") {
		t.Fatalf("error = %v", err)
	}
	if f.count("POST", "/v1/systemone") != 0 {
		t.Fatal("invalid history was sent to inference")
	}
}

func TestRouterSelectRestrictsCandidatesAndReadsDefaultsOnce(t *testing.T) {
	routes := cloudRoutes()
	f := newFake(t, routes)
	c, _ := f.client()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5"})
	for i := 0; i < 2; i++ {
		if _, err := router.Select(context.Background(), routerMessages, &grad.SelectOptions{Strict: true}); err != nil {
			t.Fatal(err)
		}
	}
	if f.count("GET", "/v1/whoami") != 1 || f.count("POST", "/v1/systemone") != 2 {
		t.Fatalf("requests %+v", f.requests())
	}
	criteria := f.last("POST", "/v1/systemone").JSON(t)["questions"].(map[string]any)["model"].(map[string]any)["criteria"]
	if !reflect.DeepEqual(criteria, []any{"openai/gpt-5-mini", "openai/gpt-5.5"}) {
		t.Fatalf("criteria %v", criteria)
	}
	info, err := router.Info(context.Background(), false)
	if err != nil || info.VersionID != routerVersion || info.FallbackModel != "openai/gpt-5.5" || !reflect.DeepEqual(info.Candidates, routerCandidates) {
		t.Fatalf("info %+v %v", info, err)
	}

	routes["POST /v1/systemone"] = routerAnswer("openai/gpt-5.5", map[string]float64{"openai/gpt-5.5": 0.97})
	pick, err := router.Select(context.Background(), routerMessages, &grad.SelectOptions{Candidates: []string{"openai/gpt-5.5"}, Strict: true})
	if err != nil || pick.Model != "openai/gpt-5.5" {
		t.Fatalf("pick %+v %v", pick, err)
	}
}

func TestRouterInfoWarnsWhenTheTrainedFallbackDiffers(t *testing.T) {
	f := newFake(t, cloudRoutes())
	c, _ := f.client()
	logger, buf := logs()
	if _, err := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5-mini", Logger: logger}).Info(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "trained=openai/gpt-5.5") {
		t.Fatalf("log %q", buf.String())
	}
}

func TestRouterSelectFailsOpen(t *testing.T) {
	hang := func(w http.ResponseWriter, r *http.Request, _ []byte) {
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}
	cases := []struct {
		name       string
		routes     map[string]route
		candidates []string
		reason     string
	}{
		{"busy", map[string]route{"POST /v1/systemone": jsonValue(429, map[string]any{"error": map[string]any{"message": "busy"}})}, routerCandidates, "HTTP 429: busy"},
		{"no capacity", map[string]route{"POST /v1/systemone": jsonValue(503, map[string]any{"error": map[string]any{"message": "no capacity"}})}, routerCandidates, "HTTP 503: no capacity"},
		{"unknown candidate", map[string]route{"POST /v1/systemone": jsonValue(400, map[string]any{"error": map[string]any{"message": "unknown candidate x"}})}, routerCandidates, "unknown candidate x"},
		{"timeout", map[string]route{"POST /v1/systemone": hang}, routerCandidates, "timed out"},
		{"not offered", map[string]route{"POST /v1/systemone": routerAnswer("openai/gpt-9", map[string]float64{"openai/gpt-9": 0.5})}, routerCandidates, "not offered"},
		{"missing answer", map[string]route{"POST /v1/systemone": jsonValue(200, map[string]any{"answers": map[string]any{}})}, routerCandidates, "missing"},
		{"not cloud", map[string]route{}, routerCandidates, "Gradiated Cloud only"},
		{"self-hosted", map[string]route{"GET /v1/whoami": jsonValue(200, map[string]any{"workspace_id": routerWS, "deployment_mode": "self-hosted"})}, nil, "Gradiated Cloud only"},
		{"metadata error", map[string]route{"GET /v1/whoami": jsonValue(500, map[string]any{"error": map[string]any{"message": "boom"}})}, nil, "HTTP 500"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := newFake(t, tc.routes)
			c, _ := f.client()
			logger, buf := logs()
			router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Candidates: tc.candidates, Timeout: 50 * time.Millisecond, Logger: logger})
			pick, err := router.Select(context.Background(), routerMessages, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !pick.Fallback || pick.Model != "openai/gpt-5.5" || !strings.Contains(pick.FallbackReason, tc.reason) {
				t.Fatalf("pick %+v", pick)
			}
			if !strings.Contains(buf.String(), tc.reason) {
				t.Fatalf("log %q lacks %q", buf.String(), tc.reason)
			}
			_, err = router.Select(context.Background(), routerMessages, &grad.SelectOptions{Strict: true})
			var routerErr *grad.RouterError
			if !errors.As(err, &routerErr) || !strings.Contains(err.Error(), tc.reason) {
				t.Fatalf("strict error %v", err)
			}
			if tc.name == "busy" && f.count("POST", "/v1/systemone") != 2 {
				t.Fatalf("select retried: %d requests", f.count("POST", "/v1/systemone"))
			}
		})
	}
}

func TestRouterRejectsInvalidArguments(t *testing.T) {
	f := newFake(t, cloudRoutes())
	c, _ := f.client()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "m"})
	if _, err := router.Select(context.Background(), nil, nil); err == nil {
		t.Fatal("empty messages accepted")
	}
	if _, err := router.Select(context.Background(), routerMessages, &grad.SelectOptions{Candidates: []string{"a", "a"}}); err == nil {
		t.Fatal("repeated candidates accepted")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("malformed name accepted")
		}
	}()
	c.Router("acme//support-router", grad.RouterOptions{})
}

func TestRouterRefreshesCandidatesAfterARejectedRequest(t *testing.T) {
	versions := [][]string{routerCandidates, {"openai/gpt-5.5", "anthropic/claude-sonnet-5-5"}}
	var mu sync.Mutex
	current, reads := versions[0], 0
	routes := cloudRoutes()
	routes["GET /api/v1/workspaces/"+routerWS+"/tasks/support-router/versions/"+routerVersion] = func(w http.ResponseWriter, r *http.Request, b []byte) {
		mu.Lock()
		candidates := versions[min(reads, len(versions)-1)]
		reads++
		mu.Unlock()
		jsonValue(200, map[string]any{"id": routerVersion, "name": "v", "adapter": map[string]any{"format": "router_bundle", "candidates": candidates, "fallback_model": "openai/gpt-5.5"}})(w, r, b)
	}
	routes["POST /v1/systemone"] = func(w http.ResponseWriter, r *http.Request, b []byte) {
		var body struct {
			Questions map[string]struct {
				Criteria []string `json:"criteria"`
			} `json:"questions"`
		}
		_ = json.Unmarshal(b, &body)
		mu.Lock()
		ok := reflect.DeepEqual(body.Questions["model"].Criteria, current)
		mu.Unlock()
		if !ok {
			jsonValue(400, map[string]any{"error": map[string]any{"message": "unknown candidate"}})(w, r, b)
			return
		}
		routerAnswer("openai/gpt-5.5", map[string]float64{"openai/gpt-5.5": 0.9, current[0]: 0.9})(w, r, b)
	}
	f := newFake(t, routes)
	c, _ := f.client()
	logger, _ := logs()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Logger: logger})
	ctx := context.Background()
	if pick, _ := router.Select(ctx, routerMessages, nil); pick.Fallback {
		t.Fatal("first select fell back")
	}
	mu.Lock()
	current = versions[1]
	mu.Unlock()
	if pick, _ := router.Select(ctx, routerMessages, nil); !pick.Fallback {
		t.Fatal("stale candidates were accepted")
	}
	if pick, _ := router.Select(ctx, routerMessages, nil); pick.Fallback {
		t.Fatal("candidates were not re-read")
	}
	if reads != 2 {
		t.Fatalf("%d metadata reads", reads)
	}
}

func slowCloudRoutes(delay time.Duration) map[string]route {
	routes := cloudRoutes()
	for key, h := range routes {
		if strings.HasPrefix(key, "GET ") {
			h := h
			routes[key] = func(w http.ResponseWriter, r *http.Request, b []byte) {
				select {
				case <-time.After(delay):
				case <-r.Context().Done():
					return
				}
				h(w, r, b)
			}
		}
	}
	return routes
}

func TestRouterMetadataLoadsUnderItsOwnBudget(t *testing.T) {
	f := newFake(t, slowCloudRoutes(110*time.Millisecond))
	c, _ := f.client()
	logger, _ := logs()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Timeout: 300 * time.Millisecond, Logger: logger})
	var got []bool
	for i := 0; i < 4; i++ {
		pick, _ := router.Select(context.Background(), routerMessages, nil)
		got = append(got, pick.Fallback)
	}
	if !got[0] || got[len(got)-1] {
		t.Fatalf("fallbacks %v: the first call waits out the load, a later one must use it", got)
	}
}

func TestRouterConcurrentCallersShareOneLoadAndKeepTheirDeadlines(t *testing.T) {
	f := newFake(t, slowCloudRoutes(2*time.Second))
	c, _ := f.client()
	logger, _ := logs()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Timeout: 300 * time.Millisecond, Logger: logger})
	start := time.Now()
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if pick, _ := router.Select(context.Background(), routerMessages, nil); !pick.Fallback {
				t.Error("answered without metadata")
			}
		}()
	}
	wg.Wait()
	if elapsed := time.Since(start); elapsed > 450*time.Millisecond {
		t.Fatalf("callers waited %v", elapsed)
	}
	if n := f.count("GET", "/v1/whoami"); n != 1 {
		t.Fatalf("%d metadata loads", n)
	}
}

func TestRouterPinsTheVersionAndSkipsMetadataWithCandidates(t *testing.T) {
	f := newFake(t, cloudRoutes())
	c, _ := f.client()
	pick, err := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5"}).Select(context.Background(), routerMessages, &grad.SelectOptions{Strict: true})
	if err != nil {
		t.Fatal(err)
	}
	if model := f.last("POST", "/v1/systemone").JSON(t)["model"]; model != "acme/support-router/2026-12-03-1" {
		t.Fatalf("sent model %v", model)
	}
	if pick.RouterVersion != "acme/support-router/2026-12-03-1" {
		t.Fatalf("router version %q", pick.RouterVersion)
	}
	g := newFake(t, cloudRoutes())
	c2, _ := g.client()
	if _, err := c2.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Candidates: routerCandidates}).Select(context.Background(), routerMessages, nil); err != nil {
		t.Fatal(err)
	}
	if n := g.count("POST", "/v1/systemone"); n != 1 || g.last("POST", "/v1/systemone").JSON(t)["model"] != "acme/support-router" {
		t.Fatalf("requests %+v", g.requests())
	}
}

func TestRouterFallsBackToAModelTheCallAllows(t *testing.T) {
	f := newFake(t, map[string]route{"POST /v1/systemone": jsonValue(503, map[string]any{"error": map[string]any{"message": "down"}})})
	c, _ := f.client()
	logger, _ := logs()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Candidates: []string{"openai/gpt-5-mini", "openai/gpt-5.5", "anthropic/claude"}, Logger: logger})
	ctx := context.Background()
	for _, tc := range []struct {
		opts *grad.SelectOptions
		want string
	}{
		{&grad.SelectOptions{Candidates: []string{"anthropic/claude"}}, "anthropic/claude"},
		{&grad.SelectOptions{Candidates: []string{"openai/gpt-5.5", "anthropic/claude"}}, "openai/gpt-5.5"},
		{&grad.SelectOptions{Fallback: "anthropic/claude"}, "anthropic/claude"},
	} {
		if pick, err := router.Select(ctx, routerMessages, tc.opts); err != nil || pick.Model != tc.want {
			t.Fatalf("%+v: %+v %v", tc.opts, pick, err)
		}
	}
	if _, err := router.Select(ctx, routerMessages, &grad.SelectOptions{Candidates: []string{"anthropic/claude"}, Fallback: "openai/gpt-5.5"}); err == nil {
		t.Fatal("a fallback outside the call's candidates was accepted")
	}
}
