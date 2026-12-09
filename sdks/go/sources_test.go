package grad_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"reflect"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

func parityResponse(t *testing.T, key string) map[string]any {
	t.Helper()
	return wireMap(t, "sdk-parity.json")["responses"].(map[string]any)[key].(map[string]any)
}

func noContent() route {
	return func(w http.ResponseWriter, _ *http.Request, _ []byte) { w.WriteHeader(http.StatusNoContent) }
}

func problemWith(status int, code string, extra map[string]any) route {
	return func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		body := map[string]any{"type": "about:blank", "title": "x", "status": status, "detail": code + " detail", "code": code, "request_id": "req_" + code}
		for k, v := range extra {
			body[k] = v
		}
		raw, _ := json.Marshal(body)
		w.Header().Set("Content-Type", "application/problem+json")
		w.WriteHeader(status)
		_, _ = w.Write(raw)
	}
}

func TestSourceRepairAndPinnedRecord(t *testing.T) {
	ctx := context.Background()
	job := map[string]any{"id": "imp_1", "dataset": "support-prod", "status": "completed",
		"dataset_version": 3, "sync": map[string]any{"updated_rows": 1}}
	start := "2026-12-01T10:00:00Z"
	end := "2026-12-01T11:00:00Z"
	f := newFake(t, map[string]route{
		"GET /v1/integrations/langfuse-prod":     jsonValue(200, parityResponse(t, "integration")),
		"POST /v1/datasets/support-prod/sources": jsonValue(201, parityResponse(t, "source")),
		"POST /v1/sources/src_01J9X/sync":        jsonValue(202, map[string]any{"id": "imp_1", "dataset": "support-prod", "status": "queued", "sync_request": map[string]any{"disposition": "queued"}}),
		"GET /v1/imports/imp_1":                  jsonValue(200, job),
		"GET /v1/datasets/support-prod":          jsonValue(200, map[string]any{"name": "support-prod", "ready_version": 3}),
		"GET /v1/datasets/support-prod/versions": jsonValue(200, map[string]any{"data": []any{map[string]any{"version": 3, "state": "ready", "kind": "sync", "counts": map[string]any{"updated_rows": 1}}}}),
		"GET /v1/datasets/support-prod/records":  jsonValue(200, map[string]any{"data": []any{map[string]any{"id": "trace-1", "raw": map[string]any{"mapper_version": 1}}}}),
	})
	c, _ := f.client()
	integration, err := c.Integrations.Get(ctx, "langfuse-prod")
	if err != nil {
		t.Fatal(err)
	}
	source, err := c.Sources.Create(ctx, grad.DatasetName("support-prod"), grad.SourceParams{Integration: integration})
	if err != nil {
		t.Fatal(err)
	}
	done, err := source.Sync(ctx, grad.RepairRange(start, end)).Wait(ctx)
	if err != nil || done.Sync == nil || done.Sync.UpdatedRows != 1 || done.SyncRequest == nil || done.SyncRequest.Disposition != "queued" {
		t.Fatalf("repair: %+v, %v", done, err)
	}
	want := map[string]any{"from": start, "to": end, "full": false}
	if got := f.last("POST", "/v1/sources/src_01J9X/sync").JSON(t); !reflect.DeepEqual(got, want) {
		t.Fatalf("repair body %v", got)
	}
	versions := 0
	for v, err := range c.Datasets.Versions(ctx, "support-prod") {
		if err != nil || v.Counts == nil || v.Counts.UpdatedRows == nil || *v.Counts.UpdatedRows != 1 {
			t.Fatalf("versions: %+v, %v", v, err)
		}
		versions++
	}
	if versions != 1 {
		t.Fatalf("got %d versions", versions)
	}
	version := 3
	record, err := c.Datasets.Record(ctx, "support-prod", "trace-1", grad.RecordOptions{Version: &version, IncludeRaw: true})
	if err != nil || record == nil || record.Raw["mapper_version"] != float64(1) {
		t.Fatalf("record: %+v, %v", record, err)
	}
	if got := f.last("GET", "/v1/datasets/support-prod/records").Query; got != "id=trace-1&include_raw=true&limit=1&version=3" {
		t.Fatalf("record query %s", got)
	}
	if _, err := source.Sync(ctx, grad.ReplayMapping()).Result(); err != nil {
		t.Fatal(err)
	}
	if got := f.last("POST", "/v1/sources/src_01J9X/sync").JSON(t); !reflect.DeepEqual(got, map[string]any{"full": false, "replay": true}) {
		t.Fatalf("replay body %v", got)
	}
}

func TestIntegrations(t *testing.T) {
	ctx := context.Background()
	integration := parityResponse(t, "integration")
	usedBy := integration["used_by"]
	f := newFake(t, map[string]route{
		"POST /v1/integrations":                    jsonValue(201, integration),
		"GET /v1/integrations/langfuse-prod":       jsonValue(200, integration),
		"GET /v1/integrations":                     jsonValue(200, map[string]any{"data": []any{integration}, "next_cursor": nil}),
		"PATCH /v1/integrations/langfuse-prod":     jsonValue(200, integration),
		"POST /v1/integrations/langfuse-prod/test": jsonValue(200, integration),
		"DELETE /v1/integrations/unused":           noContent(),
		"DELETE /v1/integrations/langfuse-prod":    problemWith(409, "integration_in_use", map[string]any{"used_by": usedBy}),
	})
	c, _ := f.client()

	lf, err := c.Integrations.Create(ctx, grad.IntegrationParams{Provider: "langfuse", Name: "langfuse-prod", Host: "https://cloud.langfuse.com",
		Credentials: grad.Credentials{PublicKey: "pk-lf-fake", SecretKey: "sk-lf-fake"}})
	if err != nil || lf.Name != "langfuse-prod" || lf.Provider != "langfuse" {
		t.Fatalf("create: %v %+v", err, lf)
	}
	want := map[string]any{"provider": "langfuse", "name": "langfuse-prod", "host": "https://cloud.langfuse.com",
		"credentials": map[string]any{"public_key": "pk-lf-fake", "secret_key": "sk-lf-fake"}}
	if got := f.last("POST", "/v1/integrations").JSON(t); !reflect.DeepEqual(got, want) {
		t.Fatalf("create body %v", got)
	}
	if _, err := c.Integrations.Create(ctx, grad.IntegrationParams{Provider: "mlflow", Host: "https://mlflow.internal"}); err != nil {
		t.Fatal(err)
	}
	if got := f.last("POST", "/v1/integrations").JSON(t); !reflect.DeepEqual(got, map[string]any{"provider": "mlflow", "host": "https://mlflow.internal"}) {
		t.Fatalf("no credentials, no name: %v", got)
	}
	if _, err := c.Integrations.Create(ctx, grad.IntegrationParams{}); err == nil {
		t.Fatal("a provider is required")
	}

	if err := lf.Test(ctx); err != nil || lf.Status != "failing" || lf.LastError == nil {
		t.Fatalf("test: %v %+v", err, lf.Integration)
	}
	if f.count("POST", "/v1/integrations/langfuse-prod/test") != 1 {
		t.Fatal("test call")
	}

	// Rotation sends only the fields given; a reset host is an explicit null.
	if err := lf.Update(ctx, grad.IntegrationUpdate{Credentials: &grad.Credentials{SecretKey: "sk-lf-new"}}); err != nil {
		t.Fatal(err)
	}
	if got := f.last("PATCH", "/v1/integrations/langfuse-prod").JSON(t); !reflect.DeepEqual(got, map[string]any{"credentials": map[string]any{"secret_key": "sk-lf-new"}}) {
		t.Fatalf("rotate body %v", got)
	}
	reset := ""
	if _, err := c.Integrations.Update(ctx, "langfuse-prod", grad.IntegrationUpdate{Host: &reset}); err != nil {
		t.Fatal(err)
	}
	if got := f.last("PATCH", "/v1/integrations/langfuse-prod").JSON(t); !reflect.DeepEqual(got, map[string]any{"host": nil}) {
		t.Fatalf("reset host body %v", got)
	}

	if err := lf.Refresh(ctx); err != nil {
		t.Fatal(err)
	}
	var names []string
	for i, err := range c.Integrations.List(ctx, "langfuse") {
		if err != nil {
			t.Fatal(err)
		}
		names = append(names, i.Name)
	}
	if !reflect.DeepEqual(names, []string{"langfuse-prod"}) || f.last("GET", "/v1/integrations").Query != "provider=langfuse" {
		t.Fatalf("list %v %q", names, f.last("GET", "/v1/integrations").Query)
	}
	for range c.Integrations.List(ctx, "") {
	}
	if q := f.last("GET", "/v1/integrations").Query; q != "" {
		t.Fatalf("unfiltered list query %q", q)
	}

	if err := c.Integrations.Delete(ctx, "unused"); err != nil {
		t.Fatal(err)
	}
	err = lf.Delete(ctx)
	var conflict *grad.ConflictError
	if !errors.As(err, &conflict) || conflict.Code != "integration_in_use" {
		t.Fatalf("delete in use: %v", err)
	}
	usage, ok := grad.IntegrationUsageOf(err)
	if !ok || usage.Count != 2 || len(usage.Sources) != 1 || usage.Sources[0].Dataset != "support-prod" || usage.Runs[0].Name != "support-sft" {
		t.Fatalf("used_by %+v", usage)
	}
	if _, ok := grad.IntegrationUsageOf(errors.New("other")); ok {
		t.Fatal("no usage on other errors")
	}
}

func TestIntegrationDefaultResolution(t *testing.T) {
	ctx := context.Background()
	f := newFake(t, map[string]route{
		"POST /v1/datasets/one/sources":  jsonValue(201, parityResponse(t, "source")),
		"POST /v1/datasets/many/sources": problemWith(422, "integration_ambiguous", map[string]any{"integrations": []string{"langfuse", "langfuse-2"}}),
		"POST /v1/datasets/none/sources": problem(422, "integration_required"),
	})
	c, _ := f.client()

	// One integration of the provider: nothing names it, the server picks it.
	if _, err := c.Sources.Create(ctx, grad.DatasetName("one"), grad.SourceParams{Provider: grad.LangfuseSource{}}); err != nil {
		t.Fatal(err)
	}
	if got := f.last("POST", "/v1/datasets/one/sources").JSON(t); !reflect.DeepEqual(got, map[string]any{"provider": map[string]any{"kind": "langfuse"}}) {
		t.Fatalf("default body %v", got)
	}

	// Several: a ValidationError that lists them.
	_, err := c.Sources.Create(ctx, grad.DatasetName("many"), grad.SourceParams{Provider: grad.LangfuseSource{}})
	var invalid *grad.ValidationError
	if !errors.As(err, &invalid) || invalid.Code != "integration_ambiguous" {
		t.Fatalf("ambiguous: %v", err)
	}
	if got := grad.IntegrationChoicesOf(err); !reflect.DeepEqual(got, []string{"langfuse", "langfuse-2"}) {
		t.Fatalf("choices %v", got)
	}

	// None: integration_required.
	_, err = c.Sources.Create(ctx, grad.DatasetName("none"), grad.SourceParams{Provider: grad.LangSmithSource{}})
	if !errors.As(err, &invalid) || invalid.Code != "integration_required" || grad.IntegrationChoicesOf(err) != nil {
		t.Fatalf("required: %v", err)
	}
}

func TestSourcesThroughTheDataset(t *testing.T) {
	ctx := context.Background()
	source := parityResponse(t, "source")
	job := map[string]any{"id": "imp_7c1d", "workspace_id": "ws", "dataset": "support-prod", "status": "completed", "source": map[string]any{}, "connector": "auto",
		"attempt": 1, "imported_count": 3, "dropped_count": 0, "detected_scores": []any{}, "drop_reasons": []any{}, "dataset_version": 3, "error": nil, "created_at": "x", "updated_at": "x"}
	dataset := map[string]any{"id": "ds_1", "workspace_id": "ws", "name": "support-prod", "version": 3, "ready_version": 3, "record_count": 10, "metadata": map[string]any{}, "created_at": "x", "updated_at": "x"}
	f := newFake(t, map[string]route{
		"GET /v1/datasets/support-prod":          jsonValue(200, dataset),
		"POST /v1/datasets/support-prod/sources": jsonValue(201, source),
		"POST /v1/sources/src_01J9X/sync":        jsonValue(202, job),
		"GET /v1/imports/imp_7c1d":               jsonValue(200, job),
		"GET /v1/sources/src_01J9X":              jsonValue(200, source),
		"GET /v1/sources":                        jsonValue(200, map[string]any{"data": []any{source}, "next_cursor": nil}),
		"DELETE /v1/sources/src_01J9X":           noContent(),
		"POST /v1/datasets/c/sources":            problem(501, "source_unavailable"),
	})
	c, _ := f.client()

	d, err := c.Datasets.Get(ctx, "support-prod")
	if err != nil {
		t.Fatal(err)
	}
	src, err := d.AddSource(ctx, grad.SourceParams{
		Integration: grad.IntegrationName("bt"),
		Provider:    grad.BraintrustSource{Project: "support-bot", Filters: map[string]any{"tag": "prod"}},
		Schedule:    "*/15 * * * *",
	})
	if err != nil || src.ID != "src_01J9X" {
		t.Fatalf("add: %v", err)
	}
	want := map[string]any{"provider": map[string]any{"kind": "braintrust", "integration": "bt", "project": "support-bot", "filters": map[string]any{"tag": "prod"}}, "schedule": "*/15 * * * *"}
	if got := f.last("POST", "/v1/datasets/support-prod/sources").JSON(t); !reflect.DeepEqual(got, want) {
		t.Fatalf("add body %v", got)
	}

	done, err := src.Sync(ctx).Wait(ctx)
	if err != nil || done.Status != "completed" {
		t.Fatalf("sync: %v", err)
	}
	if got := f.last("POST", "/v1/sources/src_01J9X/sync").JSON(t); !reflect.DeepEqual(got, map[string]any{"full": false}) {
		t.Fatalf("sync body %v", got)
	}
	if err := src.Refresh(ctx); err != nil {
		t.Fatal(err)
	}
	n := 0
	for s, err := range d.Sources(ctx) {
		if err != nil || s.ID != "src_01J9X" {
			t.Fatalf("list: %v", err)
		}
		n++
	}
	if n != 1 || f.last("GET", "/v1/sources").Query != "dataset=support-prod" {
		t.Fatalf("list %d %q", n, f.last("GET", "/v1/sources").Query)
	}
	for range c.Sources.List(ctx, nil) {
	}
	if err := src.Remove(ctx); err != nil {
		t.Fatal(err)
	}

	if _, err := c.Sources.Create(ctx, grad.DatasetName("c"), grad.SourceParams{}); err == nil {
		t.Fatal("an integration or a provider is required")
	}
	_, err = c.Sources.Create(ctx, grad.DatasetName("c"), grad.SourceParams{Provider: grad.GradiatedSource{}})
	var apiErr *grad.APIError
	if !errors.As(err, &apiErr) || apiErr.Code != "source_unavailable" || apiErr.Status != 501 {
		t.Fatalf("cloud only: %v", err)
	}
}

func TestProviderBodies(t *testing.T) {
	ctx := context.Background()
	f := newFake(t, map[string]route{"POST /v1/datasets/d/sources": jsonValue(201, parityResponse(t, "source"))})
	c, _ := f.client()
	for _, tc := range []struct {
		p    grad.SourceProvider
		want map[string]any
	}{
		{grad.LangSmithSource{Project: "support"}, map[string]any{"kind": "langsmith", "project": "support"}},
		{grad.PostHogSource{Project: "123"}, map[string]any{"kind": "posthog", "project": "123"}},
		{grad.LangfuseSource{}, map[string]any{"kind": "langfuse"}},
		{grad.GradiatedSource{Tasks: []string{"t"}, Versions: []string{"v1"}, Filters: map[string]any{"trainable_only": true}},
			map[string]any{"kind": "gradiated", "filters": map[string]any{"tasks": []any{"t"}, "versions": []any{"v1"}, "trainable_only": true}}},
	} {
		if _, err := c.Sources.Create(ctx, grad.DatasetName("d"), grad.SourceParams{Provider: tc.p}); err != nil {
			t.Fatal(err)
		}
		if got := f.last("POST", "/v1/datasets/d/sources").JSON(t)["provider"]; !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("got %v want %v", got, tc.want)
		}
	}
}

func TestAddSourceWithIntegrationOnly(t *testing.T) {
	ctx := context.Background()
	f := newFake(t, map[string]route{
		"POST /v1/integrations":       jsonValue(201, parityResponse(t, "integration")),
		"POST /v1/datasets/d/sources": jsonValue(201, parityResponse(t, "source")),
	})
	c, _ := f.client()
	lf, err := c.Integrations.Create(ctx, grad.IntegrationParams{Provider: "langfuse", Credentials: grad.Credentials{PublicKey: "pk-fake", SecretKey: "sk-fake"}})
	if err != nil {
		t.Fatal(err)
	}
	src, err := c.Sources.Create(ctx, grad.DatasetName("d"), grad.SourceParams{
		Integration: lf,
		Filters:     map[string]any{"tags": []string{"prod"}, "has_feedback": true},
		Schedule:    "*/15 * * * *",
	})
	if err != nil || src.Provider.Integration == nil || *src.Provider.Integration != "langfuse-prod" {
		t.Fatalf("add: %v", err)
	}
	want := map[string]any{"provider": map[string]any{"integration": "langfuse-prod", "filters": map[string]any{"tags": []any{"prod"}, "has_feedback": true}}, "schedule": "*/15 * * * *"}
	if got := f.last("POST", "/v1/datasets/d/sources").JSON(t); !reflect.DeepEqual(got, want) {
		t.Fatalf("body %v", got)
	}
}

func TestFromHFSendsTheIntegration(t *testing.T) {
	ctx := context.Background()
	job := map[string]any{"id": "imp_1", "workspace_id": "ws", "dataset": "gated", "status": "queued", "source": map[string]any{}, "connector": "auto",
		"attempt": 0, "imported_count": 0, "dropped_count": 0, "detected_scores": []any{}, "drop_reasons": []any{}, "dataset_version": nil, "error": nil, "created_at": "x", "updated_at": "x"}
	dataset := map[string]any{"id": "ds_1", "workspace_id": "ws", "name": "gated", "version": 0, "record_count": 0, "metadata": map[string]any{}, "created_at": "x", "updated_at": "x"}
	f := newFake(t, map[string]route{"GET /v1/datasets/gated": jsonValue(200, dataset), "POST /v1/datasets/gated/imports": jsonValue(202, job)})
	c, _ := f.client()
	d, err := c.Datasets.Get(ctx, "gated")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.ImportHF(ctx, "org/gated", grad.HFOptions{Prompt: "q", Integration: grad.IntegrationName("hf")}).Result(); err != nil {
		t.Fatal(err)
	}
	src := f.last("POST", "/v1/datasets/gated/imports").JSON(t)["source"].(map[string]any)
	if src["integration"] != "hf" {
		t.Fatalf("source %v", src)
	}
	// Without one, nothing is sent: the server uses the only huggingface integration, or
	// public access.
	if _, err := d.ImportHF(ctx, "org/public", grad.HFOptions{Prompt: "q"}).Result(); err != nil {
		t.Fatal(err)
	}
	if src := f.last("POST", "/v1/datasets/gated/imports").JSON(t)["source"].(map[string]any); src["integration"] != nil {
		t.Fatalf("default source %v", src)
	}
}

func TestUsageList(t *testing.T) {
	ctx := context.Background()
	page := wireMap(t, "sdk-parity.json")["responses"].(map[string]any)["usage_page"].(map[string]any)
	calls := 0
	f := newFake(t, map[string]route{"GET /v1/usage": func(w http.ResponseWriter, r *http.Request, b []byte) {
		calls++
		if calls == 1 {
			jsonValue(200, map[string]any{"data": page["data"], "next_cursor": "c1"})(w, r, b)
			return
		}
		jsonValue(200, map[string]any{"data": []any{}, "next_cursor": nil})(w, r, b)
	}})
	c, _ := f.client()
	var got []string
	for u, err := range c.Usage.List(ctx, grad.WithUsagePageSize(5)) {
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, u.RefID)
	}
	if len(got) != 1 || f.last("GET", "/v1/usage").Query != "cursor=c1&limit=5" {
		t.Fatalf("usage %v %q", got, f.last("GET", "/v1/usage").Query)
	}
}

func TestUsageFiltersAndTimeBounds(t *testing.T) {
	ctx := context.Background()
	f := newFake(t, map[string]route{"GET /v1/usage": jsonValue(200, map[string]any{"data": []any{}, "next_cursor": nil})})
	c, _ := f.client()
	noon := time.Date(2026, 11, 2, 13, 30, 0, 0, time.FixedZone("CET", 3600))
	for _, err := range c.Usage.List(ctx, grad.WithUsageFrom(noon), grad.WithUsageTo(""), grad.WithUsageEval("eval_1"), grad.WithUsageKind(grad.UsageEval)) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if q := f.last("GET", "/v1/usage").Query; q != "eval_id=eval_1&from=2026-11-02T12%3A30%3A00Z&kind=eval" {
		t.Fatalf("query %q", q)
	}
	for _, err := range c.Usage.List(ctx, grad.WithUsageRun("trn_123"), grad.WithUsageKind(grad.UsageTrainer)) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if q := f.last("GET", "/v1/usage").Query; q != "kind=trainer&run_id=trn_123" {
		t.Fatalf("trainer usage query %q", q)
	}
}

func TestUsageSummary(t *testing.T) {
	ctx := context.Background()
	body := wireMap(t, "sdk-parity.json")["responses"].(map[string]any)["usage_summary"]
	f := newFake(t, map[string]route{"GET /v1/usage/summary": jsonValue(200, body)})
	c, _ := f.client()
	s, err := c.Usage.Summary(ctx, grad.WithUsageTo(time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)), grad.WithUsageGroupBy(grad.UsageByRecipe))
	if err != nil {
		t.Fatal(err)
	}
	if q := f.last("GET", "/v1/usage/summary").Query; q != "group_by=recipe&to=2026-12-01T00%3A00%3A00Z" {
		t.Fatalf("query %q", q)
	}
	if s.CostUSD != 0.0046 || s.ByKind[0].Kind != grad.UsageTeacher || *s.TopRuns[0].Name != "support-sft" || *s.GroupBy != grad.UsageByModel {
		t.Fatalf("summary %+v", s)
	}
	if _, err := c.Usage.Summary(ctx); err != nil {
		t.Fatal(err)
	}
	if q := f.last("GET", "/v1/usage/summary").Query; q != "" {
		t.Fatalf("default query %q", q)
	}
}

func TestSourceUpdateAndEffectiveFilters(t *testing.T) {
	ctx := context.Background()
	source := parityResponse(t, "source")
	f := newFake(t, map[string]route{
		"GET /v1/sources/src_01J9X":   jsonValue(200, source),
		"PATCH /v1/sources/src_01J9X": jsonValue(200, source),
		"PATCH /v1/sources/bad":       problem(422, "source_filter_unsupported"),
	})
	c, _ := f.client()
	src, err := c.Sources.Get(ctx, "src_01J9X")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(src.Filters(), map[string]any{"environment": []any{"production"}}) || src.SampleRate != 0.1 || src.RecordsToday != 4200 {
		t.Fatalf("effective filters %v %v %v", src.Filters(), src.SampleRate, src.RecordsToday)
	}
	none, cron := "", "*/5 * * * *"
	day := 0
	if err := src.Update(ctx, grad.SourceUpdate{Filters: map[string]any{}, Schedule: &cron, MaxRecordsPerDay: &day}); err != nil {
		t.Fatal(err)
	}
	if got := f.last("PATCH", "/v1/sources/src_01J9X").JSON(t); !reflect.DeepEqual(got, map[string]any{"filters": map[string]any{}, "schedule": cron, "max_records_per_day": nil}) {
		t.Fatalf("update body %v", got)
	}
	if _, err := c.Sources.Update(ctx, "src_01J9X", grad.SourceUpdate{Schedule: &none}); err != nil {
		t.Fatal(err)
	}
	if got := f.last("PATCH", "/v1/sources/src_01J9X").JSON(t); !reflect.DeepEqual(got, map[string]any{"schedule": nil}) {
		t.Fatalf("clear schedule %v", got)
	}
	var invalid *grad.ValidationError
	if _, err := c.Sources.Update(ctx, "bad", grad.SourceUpdate{Filters: map[string]any{"tag": "x"}}); !errors.As(err, &invalid) {
		t.Fatalf("unsupported filter: %v", err)
	}
	if _, err := c.Sources.Update(ctx, "a/b", grad.SourceUpdate{}); err == nil {
		t.Fatal("a bad id is refused")
	}
}
