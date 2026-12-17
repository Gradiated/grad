package grad_test

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

func gzipped(t *testing.T, s string) []byte {
	t.Helper()
	var b bytes.Buffer
	zw := gzip.NewWriter(&b)
	if _, err := zw.Write([]byte(s)); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func raw(b []byte) route {
	return func(w http.ResponseWriter, _ *http.Request, _ []byte) { _, _ = w.Write(b) }
}

func TestFilterSendsTheSampleAndWaitsForTheView(t *testing.T) {
	ctx := context.Background()
	pending := wireMap(t, "dataset.json")
	pending["name"], pending["version"], pending["ready_version"] = "logs-f-1", 1, 0
	ready := wireMap(t, "dataset.json")
	ready["name"], ready["version"], ready["ready_version"] = "logs-f-1", 1, 1
	f := newFake(t, map[string]route{
		"POST /v1/datasets/logs/filter": jsonValue(201, pending),
		"GET /v1/datasets/logs-f-1":     sequence(jsonValue(200, pending), jsonValue(200, ready)),
	})
	c, _ := f.client()
	view, err := c.Datasets.Filter(ctx, "logs", grad.FilterOptions{Metadata: map[string]any{"env": "prod"}, Sample: 25, Seed: 3})
	if err != nil || view.ReadyVersion != 1 {
		t.Fatalf("view %v %v", view, err)
	}
	body := f.last("POST", "/v1/datasets/logs/filter").JSON(t)
	want := map[string]any{"metadata": map[string]any{"env": "prod"}, "sample": map[string]any{"size": 25.0, "seed": 3.0}}
	if !reflect.DeepEqual(body, want) {
		t.Fatalf("body %v", body)
	}
	if n := f.count("GET", "/v1/datasets/logs-f-1"); n != 2 {
		t.Fatalf("polled the view %d times", n)
	}
}

func TestImportWaitWaitsForItsVersionToBeReadable(t *testing.T) {
	ctx := context.Background()
	done := wireMap(t, "import-job-completed.json")
	id := done["id"].(string)
	behind := wireMap(t, "dataset.json")
	behind["name"], behind["version"], behind["ready_version"] = "support-prod", 2, 1
	caught := wireMap(t, "dataset.json")
	caught["name"], caught["version"], caught["ready_version"] = "support-prod", 3, 2
	f := newFake(t, map[string]route{
		"GET /v1/imports/" + id:         jsonValue(200, done),
		"GET /v1/datasets/support-prod": sequence(jsonValue(200, behind), jsonValue(200, caught)),
	})
	c, _ := f.client()
	job, err := c.Imports.Wait(ctx, id)
	if err != nil || job.Status != "completed" {
		t.Fatalf("job %v %v", job, err)
	}
	if n := f.count("GET", "/v1/datasets/support-prod"); n != 2 {
		t.Fatalf("polled the dataset %d times", n)
	}
}

func TestDownloadWritesTheExportsFiles(t *testing.T) {
	ctx := context.Background()
	queued := map[string]any{"id": "dse_1", "dataset": "logs", "version": 4, "format": "jsonl", "status": "queued",
		"files": []any{}, "error": nil, "created_at": "x", "finished_at": nil}
	var srv string
	files := func(format string, names ...string) map[string]any {
		out := map[string]any{}
		for k, v := range queued {
			out[k] = v
		}
		list := []any{}
		for _, n := range names {
			list = append(list, map[string]any{"url": srv + "/files/" + n, "bytes": 1, "rows": 1})
		}
		out["status"], out["format"], out["files"] = "completed", format, list
		return out
	}
	routes := map[string]route{
		"GET /files/a.gz": raw(gzipped(t, "{\"id\":\"a\"}\n")),
		"GET /files/b.gz": raw(gzipped(t, "{\"id\":\"b\"}\n")),
		"GET /files/p0":   raw([]byte("PAR1-zero")),
		"GET /files/p1":   raw([]byte("PAR1-one")),
	}
	f := newFake(t, routes)
	srv = f.srv.URL
	c, _ := f.client()
	dir := t.TempDir()

	// JSONL: the gzip files are gunzipped into one file, in order.
	routes["POST /v1/datasets/logs/exports"] = jsonValue(202, queued)
	routes["GET /v1/datasets/logs/exports/dse_1"] = sequence(jsonValue(200, queued), jsonValue(200, files("jsonl", "a.gz", "b.gz")))
	out := filepath.Join(dir, "sub", "logs.jsonl")
	if got, err := c.Datasets.Download(ctx, "logs", out, grad.DownloadOptions{Version: 4}); err != nil || got != out {
		t.Fatalf("download %q %v", got, err)
	}
	if b, _ := os.ReadFile(out); string(b) != "{\"id\":\"a\"}\n{\"id\":\"b\"}\n" {
		t.Fatalf("jsonl %q", b)
	}
	// Compare with a normal export file so this works with restrictive umasks too.
	control := filepath.Join(filepath.Dir(out), "control")
	if err := os.WriteFile(control, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	mode := func(path string) os.FileMode {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		return info.Mode().Perm()
	}
	if got, want := mode(out), mode(control); got != want {
		t.Fatalf("download permissions %o, want %o", got, want)
	}
	body := f.last("POST", "/v1/datasets/logs/exports").JSON(t)
	if !reflect.DeepEqual(body, map[string]any{"format": "jsonl", "version": 4.0}) {
		t.Fatalf("body %v", body)
	}
	if h := f.last("GET", "/files/a.gz").Header.Get("Authorization"); h != "" {
		t.Fatalf("a presigned download carried credentials")
	}

	// .gz keeps the compression: the gzip members concatenate.
	routes["GET /v1/datasets/logs/exports/dse_1"] = jsonValue(200, files("jsonl", "a.gz", "b.gz"))
	gz := filepath.Join(dir, "logs.jsonl.gz")
	if _, err := c.Datasets.Download(ctx, "logs", gz, grad.DownloadOptions{}); err != nil {
		t.Fatal(err)
	}
	zf, _ := os.Open(gz)
	zr, err := gzip.NewReader(zf)
	if err != nil {
		t.Fatal(err)
	}
	var plain bytes.Buffer
	_, _ = plain.ReadFrom(zr)
	zf.Close()
	if plain.String() != "{\"id\":\"a\"}\n{\"id\":\"b\"}\n" {
		t.Fatalf("gz %q", plain.String())
	}

	// Parquet: several files go into a directory.
	routes["POST /v1/datasets/logs/exports"] = jsonValue(202, files("parquet", "p0", "p1"))
	routes["GET /v1/datasets/logs/exports/dse_1"] = jsonValue(200, files("parquet", "p0", "p1"))
	pq := filepath.Join(dir, "logs-parquet")
	_ = os.MkdirAll(pq, 0o755)
	_ = os.WriteFile(filepath.Join(pq, "part-00009.parquet"), []byte("stale"), 0o644) // an earlier, bigger download's
	for range 2 {                                                                     // a second download replaces the parts, never appends to them
		if _, err := c.Datasets.Download(ctx, "logs", pq, grad.DownloadOptions{Format: grad.DownloadParquet}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := os.Stat(filepath.Join(pq, "part-00009.parquet")); !os.IsNotExist(err) {
		t.Fatalf("a stale part survived: %v", err)
	}
	for i, want := range []string{"PAR1-zero", "PAR1-one"} {
		if b, _ := os.ReadFile(filepath.Join(pq, "part-0000"+itoa(i)+".parquet")); string(b) != want {
			t.Fatalf("part %d %q", i, b)
		}
	}

	t.Run("literal directory through symlink", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("Windows resolves .. lexically")
		}
		sub := filepath.Join(dir, "team", "sub")
		if err := os.MkdirAll(sub, 0o755); err != nil {
			t.Fatal(err)
		}
		link := filepath.Join(dir, "link")
		if err := os.Symlink(sub, link); err != nil {
			t.Fatal(err)
		}
		dest := link + "/../export[1]"
		if _, err := c.Datasets.Download(ctx, "logs", dest, grad.DownloadOptions{Format: grad.DownloadParquet}); err != nil {
			t.Fatal(err)
		}
		if b, err := os.ReadFile(filepath.Join(dir, "team", "export[1]", "part-00000.parquet")); err != nil || string(b) != "PAR1-zero" {
			t.Fatalf("misplaced part: %q, %v", b, err)
		}
	})

	// A failed export is an error; a bad format never reaches the server.
	failed := files("jsonl")
	failed["status"], failed["error"] = "failed", "boom"
	routes["POST /v1/datasets/logs/exports"] = jsonValue(202, failed)
	_, err = c.Datasets.Download(ctx, "logs", filepath.Join(dir, "x.jsonl"), grad.DownloadOptions{})
	var ge *grad.GradError
	if !errors.As(err, &ge) || ge.Code != "export_failed" {
		t.Fatalf("failed export: %v", err)
	}
	if _, err := c.Datasets.Download(ctx, "logs", "x", grad.DownloadOptions{Format: "csv"}); !errors.As(err, &ge) || ge.Code != "invalid_argument" {
		t.Fatalf("bad format: %v", err)
	}
}

// readyAt is dataset.json at version (ready): what an import's wait polls once its version folded.
func readyAt(t *testing.T, version int) route {
	d := wireMap(t, "dataset.json")
	d["version"], d["ready_version"] = version, version
	return jsonValue(200, d)
}

func TestDownloadFetchesEachFilesURLFreshAfterTheFirst(t *testing.T) {
	ctx := context.Background()
	var srv string
	export := func(names ...string) map[string]any {
		files := []any{}
		for _, n := range names {
			files = append(files, map[string]any{"url": srv + "/files/" + n, "bytes": 1, "rows": 1})
		}
		return map[string]any{"id": "dse_1", "dataset": "logs", "version": 1, "format": "jsonl", "status": "completed",
			"files": files, "error": nil, "created_at": "x", "finished_at": "x"}
	}
	routes := map[string]route{
		"GET /files/a": raw(gzipped(t, "{\"id\":\"a\"}\n")),
		"GET /files/b": raw(gzipped(t, "{\"id\":\"b\"}\n")),
	}
	f := newFake(t, routes)
	srv = f.srv.URL
	// The export as created lists an expired second URL; a fresh GET lists a live one.
	routes["POST /v1/datasets/logs/exports"] = jsonValue(202, export("a", "b-expired"))
	routes["GET /v1/datasets/logs/exports/dse_1"] = jsonValue(200, export("a2", "b"))
	c, _ := f.client()
	out := filepath.Join(t.TempDir(), "logs.jsonl")
	if _, err := c.Datasets.Download(ctx, "logs", out, grad.DownloadOptions{}); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(out); string(b) != "{\"id\":\"a\"}\n{\"id\":\"b\"}\n" {
		t.Fatalf("jsonl %q", b)
	}
	if f.count("GET", "/files/b-expired") != 0 || f.count("GET", "/files/a2") != 0 {
		t.Fatalf("used a stale or unneeded URL: %v", f.requests())
	}

	// Fail after the first part. The previous output and another download's stage survive.
	other := filepath.Join(filepath.Dir(out), ".grad-export-other.part")
	if err := os.WriteFile(other, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	routes["GET /files/b"] = raw([]byte("invalid gzip"))
	if _, err := c.Datasets.Download(ctx, "logs", out, grad.DownloadOptions{}); err == nil {
		t.Fatal("expected a gzip error")
	}
	if b, err := os.ReadFile(out); err != nil || string(b) != "{\"id\":\"a\"}\n{\"id\":\"b\"}\n" {
		t.Fatalf("previous export changed: %q, %v", b, err)
	}
	entries, err := os.ReadDir(filepath.Dir(out))
	if err != nil || len(entries) != 2 || entries[0].Name() != filepath.Base(other) {
		t.Fatalf("unexpected files after failure: %v, %v", entries, err)
	}
}

func TestConcurrentDownloadsStageTheirFilesIndependently(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	partTwoRequested := make(chan struct{})
	resumePartTwo := make(chan struct{})
	start := gzipped(t, "{\"id\":\"first\",\"part\":1}\n")
	finish := gzipped(t, "{\"id\":\"first\",\"part\":2}\n")
	second := gzipped(t, "{\"id\":\"second\"}\n")
	routes := map[string]route{
		"GET /files/first-1": raw(start),
		"GET /files/first-2": func(w http.ResponseWriter, r *http.Request, _ []byte) {
			close(partTwoRequested)
			select {
			case <-resumePartTwo:
				_, _ = w.Write(finish)
			case <-r.Context().Done():
			}
		},
		"GET /files/second": raw(second),
	}
	f := newFake(t, routes)
	export := func(name string, parts ...string) route {
		files := make([]map[string]any, 0, len(parts))
		for _, part := range parts {
			files = append(files, map[string]any{"url": f.srv.URL + "/files/" + part, "bytes": 1, "rows": 1})
		}
		return jsonValue(200, map[string]any{
			"id": "dse_" + name, "dataset": name, "version": 1, "format": "jsonl", "status": "completed",
			"files": files, "error": nil, "created_at": "x", "finished_at": nil,
		})
	}
	routes["POST /v1/datasets/first/exports"] = export("first", "first-1", "first-2")
	routes["GET /v1/datasets/first/exports/dse_first"] = export("first", "first-1", "first-2")
	routes["POST /v1/datasets/second/exports"] = export("second", "second")
	c, _ := f.client()
	path := filepath.Join(t.TempDir(), "logs.jsonl")
	done := make(chan error, 1)
	go func() {
		_, err := c.Datasets.Download(ctx, "first", path, grad.DownloadOptions{})
		done <- err
	}()
	select {
	case <-partTwoRequested:
	case <-ctx.Done():
		t.Fatal("first download did not reach its second part")
	}
	stages, err := os.ReadDir(filepath.Dir(path))
	if err != nil || len(stages) != 1 || !stages[0].IsDir() {
		t.Errorf("expected a private staging directory: %v, %v", stages, err)
	} else if info, err := stages[0].Info(); err != nil || (runtime.GOOS != "windows" && info.Mode().Perm()&0o077 != 0) {
		t.Errorf("incomplete export is exposed: %v, %v", info, err)
	}
	_, err = c.Datasets.Download(ctx, "second", path, grad.DownloadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil || string(got) != "{\"id\":\"second\"}\n" {
		t.Fatalf("second download: got %q, err %v", got, err)
	}
	close(resumePartTwo)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	got, err = os.ReadFile(path)
	if err != nil || string(got) != "{\"id\":\"first\",\"part\":1}\n{\"id\":\"first\",\"part\":2}\n" {
		t.Fatalf("last completed download: got %q, err %v", got, err)
	}
}
