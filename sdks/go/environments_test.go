package grad_test

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	grad "github.com/Gradiated/grad/sdks/go"
	"github.com/Gradiated/grad/sdks/go/generated"
)

func TestEnvironmentsPushPresignedUpload(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "Dockerfile"), []byte("FROM alpine:3.20\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	var uploaded []byte
	var sawPurpose string
	var sawUploadID string

	f := newFake(t, map[string]route{
		"POST /v1/uploads": func(w http.ResponseWriter, r *http.Request, body []byte) {
			var req generated.CreateUploadRequest
			if err := json.Unmarshal(body, &req); err != nil {
				t.Fatal(err)
			}
			sawPurpose = string(req.Purpose)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"upload_id":  req.SHA256,
				"method":     "PUT",
				"url":        "http://" + r.Host + "/blobs/uploads/" + req.SHA256,
				"headers":    map[string]string{"x-amz-checksum-sha256": req.SHA256},
				"expires_at": "2026-01-02T00:00:00Z",
			})
		},
		"PUT /blobs/uploads/*": func(w http.ResponseWriter, _ *http.Request, body []byte) {
			uploaded = append([]byte(nil), body...)
			w.WriteHeader(http.StatusOK)
		},
		"POST /v1/environments": func(w http.ResponseWriter, _ *http.Request, body []byte) {
			var req map[string]any
			if err := json.Unmarshal(body, &req); err != nil {
				t.Fatal(err)
			}
			if _, hasB64 := req["bundle_tar_gz_b64"]; hasB64 {
				t.Fatalf("expected upload_id flow without bundle_tar_gz_b64, got %v", req)
			}
			sawUploadID, _ = req["upload_id"].(string)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id":               "env_0123456789abcdef01234567",
				"workspace_id":     "ws_1",
				"name":             req["name"],
				"version":          "v1",
				"format":           "sandbox",
				"bundle_sha256":    sawUploadID,
				"bundle_bytes":     len(uploaded),
				"task_count":       1,
				"tasks_meta":       []any{},
				"default_spec":     map[string]any{},
				"requires_compose": false,
				"created_at":       "2026-01-01T00:00:00Z",
			})
		},
	})

	c, _ := f.client()
	env, err := c.Environments.Push(ctx, dir, grad.EnvironmentPushParams{
		Name:   "go-bench",
		Format: generated.EnvironmentFormatSandbox,
	})
	if err != nil {
		t.Fatalf("Push failed: %v", err)
	}
	if sawPurpose != "environment_bundle" {
		t.Fatalf("expected purpose=environment_bundle, got %q", sawPurpose)
	}
	if len(sawUploadID) != 64 {
		t.Fatalf("expected 64-char sha256 upload_id, got %q", sawUploadID)
	}
	if len(uploaded) == 0 {
		t.Fatalf("expected non-empty uploaded tarball")
	}
	if env.Name != "go-bench" {
		t.Fatalf("expected name=go-bench, got %q", env.Name)
	}
}
