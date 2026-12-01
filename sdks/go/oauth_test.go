package grad_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

func writeOAuthConfig(t *testing.T, path string, data map[string]any) {
	t.Helper()
	raw, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, append(raw, '\n'), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestOAuthPrecedenceAndBaseURLBinding(t *testing.T) {
	ctx := context.Background()
	var lastAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[]}`))
	}))
	defer srv.Close()

	cfgPath := filepath.Join(t.TempDir(), "config.json")
	writeOAuthConfig(t, cfgPath, map[string]any{
		"version": 1,
		"profiles": map[string]any{
			"cloud": map[string]any{
				"base_url":            srv.URL,
				"access_token":        "at_initial_secret",
				"refresh_token":       "rt_initial_secret",
				"expires_at":          "2099-01-01T00:00:00Z",
				"token_endpoint":      srv.URL + "/oauth/token",
				"revocation_endpoint": srv.URL + "/oauth/revoke",
				"oauth_client_id":     "grad-cli",
				"oauth_resource":      srv.URL,
				"oauth_scope":         "training offline_access",
			},
		},
	})

	emptyEnv := func(string) string { return "" }

	// OAuth-only profile authenticates with access_token and redacts String()/GoString().
	c := grad.NewClient(grad.WithProfile("cloud"), grad.WithConfigFile(cfgPath), grad.WithEnv(emptyEnv))
	if !c.APIKeyConfigured() {
		t.Fatal("expected APIKeyConfigured() == true for OAuth profile")
	}
	if strings.Contains(c.String(), "at_initial_secret") || strings.Contains(c.GoString(), "at_initial_secret") {
		t.Fatalf("String/GoString leaked OAuth token: %s", c.String())
	}
	if _, err := c.Models.List(ctx); err != nil {
		t.Fatalf("Models.List: %v", err)
	}
	if lastAuth != "Bearer at_initial_secret" {
		t.Fatalf("got Authorization %q, want Bearer at_initial_secret", lastAuth)
	}

	// Bound to profile's base_url: never sent to another host.
	cOther := grad.NewClient(grad.WithProfile("cloud"), grad.WithBaseURL("https://other.example"), grad.WithConfigFile(cfgPath), grad.WithEnv(emptyEnv))
	_, err := cOther.Models.List(ctx)
	if err == nil || !strings.Contains(err.Error(), "belongs to") {
		t.Fatalf("expected missing_api_key with belongs to note, got %v", err)
	}

	// GRAD_API_KEY env fallback beats OAuth profile token.
	cAlt := grad.NewClient(grad.WithProfile("cloud"), grad.WithConfigFile(cfgPath), grad.WithEnv(func(k string) string {
		if k == "GRAD_API_KEY" {
			return "grad_alt_env"
		}
		return ""
	}))
	if _, err := cAlt.Models.List(ctx); err != nil {
		t.Fatalf("Models.List with GRAD_API_KEY: %v", err)
	}
	if lastAuth != "Bearer grad_alt_env" {
		t.Fatalf("got Authorization %q, want Bearer grad_alt_env", lastAuth)
	}

	// GRADIATED_API_KEY beats GRAD_API_KEY and OAuth profile token.
	cPri := grad.NewClient(grad.WithProfile("cloud"), grad.WithConfigFile(cfgPath), grad.WithEnv(func(k string) string {
		switch k {
		case "GRAD_API_KEY":
			return "grad_alt_env"
		case "GRADIATED_API_KEY":
			return "grad_primary_env"
		default:
			return ""
		}
	}))
	if _, err := cPri.Models.List(ctx); err != nil {
		t.Fatalf("Models.List with GRADIATED_API_KEY: %v", err)
	}
	if lastAuth != "Bearer grad_primary_env" {
		t.Fatalf("got Authorization %q, want Bearer grad_primary_env", lastAuth)
	}

	// Explicit WithAPIKey beats everything.
	cArg := grad.NewClient(grad.WithProfile("cloud"), grad.WithAPIKey("grad_explicit"), grad.WithConfigFile(cfgPath), grad.WithEnv(func(k string) string {
		if k == "GRADIATED_API_KEY" {
			return "grad_primary_env"
		}
		return ""
	}))
	if _, err := cArg.Models.List(ctx); err != nil {
		t.Fatalf("Models.List with WithAPIKey: %v", err)
	}
	if lastAuth != "Bearer grad_explicit" {
		t.Fatalf("got Authorization %q, want Bearer grad_explicit", lastAuth)
	}
}

func TestOAuthPreExpiryRefreshAtomicWrite0600(t *testing.T) {
	ctx := context.Background()
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)

	var seenForm map[string]string
	var tokenAuth string
	var apiAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/oauth/token" {
			tokenAuth = r.Header.Get("Authorization")
			if err := r.ParseForm(); err != nil {
				t.Errorf("ParseForm: %v", err)
			}
			seenForm = map[string]string{
				"grant_type":    r.Form.Get("grant_type"),
				"refresh_token": r.Form.Get("refresh_token"),
				"client_id":     r.Form.Get("client_id"),
				"resource":      r.Form.Get("resource"),
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"access_token":"at_refreshed","refresh_token":"rt_rotated","expires_in":3600,"scope":"training offline_access read"}`))
			return
		}
		apiAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[]}`))
	}))
	defer srv.Close()

	cfgPath := filepath.Join(t.TempDir(), "config.json")
	writeOAuthConfig(t, cfgPath, map[string]any{
		"version": 1,
		"profiles": map[string]any{
			"default": map[string]any{
				"base_url":        srv.URL,
				"access_token":    "at_expiring",
				"refresh_token":   "rt_initial",
				"expires_at":      now.Add(30 * time.Second).Format(time.RFC3339),
				"token_endpoint":  srv.URL + "/oauth/token",
				"oauth_client_id": "grad-cli",
				"oauth_resource":  srv.URL,
				"trainer_key":     "keep_me",
			},
			"other": map[string]any{
				"base_url": "https://other.test",
				"api_key":  "grad_keep_other",
			},
		},
	})

	c := grad.NewClient(
		grad.WithConfigFile(cfgPath),
		grad.WithEnv(func(string) string { return "" }),
		grad.WithClock(func() time.Time { return now }),
	)
	if _, err := c.Models.List(ctx); err != nil {
		t.Fatalf("Models.List: %v", err)
	}
	if tokenAuth != "" {
		t.Fatalf("token endpoint received Authorization %q", tokenAuth)
	}
	if seenForm["grant_type"] != "refresh_token" || seenForm["refresh_token"] != "rt_initial" || seenForm["client_id"] != "grad-cli" || seenForm["resource"] != srv.URL {
		t.Fatalf("unexpected refresh form: %+v", seenForm)
	}
	if apiAuth != "Bearer at_refreshed" {
		t.Fatalf("API call got Authorization %q, want Bearer at_refreshed", apiAuth)
	}

	if runtime.GOOS != "windows" {
		info, err := os.Stat(cfgPath)
		if err != nil {
			t.Fatal(err)
		}
		if mode := info.Mode().Perm(); mode != 0o600 {
			t.Fatalf("config file mode = %o, want 0600", mode)
		}
	}
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	var saved map[string]any
	if err := json.Unmarshal(raw, &saved); err != nil {
		t.Fatal(err)
	}
	if saved["version"] != float64(1) {
		t.Fatalf("lost top-level version: %+v", saved)
	}
	profiles := saved["profiles"].(map[string]any)
	other := profiles["other"].(map[string]any)
	if other["api_key"] != "grad_keep_other" {
		t.Fatalf("lost other profile: %+v", other)
	}
	def := profiles["default"].(map[string]any)
	if def["trainer_key"] != "keep_me" || def["access_token"] != "at_refreshed" || def["refresh_token"] != "rt_rotated" || def["oauth_scope"] != "training offline_access read" {
		t.Fatalf("unexpected saved default profile: %+v", def)
	}
	if def["expires_at"] != now.Add(3600*time.Second).Format(time.RFC3339) {
		t.Fatalf("unexpected expires_at: %v", def["expires_at"])
	}
}

func TestOAuth401RetryOnceAndConcurrentDeduplication(t *testing.T) {
	ctx := context.Background()
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)

	// 1. 401 triggers refresh + single retry -> succeeds.
	var apiCalls, refreshCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/oauth/token" {
			refreshCalls.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"access_token":"at_v2","expires_in":3600}`))
			return
		}
		apiCalls.Add(1)
		if r.Header.Get("Authorization") == "Bearer at_initial" {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"code":"unauthorized","detail":"expired"}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[]}`))
	}))
	defer srv.Close()

	cfgPath := filepath.Join(t.TempDir(), "config.json")
	writeOAuthConfig(t, cfgPath, map[string]any{
		"profiles": map[string]any{
			"default": map[string]any{
				"base_url":       srv.URL,
				"access_token":   "at_initial",
				"refresh_token":  "rt_initial",
				"expires_at":     now.Add(time.Hour).Format(time.RFC3339),
				"token_endpoint": srv.URL + "/oauth/token",
			},
		},
	})
	c := grad.NewClient(grad.WithConfigFile(cfgPath), grad.WithEnv(func(string) string { return "" }), grad.WithClock(func() time.Time { return now }))
	if _, err := c.Models.List(ctx); err != nil {
		t.Fatalf("Models.List 401 retry: %v", err)
	}
	if apiCalls.Load() != 2 || refreshCalls.Load() != 1 {
		t.Fatalf("got api=%d refresh=%d, want 2, 1", apiCalls.Load(), refreshCalls.Load())
	}

	// 2. Persistent 401 after refresh stops without a second refresh.
	var apiCalls2, refreshCalls2 atomic.Int32
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/oauth/token" {
			refreshCalls2.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"access_token":"at_still_bad","expires_in":3600}`))
			return
		}
		apiCalls2.Add(1)
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"code":"unauthorized","detail":"revoked"}`))
	}))
	defer srv2.Close()

	cfgPath2 := filepath.Join(t.TempDir(), "config.json")
	writeOAuthConfig(t, cfgPath2, map[string]any{
		"profiles": map[string]any{
			"default": map[string]any{
				"base_url":       srv2.URL,
				"access_token":   "at_initial",
				"refresh_token":  "rt_initial",
				"expires_at":     now.Add(time.Hour).Format(time.RFC3339),
				"token_endpoint": srv2.URL + "/oauth/token",
			},
		},
	})
	c2 := grad.NewClient(grad.WithConfigFile(cfgPath2), grad.WithEnv(func(string) string { return "" }), grad.WithClock(func() time.Time { return now }))
	_, err := c2.Models.List(ctx)
	var authErr *grad.AuthenticationError
	if !errors.As(err, &authErr) {
		t.Fatalf("want AuthenticationError, got %v", err)
	}
	if apiCalls2.Load() != 2 || refreshCalls2.Load() != 1 {
		t.Fatalf("got api=%d refresh=%d, want 2, 1", apiCalls2.Load(), refreshCalls2.Load())
	}

	// 3. Concurrent refreshes deduplicate via mutex (single flight).
	var dedupRefreshes atomic.Int32
	srv3 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/oauth/token" {
			dedupRefreshes.Add(1)
			time.Sleep(30 * time.Millisecond)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"access_token":"at_dedup","refresh_token":"rt_dedup","expires_in":3600}`))
			return
		}
		if r.Header.Get("Authorization") != "Bearer at_dedup" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[]}`))
	}))
	defer srv3.Close()

	cfgPath3 := filepath.Join(t.TempDir(), "config.json")
	writeOAuthConfig(t, cfgPath3, map[string]any{
		"profiles": map[string]any{
			"default": map[string]any{
				"base_url":       srv3.URL,
				"access_token":   "at_expired",
				"refresh_token":  "rt_initial",
				"expires_at":     now.Add(-10 * time.Second).Format(time.RFC3339),
				"token_endpoint": srv3.URL + "/oauth/token",
			},
		},
	})
	c3 := grad.NewClient(grad.WithConfigFile(cfgPath3), grad.WithEnv(func(string) string { return "" }), grad.WithClock(func() time.Time { return now }))

	const workers = 6
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			_, err := c3.Models.List(ctx)
			if err != nil {
				errs <- err
			}
		}()
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent request failed: %v", err)
	}
	if dedupRefreshes.Load() != 1 {
		t.Fatalf("expected exactly 1 refresh call across %d goroutines, got %d", workers, dedupRefreshes.Load())
	}

	// 4. Refresh rejection (400 invalid_grant) returns AuthenticationError.
	srv4 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":"invalid_grant","error_description":"refresh token revoked"}`))
	}))
	defer srv4.Close()
	cfgPath4 := filepath.Join(t.TempDir(), "config.json")
	writeOAuthConfig(t, cfgPath4, map[string]any{
		"profiles": map[string]any{
			"default": map[string]any{
				"base_url":       srv4.URL,
				"access_token":   "at_expired",
				"refresh_token":  "rt_revoked",
				"expires_at":     now.Add(-10 * time.Second).Format(time.RFC3339),
				"token_endpoint": srv4.URL + "/oauth/token",
			},
		},
	})
	c4 := grad.NewClient(grad.WithConfigFile(cfgPath4), grad.WithEnv(func(string) string { return "" }), grad.WithClock(func() time.Time { return now }))
	_, err = c4.Models.List(ctx)
	var rejErr *grad.AuthenticationError
	if !errors.As(err, &rejErr) || rejErr.Code != "invalid_grant" {
		t.Fatalf("want AuthenticationError(invalid_grant), got %v", err)
	}
}

func TestOAuthCrossClientFlockPreventsRefreshTokenReuse(t *testing.T) {
	ctx := context.Background()
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)

	var mu sync.Mutex
	usedRTs := map[string]bool{}
	revoked := false
	refreshCount := 0
	apiCalls := 0

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/oauth/token" {
			_ = r.ParseForm()
			rt := r.FormValue("refresh_token")
			mu.Lock()
			if usedRTs[rt] || revoked {
				revoked = true
				mu.Unlock()
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"error":"invalid_grant","error_description":"refresh token reuse detected"}`))
				return
			}
			usedRTs[rt] = true
			refreshCount++
			mu.Unlock()
			time.Sleep(100 * time.Millisecond)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"access_token":"at_v2","refresh_token":"rt_v2","expires_in":3600}`))
			return
		}
		mu.Lock()
		isRevoked := revoked
		apiCalls++
		mu.Unlock()
		if isRevoked || r.Header.Get("Authorization") != "Bearer at_v2" {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"code":"unauthorized"}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[]}`))
	}))
	defer srv.Close()

	cfgPath := filepath.Join(t.TempDir(), "config.json")
	writeOAuthConfig(t, cfgPath, map[string]any{
		"profiles": map[string]any{
			"default": map[string]any{
				"base_url":       srv.URL,
				"access_token":   "at_v1",
				"refresh_token":  "rt_v1",
				"expires_at":     now.Add(-10 * time.Second).Format(time.RFC3339),
				"token_endpoint": srv.URL + "/oauth/token",
			},
		},
	})

	// Three independent clients sharing the same config.json race to refresh.
	const clients = 3
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, clients)
	for range clients {
		c := grad.NewClient(
			grad.WithConfigFile(cfgPath),
			grad.WithEnv(func(string) string { return "" }),
			grad.WithClock(func() time.Time { return now }),
		)
		wg.Add(1)
		go func(cl *grad.Client) {
			defer wg.Done()
			<-start
			if _, err := cl.Models.List(ctx); err != nil {
				errs <- err
			}
		}(c)
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent client failed: %v", err)
	}
	if revoked {
		t.Fatal("refresh token reuse was triggered across clients")
	}
	if refreshCount != 1 {
		t.Fatalf("expected 1 refresh across %d clients, got %d", clients, refreshCount)
	}
	if apiCalls != clients {
		t.Fatalf("expected %d API calls, got %d", clients, apiCalls)
	}
	if _, err := os.Stat(cfgPath + ".lock"); err != nil {
		t.Fatalf("expected sibling lockfile %s.lock to exist: %v", cfgPath, err)
	}
}
