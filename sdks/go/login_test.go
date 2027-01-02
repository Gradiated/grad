//go:build !windows

package grad_test

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
	"github.com/Gradiated/grad/sdks/go/generated"
)

func TestCLILogin(t *testing.T) {
	var seen []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Get("Authorization")
		if strings.HasPrefix(auth, "Bearer grada_") && r.URL.Path != "/TeamA//v1/base-models" {
			t.Error("API request changed the login path")
		}
		seen = append(seen, auth)
		w.Header().Set("Content-Type", "application/json")
		if auth == "Bearer grada_rejected" || auth == "Bearer grada_first" || auth == "Bearer grada_second" {
			w.WriteHeader(401)
		}
		fmt.Fprint(w, `{"data":[]}`)
	}))
	defer server.Close()
	home := t.TempDir()
	for _, key := range []string{"GRADIATED_API_KEY", "GRAD_API_KEY", "GRADIATED_BASE_URL", "GRADIATED_PROFILE"} {
		t.Setenv(key, "")
	}
	cli, err := filepath.Abs("../../spec/fixtures/auth/cli")
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", cli+":/bin:/usr/bin")
	t.Setenv("XDG_CONFIG_HOME", home)
	root := server.URL + "/TeamA/"
	t.Setenv("TEST_GRAD_URL", root)
	path := grad.DefaultConfigPath(os.Getenv)
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	config := fmt.Sprintf(`{"default_profile":"work","profiles":{"work":{"base_url":%q,"oauth_session_id":" fixture-session "}}}`, root+"/v1")
	if err := os.WriteFile(path, []byte(config), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GRADIATED_API_KEY", "ignored")
	t.Setenv("GRAD_API_KEY", "ignored")
	t.Setenv("GRAD_SDK_SESSION", "other")
	state := filepath.Join(home, "exchange")
	if err := os.WriteFile(state, []byte("guard"), 0600); err != nil {
		t.Fatal(err)
	}
	c := grad.NewClient(grad.WithEnv(func(key string) string {
		switch key {
		case "XDG_CONFIG_HOME":
			return home
		case "GRADIATED_BASE_URL":
			return strings.Replace(root+"/v1", "http:", "HtTp:", 1)
		}
		return ""
	}))
	for _, router := range []*grad.RouterHandle[string]{
		c.Router("acme/model", grad.RouterOptions{Fallback: "a", Candidates: []string{"a", "b"}}),
		c.Router("model", grad.RouterOptions{Fallback: "a"}),
		c.Router("model", grad.RouterOptions{}),
	} {
		for _, strict := range []bool{false, true} {
			pick, err := router.Select(context.Background(), routerMessages, &grad.SelectOptions{Strict: strict})
			var failure *grad.GradError
			if pick != nil || !errors.As(err, &failure) || failure.Code != "api_key_required" {
				t.Fatalf("router masked missing workspace key: pick=%v err=%v", pick, err)
			}
		}
	}
	model, err := c.Model("acme/model")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := model.Versions(context.Background()); err == nil || !strings.Contains(err.Error(), "GRADIATED_API_KEY") {
		t.Fatal("model discovery should require a workspace key")
	}
	if stateBytes, err := os.ReadFile(state); err != nil || string(stateBytes) != "guard" || len(seen) != 0 {
		t.Fatal("model discovery started login or sent a request")
	}
	for _, client := range []*grad.Client{c, c, c, grad.NewClient(grad.WithAPIKey("grad_key"))} {
		if _, err := client.Models.List(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("GRADIATED_API_KEY", "")
	t.Setenv("GRAD_API_KEY", "")
	var loginErr *grad.GradError
	if _, err := grad.NewClient().Models.List(context.Background()); !errors.As(err, &loginErr) || loginErr.Code != "login_unavailable" || !strings.Contains(err.Error(), "grad login") {
		t.Fatal("a failed login exchange should point to grad login")
	}
	if !strings.Contains(loginErr.Message, "grad --version") || !strings.Contains(loginErr.Message, "upgrade") {
		t.Fatal("login guidance should mention checking and upgrading the CLI")
	}
	if err := os.WriteFile(state, []byte("double"), 0600); err != nil {
		t.Fatal(err)
	}
	twice := grad.NewClient()
	if _, err := twice.Models.List(context.Background()); err == nil {
		t.Fatal("expected second 401")
	}
	if _, err := twice.Models.List(context.Background()); !errors.As(err, &loginErr) || loginErr.Code != "login_unavailable" {
		t.Fatal("must not fall back to the rejected replay grant")
	}

	if err := os.WriteFile(state, []byte("pause"), 0600); err != nil {
		t.Fatal(err)
	}
	renewing := grad.NewClient()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, err := renewing.Models.List(ctx)
		done <- err
	}()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if _, err := os.Stat(state + ".started"); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("login helper never started")
		}
		time.Sleep(10 * time.Millisecond)
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected cancellation, got %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("request blocked on login after cancellation")
	}
	if err := os.WriteFile(state+".continue", nil, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := renewing.Models.List(context.Background()); err != nil {
		t.Fatal(err)
	}

	for name, script := range map[string]string{
		"inherited pipes do not strand renewal":    "sleep 5 &\nexit 1",
		"invalid readiness stops a stalled helper": "printf x\nexec sleep 5",
	} {
		t.Run(name, func(t *testing.T) {
			t.Setenv("PATH", home+":/bin:/usr/bin")
			if err := os.WriteFile(filepath.Join(home, "grad"), []byte("#!/bin/sh\n"+script+"\n"), 0700); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			if _, err := grad.NewClient().Models.List(ctx); !errors.As(err, &loginErr) || loginErr.Code != "login_unavailable" {
				t.Fatal("expected the launcher failure before the caller deadline")
			}
		})
	}
	// An unrelated malformed login hint must not disable a saved API key.
	config = fmt.Sprintf(`{"profiles":{"default":{"base_url":%q,"api_key":"grad_saved","oauth_session_id":123}}}`, server.URL)
	if err := os.WriteFile(path, []byte(config), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := grad.NewClient().Models.List(context.Background()); err != nil {
		t.Fatal(err)
	}
	server.Close()
	if !reflect.DeepEqual(seen, []string{"Bearer grada_short", "Bearer grada_rejected", "Bearer grada_current", "Bearer grada_current", "Bearer grad_key", "Bearer grada_first", "Bearer grada_second", "Bearer grada_rotated", "Bearer grad_saved"}) {
		t.Fatal("unexpected SDK credential sequence")
	}
}

func TestHTTPTimeoutExcludesLogin(t *testing.T) {
	stopped := errors.New("login finished")
	transport, err := generated.NewTransport(generated.Config{
		BaseURL: "https://training.example",
		Timeout: 10 * time.Millisecond,
		Login: func(ctx context.Context, _ string) (string, error) {
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(50 * time.Millisecond):
				return "", stopped
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	spec := generated.RequestSpec{Method: "GET", Path: "/models"}
	for _, opts := range [][]generated.RequestOption{nil, {generated.WithRequestTimeout(time.Millisecond)}} {
		if err := transport.DoJSON(context.Background(), spec, nil, opts...); err != stopped {
			t.Fatalf("HTTP timeout interrupted login: %v", err)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	if err := transport.DoJSON(ctx, spec, nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("caller deadline did not interrupt login: %v", err)
	}
}

func TestExplicitAuthSkipsLogin(t *testing.T) {
	var seen []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = append(seen, r.Header.Get("Authorization"))
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer server.Close()
	cfg := generated.Config{BaseURL: server.URL, Login: func(context.Context, string) (string, error) {
		t.Fatal("explicit credentials must not trigger login, even on 401")
		return "", nil
	}}
	for _, key := range []string{"", "grad_key"} {
		cfg.APIKey = key
		transport, err := generated.NewTransport(cfg)
		if err != nil {
			t.Fatal(err)
		}
		var opts []generated.RequestOption
		if key == "" {
			opts = append(opts, generated.WithHeader("authorization", "Bearer override"))
		}
		if err := transport.DoJSON(context.Background(), generated.RequestSpec{Method: "GET", Path: "/models"}, nil, opts...); err == nil {
			t.Fatal("expected 401")
		} else if strings.Contains(err.Error(), "No API key is configured") {
			t.Fatal("rejected credentials were reported as missing")
		}
	}
	transport, err := generated.NewTransport(cfg)
	if err != nil {
		t.Fatal(err)
	}
	signed := generated.RequestSpec{Method: "GET", Path: server.URL + "/blob", Presigned: true}
	if err := transport.DoJSON(context.Background(), signed, nil); err == nil || strings.Contains(err.Error(), "No API key is configured") {
		t.Fatal("expected 401 without an API key hint for a presigned request")
	}
	server.Close()
	if !reflect.DeepEqual(seen, []string{"Bearer override", "Bearer grad_key", ""}) {
		t.Fatal("unexpected credential sequence")
	}
}

func TestEmptyDefaultHeaderAllowsLogin(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer grada_login" {
			t.Error("missing login grant")
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()
	for _, values := range [][]string{nil, {}} {
		transport, err := generated.NewTransport(generated.Config{
			BaseURL: server.URL,
			Header:  http.Header{"Authorization": values},
			Login:   func(context.Context, string) (string, error) { return "grada_login", nil },
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := transport.DoJSON(context.Background(), generated.RequestSpec{Method: "GET", Path: "/models"}, nil); err != nil {
			t.Fatal(err)
		}
	}
}

func TestLoginRenewsWithoutReadingDiscarded401(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		if r.Header.Get("Authorization") == "Bearer grada_old" {
			w.(http.Flusher).Flush()
			<-r.Context().Done()
			return
		}
		fmt.Fprint(w, `{"code":"final_rejection"}`)
	}))
	defer server.Close()
	transport, err := generated.NewTransport(generated.Config{
		BaseURL: server.URL,
		Login: func(_ context.Context, rejected string) (string, error) {
			if rejected == "" {
				return "grada_old", nil
			}
			if rejected != "grada_old" {
				t.Fatal("unexpected second renewal")
			}
			return "grada_new", nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	err = transport.DoJSON(ctx, generated.RequestSpec{Method: "GET", Path: "/models"}, nil)
	var problem *generated.GradError
	if !errors.As(err, &problem) || problem.Code != "final_rejection" {
		t.Fatalf("expected the replay's 401 body, got %v", err)
	}
}

func TestLoginRequiresKeyForInference(t *testing.T) {
	transport, err := generated.NewTransport(generated.Config{
		BaseURL: "https://training.example",
		Login: func(context.Context, string) (string, error) {
			t.Fatal("inference must not trigger training login")
			return "", nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"/v1/systemone", "/api/v1/credentials/current"} {
		err := transport.DoJSON(context.Background(), generated.RequestSpec{Method: "POST", Path: path}, nil)
		if err == nil || !strings.Contains(err.Error(), "GRADIATED_API_KEY") {
			t.Fatal("missing API key guidance")
		}
	}
}

func TestLoginRechecksRedirectScope(t *testing.T) {
	for location, allowed := range map[string]bool{
		"/api/v1/credentials/current":          false,
		"/team/api/v1/workspaces":              false,
		"/team/v1/systemone":                   false,
		"/team/v1/deployments/identity":        false,
		"/team/v1/keys":                        false,
		"/team/v1/runs/plan":                   false,
		"/team/v1/evals/plan":                  false,
		"/team/v1/trainers/t1/ops/wait":        false,
		"/team/v1/artifacts/model@latest":      true,
		"/team/v1/artifacts/model%40latest":    true,
		"/team/v1/artifacts/a%2Fb%40latest":    false,
		"/team/v1/runs/plan-1":                 true,
		"/team/v1/trainers/t1/ops/wait-1":      true,
		"/team/v1/runs/r1/unlisted":            false,
		"/team/v1/runs/x%2Fy":                  false,
		"/team/v1/runs":                        true,
		"/team/v1/runs/run-1/metrics?limit=10": true,
	} {
		t.Run(location, func(t *testing.T) {
			logins := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/team/v1/models" {
					http.Redirect(w, r, location, http.StatusFound)
					return
				}
				if !allowed {
					t.Error("followed a workspace redirect with a training grant")
				}
				w.WriteHeader(http.StatusNoContent)
			}))
			defer server.Close()
			transport, err := generated.NewTransport(generated.Config{
				BaseURL: server.URL + "/team",
				Login: func(context.Context, string) (string, error) {
					logins++
					return "grada_fixture", nil
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			err = transport.DoJSON(context.Background(), generated.RequestSpec{Method: "GET", Path: "/v1/models"}, nil)
			if allowed {
				if err != nil || logins != 2 {
					t.Fatal("training redirect refused")
				}
			} else if err == nil || !strings.Contains(err.Error(), "GRADIATED_API_KEY") || logins != 1 {
				t.Fatal("workspace redirect should stop before a second login")
			}
		})
	}
}
