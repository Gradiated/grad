package grad

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestCloudClientsKeepIdleConnectionsLonger(t *testing.T) {
	for _, base := range []string{DefaultBaseURL, "https://API.gradiated.com/", "https://api.gradiated.com:443"} {
		c := NewClient(WithBaseURL(base), WithAPIKey("grad_test_key"), WithEnv(func(string) string { return "" }))
		transport, ok := c.httpClient.Transport.(*http.Transport)
		if !ok || transport.IdleConnTimeout != cloudIdleTimeout || transport.MaxIdleConnsPerHost != 64 {
			t.Fatalf("%s: transport %#v", base, c.httpClient.Transport)
		}
	}
	if d := http.DefaultTransport.(*http.Transport); d.IdleConnTimeout == cloudIdleTimeout || d.MaxIdleConnsPerHost == 64 {
		t.Fatal("http.DefaultTransport was changed")
	}
	for _, base := range []string{"http://127.0.0.1:8080", "https://grad.example.com", "https://api.gradiated.com.example.org"} {
		if c := NewClient(WithBaseURL(base), WithAPIKey("grad_test_key"), WithEnv(func(string) string { return "" })); c.httpClient != http.DefaultClient {
			t.Fatalf("%s: a self-hosted server keeps http.DefaultClient", base)
		}
	}
	mine := &http.Client{}
	if c := NewClient(WithAPIKey("grad_test_key"), WithEnv(func(string) string { return "" }), WithHTTPClient(mine)); c.httpClient != mine {
		t.Fatal("WithHTTPClient is used as given")
	}
}

// A request whose caller is cancelled early gets DrainGrace from the cancellation, not from its
// deadline, and holds a place only that long; past maxDraining the rest are cancelled at once.
func TestDrainedCountsTheGraceFromTheCancellation(t *testing.T) {
	var draining atomic.Int32
	const calls = maxDraining + 2
	var mu sync.Mutex
	var ended []time.Duration
	var wg sync.WaitGroup
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	start := time.Now()
	for i := 0; i < calls; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			err := drained(ctx, &draining, "POST", "/v1/systemone", func(run context.Context) error {
				<-run.Done()
				mu.Lock()
				ended = append(ended, time.Since(start))
				mu.Unlock()
				return run.Err()
			})
			if err == nil {
				t.Error("a cancelled caller got no error")
			}
		}()
	}
	time.Sleep(50 * time.Millisecond)
	cancel()
	wg.Wait() // Callers return at once.
	if elapsed := time.Since(start); elapsed > 150*time.Millisecond {
		t.Fatalf("callers returned after %v", elapsed)
	}
	time.Sleep(100 * time.Millisecond)
	if n := draining.Load(); n != maxDraining {
		t.Fatalf("%d places taken, want %d", n, maxDraining)
	}
	until := time.Now().Add(DrainGrace + time.Second)
	for draining.Load() > 0 && time.Now().Before(until) {
		time.Sleep(10 * time.Millisecond)
	}
	if n := draining.Load(); n != 0 {
		t.Fatalf("%d places still taken %v after the cancellation", n, DrainGrace+time.Second)
	}
	time.Sleep(50 * time.Millisecond)
	mu.Lock()
	defer mu.Unlock()
	if len(ended) != calls {
		t.Fatalf("%d of %d requests ended", len(ended), calls)
	}
	early, graced := 0, 0
	for _, d := range ended {
		switch {
		case d < 200*time.Millisecond:
			early++
		case d >= 50*time.Millisecond+DrainGrace-100*time.Millisecond && d < 50*time.Millisecond+DrainGrace+500*time.Millisecond:
			graced++
		default:
			t.Errorf("a request ended at %v", d)
		}
	}
	if early != calls-maxDraining || graced != maxDraining {
		t.Fatalf("%d cancelled at once, %d after the grace; want %d and %d", early, graced, calls-maxDraining, maxDraining)
	}
}

type wrappedTransport struct{ http.RoundTripper }

func TestCloudHTTPClientKeepsAWrappedDefaultTransport(t *testing.T) {
	original := http.DefaultTransport
	http.DefaultTransport = wrappedTransport{original}
	defer func() { http.DefaultTransport = original }()
	if got := newCloudHTTPClient(); got != http.DefaultClient {
		t.Fatalf("a wrapped DefaultTransport must fall back to http.DefaultClient, got %#v", got)
	}
}

func TestCloudHTTPClientTunesTheDefaultTransport(t *testing.T) {
	transport, ok := newCloudHTTPClient().Transport.(*http.Transport)
	if !ok || transport.IdleConnTimeout != cloudIdleTimeout || transport.MaxIdleConnsPerHost != cloudMaxIdleConnsPerHost {
		t.Fatalf("unexpected cloud transport %#v", transport)
	}
}

func TestEmptyHomeKeepsWindowsKeysOnly(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows USERPROFILE fallback")
	}
	user := t.TempDir()
	t.Setenv("USERPROFILE", user)
	for _, key := range []string{"HOME", "XDG_CONFIG_HOME", EnvAPIKey, EnvAPIKeyAlt, EnvBaseURL, EnvProfile} {
		t.Setenv(key, "")
	}
	path := filepath.Join(user, ".config", "gradiated", "config.json")
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`{"profiles":{"work":{"api_key":"grad_fixture"},"login":{"oauth_session_id":"fixture"}}}`), 0600); err != nil {
		t.Fatal(err)
	}
	if DefaultConfigPath(nil) != path || !NewClient(WithProfile("work")).APIKeyConfigured() {
		t.Fatal("lost the saved Windows API key")
	}
	if err, ok := NewClient(WithProfile("login")).configErr.(*GradError); !ok || err.Code != "missing_api_key" {
		t.Fatal("an empty HOME must still disable CLI login via USERPROFILE")
	}
}

func TestCustomEnvWithoutHomeFindsSavedKeysOnly(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CONFIG_HOME", "")
	path := filepath.Join(home, ".config", "gradiated", "config.json")
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`{"profiles":{"prod":{"api_key":"grad_fixture"},"login":{"oauth_session_id":"fixture"}}}`), 0600); err != nil {
		t.Fatal(err)
	}
	getenv := func(key string) string {
		if key == EnvProfile {
			return "prod"
		}
		return ""
	}
	if DefaultConfigPath(getenv) != path || !NewClient(WithEnv(getenv)).APIKeyConfigured() {
		t.Fatal("custom env lost the saved key in the process home")
	}
	if err, ok := NewClient(WithEnv(getenv), WithProfile("login")).configErr.(*GradError); !ok || err.Code != "missing_api_key" {
		t.Fatal("a saved-key fallback must not opt into CLI login")
	}
}

func TestDefaultLoginHome(t *testing.T) {
	user := t.TempDir()
	t.Setenv("USERPROFILE", user)
	t.Setenv("XDG_CONFIG_HOME", "relative")
	t.Setenv("HOME", "")
	if runtime.GOOS != "windows" && DefaultConfigPath(nil) != "" {
		t.Fatal("explicitly empty HOME should suppress USERPROFILE")
	}
	if err := os.Unsetenv("HOME"); err != nil {
		t.Fatal(err)
	}
	want := filepath.Join(user, ".config", "gradiated", "config.json")
	if DefaultConfigPath(nil) != want || DefaultConfigPath(os.Getenv) != want {
		t.Fatal("missing USERPROFILE fallback")
	}
	if runtime.GOOS != "windows" && DefaultConfigPath(func(string) string { return "" }) != "" {
		t.Fatal("custom environment read the process home")
	}
	if err := os.MkdirAll(filepath.Dir(want), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(want, []byte(`{"profiles":{"default":{"base_url":"https://training.example","oauth_session_id":"fixture-session"}}}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{EnvAPIKey, EnvAPIKeyAlt, EnvBaseURL, EnvProfile} {
		t.Setenv(key, "")
	}
	if NewClient().BaseURL() != "https://training.example" {
		t.Fatal("client missed saved login profile")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	if DefaultConfigPath(nil) != filepath.Join(home, ".config", "gradiated", "config.json") {
		t.Fatal("HOME should override USERPROFILE")
	}
}
