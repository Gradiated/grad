//go:build !windows

package grad_test

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	grad "github.com/Gradiated/grad/sdks/go"
)

func TestCLILogin(t *testing.T) {
	var seen []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Get("Authorization")
		seen = append(seen, auth)
		w.Header().Set("Content-Type", "application/json")
		if auth == "Bearer grada_rejected" {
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
	t.Setenv("TEST_GRAD_URL", server.URL)
	path := grad.DefaultConfigPath(os.Getenv)
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	config := fmt.Sprintf(`{"default_profile":"work","profiles":{"work":{"base_url":%q,"oauth_session_id":"fixture-session"}}}`, server.URL)
	if err := os.WriteFile(path, []byte(config), 0600); err != nil {
		t.Fatal(err)
	}
	c := grad.NewClient()
	for _, client := range []*grad.Client{c, c, c, grad.NewClient(grad.WithAPIKey("grad_key"))} {
		if _, err := client.Models.List(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := grad.NewClient().Models.List(context.Background()); err == nil || !strings.Contains(err.Error(), "GRADIATED_API_KEY") {
		t.Fatal("missing login should require a key")
	}
	server.Close()
	if !reflect.DeepEqual(seen, []string{"Bearer grada_short", "Bearer grada_rejected", "Bearer grada_current", "Bearer grada_current", "Bearer grad_key"}) {
		t.Fatal("unexpected SDK credential sequence")
	}
}
