//go:build !windows

package grad

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestRenewalFallback(t *testing.T) {
	home := t.TempDir()
	cli, err := filepath.Abs("../../spec/fixtures/auth/cli")
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", cli+":/bin:/usr/bin")
	t.Setenv("XDG_CONFIG_HOME", home)
	t.Setenv("TEST_GRAD_URL", "https://training.example")
	set := func(value string) {
		if err := os.WriteFile(filepath.Join(home, "exchange"), []byte(value), 0600); err != nil {
			t.Fatal(err)
		}
	}
	ctx := context.Background()
	t.Run("reissued before replay", func(t *testing.T) {
		login, reject := cliLogin(os.Getenv("TEST_GRAD_URL"), "work", "fixture-session")
		set("early")
		original, err := login(ctx, "")
		if err != nil {
			t.Fatal(err)
		}
		reject(original)
		// Another renewal finishes while the transport drains the 401.
		set("early")
		if other, err := login(ctx, ""); err != nil || other != original {
			t.Fatal("expected the same grant to be reissued")
		}
		if _, err := login(ctx, original); err == nil {
			t.Fatal("replay reused the rejected grant during an outage")
		}
	})
	for _, failure := range []string{"denied", "invalid", "rejected", "expired", "inherited"} {
		t.Run(failure, func(t *testing.T) {
			login, reject := cliLogin(os.Getenv("TEST_GRAD_URL"), "work", "fixture-session")
			if failure == "expired" {
				set("last")
			} else {
				set("early")
			}
			original, err := login(ctx, "")
			if err != nil {
				t.Fatal(err)
			}
			if failure != "expired" {
				if got, err := login(ctx, ""); err != nil || got != original {
					t.Fatal("valid grant lost during outage")
				}
			}
			if failure == "rejected" {
				reject(original)
			} else if failure != "expired" {
				set(failure)
			}
			if _, err := login(ctx, ""); err == nil {
				t.Fatal("unexpected fallback")
			}
			set("outage")
			if _, err := login(ctx, ""); err == nil {
				t.Fatal("stale grant restored")
			}
		})
	}
}
