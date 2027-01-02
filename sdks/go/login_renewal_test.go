//go:build !windows

package grad

import (
	"context"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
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
	t.Run("poll retries only temporary renewal failures", func(t *testing.T) {
		for _, state := range []string{"outage", "broken-pipe", "invalid", "denied"} {
			set(state)
			login, _ := cliLogin(os.Getenv("TEST_GRAD_URL"), "work", "fixture-session")
			sleeps := 0
			c := NewClient(WithSleep(func(context.Context, time.Duration) error {
				sleeps++
				if sleeps > 1 {
					t.Fatal("unexpected second retry")
				}
				set("early")
				return nil
			}))
			err := c.poll(ctx, newWaitConfig(nil), "login", func(ctx context.Context) (string, bool, error) {
				token, err := login(ctx, "")
				if err != nil && definite(err) {
					t.Fatal("login failure on retry cannot rule out a previous POST")
				}
				return "", token != "", err
			})
			if state == "outage" || state == "broken-pipe" {
				if err != nil || sleeps != 1 {
					t.Fatalf("%s: sleeps=%d, err=%v", state, sleeps, err)
				}
			} else if err == nil || sleeps != 0 {
				t.Fatalf("%s: expected immediate refusal", state)
			}
		}
	})
	t.Run("stream retries a temporary outage before opening", func(t *testing.T) {
		set("outage")
		config := DefaultConfigPath(os.Getenv)
		if err := os.MkdirAll(filepath.Dir(config), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(config, []byte(`{"default_profile":"work","profiles":{"work":{"base_url":"https://training.example","oauth_session_id":"fixture-session"}}}`), 0600); err != nil {
			t.Fatal(err)
		}
		sleeps := 0
		c := NewClient(WithEnv(func(key string) string {
			if key == "XDG_CONFIG_HOME" {
				return home
			}
			return ""
		}), WithSleep(func(context.Context, time.Duration) error {
			sleeps++
			set("denied")
			return nil
		}))
		for _, err := range c.Runs.Events(ctx, "run", EventsOptions{Follow: true}) {
			if err == nil || isTransient(err) || sleeps != 1 {
				t.Fatalf("expected refusal after one retry, sleeps=%d, err=%v", sleeps, err)
			}
			return
		}
		t.Fatal("missing stream error")
	})
	t.Run("grant delivery failed", func(t *testing.T) {
		set("broken-pipe")
		if _, _, err := exchangeLogin(os.Getenv("TEST_GRAD_URL"), "work", "fixture-session"); err != errTemporaryLogin {
			t.Fatal("broken pipe treated as a refusal")
		}
	})
	t.Run("reissued before replay", func(t *testing.T) {
		login, reject := cliLogin(os.Getenv("TEST_GRAD_URL"), "work", "fixture-session")
		set("early")
		original, err := login(ctx, "")
		if err != nil {
			t.Fatal(err)
		}
		reject(original)
		reject("grada_older") // A delayed 401 must not undo the newer rejection.
		set("early")
		if _, err := login(ctx, ""); err == nil {
			t.Fatal("reissued rejected grant was cached")
		}
		if _, err := login(ctx, original); err == nil {
			t.Fatal("replay reused the rejected grant during an outage")
		}
	})
	t.Run("proactive renewal", func(t *testing.T) {
		login, reject := cliLogin(os.Getenv("TEST_GRAD_URL"), "work", "fixture-session")
		set("early")
		original, err := login(ctx, "")
		if err != nil {
			t.Fatal(err)
		}
		set("pause")
		short, cancel := context.WithTimeout(ctx, time.Second)
		defer cancel()
		if got, err := login(short, ""); err != nil || got != original {
			t.Fatal("proactive renewal blocked a short request")
		}
		for {
			if _, err := os.Stat(filepath.Join(home, "exchange.started")); err == nil {
				break
			}
			if short.Err() != nil {
				t.Fatal("proactive renewal never started")
			}
			time.Sleep(10 * time.Millisecond)
		}
		if got, err := login(short, ""); err != nil || got != original {
			t.Fatal("another caller blocked on the paused renewal")
		}
		reject(original)
		if err := os.WriteFile(filepath.Join(home, "exchange.continue"), nil, 0600); err != nil {
			t.Fatal(err)
		}
		if got, err := login(ctx, original); err != nil || got != "grada_rotated" {
			t.Fatal("replay did not use the renewed grant")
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
			if failure == "rejected" {
				reject(original)
			} else if failure != "expired" {
				set(failure)
				if got, err := login(ctx, ""); err != nil || got != original {
					t.Fatal("missing usable grant during renewal")
				}
			}
			deadline := time.Now().Add(5 * time.Second)
			for {
				got, err := login(ctx, "")
				if err != nil {
					break
				}
				if failure == "expired" || failure == "rejected" || got != original || time.Now().After(deadline) {
					t.Fatal("unexpected fallback")
				}
				time.Sleep(10 * time.Millisecond)
			}
			if failure == "denied" {
				// The outstanding request receives its 401 after the cache was cleared.
				reject(original)
				set("early")
				if _, err := login(ctx, ""); err == nil {
					t.Fatal("late rejection was forgotten after a background refusal")
				}
				set("early")
				if _, err := login(ctx, original); err == nil {
					t.Fatal("replay reused a reissued grant")
				}
			}
			set("outage")
			if _, err := login(ctx, ""); err == nil {
				t.Fatal("stale grant restored")
			}
		})
	}
}

func TestTemporaryRenewalCooldown(t *testing.T) {
	for _, trigger := range []string{"cooldown elapsed", "401", "near expiry"} {
		t.Run(trigger, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
			defer cancel()
			ttl := 25 * time.Second
			if trigger == "near expiry" {
				ttl = 6 * time.Second
			}
			var calls atomic.Int32
			failed := make(chan time.Time, 1)
			login, reject := cachedLogin(func() (string, time.Time, error) {
				switch calls.Add(1) {
				case 1:
					return "current", time.Now().Add(ttl), nil
				case 2:
					failed <- time.Now()
					return "", time.Time{}, errTemporaryLogin
				default:
					return "renewed", time.Now().Add(time.Minute), nil
				}
			})
			current := func() {
				t.Helper()
				if got, err := login(ctx, ""); err != nil || got != "current" {
					t.Fatalf("expected the current grant, got %q, %v", got, err)
				}
			}
			current()
			current() // Start the proactive renewal.
			var start time.Time
			select {
			case start = <-failed:
			case <-ctx.Done():
				t.Fatal("renewal never started")
			}
			for range 10 {
				time.Sleep(10 * time.Millisecond)
				current()
			}
			if calls.Load() != 2 {
				t.Fatal("repeated requests restarted the failed renewal")
			}
			if trigger == "401" {
				reject("current")
			}
			for {
				got, err := login(ctx, "")
				if err != nil || ctx.Err() != nil {
					t.Fatalf("renewal did not recover: %v", err)
				}
				if got == "renewed" {
					break
				}
				if trigger == "401" || got != "current" {
					t.Fatal("reused a rejected or unexpected grant")
				}
				time.Sleep(10 * time.Millisecond)
			}
			elapsed := time.Since(start)
			if trigger == "cooldown elapsed" && elapsed < 5*time.Second {
				t.Fatal("retried before the cooldown elapsed")
			}
			if trigger != "cooldown elapsed" && elapsed >= 5*time.Second {
				t.Fatal("mandatory renewal waited for the cooldown")
			}
		})
	}
}

func TestLoginFromHomeAndRoot(t *testing.T) {
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(home, ".local", "bin")
	if err := os.MkdirAll(bin, 0700); err != nil {
		t.Fatal(err)
	}
	for _, dir := range []string{home, bin} {
		if err := os.WriteFile(filepath.Join(dir, "grad"), nil, 0700); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("HOME", home)
	t.Chdir("/")
	check := func(path string) {
		t.Helper()
		got, err := findLoginCLI(path, false, os.Stat)
		if err != nil || got != filepath.Join(bin, "grad") {
			t.Fatalf("nested CLI lookup: %q, %v", got, err)
		}
	}
	check(bin)
	alias := filepath.Join(home, "root-alias")
	if err := os.Symlink("/", alias); err != nil {
		t.Fatal(err)
	}
	for _, pwd := range []string{"//", alias} {
		t.Setenv("PWD", pwd)
		check(bin)
	}
	t.Chdir(home)
	check(".:" + home + ":" + bin)
	if err := os.Mkdir(".git", 0700); err != nil {
		t.Fatal(err)
	}
	if _, err := findLoginCLI(bin, false, os.Stat); err == nil {
		t.Fatal("found a checkout-local helper")
	}
}

func TestLoginBeforeConfirmation(t *testing.T) {
	if _, _, err := loginResult(&loginOutput{badProbe: true}, context.DeadlineExceeded); err != errLoginSetup {
		t.Fatal("malformed handshake should not be retried")
	}
	if _, _, err := loginResult(nil, exec.ErrNotFound); err != errLoginSetup {
		t.Fatal("missing CLI should not be retried")
	}
	if _, _, err := loginResult(nil, exec.Command("sh", "-c", "exit 1").Run()); err != errLoginSetup {
		t.Fatal("a shim rejecting the command should not be retried")
	}
	root := t.TempDir()
	checkout := filepath.Join(root, "checkout")
	for _, dir := range []string{checkout, filepath.Join(checkout, "bin"), root} {
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "grad"), []byte("#!/bin/sh\nexit 2\n"), 0700); err != nil {
			t.Fatal(err)
		}
	}
	t.Chdir(checkout)
	path := ":.:" + checkout + ":" + filepath.Join(checkout, "bin")
	if _, err := findLoginCLI(path, false, os.Stat); err == nil {
		t.Fatal("found a checkout-local helper")
	}
	t.Setenv("PATH", path+":"+root)
	out, err := runLogin("https://training.example", "work", "fixture-session")
	if out == nil || err == nil || !out.confirmedAt.IsZero() {
		t.Fatal("expected helper to exit before confirmation")
	}
	if _, _, err := exchangeLogin("https://training.example", "work", "fixture-session"); err != errLoginSetup {
		t.Fatal("incompatible CLI should preserve the grant without retrying")
	}
}

func TestStalledLoginDiscovery(t *testing.T) {
	release := make(chan struct{})
	defer close(release)
	var calls atomic.Int32
	login, _ := cachedLogin(func() (string, time.Time, error) {
		if calls.Add(1) == 1 {
			_, err := runLoginWith(loginWorkers, "https://training.example", "work", "fixture-session", 25*time.Millisecond, func() (string, error) {
				<-release
				return "", os.ErrNotExist
			})
			if err == context.DeadlineExceeded {
				return "", time.Time{}, errTemporaryLogin
			}
			return "unexpected", time.Now().Add(time.Minute), nil
		}
		return "current", time.Now().Add(time.Minute), nil
	})
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if _, err := login(ctx, ""); err == nil || ctx.Err() != nil {
		t.Fatal("discovery did not expire before the request deadline")
	}
	if got, err := login(ctx, ""); err != nil || got != "current" {
		t.Fatal("retry joined the stalled discovery")
	}
}

func TestLoginWorkerLimitSurvivesTimeout(t *testing.T) {
	workers := make(chan struct{}, 1)
	release := make(chan struct{})
	started := make(chan struct{})
	_, err := runLoginWith(workers, "https://training.example", "work", "fixture-session", 0, func() (string, error) {
		close(started)
		<-release
		return "", os.ErrNotExist
	})
	if err != context.DeadlineExceeded {
		close(release)
		t.Fatal("stalled lookup did not time out")
	}
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		close(release)
		t.Fatal("lookup never started")
	}
	_, err = runLoginWith(workers, "https://training.example", "work", "fixture-session", time.Second, func() (string, error) {
		return "", os.ErrNotExist
	})
	close(release)
	if err != errTemporaryLogin {
		t.Fatal("retry bypassed the occupied slot")
	}
	select {
	case workers <- struct{}{}:
		<-workers
	case <-time.After(5 * time.Second):
		t.Fatal("worker never released its slot")
	}
}

func TestOverdueReadinessCannotConfirm(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	// Simulate an overdue timer whose callback has not run yet.
	out := &loginOutput{input: w, deadline: time.Now().Add(-time.Second), timer: time.AfterFunc(time.Hour, func() {}), cancel: func() {}}
	defer out.timer.Stop()
	if _, err := out.Write([]byte("+")); err == nil {
		t.Fatal("accepted late readiness")
	}
	if p, err := io.ReadAll(r); err != nil || len(p) != 0 {
		t.Fatal("sent a late confirmation")
	}
	if _, _, err := loginResult(out, exec.Command("sh", "-c", "exit 1").Run()); err != errTemporaryLogin {
		t.Fatal("EOF after late readiness must remain retryable")
	}
}

func TestExpiredReplacementKeepsUsableGrant(t *testing.T) {
	var calls atomic.Int32
	login, _ := cachedLogin(func() (string, time.Time, error) {
		switch calls.Add(1) {
		case 1:
			return "current", time.Now().Add(25 * time.Second), nil
		case 2:
			return "expired", time.Now().Add(-time.Second), nil
		default:
			return "", time.Time{}, errTemporaryLogin
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	for calls.Load() < 3 {
		if got, err := login(ctx, ""); err != nil || got != "current" || ctx.Err() != nil {
			t.Fatal("expired replacement displaced a usable grant")
		}
		time.Sleep(time.Millisecond)
	}
}

func TestLoginConfigAlias(t *testing.T) {
	home := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", home)
	path := DefaultConfigPath(nil)
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	alias := filepath.Join(home, "alias")
	if err := os.Symlink(path, alias); err != nil {
		t.Fatal(err)
	}
	if isCLIConfig(alias) {
		t.Fatal("broken link accepted")
	}
	copy := filepath.Join(home, "copy")
	for _, file := range []string{path, copy} {
		if err := os.WriteFile(file, []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	hardlink := filepath.Join(home, "hardlink")
	if err := os.Link(path, hardlink); err != nil {
		t.Fatal(err)
	}
	if !isCLIConfig(alias) || isCLIConfig(copy) || isCLIConfig(hardlink) {
		t.Fatal("only aliases of the CLI file should qualify for login")
	}

	dirLink := filepath.Join(t.TempDir(), "config-dir")
	if err := os.Symlink(home, dirLink); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dirLink)
	t.Setenv("PWD", dirLink)
	if !isCLIConfig("gradiated/config.json") {
		t.Error("relative config from symlinked working directory rejected")
	}
	variant := filepath.Join(home, "gradiated", "config.JSON")
	if _, err := os.Stat(variant); err == nil {
		if !isCLIConfig(variant) {
			t.Error("case alias on a case-insensitive filesystem rejected")
		}
	} else if err := os.Link(path, variant); err != nil {
		t.Fatal(err)
	} else if isCLIConfig(variant) {
		t.Error("separate hard link differing only by case accepted")
	}
}

func TestLoginLocalFailuresAfterConfirmation(t *testing.T) {
	out := &loginOutput{confirmedAt: time.Now()}
	for _, err := range []error{context.DeadlineExceeded, io.ErrClosedPipe, exec.ErrWaitDelay} {
		if _, _, got := loginResult(out, err); got != errTemporaryLogin {
			t.Fatal("local failures should preserve a usable grant")
		}
	}
	out.overflow = true
	if _, _, got := loginResult(out, context.Canceled); got == nil || got == errTemporaryLogin {
		t.Fatal("oversized output is a protocol failure")
	}
}

// Pause one waiter before its first select, so a faster caller can reject
// the shared result before the waiter checks the cache.
type pausedLoginContext struct {
	context.Context
	waits   chan struct{}
	release chan struct{}
}

func (c *pausedLoginContext) Done() <-chan struct{} {
	c.waits <- struct{}{}
	select {
	case <-c.release:
	case <-c.Context.Done():
	}
	return c.Context.Done()
}

func TestLoginWaiterJoinsPendingReplacement(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	var calls atomic.Int32
	started := make(chan struct{})
	finish := make(chan struct{})
	login, _ := cachedLogin(func() (string, time.Time, error) {
		if calls.Add(1) == 1 {
			return "first", time.Now().Add(time.Minute), nil
		}
		close(started)
		select {
		case <-finish:
			return "second", time.Now().Add(time.Minute), nil
		case <-ctx.Done():
			return "", time.Time{}, ctx.Err()
		}
	})
	slow := &pausedLoginContext{ctx, make(chan struct{}, 2), make(chan struct{})}
	result := make(chan string, 2)
	go func() { got, _ := login(slow, ""); result <- got }()
	select {
	case <-slow.waits:
	case <-ctx.Done():
		t.Fatal("first exchange did not start")
	}
	if got, err := login(ctx, ""); err != nil || got != "first" {
		t.Fatal("expected the first grant")
	}
	go func() { got, _ := login(ctx, "first"); result <- got }()
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal("replacement did not start")
	}
	close(slow.release)
	select {
	case <-slow.waits:
	case <-result:
		t.Fatal("waiter failed instead of joining the replacement")
	case <-ctx.Done():
		t.Fatal("waiter did not join the replacement")
	}
	close(finish)
	for range 2 {
		select {
		case got := <-result:
			if got != "second" {
				t.Fatal("caller did not receive the replacement")
			}
		case <-ctx.Done():
			t.Fatal("caller did not finish")
		}
	}
	if calls.Load() != 2 {
		t.Fatal("waiter launched another exchange")
	}
}
