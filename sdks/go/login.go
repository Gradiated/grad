package grad

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

// Local failures and a confirmed, empty EXIT_UNAVAILABLE preserve the cache.
var errTemporaryLogin = errors.New("temporary CLI login outage")

// An absent or incompatible helper also preserves the cache, but waiting
// longer cannot make that installation usable.
var errLoginSetup = errors.New("CLI login helper unavailable")

func loginError() *GradError {
	return &GradError{Code: "login_unavailable", Message: "Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login."}
}

func cliLogin(baseURL, profile, session string) (func(context.Context, string) (string, error), func(string)) {
	return cachedLogin(func() (string, time.Time, error) {
		return exchangeLogin(baseURL, profile, session)
	})
}

// A request may stop waiting, but the CLI must be allowed to persist a
// rotated refresh token. Concurrent callers share the bounded exchange.
func cachedLogin(renew func() (string, time.Time, error)) (func(context.Context, string) (string, error), func(string)) {
	type exchange struct {
		done chan struct{}
		err  error
	}
	var mu sync.Mutex
	var pending *exchange
	var token string
	denied := make(map[string]time.Time)
	var expiresAt time.Time
	// Responses can arrive out of order. Remember each 401 for at most a grant lifetime.
	rejectLocked := func(rejected string) {
		if rejected == "" {
			return
		}
		if token == rejected {
			token = ""
		}
		denied[rejected] = time.Now().Add(maxLoginTTL * time.Second)
	}
	reject := func(rejected string) {
		mu.Lock()
		defer mu.Unlock()
		rejectLocked(rejected)
	}
	login := func(ctx context.Context, rejected string) (string, error) {
		mu.Lock()
		// A renewal may have repopulated the cache since the 401.
		rejectLocked(rejected)
		if token != "" && time.Now().Add(30*time.Second).Before(expiresAt) {
			cached := token
			mu.Unlock()
			return cached, nil
		}
		flight := pending
		if flight == nil {
			flight = &exchange{done: make(chan struct{})}
			pending = flight
			go func() {
				fresh, expiry, err := renew()
				mu.Lock()
				defer mu.Unlock()
				now := time.Now()
				for grant, until := range denied {
					if !now.Before(until) {
						delete(denied, grant)
					}
				}
				if _, rejected := denied[fresh]; rejected || err == errTemporaryLogin || err == errLoginSetup || (err == nil && !now.Before(expiry)) {
					failure := loginError()
					if err == errTemporaryLogin {
						failure.Cause = errTemporaryLogin
					}
					flight.err = failure
				} else {
					token, expiresAt = fresh, expiry
					flight.err = err
				}
				pending = nil
				close(flight.done)
			}()
		}
		// Requests can use the current grant while one worker renews it.
		if token != "" && time.Now().Add(5*time.Second).Before(expiresAt) {
			cached := token
			mu.Unlock()
			return cached, nil
		}
		mu.Unlock()
		// A faster caller can reject the result and begin replacing it
		// before we wake. Join that exchange once, without starting one.
		waiting := flight
		for joined := false; ; joined = true {
			select {
			case <-ctx.Done():
				return "", &GradError{Code: "aborted", Message: "Grad login wait was cancelled", Cause: ctx.Err()}
			case <-waiting.done:
				if waiting.err != nil {
					return "", waiting.err
				}
			}
			mu.Lock()
			cached, valid, next := token, time.Now().Before(expiresAt), pending
			mu.Unlock()
			if cached != "" && valid {
				return cached, nil
			}
			if joined || next == nil {
				return "", loginError()
			}
			waiting = next
		}
	}
	return login, reject
}

const loginPhaseTimeout = 65 * time.Second
const maxLoginTTL = 300

// The CLI starts its 60-second rotation budget before replying "+". Only
// authorize rotation once we've given it a fresh window to save the result.
type loginOutput struct {
	input       io.WriteCloser
	timer       *time.Timer
	deadline    time.Time
	cancel      context.CancelFunc
	data        bytes.Buffer
	confirmedAt time.Time
	badProbe    bool
	ready       bool
	complete    bool
	overflow    bool
}

// os/exec can return the helper's exit status even if WaitDelay cut off
// stdout. Only a clean EOF proves that the helper sent an empty reply.
func (out *loginOutput) ReadFrom(src io.Reader) (int64, error) {
	n, err := io.Copy(struct{ io.Writer }{out}, src)
	out.complete = err == nil
	return n, err
}

func (out *loginOutput) Write(p []byte) (int, error) {
	if out.input != nil {
		out.ready = bytes.Equal(p, []byte("+"))
		out.badProbe = !out.ready
		if out.badProbe || !time.Now().Before(out.deadline) || !out.timer.Stop() {
			// Returning a copy error alone leaves cmd.Run waiting for the helper.
			out.cancel()
			out.input.Close()
			return 0, io.ErrUnexpectedEOF
		}
		// Successfully stopping the startup timer commits us to waiting for
		// the exchange. Its own timer cancels the command without detaching it.
		out.timer = time.AfterFunc(loginPhaseTimeout, out.cancel)
		// No grant can be issued before confirmation. Exclude CLI startup
		// while still accounting for time spent exchanging the grant.
		confirmedAt := time.Now()
		_, err := io.WriteString(out.input, "!")
		out.input.Close()
		out.input = nil
		if err != nil {
			out.cancel()
			return 0, err
		}
		out.confirmedAt = confirmedAt
		return len(p), nil
	}
	if out.data.Len()+len(p) > 65536 {
		out.overflow = true
		out.cancel()
		return 0, io.ErrShortBuffer
	}
	return out.data.Write(p)
}

func allowsNestedInstall(cwd os.FileInfo) bool {
	dir, err := os.Getwd()
	if err != nil {
		return false
	}
	// Getwd can preserve a logical PWD such as // or a symlink to root.
	dir, err = resolveLoginPath(dir)
	if err != nil {
		return false
	}
	if filepath.Dir(dir) != dir || strings.HasPrefix(filepath.VolumeName(dir), `\`) {
		home, err := os.UserHomeDir()
		if err != nil || !filepath.IsAbs(home) {
			return false
		}
		info, err := os.Stat(home)
		if err != nil || !os.SameFile(info, cwd) {
			return false
		}
	}
	for _, marker := range []string{".git", "grad.toml"} {
		if _, err := os.Lstat(filepath.Join(dir, marker)); !errors.Is(err, os.ErrNotExist) {
			return false
		}
	}
	return true
}

// A bare executable name on Windows can stop at ErrDot before reaching
// the installed CLI. Search absolute PATH entries without a shell or PATHEXT.
func findLoginCLI(path string, windows bool, stat func(string) (os.FileInfo, error)) (string, error) {
	cwd, err := stat(".")
	if err != nil {
		return "", err
	}
	outsideCheckout := func(dir string, canonical bool) bool {
		for ancestor := dir; ; ancestor = filepath.Dir(ancestor) {
			info, err := stat(ancestor)
			if err != nil {
				// Only compare verified local paths when a parent denies metadata.
				// An alias or another share may hide the checkout's identity.
				if !canonical || ancestor == dir || !errors.Is(err, os.ErrPermission) {
					return false
				}
				root, err := os.Getwd()
				if err != nil {
					return false
				}
				root, err = resolveLoginPath(root)
				if err != nil || strings.HasPrefix(filepath.VolumeName(root), `\`) {
					return false
				}
				rel, err := filepath.Rel(root, dir)
				return err == nil && (rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)))
			}
			if os.SameFile(info, cwd) {
				return ancestor != dir && allowsNestedInstall(cwd)
			}
			if filepath.Dir(ancestor) == ancestor {
				return true
			}
		}
	}
	name := "grad"
	if windows {
		name = "grad.exe"
	}
	for _, entry := range filepath.SplitList(path) {
		if !filepath.IsAbs(entry) {
			continue
		}
		original := entry
		if windows {
			original = filepath.Clean(entry)
		}
		dir, err := resolveLoginPath(original)
		if err != nil || !filepath.IsAbs(dir) {
			continue
		}
		target, err := resolveLoginPath(filepath.Join(dir, name))
		if err != nil || !filepath.IsAbs(target) || (windows && !strings.EqualFold(filepath.Ext(target), ".exe")) {
			continue
		}
		// Still walk the original entry for junctions. Case normalization alone
		// permits the same restricted-parent fallback as the resolved spelling.
		if original != dir && !outsideCheckout(original, windows && strings.EqualFold(original, dir)) {
			continue
		}
		targetDir := filepath.Dir(target)
		if !outsideCheckout(dir, true) || (targetDir != dir && !outsideCheckout(targetDir, true)) {
			continue
		}
		if !windows {
			if _, err := exec.LookPath(target); err != nil {
				continue
			}
		}
		if info, err := stat(target); err == nil && info.Mode().IsRegular() {
			return target, nil
		}
	}
	return "", exec.ErrNotFound
}

// Multiple clients can retry while the OS is still resolving an old PATH.
// Bound live helpers and stalled lookups together across the process.
var loginWorkers = make(chan struct{}, 16)

func runLogin(baseURL, profile, session string) (*loginOutput, error) {
	return runLoginWith(loginWorkers, baseURL, profile, session, loginPhaseTimeout, func() (string, error) {
		return findLoginCLI(os.Getenv("PATH"), runtime.GOOS == "windows", os.Stat)
	})
}

func runLoginWith(workers chan struct{}, baseURL, profile, session string, limit time.Duration, lookup func() (string, error)) (*loginOutput, error) {
	select {
	case workers <- struct{}{}:
	default:
		return nil, errTemporaryLogin
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	expired := make(chan struct{})
	out := &loginOutput{deadline: time.Now().Add(limit), cancel: cancel}
	out.timer = time.AfterFunc(limit, func() {
		cancel()
		close(expired)
	})
	// Discovery and process creation can block in the OS. An expired
	// startup loses the right to confirm even if the worker returns later.
	done := make(chan error, 1)
	go func() {
		defer func() { <-workers }()
		done <- out.run(ctx, baseURL, profile, session, lookup)
	}()
	select {
	case <-expired:
		return nil, context.DeadlineExceeded
	case err := <-done:
		out.timer.Stop()
		return out, err
	}
}

func (out *loginOutput) run(ctx context.Context, baseURL, profile, session string, lookup func() (string, error)) error {
	cli, err := lookup()
	if err != nil {
		return err
	}
	if !time.Now().Before(out.deadline) {
		return context.DeadlineExceeded
	}
	cmd := exec.CommandContext(ctx, cli, "__sdk-credential", "--profile="+profile, "--base-url="+baseURL, "--confirm")
	cmd.Env = []string{"GRAD_SDK_PENDING_SESSION=" + session}
	for _, entry := range os.Environ() {
		key, _, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(key, "LD_") || strings.HasPrefix(key, "DYLD_") {
			continue
		}
		switch strings.ToUpper(key) {
		case EnvAPIKey, EnvAPIKeyAlt, "GRAD_SDK_SESSION", "GRAD_SDK_PENDING_SESSION":
			continue
		}
		cmd.Env = append(cmd.Env, entry)
	}
	// A launcher may exit while its descendants still hold the output pipes.
	cmd.WaitDelay = time.Second
	input, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	out.input = input
	cmd.Stdout = out
	if _, err := io.WriteString(input, "?"); err != nil {
		input.Close()
		return err
	}
	// A timer kill can also look like a normal exit code on Windows.
	// Record whether CommandContext actually stopped the helper.
	kill := cmd.Cancel
	killed := false
	cmd.Cancel = func() error {
		err := kill()
		killed = err == nil
		return err
	}
	err = cmd.Run()
	if killed && !out.overflow {
		return context.DeadlineExceeded
	}
	return err
}

func exchangeLogin(baseURL, profile, session string) (string, time.Time, error) {
	return loginResult(runLogin(baseURL, profile, session))
}

func loginResult(out *loginOutput, err error) (string, time.Time, error) {
	if out == nil || out.confirmedAt.IsZero() {
		// If we closed stdin after a valid probe, the CLI can exit 1 on EOF
		// before CommandContext kills it. That is not a setup refusal.
		if out != nil && out.ready {
			return "", time.Time{}, errTemporaryLogin
		}
		var exit *exec.ExitError
		if (out != nil && out.badProbe) || (errors.As(err, &exit) && (exit.ExitCode() == 1 || exit.ExitCode() == 2)) ||
			errors.Is(err, exec.ErrNotFound) || errors.Is(err, os.ErrNotExist) || errors.Is(err, os.ErrPermission) {
			return "", time.Time{}, errLoginSetup
		}
		return "", time.Time{}, errTemporaryLogin
	}
	if out.overflow {
		return "", time.Time{}, loginError()
	}
	if exit, ok := err.(*exec.ExitError); ok {
		// EX_IOERR may include a partial grant. Discard its bytes.
		if exit.ExitCode() == 74 || (exit.ExitCode() == 6 && out.complete && out.data.Len() == 0) {
			return "", time.Time{}, errTemporaryLogin
		}
		return "", time.Time{}, loginError()
	}
	if err != nil {
		// Local wait, read or timeout failure. No CLI refusal was received.
		return "", time.Time{}, errTemporaryLogin
	}
	var grant struct {
		Token string `json:"access_token"`
		TTL   int    `json:"expires_in"`
	}
	if json.Unmarshal(out.data.Bytes(), &grant) != nil || !strings.HasPrefix(grant.Token, "grada_") || strings.ContainsAny(grant.Token, " \t\r\n") || grant.TTL < 1 || grant.TTL > maxLoginTTL {
		return "", time.Time{}, loginError()
	}
	return grant.Token, out.confirmedAt.Add(time.Duration(grant.TTL) * time.Second), nil
}
