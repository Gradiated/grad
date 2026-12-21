package grad

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"
)

// A request may stop waiting, but the CLI must be allowed to persist a
// rotated refresh token. Concurrent callers share the bounded exchange.
func cliLogin(baseURL, profile, session string) func(context.Context, string) (string, error) {
	type exchange struct {
		done  chan struct{}
		token string
		err   error
	}
	var mu sync.Mutex
	var pending *exchange
	var token string
	var renewAt time.Time
	return func(ctx context.Context, rejected string) (string, error) {
		mu.Lock()
		if token != rejected && time.Now().Before(renewAt) {
			cached := token
			mu.Unlock()
			return cached, nil
		}
		flight := pending
		if flight == nil {
			renewAt = time.Time{}
			flight = &exchange{done: make(chan struct{})}
			pending = flight
			go func() {
				fresh, nextRenewal, err := exchangeLogin(baseURL, profile, session)
				mu.Lock()
				defer mu.Unlock()
				if err == nil {
					token = fresh
					renewAt = nextRenewal
				}
				flight.token, flight.err = fresh, err
				pending = nil
				close(flight.done)
			}()
		}
		mu.Unlock()
		select {
		case <-ctx.Done():
			return "", &GradError{Code: "aborted", Message: "Grad login wait was cancelled", Cause: ctx.Err()}
		case <-flight.done:
			return flight.token, flight.err
		}
	}
}

const loginPhaseTimeout = 65 * time.Second

// The CLI starts its 60-second rotation budget before replying "+". Only
// authorize rotation once we've given it a fresh window to save the result.
type loginOutput struct {
	input       io.WriteCloser
	timer       *time.Timer
	cancel      context.CancelFunc
	data        bytes.Buffer
	confirmedAt time.Time
}

func (out *loginOutput) Write(p []byte) (int, error) {
	if out.input != nil {
		if !bytes.Equal(p, []byte("+")) || !out.timer.Reset(loginPhaseTimeout) {
			// Returning a copy error alone leaves cmd.Run waiting for the helper.
			out.cancel()
			out.input.Close()
			return 0, io.ErrUnexpectedEOF
		}
		// No grant can be issued before confirmation. Exclude CLI startup
		// while still accounting for time spent exchanging the grant.
		out.confirmedAt = time.Now()
		_, err := io.WriteString(out.input, "!")
		out.input.Close()
		out.input = nil
		if err != nil {
			out.cancel()
			return 0, err
		}
		return len(p), nil
	}
	if out.data.Len()+len(p) > 65536 {
		out.cancel()
		return 0, io.ErrShortBuffer
	}
	return out.data.Write(p)
}

func runLogin(baseURL, profile, session string) (*loginOutput, error) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cmd := exec.CommandContext(ctx, "grad", "__sdk-credential", "--profile="+profile, "--base-url="+baseURL, "--confirm")
	cmd.Env = []string{"GRAD_SDK_PENDING_SESSION=" + session}
	for _, entry := range os.Environ() {
		key, _, _ := strings.Cut(entry, "=")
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
		return nil, err
	}
	timer := time.AfterFunc(loginPhaseTimeout, cancel)
	defer timer.Stop()
	out := &loginOutput{input: input, timer: timer, cancel: cancel}
	cmd.Stdout = out
	if _, err := io.WriteString(input, "?"); err != nil {
		input.Close()
		return nil, err
	}
	err = cmd.Run()
	return out, err
}

func exchangeLogin(baseURL, profile, session string) (string, time.Time, error) {
	out, err := runLogin(baseURL, profile, session)
	var grant struct {
		Token string `json:"access_token"`
		TTL   int    `json:"expires_in"`
	}
	if err != nil || json.Unmarshal(out.data.Bytes(), &grant) != nil || !strings.HasPrefix(grant.Token, "grada_") || strings.ContainsAny(grant.Token, " \t\r\n") || grant.TTL < 1 || grant.TTL > 300 {
		return "", time.Time{}, &GradError{Code: "login_unavailable", Message: "Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login."}
	}
	return grant.Token, out.confirmedAt.Add(time.Duration(grant.TTL-30) * time.Second), nil
}
