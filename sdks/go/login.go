package grad

import (
	"context"
	"encoding/json"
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
		now := time.Now()
		if token != rejected && now.Before(renewAt) {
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
				fresh, ttl, err := exchangeLogin(baseURL, profile, session)
				mu.Lock()
				defer mu.Unlock()
				if err == nil {
					token = fresh
					renewAt = now.Add(ttl - 30*time.Second)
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

func exchangeLogin(baseURL, profile, session string) (string, time.Duration, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 65*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "grad", "__sdk-credential", "--profile="+profile, "--base-url="+baseURL)
	cmd.Env = append(os.Environ(), "GRAD_SDK_SESSION="+session)
	// A launcher may exit while its descendants still hold the output pipes.
	cmd.WaitDelay = time.Second
	data, err := cmd.Output()
	var grant struct {
		Token string `json:"access_token"`
		TTL   int    `json:"expires_in"`
	}
	if err != nil || json.Unmarshal(data, &grant) != nil || !strings.HasPrefix(grant.Token, "grada_") || strings.ContainsAny(grant.Token, " \t\r\n") || grant.TTL < 1 || grant.TTL > 300 {
		return "", 0, &GradError{Code: "login_unavailable", Message: "Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login."}
	}
	return grant.Token, time.Duration(grant.TTL) * time.Second, nil
}
