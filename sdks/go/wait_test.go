package grad

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"
)

func TestPollDeadlineDuringStep(t *testing.T) {
	c := NewClient()
	w := newWaitConfig([]WaitOption{WithWaitTimeout(100 * time.Millisecond)})
	// Only the callback ran past the deadline. The response was on time.
	var observed context.Context
	w.onStatus = func(string) { <-observed.Done() }
	err := c.poll(context.Background(), w, "run", func(ctx context.Context) (string, bool, error) {
		observed = ctx
		return "completed", true, nil
	})
	if err != nil {
		t.Errorf("lost terminal result: %v", err)
	}
	w.onStatus = nil
	failure := newError("invalid_score", "invalid score")
	err = c.poll(context.Background(), w, "eval", func(ctx context.Context) (string, bool, error) {
		<-ctx.Done()
		return "awaiting_scores", false, failure
	})
	if err != failure {
		t.Errorf("lost scorer failure: %v", err)
	}
	err = c.poll(context.Background(), w, "run", func(ctx context.Context) (string, bool, error) {
		<-ctx.Done()
		return "completed", true, nil
	})
	var timeout *WaitTimeoutError
	if !errors.As(err, &timeout) {
		t.Errorf("accepted a late result: %v", err)
	}
	err = c.poll(context.Background(), w, "run", func(ctx context.Context) (string, bool, error) {
		// A metrics fetch was interrupted after the run status was observed.
		<-ctx.Done()
		return "running", false, ctx.Err()
	})
	if !errors.As(err, &timeout) || timeout.LastStatus != "running" {
		t.Errorf("expected timeout with latest status, got %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	w.timeout = time.Nanosecond
	err = c.poll(ctx, w, "run", func(ctx context.Context) (string, bool, error) {
		return "", false, ctx.Err()
	})
	if !errors.Is(err, context.Canceled) {
		t.Errorf("lost caller cancellation: %v", err)
	}
}

func TestPollUsesInjectedClock(t *testing.T) {
	now := time.Unix(1, 0)
	c := NewClient(WithClock(func() time.Time { return now }))
	w := newWaitConfig([]WaitOption{WithWaitTimeout(time.Minute)})
	err := c.poll(context.Background(), w, "run", func(ctx context.Context) (string, bool, error) {
		if _, ok := ctx.Deadline(); ok {
			t.Error("unexpected wall-clock deadline with injected clock")
		}
		now = now.Add(time.Minute)
		return "running", false, nil
	})
	var timeout *WaitTimeoutError
	if !errors.As(err, &timeout) || timeout.LastStatus != "running" {
		t.Fatalf("want timeout from injected clock, got %v", err)
	}
}

func TestPollTimeoutForwardedAsCancellation(t *testing.T) {
	c := NewClient()
	w := newWaitConfig([]WaitOption{WithWaitTimeout(100 * time.Millisecond)})
	err := c.poll(context.Background(), w, "eval", func(ctx context.Context) (string, bool, error) {
		worker, cancel := context.WithCancel(context.Background())
		defer cancel()
		stop := context.AfterFunc(ctx, cancel)
		defer stop()
		<-worker.Done()
		return "awaiting_scores", false, fmt.Errorf("scorer: %w", worker.Err())
	})
	var timeout *WaitTimeoutError
	if !errors.As(err, &timeout) || timeout.LastStatus != "awaiting_scores" {
		t.Fatalf("expected a poll timeout, got %v", err)
	}
}
