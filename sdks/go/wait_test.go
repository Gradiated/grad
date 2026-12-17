package grad

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestPollDeadlineDuringStep(t *testing.T) {
	c := NewClient()
	w := newWaitConfig([]WaitOption{WithWaitTimeout(100 * time.Millisecond)})
	err := c.poll(context.Background(), w, "run", func(ctx context.Context) (string, bool, error) {
		// The terminal response arrived, but a status callback ran past the deadline.
		<-ctx.Done()
		return "completed", true, nil
	})
	if err != nil {
		t.Errorf("lost terminal result: %v", err)
	}
	err = c.poll(context.Background(), w, "run", func(ctx context.Context) (string, bool, error) {
		// A metrics fetch was interrupted after the run status was observed.
		<-ctx.Done()
		return "running", false, ctx.Err()
	})
	var timeout *WaitTimeoutError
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
