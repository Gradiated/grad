package grad

import (
	"context"
	"errors"
	"time"
)

type waitConfig struct {
	timeout     time.Duration
	minInterval time.Duration
	maxInterval time.Duration
	onStatus    func(status string)
	onMetric    func(MetricPoint)
	onEvent     func(RunEvent)
	confirmDone func() bool
	rubric      Rubric
}

// WaitOption configures Wait on runs, imports and evals.
type WaitOption func(*waitConfig)

// DefaultWaitTimeout is how long Wait polls without WithWaitTimeout (as every SDK).
const DefaultWaitTimeout = 24 * time.Hour

// WithWaitTimeout gives up with *WaitTimeoutError after d (default DefaultWaitTimeout;
// the ctx deadline applies too).
func WithWaitTimeout(d time.Duration) WaitOption { return func(w *waitConfig) { w.timeout = d } }

// WithPollInterval sets the polling backoff bounds (default 500 ms growing to 5 s).
func WithPollInterval(min, max time.Duration) WaitOption {
	return func(w *waitConfig) { w.minInterval, w.maxInterval = min, max }
}

// WithOnStatus is called whenever the observed status changes (for runs: the
// status or the phase; read Run.Phase).
func WithOnStatus(fn func(status string)) WaitOption { return func(w *waitConfig) { w.onStatus = fn } }

// WithOnMetric is called with each new training metric while a run is waited on.
func WithOnMetric(fn func(MetricPoint)) WaitOption { return func(w *waitConfig) { w.onMetric = fn } }

// WithOnEvent makes Run.Wait follow the run's event stream (see Run.Events),
// calling fn with every event: phases, metrics, checkpoints, attempts,
// warnings, logs and the final completed event.
func WithOnEvent(fn func(RunEvent)) WaitOption { return func(w *waitConfig) { w.onEvent = fn } }

// WithRubric supplies the local scorers an eval needs when it was not created by this handle.
func WithRubric(r Rubric) WaitOption { return func(w *waitConfig) { w.rubric = r } }

func newWaitConfig(opts []WaitOption) *waitConfig {
	w := &waitConfig{timeout: DefaultWaitTimeout, minInterval: 500 * time.Millisecond, maxInterval: 5 * time.Second}
	for _, opt := range opts {
		if opt != nil {
			opt(w)
		}
	}
	if w.minInterval <= 0 {
		w.minInterval = 500 * time.Millisecond
	}
	if w.maxInterval < w.minInterval {
		w.maxInterval = w.minInterval
	}
	return w
}

var errPollTimeout = errors.New("grad: wait timeout elapsed")

// poll calls step until it reports done, backing off between calls and tolerating
// transient errors (connection failures, timeouts, 408/429/5xx). step returns the
// current status for callbacks and timeout messages.
func (c *Client) poll(ctx context.Context, w *waitConfig, what string, step func(ctx context.Context) (status string, done bool, err error)) error {
	var deadline time.Time
	if w.timeout > 0 {
		deadline = c.now().Add(w.timeout)
		if !c.customClock {
			var cancel context.CancelFunc
			ctx, cancel = context.WithDeadlineCause(ctx, deadline, errPollTimeout)
			defer cancel()
		}
	}
	interval := w.minInterval
	last := ""
	timeout := func() error {
		return &WaitTimeoutError{
			GradError:  newError("wait_timeout", "timed out after %s waiting for %s (last status %q)", w.timeout, what, last),
			LastStatus: last,
		}
	}
	expired := func() bool {
		if ctx.Err() != nil {
			return context.Cause(ctx) == errPollTimeout
		}
		return !deadline.IsZero() && !c.now().Before(deadline)
	}
	for {
		if expired() {
			return timeout()
		}
		status, done, err := step(ctx)
		if expired() {
			// A definitive failure (e.g. an invalid local score) is still
			// actionable even when the step ran past the deadline.
			// A scorer may forward the deadline to a worker as cancellation.
			canceled := context.Cause(ctx) == errPollTimeout && errors.Is(err, context.Canceled)
			if err != nil && !isTransient(err) && !canceled && !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, errPollTimeout) {
				return err
			}
			if status != "" {
				last = status
			}
			return timeout()
		}
		if err != nil {
			if !isTransient(err) || ctx.Err() != nil {
				return err
			}
		} else {
			if status != last && w.onStatus != nil {
				w.onStatus(status)
			}
			last = status
			if done && (w.confirmDone == nil || w.confirmDone()) {
				return nil
			}
		}
		delay := interval
		if hint := retryDelay(err); hint > delay {
			delay = hint
		}
		if !deadline.IsZero() {
			remaining := deadline.Sub(c.now())
			if remaining <= 0 {
				return timeout()
			}
			if delay > remaining {
				delay = remaining
			}
		}
		if serr := c.sleep(ctx, delay); serr != nil {
			if context.Cause(ctx) == errPollTimeout {
				return timeout()
			}
			return &GradError{Code: "aborted", Message: "grad: stopped waiting for " + what + ": " + serr.Error(), Cause: serr}
		}
		interval = time.Duration(float64(interval) * 1.5)
		if interval > w.maxInterval {
			interval = w.maxInterval
		}
	}
}
