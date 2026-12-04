package grad_test

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

// warmServer serves routes over HTTP/1.1 keep-alive and counts the connections opened;
// slow(key, n) delays the n-th request (from 1) to key.
func warmServer(t *testing.T, routes map[string]route, slow func(key string, n int32) time.Duration) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var opened atomic.Int32
	counts := map[string]*atomic.Int32{}
	for key := range routes {
		counts[key] = &atomic.Int32{}
	}
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		key := r.Method + " " + r.URL.Path
		h, ok := routes[key]
		if !ok {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if slow != nil {
			time.Sleep(slow(key, counts[key].Add(1)))
		}
		h(w, r, body)
	}))
	srv.Config.ConnState = func(_ net.Conn, s http.ConnState) {
		if s == http.StateNew {
			opened.Add(1)
		}
	}
	srv.Start()
	t.Cleanup(srv.Close)
	return srv, &opened
}

// warmClient's new connections take 400 ms to open (a TCP+TLS handshake from far away).
func warmClient(srv *httptest.Server) (*grad.Client, *http.Client) {
	var dialer net.Dialer
	hc := &http.Client{Transport: &http.Transport{DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
		select {
		case <-time.After(400 * time.Millisecond):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		return dialer.DialContext(ctx, network, addr)
	}}}
	return grad.NewClient(grad.WithBaseURL(srv.URL), grad.WithAPIKey("grad_test_key"), grad.WithEnv(noEnv), grad.WithHTTPClient(hc)), hc
}

func secondSlow(route string) func(string, int32) time.Duration {
	return func(key string, n int32) time.Duration {
		if key == route && n == 2 {
			return 400 * time.Millisecond
		}
		return 0
	}
}

// Prod 2026-12-04: from ~93 ms away, one select past the 300 ms deadline made the next ones time
// out, because the timeout closed the connection and a new TLS handshake doesn't fit in 300 ms.
func TestRouterOneSlowSelectDoesNotMakeTheNextOnesTimeOut(t *testing.T) {
	srv, opened := warmServer(t, cloudRoutes(), secondSlow("POST /v1/systemone"))
	c, _ := warmClient(srv)
	logger, _ := logs()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Timeout: 300 * time.Millisecond, Logger: logger})
	if _, err := router.Info(context.Background(), false); err != nil { // Opens the connection; caches the candidates.
		t.Fatal(err)
	}
	var got []string
	for i := 0; i < 5; i++ {
		start := time.Now()
		pick, err := router.Select(context.Background(), routerMessages, &grad.SelectOptions{Strict: true})
		if elapsed := time.Since(start); elapsed > 400*time.Millisecond {
			t.Fatalf("select %d took %v, past its 300 ms deadline", i, elapsed)
		}
		var routerErr *grad.RouterError
		switch {
		case errors.As(err, &routerErr):
			got = append(got, "timeout")
		case err != nil:
			t.Fatalf("select %d: %T %v", i, err, err)
		default:
			got = append(got, pick.Model)
		}
		time.Sleep(200 * time.Millisecond) // Long enough for the slow call to finish in the background.
	}
	want := []string{"openai/gpt-5-mini", "timeout", "openai/gpt-5-mini", "openai/gpt-5-mini", "openai/gpt-5-mini"}
	if !equalStrings(got, want) {
		t.Fatalf("selects %v, want %v", got, want)
	}
	if n := opened.Load(); n != 1 {
		t.Fatalf("%d connections opened, want 1", n)
	}
}

func decideOnWarmServer(t *testing.T, slow func(string, int32) time.Duration) (*grad.DecisionModel[Triage], *http.Client, *atomic.Int32) {
	t.Helper()
	routes := decisionRoutes(nil)
	routes["POST /v1/systemone"] = answerAsked
	srv, opened := warmServer(t, routes, slow)
	c, hc := warmClient(srv)
	triage, err := grad.Decision[Triage](c, "support-triage")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := triage.Contract(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	return triage, hc, opened
}

func decideWithin(triage *grad.DecisionModel[Triage], timeout time.Duration) error {
	_, err := triage.Decide(context.Background(), "x", &grad.DecideOptions[Triage]{Timeout: timeout})
	return err
}

func TestDecisionOneSlowCallKeepsItsConnectionForTheNext(t *testing.T) {
	triage, _, opened := decideOnWarmServer(t, secondSlow("POST /v1/systemone"))
	if err := decideWithin(triage, 250*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	if err := decideWithin(triage, 250*time.Millisecond); !errors.Is(err, grad.ErrDeadlineExceeded) {
		t.Fatalf("slow call: %v, want ErrDeadlineExceeded", err)
	}
	if elapsed := time.Since(start); elapsed > 350*time.Millisecond {
		t.Fatalf("the caller waited %v past its 250 ms deadline", elapsed)
	}
	time.Sleep(250 * time.Millisecond) // The slow call finishes in the background.
	for i := 0; i < 3; i++ {
		if err := decideWithin(triage, 250*time.Millisecond); err != nil {
			t.Fatalf("call %d after the slow one: %v", i, err)
		}
	}
	if n := opened.Load(); n != 1 {
		t.Fatalf("%d connections opened, want 1", n)
	}
}

func TestDecisionColdCallPastTheDeadlineWarmsThePool(t *testing.T) {
	triage, hc, opened := decideOnWarmServer(t, nil)
	hc.CloseIdleConnections() // Cold: the next call needs a new connection, which takes 400 ms.
	before := opened.Load()
	if err := decideWithin(triage, 250*time.Millisecond); !errors.Is(err, grad.ErrDeadlineExceeded) {
		t.Fatalf("cold call: %v, want ErrDeadlineExceeded", err)
	}
	time.Sleep(300 * time.Millisecond)
	for i := 0; i < 3; i++ {
		if err := decideWithin(triage, 250*time.Millisecond); err != nil {
			t.Fatalf("warm call %d: %v", i, err)
		}
	}
	if n := opened.Load() - before; n != 1 {
		t.Fatalf("%d connections opened after going cold, want 1", n)
	}
}

func TestRouterCallersKeepTheirDeadlineWhenEveryAnswerIsSlow(t *testing.T) {
	srv, _ := warmServer(t, cloudRoutes(), func(key string, _ int32) time.Duration {
		if key == "POST /v1/systemone" {
			return time.Second
		}
		return 0
	})
	c, _ := warmClient(srv)
	logger, _ := logs()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Timeout: 200 * time.Millisecond, Logger: logger})
	if _, err := router.Info(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	// More callers than may run past the deadline: all of them still return at it.
	var wg sync.WaitGroup
	start := time.Now()
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if pick, _ := router.Select(context.Background(), routerMessages, nil); !pick.Fallback {
				t.Error("answered before the slow server did")
			}
		}()
	}
	wg.Wait()
	if elapsed := time.Since(start); elapsed > 350*time.Millisecond {
		t.Fatalf("callers waited %v", elapsed)
	}
}

// A decide cancelled long before its deadline stops after DrainGrace, not at deadline+DrainGrace.
func TestDecisionCancelledEarlyStopsAfterTheGrace(t *testing.T) {
	routes := decisionRoutes(nil)
	served := make(chan time.Duration, 1)
	var start atomic.Value
	routes["POST /v1/systemone"] = func(w http.ResponseWriter, r *http.Request, b []byte) {
		select {
		case <-r.Context().Done(): // The client gave up on the request.
		case <-time.After(10 * time.Second):
		}
		served <- time.Since(start.Load().(time.Time))
	}
	srv, _ := warmServer(t, routes, nil)
	c, _ := warmClient(srv)
	triage, err := grad.Decision[Triage](c, "support-triage")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := triage.Contract(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	start.Store(time.Now())
	time.AfterFunc(100*time.Millisecond, cancel)
	if _, err := triage.Decide(ctx, "x", nil); err == nil { // The handle's 30 s timeout.
		t.Fatal("a cancelled decide succeeded")
	}
	select {
	case d := <-served:
		if d < grad.DrainGrace || d > grad.DrainGrace+time.Second {
			t.Fatalf("the request ran %v after the decide started; want about 100 ms + %v", d, grad.DrainGrace)
		}
	case <-time.After(grad.DrainGrace + 3*time.Second):
		t.Fatal("the cancelled request still runs")
	}
}

// More than maxDraining calls in flight must not take every place: a place is taken when the
// caller stops waiting, so slow calls that start while many fast ones are in flight still keep
// their connections.
func TestRouterSlowCallsUnderLoadKeepTheirConnections(t *testing.T) {
	routes := cloudRoutes()
	answer := routes["POST /v1/systemone"]
	routes["POST /v1/systemone"] = func(w http.ResponseWriter, r *http.Request, b []byte) {
		if strings.Contains(string(b), "slow") {
			time.Sleep(500 * time.Millisecond)
		} else {
			time.Sleep(150 * time.Millisecond)
		}
		answer(w, r, b)
	}
	srv, opened := warmServer(t, routes, nil)
	hc := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 64}}
	c := grad.NewClient(grad.WithBaseURL(srv.URL), grad.WithAPIKey("grad_test_key"), grad.WithEnv(noEnv), grad.WithHTTPClient(hc))
	logger, _ := logs()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Candidates: routerCandidates, Timeout: 300 * time.Millisecond, Logger: logger})
	slow := []map[string]any{{"role": "user", "content": "slow"}}
	burst := func(n int, messages []map[string]any) *sync.WaitGroup {
		var wg sync.WaitGroup
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				_, _ = router.Select(context.Background(), messages, nil)
			}()
		}
		return &wg
	}
	fast := burst(12, routerMessages)
	time.Sleep(50 * time.Millisecond) // The 12 fast calls are in flight.
	slowCalls := burst(4, slow)
	fast.Wait()
	slowCalls.Wait()
	time.Sleep(600 * time.Millisecond) // The slow calls finish in the background.
	before := opened.Load()
	var failed atomic.Int32
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := router.Select(context.Background(), routerMessages, &grad.SelectOptions{Strict: true}); err != nil {
				failed.Add(1)
			}
		}()
	}
	wg.Wait()
	if n := opened.Load() - before; n != 0 || failed.Load() != 0 {
		t.Fatalf("the burst opened %d new connections (of %d), %d calls failed", n, before, failed.Load())
	}
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
