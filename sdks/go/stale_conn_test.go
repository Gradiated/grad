package grad_test

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	grad "github.com/Gradiated/grad/sdks/go"
)

type staleConnKey struct{}

// A pooled connection the server has dropped (an idle timeout, a NAT or load balancer forgetting
// it) fails a request already written to it before any answer: the next Select retries it at once
// on a new connection instead of falling back.
func TestRouterRetriesARequestLostOnAStaleConnection(t *testing.T) {
	var opened atomic.Int32
	answer := routerAnswer("openai/gpt-5-mini", map[string]float64{"openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97})
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		conn := r.Context().Value(staleConnKey{}).(*struct{ index, requests int32 })
		n := atomic.AddInt32(&conn.requests, 1)
		if conn.index == 1 && n == 2 {
			// The first connection's second request: hang up without answering.
			raw, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				_ = raw.Close()
			}
			return
		}
		answer(w, r, nil)
	}))
	srv.Config.ConnContext = func(ctx context.Context, _ net.Conn) context.Context {
		return context.WithValue(ctx, staleConnKey{}, &struct{ index, requests int32 }{index: opened.Add(1)})
	}
	srv.Start()
	t.Cleanup(srv.Close)
	c := grad.NewClient(grad.WithBaseURL(srv.URL), grad.WithAPIKey("grad_test_key"), grad.WithEnv(noEnv), grad.WithHTTPClient(&http.Client{Transport: &http.Transport{}}))
	logger, logged := logs()
	router := c.Router("acme/support-router", grad.RouterOptions{Fallback: "openai/gpt-5.5", Candidates: routerCandidates, Timeout: 2 * time.Second, Logger: logger})
	for i := 0; i < 3; i++ {
		pick, err := router.Select(context.Background(), routerMessages, nil)
		if err != nil || pick.Fallback || pick.Model != "openai/gpt-5-mini" {
			t.Fatalf("select %d: %+v %v (log: %s)", i, pick, err, logged.String())
		}
	}
	if n := opened.Load(); n != 2 {
		t.Fatalf("%d connections opened, want 2", n)
	}
}
