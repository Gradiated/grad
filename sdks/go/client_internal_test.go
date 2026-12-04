package grad

import (
	"net/http"
	"testing"
)

func TestCloudClientsKeepIdleConnectionsLonger(t *testing.T) {
	for _, base := range []string{DefaultBaseURL, "https://API.gradiated.com/", "https://api.gradiated.com:443"} {
		c := NewClient(WithBaseURL(base), WithAPIKey("grad_test_key"), WithEnv(func(string) string { return "" }))
		transport, ok := c.httpClient.Transport.(*http.Transport)
		if !ok || transport.IdleConnTimeout != cloudIdleTimeout {
			t.Fatalf("%s: transport %#v", base, c.httpClient.Transport)
		}
	}
	if http.DefaultTransport.(*http.Transport).IdleConnTimeout == cloudIdleTimeout {
		t.Fatal("http.DefaultTransport was changed")
	}
	for _, base := range []string{"http://127.0.0.1:8080", "https://grad.example.com", "https://api.gradiated.com.example.org"} {
		if c := NewClient(WithBaseURL(base), WithAPIKey("grad_test_key"), WithEnv(func(string) string { return "" })); c.httpClient != http.DefaultClient {
			t.Fatalf("%s: a self-hosted server keeps http.DefaultClient", base)
		}
	}
	mine := &http.Client{}
	if c := NewClient(WithAPIKey("grad_test_key"), WithEnv(func(string) string { return "" }), WithHTTPClient(mine)); c.httpClient != mine {
		t.Fatal("WithHTTPClient is used as given")
	}
}
