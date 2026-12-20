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

// Rotation of the underlying login stays in the CLI, which serializes
// refreshes across SDK processes.
func cliLogin(baseURL, profile, session string) func(context.Context, string) (string, error) {
	var mu sync.Mutex
	var token string
	var renewAt time.Time
	return func(ctx context.Context, rejected string) (string, error) {
		mu.Lock()
		defer mu.Unlock()
		now := time.Now()
		if token != rejected && now.Before(renewAt) {
			return token, nil
		}
		renewAt = time.Time{}
		ctx, cancel := context.WithTimeout(ctx, 65*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, "grad", "__sdk-credential", "--profile="+profile, "--base-url="+baseURL)
		cmd.Env = append(os.Environ(), "GRAD_SDK_SESSION="+session)
		data, err := cmd.Output()
		var grant struct {
			Token string `json:"access_token"`
			TTL   int    `json:"expires_in"`
		}
		if err != nil || json.Unmarshal(data, &grant) != nil || !strings.HasPrefix(grant.Token, "grada_") || strings.ContainsAny(grant.Token, " \t\r\n") || grant.TTL < 1 || grant.TTL > 300 {
			return "", &GradError{Code: "login_failed", Message: "Could not use your Grad login. Update the Grad CLI and run `grad login` again, or set GRADIATED_API_KEY."}
		}
		token = grant.Token
		renewAt = now.Add(time.Duration(grant.TTL-30) * time.Second)
		return token, nil
	}
}
