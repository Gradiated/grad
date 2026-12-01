package grad

import (
	"bytes"
	"context"
	crand "crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/Gradiated/grad/sdks/go/generated"
)

const (
	defaultOAuthClientID = "grad-cli"
	oauthRefreshLeeway   = 60 * time.Second
)

type configProfile struct {
	BaseURL            string `json:"base_url"`
	APIKey             string `json:"api_key"`
	AccessToken        string `json:"access_token"`
	RefreshToken       string `json:"refresh_token"`
	ExpiresAt          string `json:"expires_at"`
	TokenEndpoint      string `json:"token_endpoint"`
	RevocationEndpoint string `json:"revocation_endpoint"`
	OAuthClientID      string `json:"oauth_client_id"`
	OAuthResource      string `json:"oauth_resource"`
	OAuthScope         string `json:"oauth_scope"`
}

func parseRFC3339(raw string) (time.Time, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return time.Time{}, false
	}
	if t, err := time.Parse(time.RFC3339, trimmed); err == nil {
		return t, true
	}
	if t, err := time.Parse(time.RFC3339Nano, trimmed); err == nil {
		return t, true
	}
	return time.Time{}, false
}

func oauthNeedsRefresh(accessToken, expiresAt string, now time.Time) bool {
	if strings.TrimSpace(accessToken) == "" {
		return true
	}
	exp, ok := parseRFC3339(expiresAt)
	if !ok {
		return true
	}
	return !exp.After(now.Add(oauthRefreshLeeway))
}

func lockOAuthConfig(path string) (func(), error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, &GradError{Code: "invalid_config", Message: fmt.Sprintf("creating config directory %s: %v", dir, err), Cause: err}
	}
	lockPath := path + ".lock"
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, &GradError{Code: "invalid_config", Message: fmt.Sprintf("opening OAuth lock file %s: %v", lockPath, err), Cause: err}
	}
	if err := flockExclusive(f); err != nil {
		_ = f.Close()
		return nil, &GradError{Code: "invalid_config", Message: fmt.Sprintf("locking OAuth lock file %s: %v", lockPath, err), Cause: err}
	}
	return func() {
		_ = flockUnlock(f)
		_ = f.Close()
	}, nil
}

func loadOAuthTokensFromDisk(path, profile string) (accessToken, refreshToken, expiresAt string, ok bool) {
	raw, err := os.ReadFile(path)
	if err != nil || len(bytes.TrimSpace(raw)) == 0 {
		return "", "", "", false
	}
	var file struct {
		Profiles map[string]configProfile `json:"profiles"`
	}
	if err := json.Unmarshal(raw, &file); err != nil {
		return "", "", "", false
	}
	entry, exists := file.Profiles[profile]
	if !exists {
		return "", "", "", false
	}
	return strings.TrimSpace(entry.AccessToken), strings.TrimSpace(entry.RefreshToken), strings.TrimSpace(entry.ExpiresAt), true
}

type oauthTokenManager struct {
	mu            sync.Mutex
	accessToken   string
	refreshToken  string
	expiresAt     string
	tokenEndpoint string
	clientID      string
	resource      string
	profile       string
	configPath    string
	httpClient    *http.Client
	now           func() time.Time
}

func newOAuthTokenManager(p configProfile, profile, configPath string, httpClient *http.Client, now func() time.Time) *oauthTokenManager {
	clientID := strings.TrimSpace(p.OAuthClientID)
	if clientID == "" {
		clientID = defaultOAuthClientID
	}
	base := http.DefaultClient
	if httpClient != nil {
		base = httpClient
	}
	hc := *base
	hc.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	if now == nil {
		now = time.Now
	}
	return &oauthTokenManager{
		accessToken:   strings.TrimSpace(p.AccessToken),
		refreshToken:  strings.TrimSpace(p.RefreshToken),
		expiresAt:     strings.TrimSpace(p.ExpiresAt),
		tokenEndpoint: strings.TrimSpace(p.TokenEndpoint),
		clientID:      clientID,
		resource:      strings.TrimSpace(p.OAuthResource),
		profile:       profile,
		configPath:    configPath,
		httpClient:    &hc,
		now:           now,
	}
}

func (m *oauthTokenManager) canRefresh() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.refreshToken != "" && m.tokenEndpoint != ""
}

func (m *oauthTokenManager) Token(ctx context.Context) (string, error) {
	m.mu.Lock()
	tok := m.accessToken
	exp := m.expiresAt
	canRef := m.refreshToken != "" && m.tokenEndpoint != ""
	m.mu.Unlock()
	if canRef && oauthNeedsRefresh(tok, exp, m.now()) {
		return m.refresh(ctx, "")
	}
	return tok, nil
}

func (m *oauthTokenManager) RefreshOn401(ctx context.Context, failedToken string) (string, error) {
	return m.refresh(ctx, failedToken)
}

func (m *oauthTokenManager) refresh(ctx context.Context, failedToken string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if failedToken != "" {
		if m.accessToken != "" && m.accessToken != failedToken {
			return m.accessToken, nil
		}
	} else if m.accessToken != "" && !oauthNeedsRefresh(m.accessToken, m.expiresAt, m.now()) {
		return m.accessToken, nil
	}

	if m.configPath != "" {
		unlock, err := lockOAuthConfig(m.configPath)
		if err != nil {
			return "", err
		}
		defer unlock()

		if diskAt, diskRt, diskExp, ok := loadOAuthTokensFromDisk(m.configPath, m.profile); ok {
			now := m.now()
			if diskAt != "" && (failedToken == "" || diskAt != failedToken) {
				diskFresh := !oauthNeedsRefresh(diskAt, diskExp, now)
				diskExpTime, hasDiskExp := parseRFC3339(diskExp)
				diskRotatedUsable := diskRt != "" && diskRt != m.refreshToken && (!hasDiskExp || diskExpTime.After(now))
				if diskFresh || diskRotatedUsable {
					m.accessToken = diskAt
					if diskRt != "" {
						m.refreshToken = diskRt
					}
					m.expiresAt = diskExp
					return diskAt, nil
				}
			}
			if diskRt != "" && diskRt != m.refreshToken {
				m.refreshToken = diskRt
				if diskAt != "" {
					m.accessToken = diskAt
				}
				m.expiresAt = diskExp
			}
		}
	}

	if m.refreshToken == "" || m.tokenEndpoint == "" {
		return "", &AuthenticationError{APIError: &APIError{
			GradError: &GradError{
				Status:  http.StatusUnauthorized,
				Code:    "oauth_refresh_failed",
				Message: "OAuth session cannot be refreshed (missing refresh_token or token_endpoint). Run `grad login` to sign in again.",
			},
			Title:  "OAuth refresh failed",
			Detail: "OAuth session cannot be refreshed.",
			Method: http.MethodPost,
			URL:    m.tokenEndpoint,
		}}
	}

	form := url.Values{}
	form.Set("grant_type", "refresh_token")
	form.Set("refresh_token", m.refreshToken)
	form.Set("client_id", m.clientID)
	if m.resource != "" {
		form.Set("resource", m.resource)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.tokenEndpoint, strings.NewReader(form.Encode()))
	if err != nil {
		return "", &GradError{Code: "oauth_refresh_failed", Message: fmt.Sprintf("building OAuth refresh request: %v", err), Cause: err}
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")

	resp, err := m.httpClient.Do(req)
	if err != nil {
		return "", &ConnectionError{GradError: &GradError{
			Code:    "oauth_refresh_failed",
			Message: fmt.Sprintf("OAuth token refresh failed contacting %s: %v", m.tokenEndpoint, err),
			Cause:   err,
		}}
	}
	raw, readErr := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	resp.Body.Close()
	if readErr != nil {
		return "", &ConnectionError{GradError: &GradError{
			Code:    "oauth_refresh_failed",
			Message: fmt.Sprintf("reading OAuth refresh response: %v", readErr),
			Cause:   readErr,
		}}
	}

	raw = bytes.TrimPrefix(raw, []byte{0xEF, 0xBB, 0xBF})
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		var errBody struct {
			Error            string `json:"error"`
			ErrorDescription string `json:"error_description"`
		}
		_ = json.Unmarshal(raw, &errBody)
		code := strings.TrimSpace(errBody.Error)
		if code == "" {
			code = "oauth_refresh_failed"
		}
		detail := fmt.Sprintf("OAuth token refresh rejected (%s)", code)
		if desc := strings.TrimSpace(errBody.ErrorDescription); desc != "" {
			detail = fmt.Sprintf("OAuth token refresh rejected (%s: %s)", code, desc)
		}
		return "", &AuthenticationError{APIError: &APIError{
			GradError: &GradError{
				Status:    resp.StatusCode,
				Code:      code,
				RequestID: resp.Header.Get("X-Request-Id"),
				Message:   detail + ". Session expired or revoked. Run `grad login` to sign in again.",
			},
			Title:  "OAuth refresh failed",
			Detail: detail,
			Type:   "about:blank",
			Method: http.MethodPost,
			URL:    m.tokenEndpoint,
			Header: resp.Header,
			Body:   raw,
		}}
	}

	var tokenResp struct {
		AccessToken  string   `json:"access_token"`
		RefreshToken string   `json:"refresh_token"`
		ExpiresIn    *float64 `json:"expires_in"`
		Scope        string   `json:"scope"`
	}
	if err := json.Unmarshal(raw, &tokenResp); err != nil {
		return "", &DecodeError{GradError: &GradError{
			Status:    resp.StatusCode,
			Code:      "invalid_json",
			RequestID: resp.Header.Get("X-Request-Id"),
			Message:   fmt.Sprintf("OAuth token refresh at %s returned invalid JSON: %v", m.tokenEndpoint, err),
			Cause:     err,
		}}
	}
	access := strings.TrimSpace(tokenResp.AccessToken)
	if access == "" {
		return "", &AuthenticationError{APIError: &APIError{
			GradError: &GradError{
				Status:    resp.StatusCode,
				Code:      "oauth_refresh_failed",
				RequestID: resp.Header.Get("X-Request-Id"),
				Message:   "OAuth server returned an empty access_token during refresh. Run `grad login` to sign in again.",
			},
			Title:  "OAuth refresh failed",
			Detail: "OAuth server returned an empty access_token during refresh.",
			Method: http.MethodPost,
			URL:    m.tokenEndpoint,
			Header: resp.Header,
			Body:   raw,
		}}
	}

	rotated := strings.TrimSpace(tokenResp.RefreshToken)
	if rotated != "" {
		m.refreshToken = rotated
	}
	var newExpiresAt string
	if tokenResp.ExpiresIn != nil && *tokenResp.ExpiresIn > 0 {
		newExpiresAt = m.now().UTC().Add(time.Duration(*tokenResp.ExpiresIn * float64(time.Second))).Truncate(time.Second).Format(time.RFC3339)
	}
	newScope := strings.TrimSpace(tokenResp.Scope)

	m.accessToken = access
	m.expiresAt = newExpiresAt
	if m.configPath != "" {
		if err := saveOAuthTokens(m.configPath, m.profile, access, rotated, newExpiresAt, newScope); err != nil {
			return "", err
		}
	}
	return access, nil
}

func saveOAuthTokens(path, profile, accessToken, refreshToken, expiresAt, oauthScope string) error {
	root := map[string]any{}
	raw, err := os.ReadFile(path)
	if err == nil {
		if len(bytes.TrimSpace(raw)) > 0 {
			if jerr := json.Unmarshal(raw, &root); jerr != nil {
				return &GradError{Code: "invalid_config", Message: fmt.Sprintf("reloading config file %s before saving OAuth token: %v", path, jerr), Cause: jerr}
			}
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return &GradError{Code: "invalid_config", Message: fmt.Sprintf("reading config file %s: %v", path, err), Cause: err}
	}

	profiles, ok := root["profiles"].(map[string]any)
	if !ok || profiles == nil {
		profiles = map[string]any{}
		root["profiles"] = profiles
	}
	entry, ok := profiles[profile].(map[string]any)
	if !ok || entry == nil {
		entry = map[string]any{}
		profiles[profile] = entry
	}
	entry["access_token"] = accessToken
	if refreshToken != "" {
		entry["refresh_token"] = refreshToken
	}
	if expiresAt != "" {
		entry["expires_at"] = expiresAt
	} else {
		delete(entry, "expires_at")
	}
	if oauthScope != "" {
		entry["oauth_scope"] = oauthScope
	}

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return &GradError{Code: "invalid_config", Message: fmt.Sprintf("creating config directory %s: %v", dir, err), Cause: err}
	}
	encoded, err := json.MarshalIndent(root, "", "  ")
	if err != nil {
		return &GradError{Code: "invalid_config", Message: fmt.Sprintf("encoding config file %s: %v", path, err), Cause: err}
	}
	encoded = append(encoded, '\n')

	var randBytes [6]byte
	_, _ = crand.Read(randBytes[:])
	tmp := filepath.Join(dir, fmt.Sprintf(".config.json.%d.%s.tmp", os.Getpid(), hex.EncodeToString(randBytes[:])))
	f, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return &GradError{Code: "invalid_config", Message: fmt.Sprintf("creating temp config file %s: %v", tmp, err), Cause: err}
	}
	writeErr := func() error {
		if _, err := f.Write(encoded); err != nil {
			return err
		}
		if err := f.Sync(); err != nil {
			return err
		}
		return f.Close()
	}()
	if writeErr != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return &GradError{Code: "invalid_config", Message: fmt.Sprintf("writing config file %s: %v", path, writeErr), Cause: writeErr}
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return &GradError{Code: "invalid_config", Message: fmt.Sprintf("renaming config file %s: %v", path, err), Cause: err}
	}
	if runtime.GOOS != "windows" {
		if err := os.Chmod(path, 0o600); err != nil {
			return &GradError{Code: "invalid_config", Message: fmt.Sprintf("chmod 0600 on %s: %v", path, err), Cause: err}
		}
	}
	return nil
}

// Keep generated import referenced even if aliases change.
var _ = (*generated.AuthenticationError)(nil)
