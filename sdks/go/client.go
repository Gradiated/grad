package grad

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// DefaultBaseURL is used when no base URL is configured anywhere.
const DefaultBaseURL = "https://api.gradiated.com"

// Environment variables read by NewClient.
const (
	EnvAPIKey    = "GRADIATED_API_KEY"
	EnvAPIKeyAlt = "GRAD_API_KEY"
	EnvBaseURL   = "GRADIATED_BASE_URL"
	EnvProfile   = "GRADIATED_PROFILE"
)

// Client is the Gradiated training and serving client. Create it with NewClient.
type Client struct {
	// API is the generated low-level client (one method per OpenAPI operation).
	// It is nil when the configuration is invalid; every call then returns that error.
	API *generated.Client

	Models       *ModelsService
	Datasets     *DatasetsService
	Environments *EnvironmentsService
	Imports      *ImportsService
	Runs         *RunsService
	Checkpoints  *CheckpointsService
	Artifacts    *ArtifactsService
	Evals        *EvalsService
	Keys         *KeysService
	Integrations *IntegrationsService
	Sources      *SourcesService
	Usage        *UsageService
	// Media uploads and fetches content-addressed multimodal payloads (`med_...`).
	Media *MediaService
	// Trainers start LoRAs you drive op by op (custom training loops).
	Trainers *TrainersService

	baseURL     string
	apiKey      string
	httpClient  *http.Client
	configErr   error
	sleep       func(ctx context.Context, d time.Duration) error
	rand        func() float64
	now         func() time.Time
	customClock bool

	// identity caches the credential's Cloud workspace and organization (deployed models).
	identityMu sync.Mutex
	identityID *cloudIdentity
}

type settings struct {
	apiKey     *string
	baseURL    *string
	profile    string
	configFile string
	httpClient *http.Client
	timeout    time.Duration
	maxRetries *int
	userAgent  string
	sleep      func(ctx context.Context, d time.Duration) error
	rand       func() float64
	now        func() time.Time
	getenv     func(string) string
}

// Option configures a Client.
type Option func(*settings)

// WithAPIKey sets the API key (overrides GRADIATED_API_KEY and the config file).
func WithAPIKey(key string) Option { return func(s *settings) { s.apiKey = &key } }

// WithBaseURL sets the API root (overrides GRADIATED_BASE_URL and the config file).
func WithBaseURL(baseURL string) Option { return func(s *settings) { s.baseURL = &baseURL } }

// WithProfile selects a profile from the config file (default GRADIATED_PROFILE, then "default").
func WithProfile(name string) Option { return func(s *settings) { s.profile = name } }

// WithConfigFile reads credentials from this file instead of $XDG_CONFIG_HOME/gradiated/config.json.
func WithConfigFile(path string) Option { return func(s *settings) { s.configFile = path } }

// cloudIdleTimeout is how long an idle connection to Gradiated Cloud stays pooled: below the
// most common client-side NAT idle timeout (Azure's 4 min) and well under the public load
// balancer's 660 s, so a pooled connection is rarely one the network has already forgotten.
const cloudIdleTimeout = 235 * time.Second

// cloudMaxIdleConnsPerHost is how many idle connections to Gradiated Cloud stay pooled.
const cloudMaxIdleConnsPerHost = 64

// cloudHTTPClient is shared by every client of Gradiated Cloud that brings no *http.Client:
// http.DefaultTransport's settings with up to cloudMaxIdleConnsPerHost idle connections kept
// for cloudIdleTimeout.
var cloudHTTPClient = sync.OnceValue(newCloudHTTPClient)

func newCloudHTTPClient() *http.Client {
	base, ok := http.DefaultTransport.(*http.Transport)
	if !ok { // An app wrapped http.DefaultTransport (tracing, metrics): keep its wrapper.
		return http.DefaultClient
	}
	transport := base.Clone()
	transport.IdleConnTimeout = cloudIdleTimeout
	// DefaultTransport keeps only 2 idle connections per host: a service making concurrent
	// router calls would close the rest after each burst and pay new handshakes on the next.
	transport.MaxIdleConnsPerHost = cloudMaxIdleConnsPerHost
	return &http.Client{Transport: transport}
}

// defaultHTTPClient is the *http.Client for a client given none. Self-hosted servers keep
// http.DefaultClient: grad-server closes idle connections after Node's 5 s, and net/http drops a
// pooled connection once the server's FIN arrives.
func defaultHTTPClient(baseURL string) *http.Client {
	if u, err := url.Parse(baseURL); err == nil && strings.EqualFold(u.Hostname(), "api.gradiated.com") {
		return cloudHTTPClient()
	}
	return http.DefaultClient
}

// WithHTTPClient uses a custom *http.Client (its redirect policy is replaced by the SDK's same-origin policy).
func WithHTTPClient(c *http.Client) Option { return func(s *settings) { s.httpClient = c } }

// WithTimeout bounds each HTTP attempt until its response headers (and the body for JSON calls). Default 60 s.
// Use a context deadline to also bound the wait for a shared CLI login renewal.
func WithTimeout(d time.Duration) Option { return func(s *settings) { s.timeout = d } }

// WithMaxRetries sets the retry budget for transient failures (default 2).
func WithMaxRetries(n int) Option { return func(s *settings) { s.maxRetries = &n } }

// WithUserAgent overrides the User-Agent header.
func WithUserAgent(ua string) Option { return func(s *settings) { s.userAgent = ua } }

// WithSleep replaces the function used to wait between retries and polls (tests use a fake clock).
// It must return ctx.Err() when ctx ends first.
func WithSleep(fn func(ctx context.Context, d time.Duration) error) Option {
	return func(s *settings) { s.sleep = fn }
}

// WithRand replaces the jitter source (values in [0, 1)).
func WithRand(fn func() float64) Option { return func(s *settings) { s.rand = fn } }

// WithClock replaces time.Now for poll timeouts (tests use a fake clock).
// An injected clock is checked between requests. Use ctx to bound in-flight
// requests, since a custom clock cannot schedule a wall-clock timer.
func WithClock(now func() time.Time) Option { return func(s *settings) { s.now = now } }

// WithEnv replaces os.Getenv when resolving configuration (tests).
func WithEnv(getenv func(string) string) Option { return func(s *settings) { s.getenv = getenv } }

type configFile struct {
	DefaultProfile string                   `json:"default_profile"`
	Profiles       map[string]configProfile `json:"profiles"`
}

// configProfile reads the server, API key and CLI session ID. OAuth tokens stay with the CLI.
type configProfile struct {
	Name    string `json:"-"`
	Session any    `json:"oauth_session_id"`
	BaseURL string `json:"base_url"`
	APIKey  string `json:"api_key"`
}

// MissingKeyMessage explains how to authenticate with a remote server.
func MissingKeyMessage(baseURL string) string {
	return "No API key for " + baseURL + ": run grad login, use grad.WithAPIKey, set GRADIATED_API_KEY, or export GRADIATED_PROFILE=local after starting the workspace with `grad --profile local ui --no-open`."
}

func normalizeBaseURL(raw string) string {
	u := strings.TrimRight(strings.TrimSpace(raw), "/")
	if scheme, rest, ok := strings.Cut(u, ":"); ok {
		u = strings.ToLower(scheme) + ":" + rest
	}
	if strings.HasSuffix(u, "/v1") {
		fmt.Fprintf(os.Stderr, "grad: base URL %q ends in /v1; the SDK adds /v1 itself, so it was dropped.\n", u)
		u = strings.TrimSuffix(u, "/v1")
	}
	return u
}

func isLoopback(baseURL string) bool {
	u, err := url.Parse(baseURL)
	if err != nil {
		return false
	}
	host := u.Hostname()
	if host == "localhost" || strings.HasSuffix(host, ".localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// DefaultConfigPath is $XDG_CONFIG_HOME/gradiated/config.json (default ~/.config/gradiated/config.json),
// the config file the grad CLI writes. Pass nil to use the process environment.
// A custom getter cannot distinguish an empty HOME from an unset one.
func DefaultConfigPath(getenv func(string) string) string {
	path, _ := defaultConfigPath(getenv)
	return path
}

// The process home is a fallback for saved keys only. A CLI session must
// come from the supplied environment or an explicitly selected file.
func defaultConfigPath(getenv func(string) string) (path string, allowLogin bool) {
	if path := cliConfigPath(getenv); path != "" {
		return path, true
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, ".config", "gradiated", "config.json"), false
	}
	return "", false
}

func cliConfigPath(getenv func(string) string) string {
	processEnv := getenv == nil
	if processEnv {
		getenv = os.Getenv
	}
	if dir := getenv("XDG_CONFIG_HOME"); filepath.IsAbs(dir) {
		return filepath.Join(dir, "gradiated", "config.json")
	}
	var home string
	var found bool
	if processEnv {
		home, found = os.LookupEnv("HOME")
	} else {
		home = getenv("HOME")
		found = home != ""
	}
	if !found {
		home = getenv("USERPROFILE")
	}
	if home == "" {
		return ""
	}
	return filepath.Join(home, ".config", "gradiated", "config.json")
}

func isCLIConfig(path string) bool {
	cli := cliConfigPath(nil)
	if cli == "" || path == "" {
		return false
	}
	if path == cli {
		return true
	}
	// Compare directory entries, not just file IDs. An atomic save replaces
	// the CLI entry without updating any other hard links.
	file, err := filepath.EvalSymlinks(path)
	if err != nil {
		return false
	}
	other, err := filepath.EvalSymlinks(cli)
	if err != nil {
		return false
	}
	// A refresh can replace the same directory entry between two stats.
	if file == other {
		return true
	}
	// Stat resolves relative paths against the actual cwd even with a symlinked PWD.
	dir := filepath.Dir(file)
	// A file-level bind mount can override one entry in an otherwise shared directory.
	if !sameConfigObject(dir, filepath.Dir(other)) || !sameConfigObject(file, other) {
		return false
	}
	name, want := filepath.Base(file), filepath.Base(other)
	if name == want {
		return true
	}
	if !strings.EqualFold(name, want) {
		return false
	}
	// A case-insensitive lookup has one spelling in the directory. Separate
	// hard links differing only in case have two.
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	matches := 0
	for _, entry := range entries {
		if strings.EqualFold(name, entry.Name()) {
			matches++
		}
	}
	return matches == 1
}

func sameConfigObject(a, b string) bool {
	left, err := os.Stat(a)
	if err != nil {
		return false
	}
	right, err := os.Stat(b)
	return err == nil && os.SameFile(left, right)
}

func readProfile(path, profile string, explicitFile, explicitProfile bool) (configProfile, error) {
	if path == "" {
		return configProfile{}, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) && !explicitFile && !explicitProfile {
			return configProfile{}, nil
		}
		return configProfile{}, fmt.Errorf("reading config file %s: %w", path, err)
	}
	if strings.TrimSpace(string(raw)) == "" {
		if explicitProfile {
			return configProfile{}, fmt.Errorf("profile %q not found in %s", profile, path)
		}
		return configProfile{}, nil
	}
	var cfg configFile
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return configProfile{}, fmt.Errorf("parsing config file %s: %w", path, err)
	}
	target := profile
	if !explicitProfile && target == "" {
		target = strings.TrimSpace(cfg.DefaultProfile)
		if target == "" {
			target = "default"
		}
	}
	p, ok := cfg.Profiles[target]
	if !ok {
		if explicitProfile {
			return configProfile{}, fmt.Errorf("profile %q not found in %s", target, path)
		}
		return configProfile{}, nil
	}
	p.Name = target
	return p, nil
}

// NewClient builds a client. Every SDK and the CLI share one precedence for each setting:
// the option, then the selected profile (WithProfile or GRADIATED_PROFILE), then
// GRADIATED_API_KEY / GRADIATED_BASE_URL, then the default profile of the config file, then
// https://api.gradiated.com. When no key applies, a saved login can supply
// a short-lived training grant through the CLI. A key saved in a profile is only sent to that
// profile's base URL, and a trailing /v1 on the base URL is dropped. Configuration errors (bad
// URL, unreadable config file, missing credentials for a remote server) are returned by the first call
// rather than here, before anything is sent; WithAPIKey("") talks to a server without auth.
func NewClient(opts ...Option) *Client {
	s := &settings{}
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	c := &Client{sleep: s.sleep, rand: s.rand, now: s.now, customClock: s.now != nil}
	if c.sleep == nil {
		c.sleep = sleepContext
	}
	if c.rand == nil {
		var mu sync.Mutex
		r := rand.New(rand.NewSource(time.Now().UnixNano()))
		c.rand = func() float64 {
			mu.Lock()
			defer mu.Unlock()
			return r.Float64()
		}
	}
	if c.now == nil {
		c.now = time.Now
	}

	getenv := s.getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	profile := s.profile
	explicitProfile := profile != ""
	if profile == "" {
		profile = getenv(EnvProfile)
		explicitProfile = profile != ""
	}
	path := s.configFile
	explicitFile := path != ""
	allowLogin := explicitFile
	if !explicitFile {
		path, allowLogin = defaultConfigPath(s.getenv)
	}

	envKey := strings.TrimSpace(getenv(EnvAPIKey))
	if envKey == "" {
		envKey = strings.TrimSpace(getenv(EnvAPIKeyAlt))
	}
	envURL := strings.TrimSpace(getenv(EnvBaseURL))
	covered := (s.baseURL != nil || envURL != "") && (s.apiKey != nil || envKey != "")
	var fileProf configProfile
	if !covered || explicitFile || explicitProfile {
		var err error
		fileProf, err = readProfile(path, profile, explicitFile, explicitProfile)
		if err != nil {
			c.configErr = &GradError{Code: "invalid_config", Message: "grad: " + err.Error(), Cause: err}
		}
	}
	fileBase := strings.TrimSpace(fileProf.BaseURL)
	fileKey := strings.TrimSpace(fileProf.APIKey)

	// Shared precedence: option > selected profile > GRADIATED_* / GRAD_API_KEY > default profile > Cloud.
	var baseURL string
	switch {
	case s.baseURL != nil:
		baseURL = *s.baseURL
	case explicitProfile && fileBase != "":
		baseURL = fileBase
	case envURL != "":
		baseURL = envURL
	case fileBase != "":
		baseURL = fileBase
	default:
		baseURL = DefaultBaseURL
	}
	baseURL = normalizeBaseURL(baseURL)
	// A saved key belongs to its profile's server: never send it anywhere else.
	owner := DefaultBaseURL
	if fileBase != "" {
		owner = normalizeBaseURL(fileBase)
	}
	sameOwner := owner == baseURL
	usableFileKey := ""
	if sameOwner {
		usableFileKey = fileKey
	}
	var apiKey string
	switch {
	case s.apiKey != nil:
		apiKey = *s.apiKey
	case explicitProfile && usableFileKey != "":
		apiKey = usableFileKey
	case envKey != "":
		apiKey = envKey
	case usableFileKey != "":
		apiKey = usableFileKey
	}
	var missingKey error
	// A credential is an API key: a `grad login` token passed as one is refused.
	if strings.HasPrefix(apiKey, "grada_") || strings.HasPrefix(apiKey, "gradr_") {
		missingKey = &GradError{Code: "login_token_not_api_key", Message: "The API key is a `grad login` token (" + apiKey[:6] + "…), not an API key: create a key (`grad keys create`, or in the console) and pass it with grad.WithAPIKey or GRADIATED_API_KEY."}
		apiKey = ""
	}
	var login func(context.Context, string) (string, error)
	var rejectLogin func(string)
	session, _ := fileProf.Session.(string)
	session = strings.TrimSpace(session)
	if missingKey == nil && s.apiKey == nil && apiKey == "" && sameOwner && session != "" && allowLogin && isCLIConfig(path) {
		login, rejectLogin = cliLogin(baseURL, fileProf.Name, session)
	}
	if login == nil && missingKey == nil && s.apiKey == nil && apiKey == "" && !isLoopback(baseURL) {
		msg := MissingKeyMessage(baseURL)
		if fileKey != "" && !sameOwner {
			msg += fmt.Sprintf(" (the key saved in profile '%s' belongs to %s, so it was not sent)", profile, owner)
		}
		missingKey = &GradError{Code: "missing_api_key", Message: msg}
	}
	c.baseURL = baseURL
	c.apiKey = apiKey
	c.httpClient = s.httpClient
	if c.httpClient == nil {
		c.httpClient = defaultHTTPClient(baseURL)
	}

	if c.configErr == nil {
		tcfg := generated.Config{
			BaseURL:     baseURL,
			APIKey:      apiKey,
			Login:       login,
			RejectLogin: rejectLogin,
			HTTPClient:  c.httpClient,
			Timeout:     s.timeout,
			MaxRetries:  s.maxRetries,
			UserAgent:   s.userAgent,
			Sleep:       s.sleep,
			Rand:        s.rand,
		}
		t, err := generated.NewResolvedTransport(tcfg)
		if err != nil {
			c.configErr = err
		} else {
			c.API = generated.NewClient(t)
		}
	}
	if c.configErr == nil {
		c.configErr = missingKey
	}

	c.Models = &ModelsService{c: c}
	c.Datasets = &DatasetsService{c: c}
	c.Environments = &EnvironmentsService{c: c}
	c.Imports = &ImportsService{c: c}
	c.Runs = &RunsService{c: c}
	c.Checkpoints = &CheckpointsService{c: c}
	c.Artifacts = &ArtifactsService{c: c}
	c.Evals = &EvalsService{c: c}
	c.Keys = &KeysService{c: c}
	c.Integrations = &IntegrationsService{c: c}
	c.Sources = &SourcesService{c: c}
	c.Usage = &UsageService{c: c}
	c.Media = &MediaService{c: c}
	c.Trainers = &TrainersService{c: c}
	return c
}

// BaseURL is the resolved API root.
func (c *Client) BaseURL() string { return c.baseURL }

// APIKeyConfigured reports whether an API key is set. CLI grants are separate.
func (c *Client) APIKeyConfigured() bool { return c.apiKey != "" }

// String returns a redacted representation so fmt printing never leaks the API key.
func (c *Client) String() string {
	key := "none"
	if c.apiKey != "" {
		key = "[REDACTED]"
	}
	return fmt.Sprintf("grad.Client{baseURL:%q, apiKey:%s}", c.baseURL, key)
}

// GoString returns a redacted Go-syntax representation so fmt %#v never leaks the API key.
func (c *Client) GoString() string { return c.String() }

// api returns the generated client, or the configuration error.
func (c *Client) api() (*generated.Client, error) {
	if c.configErr != nil {
		return nil, c.configErr
	}
	return c.API, nil
}

func sleepContext(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// WhoamiResponse identifies the authenticated caller, workspace, and deployment mode.
type (
	WhoamiResponse = generated.WhoamiResponse
	DeploymentMode = generated.DeploymentMode
)

// Whoami identifies the authenticated workspace, auth kind, and deployment mode (GET /v1/whoami).
func (c *Client) Whoami(ctx context.Context) (*WhoamiResponse, error) {
	api, err := c.api()
	if err != nil {
		return nil, err
	}
	return api.Whoami(ctx)
}

// OpenSampler starts a decoupled sample-only client (mode "sample") on a model, artifact or checkpoint.
func (c *Client) OpenSampler(ctx context.Context, p SamplerParams) (*SamplingClient, error) {
	return c.Trainers.OpenSampler(ctx, p)
}

func ptr[T any](v T) *T { return &v }

// optString returns nil for "".
func optString(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

// statusQuery joins a status filter for the wire; nil when empty.
func statusQuery[S ~string](statuses []S) *string {
	parts := make([]string, len(statuses))
	for i, s := range statuses {
		parts[i] = string(s)
	}
	return optString(strings.Join(parts, ","))
}

func optInt(n int) *int {
	if n == 0 {
		return nil
	}
	return &n
}

func optFloat(f float64) *float64 {
	if f == 0 {
		return nil
	}
	return &f
}

func deref[T any](p *T) T {
	var zero T
	if p == nil {
		return zero
	}
	return *p
}
