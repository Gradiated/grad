package grad

import (
	"context"
	"encoding/json"
	"errors"
	"iter"

	"github.com/Gradiated/grad/sdks/go/generated"
)

type (
	// IntegrationProvider is a tool a workspace can connect: "langfuse", "langsmith",
	// "braintrust", "posthog", "phoenix", "huggingface", "wandb" or "mlflow".
	IntegrationProvider = generated.IntegrationProvider
	// IntegrationStatus is "pending" (not verified yet), "active" (the last test passed) or
	// "failing" (LastError says why).
	IntegrationStatus = generated.IntegrationStatus
	// IntegrationUsage is what references an integration: sources, and imports and runs that
	// have not finished.
	IntegrationUsage = generated.IntegrationUsage
)

// Credentials are an integration's write-only keys; set the fields the provider takes:
// Langfuse PublicKey and SecretKey; LangSmith, Braintrust and W&B APIKey; PostHog
// PersonalAPIKey; Phoenix APIKey (optional); Hugging Face Token; MLflow Token (optional).
type Credentials struct {
	PublicKey, SecretKey, APIKey, PersonalAPIKey, Token string
}

func (c Credentials) wire() *generated.IntegrationCredentials {
	out := generated.IntegrationCredentials{
		PublicKey:      optString(c.PublicKey),
		SecretKey:      optString(c.SecretKey),
		APIKey:         optString(c.APIKey),
		PersonalAPIKey: optString(c.PersonalAPIKey),
		Token:          optString(c.Token),
	}
	if out == (generated.IntegrationCredentials{}) {
		return nil
	}
	return &out
}

// IntegrationParams connects a provider.
type IntegrationParams struct {
	Provider IntegrationProvider
	// Name is unique per workspace (default: the provider, then "langfuse-2", ...).
	Name string
	// Host is the provider's base URL (default: its public host). Required for Phoenix (the
	// space or server URL) and MLflow (the tracking URI).
	Host        string
	Credentials Credentials
}

// IntegrationUpdate changes an integration; nil fields keep their value, and the status
// returns to "pending".
type IntegrationUpdate struct {
	// Host: a new base URL, or "" to reset it to the provider's public host. Changing the
	// host of an integration that holds credentials needs every credential again.
	Host *string
	// Credentials rotates the fields set; the others keep their value. Every paused source
	// using the integration resumes.
	Credentials *Credentials
}

func (u IntegrationUpdate) body() map[string]any {
	body := map[string]any{}
	if u.Host != nil {
		body["host"] = nilIfZero(*u.Host)
	}
	if u.Credentials != nil {
		if creds := u.Credentials.wire(); creds != nil {
			body["credentials"] = creds
		} else {
			body["credentials"] = map[string]any{}
		}
	}
	return body
}

// IntegrationLike is an *Integration or an IntegrationName.
type IntegrationLike interface{ integrationName() string }

// IntegrationName refers to an integration by name.
type IntegrationName string

func (n IntegrationName) integrationName() string { return string(n) }

func integrationRef(i IntegrationLike) *string {
	if i == nil {
		return nil
	}
	return optString(i.integrationName())
}

// Integration is a connection to a provider (Langfuse, Hugging Face, W&B, ...) used by
// sources, HF imports and training loggers. Its credentials are never returned.
type Integration struct {
	generated.Integration
	c *Client
}

func (i *Integration) integrationName() string {
	if i == nil {
		return ""
	}
	return i.Name
}

// Test makes one cheap authenticated call to the provider and updates Status and LastError.
func (i *Integration) Test(ctx context.Context) error {
	return i.reload(i.c.Integrations.Test(ctx, i.Name))
}

// Update rotates credentials or changes the host, and reloads the integration.
func (i *Integration) Update(ctx context.Context, u IntegrationUpdate) error {
	return i.reload(i.c.Integrations.Update(ctx, i.Name, u))
}

// Refresh reloads the integration.
func (i *Integration) Refresh(ctx context.Context) error {
	return i.reload(i.c.Integrations.Get(ctx, i.Name))
}

// Delete deletes the integration (*ConflictError while anything uses it; see IntegrationUsageOf).
func (i *Integration) Delete(ctx context.Context) error {
	return i.c.Integrations.Delete(ctx, i.Name)
}

func (i *Integration) reload(fresh *Integration, err error) error {
	if err != nil {
		return err
	}
	i.Integration = fresh.Integration
	return nil
}

// IntegrationsService connects providers. Credentials are write-only.
type IntegrationsService struct{ c *Client }

var errNoIntegrationProvider = errors.New("grad: IntegrationParams.Provider is required (for example \"langfuse\")")

func (s *IntegrationsService) wrap(data *generated.Integration, err error) (*Integration, error) {
	if err != nil {
		return nil, err
	}
	return &Integration{Integration: *data, c: s.c}, nil
}

// Create connects a provider. The integration starts "pending"; call Test to check it.
func (s *IntegrationsService) Create(ctx context.Context, p IntegrationParams) (*Integration, error) {
	if p.Provider == "" {
		return nil, errNoIntegrationProvider
	}
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return s.wrap(api.CreateIntegration(ctx, &generated.CreateIntegrationRequest{
		Provider:    p.Provider,
		Name:        optString(p.Name),
		Host:        optString(p.Host),
		Credentials: p.Credentials.wire(),
	}))
}

// Get fetches an integration by name.
func (s *IntegrationsService) Get(ctx context.Context, name string) (*Integration, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return s.wrap(api.GetIntegration(ctx, name))
}

// List iterates over integrations, newest first; a non-empty provider keeps that provider's.
func (s *IntegrationsService) List(ctx context.Context, provider IntegrationProvider) iter.Seq2[*Integration, error] {
	var filter *generated.ListIntegrationsParamsProvider
	if provider != "" {
		filter = ptr(generated.ListIntegrationsParamsProvider(provider))
	}
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*Integration, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListIntegrations(ctx, &generated.ListIntegrationsParams{Cursor: cursor, Provider: filter})
		if err != nil {
			return nil, nil, err
		}
		out := make([]*Integration, len(page.Data))
		for i := range page.Data {
			out[i] = &Integration{Integration: page.Data[i], c: s.c}
		}
		return out, page.NextCursor, nil
	})
}

// Update rotates credentials (fields left out keep their value) or changes the host. Every
// paused source using the integration resumes.
func (s *IntegrationsService) Update(ctx context.Context, name string, u IntegrationUpdate) (*Integration, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	path, err := generated.EscapePathParam("name", name)
	if err != nil {
		return nil, err
	}
	// A map body, so a reset host is sent as an explicit null.
	var out generated.Integration
	if err := api.T.DoJSON(ctx, generated.RequestSpec{Method: "PATCH", Path: "/v1/integrations/" + path, Body: u.body()}, &out); err != nil {
		return nil, err
	}
	return &Integration{Integration: out, c: s.c}, nil
}

// Delete deletes an integration; while anything uses it the server answers *ConflictError
// integration_in_use (IntegrationUsageOf lists what).
func (s *IntegrationsService) Delete(ctx context.Context, name string) error {
	api, err := s.c.api()
	if err != nil {
		return err
	}
	return api.DeleteIntegration(ctx, name)
}

// Test makes one cheap authenticated call to the provider and returns the integration with
// its new Status ("active" or "failing") and LastError.
func (s *IntegrationsService) Test(ctx context.Context, name string) (*Integration, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return s.wrap(api.TestIntegration(ctx, name))
}

func problemOf(err error) map[string]json.RawMessage {
	var apiErr *APIError
	if !errors.As(err, &apiErr) || len(apiErr.Body) == 0 {
		return nil
	}
	var problem map[string]json.RawMessage
	if json.Unmarshal(apiErr.Body, &problem) != nil {
		return nil
	}
	return problem
}

// IntegrationUsageOf returns what still uses an integration from a 409 integration_in_use.
func IntegrationUsageOf(err error) (*IntegrationUsage, bool) {
	raw, ok := problemOf(err)["used_by"]
	if !ok {
		return nil, false
	}
	var usage IntegrationUsage
	if json.Unmarshal(raw, &usage) != nil {
		return nil, false
	}
	return &usage, true
}

// IntegrationChoicesOf returns the integrations to choose from in a 422 integration_ambiguous
// (pass one of them as the integration); nil otherwise.
func IntegrationChoicesOf(err error) []string {
	raw, ok := problemOf(err)["integrations"]
	if !ok {
		return nil
	}
	var names []string
	if json.Unmarshal(raw, &names) != nil {
		return nil
	}
	return names
}
