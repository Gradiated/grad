package grad

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// Deploy errors' codes (*DeployError.Code).
const (
	DeployUnavailable = "deploy_unavailable"
	DeployRejected    = "deploy_rejected"
	DeployTimeout     = "deploy_timeout"
	RunHasNoArtifact  = "run_has_no_artifact"
)

// DeployError means a deploy could not finish; Code is one of the Deploy* constants.
type DeployError struct {
	*GradError
	Version *ModelVersion
	Detail  string
}

// Unwrap exposes the embedded *GradError.
func (e *DeployError) Unwrap() error { return e.GradError }

// ModelVersion is a version of a model served on Gradiated Cloud (the Cloud API's record).
type ModelVersion struct {
	ID            string         `json:"id"`
	Name          string         `json:"name"`
	Task          string         `json:"task"`
	BaseModelID   string         `json:"base_model_id"`
	Status        string         `json:"status"`
	IsProduction  bool           `json:"is_production"`
	CreatedAt     string         `json:"created_at"`
	Adapter       map[string]any `json:"adapter"`
	Qualification *struct {
		Outcome string `json:"outcome"`
		Detail  string `json:"detail,omitempty"`
	} `json:"qualification,omitempty"`
}

// UnmarshalJSON accepts the workspace API's model field and preserves the
// existing Task field and its JSON representation for SDK callers.
func (v *ModelVersion) UnmarshalJSON(data []byte) error {
	type version ModelVersion
	wire := struct {
		*version
		Model string `json:"model"`
	}{version: (*version)(v)}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	if wire.Model != "" {
		v.Task = wire.Model
	}
	return nil
}

// Deployment is a deployed version. Status is "serving" (promoted), "available" (tested, not
// promoted: call it as Model@Version) or "pending" (not tested yet; deploy again to keep waiting).
type Deployment struct {
	Model    string
	Version  string
	ID       string
	Status   string
	Created  bool
	Artifact string
	// Kind is the shape: decision, router, embedding or chat.
	Kind string
	// Ref is model@version: pass it to Decision or Router to call this version.
	Ref string
	// ServedAs is the gateway model id for raw calls: org/model once serving, else org/model/version.
	ServedAs string
	Info     ModelVersion
}

// DeployOptions customizes Deploy.
type DeployOptions struct {
	// Model to publish under (default the artifact's name).
	Model string
	// Version name (default the artifact's version).
	Version string
	// NoPromote publishes and tests without making it the production version.
	NoPromote bool
	// NoWait publishes (and promotes) once, without waiting for serving to test the version.
	NoWait bool
	// Timeout bounds the wait (default 15 minutes); PollInterval is the pause between attempts (default 10 s).
	Timeout      time.Duration
	PollInterval time.Duration
}

// Deploy publishes an artifact on Gradiated Cloud as `grad deploy` does: ref is an artifact
// ("name@version", "name@latest"), a run (id or name: its artifact) or an artifact name (its latest
// version). It publishes (idempotent), waits for serving to test the version unless NoWait, and
// promotes it unless NoPromote.
//
//	dep, err := client.Deploy(ctx, run.ID, &grad.DeployOptions{Model: "support-triage"})
//	// dep.Model, dep.Version, dep.Status == "support-triage", "2026-12-03-1", "serving"
func (c *Client) Deploy(ctx context.Context, ref string, opts *DeployOptions) (*Deployment, error) {
	if opts == nil {
		opts = &DeployOptions{}
	}
	api, err := c.api()
	if err != nil {
		return nil, err
	}
	call := func(method, path string, body, out any, info func(generated.ResponseInfo), retries int) error {
		ro := []generated.RequestOption{generated.WithRetries(retries)}
		if info != nil {
			ro = append(ro, generated.WithResponseInfo(info))
		}
		return api.T.DoJSON(ctx, generated.RequestSpec{Method: method, Path: path, Body: body}, out, ro...)
	}
	var whoami struct {
		DeploymentMode string `json:"deployment_mode"`
	}
	if err := call("GET", "/v1/whoami", nil, &whoami, nil, 2); err != nil {
		return nil, err
	}
	if whoami.DeploymentMode != "cloud" {
		return nil, &DeployError{GradError: &GradError{Code: DeployUnavailable, Message: fmt.Sprintf("grad: deploy is Gradiated Cloud only: this is a %s grad server, which trains models but doesn't serve them. Download the artifact and serve it yourself: docs/ARTIFACT_FORMATS.md has a reference loader for every format", orDefault(whoami.DeploymentMode, "self-hosted"))}}
	}
	artifact, err := c.resolveArtifact(ctx, call, strings.TrimSpace(ref))
	if err != nil {
		return nil, err
	}
	served := orDefault(opts.Model, artifact.Name)
	var credential struct {
		WorkspaceID      string `json:"workspace_id"`
		OrganizationSlug string `json:"organization_slug"`
	}
	if err := call("GET", "/api/v1/credentials/current", nil, &credential, nil, 2); err != nil {
		return nil, err
	}
	base := "/api/v1/workspaces/" + url.PathEscape(credential.WorkspaceID) + "/models/" + url.PathEscape(served)
	timeout, poll := opts.Timeout, opts.PollInterval
	if timeout <= 0 {
		timeout = 15 * time.Minute
	}
	if poll <= 0 {
		poll = 10 * time.Second
	}
	deadline := time.Now().Add(timeout)
	timedOut := func() error {
		return &DeployError{GradError: &GradError{Code: DeployTimeout, Message: fmt.Sprintf("grad: no serving capacity could test the version within %s; deploy %s again: it returns the same version and tests it again", timeout, ref)}}
	}
	sleep := func() error {
		select {
		case <-time.After(poll):
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	body := map[string]any{"artifact": artifact.ID}
	if opts.Version != "" {
		body["name"] = opts.Version
	}
	var version ModelVersion
	created, outcome := false, ""
	for {
		status := 0
		version = ModelVersion{}
		if err := call("POST", base+"/versions", body, &version, func(info generated.ResponseInfo) { status = info.StatusCode }, 0); err != nil {
			return nil, err
		}
		created, outcome = status == http.StatusCreated, ""
		if version.Qualification != nil {
			outcome = version.Qualification.Outcome
		}
		if outcome == "rejected" {
			return nil, deployRejected(&version, version.Qualification.Detail, nil)
		}
		if outcome != "pending" || opts.NoWait {
			break
		}
		if time.Now().After(deadline) {
			return nil, timedOut()
		}
		if err := sleep(); err != nil {
			return nil, err
		}
	}
	state := "pending"
	if outcome == "passed" {
		state = "available"
	}
	for !opts.NoPromote {
		err := call("PUT", base+"/production", map[string]any{"version_id": version.ID}, nil, nil, 0)
		if err == nil {
			state, version.IsProduction = "serving", true
			break
		}
		var apiErr *APIError
		if !errors.As(err, &apiErr) {
			return nil, err
		}
		if apiErr.Status == http.StatusConflict {
			return nil, deployRejected(&version, apiErr.Detail, err)
		}
		if apiErr.Status != http.StatusServiceUnavailable {
			return nil, err
		}
		if opts.NoWait {
			state = "pending"
			break
		}
		if time.Now().After(deadline) {
			return nil, timedOut()
		}
		if err := sleep(); err != nil {
			return nil, err
		}
	}
	kind := contractKinds[artifact.Format]
	if kind == "" {
		kind = "chat"
	}
	servedAs := credential.OrganizationSlug + "/" + served
	if state != "serving" {
		servedAs += "/" + version.Name
	}
	return &Deployment{Model: served, Version: version.Name, ID: version.ID, Status: state, Created: created, Artifact: artifact.ID, Kind: kind, Ref: served + "@" + version.Name, ServedAs: servedAs, Info: version}, nil
}

type deployArtifact struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Format string `json:"format"`
}

func (c *Client) resolveArtifact(ctx context.Context, call func(string, string, any, any, func(generated.ResponseInfo), int) error, ref string) (*deployArtifact, error) {
	if ref == "" {
		return nil, &GradError{Code: "invalid_argument", Message: "grad: Deploy takes an artifact (\"name@version\"), a run id or name, or an artifact name"}
	}
	get := func(id string) (*deployArtifact, error) {
		var a deployArtifact
		return &a, call("GET", "/v1/artifacts/"+url.PathEscape(id), nil, &a, nil, 2)
	}
	if strings.Contains(ref, "@") {
		return get(ref)
	}
	var run struct {
		ID         string  `json:"id"`
		Status     string  `json:"status"`
		ArtifactID *string `json:"artifact_id"`
	}
	err := call("GET", "/v1/runs/"+url.PathEscape(ref), nil, &run, nil, 2)
	var notFound *NotFoundError
	if errors.As(err, &notFound) {
		return get(ref + "@latest")
	}
	if err != nil {
		return nil, err
	}
	if run.ArtifactID == nil || *run.ArtifactID == "" {
		return nil, &DeployError{GradError: &GradError{Code: RunHasNoArtifact, Message: fmt.Sprintf("grad: run %q has no artifact to deploy (status %s): a run releases one when it completes", run.ID, run.Status)}}
	}
	return get(*run.ArtifactID)
}

func deployRejected(v *ModelVersion, detail string, cause error) error {
	msg := fmt.Sprintf("grad: serving rejected version %q", v.Name)
	if detail != "" {
		msg += ": " + detail
	}
	return &DeployError{GradError: &GradError{Code: DeployRejected, Message: msg + ". Check that the artifact was trained with the current recipe, then retrain if needed", Cause: cause}, Version: v, Detail: detail}
}

func orDefault(s, d string) string {
	if s == "" {
		return d
	}
	return s
}
