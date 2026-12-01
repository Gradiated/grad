package grad

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"iter"
	"os"
	"path/filepath"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// Environment is a versioned Harbor or sandbox environment bundle.
type Environment = generated.Environment

// EnvironmentPushParams configures EnvironmentsService.Push.
type EnvironmentPushParams struct {
	Name        string
	Version     string
	Format      generated.EnvironmentFormat
	DefaultSpec map[string]any
}

// EnvironmentListParams filters EnvironmentsService.List.
type EnvironmentListParams struct {
	Name  string
	Q     string
	Limit int
}

// EnvironmentsService manages versioned Harbor and sandbox environments (/v1/environments).
type EnvironmentsService struct {
	c *Client
}

// Push packs a local environment directory (or .tar.gz archive), uploads it via
// a presigned environment_bundle ticket, and registers it with POST /v1/environments.
func (s *EnvironmentsService) Push(ctx context.Context, path string, p EnvironmentPushParams) (*Environment, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	name := p.Name
	if name == "" {
		name = artifactName(path)
	}
	packed, cleanup, err := packArtifact(path)
	if err != nil {
		return nil, err
	}
	defer cleanup()

	f, err := os.Open(packed)
	if err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	defer f.Close()

	h := sha256.New()
	size, err := io.Copy(h, f)
	if err != nil {
		return nil, fmt.Errorf("grad: hashing %s: %w", packed, err)
	}
	ticket, err := api.CreateUpload(ctx, &generated.CreateUploadRequest{
		Purpose:   generated.CreateUploadRequestPurposeEnvironmentBundle,
		Filename:  filepath.Base(packed),
		SizeBytes: int(size),
		SHA256:    hex.EncodeToString(h.Sum(nil)),
	})
	if err != nil {
		return nil, err
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	if err := s.c.upload(ctx, ticket, f, size); err != nil {
		return nil, err
	}

	req := &generated.CreateEnvironmentRequest{
		Name:        name,
		Version:     optString(p.Version),
		UploadID:    &ticket.UploadID,
		DefaultSpec: p.DefaultSpec,
	}
	if p.Format != "" {
		f := p.Format
		req.Format = &f
	}
	return api.CreateEnvironment(ctx, req)
}

// Create registers an environment bundle directly with POST /v1/environments.
func (s *EnvironmentsService) Create(ctx context.Context, req *generated.CreateEnvironmentRequest) (*Environment, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.CreateEnvironment(ctx, req)
}

// Get fetches an environment by id (env_...), name@version, or name@latest.
func (s *EnvironmentsService) Get(ctx context.Context, ref string, includeBundleURL bool) (*Environment, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	var params *generated.GetEnvironmentParams
	if includeBundleURL {
		b := true
		params = &generated.GetEnvironmentParams{IncludeBundleURL: &b}
	}
	return api.GetEnvironment(ctx, ref, params)
}

// List iterates registered environments, newest first.
func (s *EnvironmentsService) List(ctx context.Context, p EnvironmentListParams) iter.Seq2[*Environment, error] {
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*Environment, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		var limit *int
		if p.Limit > 0 {
			l := p.Limit
			limit = &l
		}
		page, err := api.ListEnvironments(ctx, &generated.ListEnvironmentsParams{
			Name:   optString(p.Name),
			Q:      optString(p.Q),
			Limit:  limit,
			Cursor: cursor,
		})
		if err != nil {
			return nil, nil, err
		}
		return pointers(page.Data), page.NextCursor, nil
	})
}

// Delete soft-deletes a registered environment by id or name@version.
func (s *EnvironmentsService) Delete(ctx context.Context, ref string) (*generated.DeleteEnvironmentResponse, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.DeleteEnvironment(ctx, ref)
}
