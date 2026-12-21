package grad

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"hash"
	"io"
	"iter"
	"mime"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// Wire types re-exported for convenience.
type (
	// ArtifactProvenance says where an artifact came from: a run, an upload or an HF import.
	ArtifactProvenance = generated.ArtifactProvenance
	// ArtifactDownloadURL is a presigned URL of an artifact bundle (DownloadURL).
	ArtifactDownloadURL = generated.ArtifactDownloadURL
	// TrainableModel is a catalog model.
	TrainableModel = generated.TrainableModel
	// APIKey is a scoped API key (without its secret).
	APIKey = generated.APIKey
	// CreatedAPIKey is a new key and its one-time secret.
	CreatedAPIKey = generated.CreatedAPIKey
)

// Artifact is an immutable trained bundle (adapter weights, manifest, eval report).
type Artifact struct {
	generated.Artifact
	c *Client
}

func (c *Client) artifact(a *generated.Artifact) *Artifact { return &Artifact{Artifact: *a, c: c} }

// Ref is "name@version".
func (a *Artifact) Ref() string { return a.Name + "@" + a.Version }

// ArtifactsService reads and downloads artifacts.
type ArtifactsService struct{ c *Client }

// Get fetches an artifact by id, "name@version" or "name@latest".
func (s *ArtifactsService) Get(ctx context.Context, ref string) (*Artifact, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	a, err := api.GetArtifact(ctx, ref)
	if err != nil {
		return nil, err
	}
	return s.c.artifact(a), nil
}

// ArtifactListOptions filters Artifacts.List; the zero value lists every artifact.
type ArtifactListOptions struct {
	// Name keeps one name's versions.
	Name string
	// Search keeps artifacts whose name contains it (any case) or whose id is exactly it.
	Search string
}

// List iterates over artifacts, newest first.
func (s *ArtifactsService) List(ctx context.Context, o ArtifactListOptions) iter.Seq2[*Artifact, error] {
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*Artifact, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListArtifacts(ctx, &generated.ListArtifactsParams{Cursor: cursor, Name: optString(o.Name), Q: optString(o.Search)})
		if err != nil {
			return nil, nil, err
		}
		out := make([]*Artifact, len(page.Data))
		for i := range page.Data {
			out[i] = s.c.artifact(&page.Data[i])
		}
		return out, page.NextCursor, nil
	})
}

// Download is the result of a verified download.
type Download struct {
	Path      string
	SHA256    string
	SizeBytes int64
}

type downloadConfig struct{ verify, extract bool }

// DownloadOption configures Download.
type DownloadOption func(*downloadConfig)

// SkipChecksum disables SHA-256 verification (not recommended).
func SkipChecksum() DownloadOption { return func(d *downloadConfig) { d.verify = false } }

var hex64 = regexp.MustCompile(`^[0-9a-f]{64}$`)

func expectedSHA(resp *generated.StreamResponse) (string, error) {
	expected := strings.ToLower(strings.TrimSpace(resp.Header.Get("X-Artifact-Sha256")))
	if !hex64.MatchString(expected) {
		return "", &ChecksumMismatchError{GradError: &GradError{Code: "invalid_checksum_header", RequestID: resp.RequestID,
			Message: fmt.Sprintf("grad: %s returned no valid X-Artifact-Sha256 header (got %q); refusing an unverifiable download", resp.URL, expected)}, Expected: expected}
	}
	return expected, nil
}

var unsafeFileChars = regexp.MustCompile(`[^A-Za-z0-9._@-]+`)

func downloadFileName(resp *generated.StreamResponse, ref string) string {
	if _, params, err := mime.ParseMediaType(resp.Header.Get("Content-Disposition")); err == nil {
		name := filepath.Base(params["filename"])
		if name != "" && name != "." && name != ".." && name != string(filepath.Separator) {
			return unsafeFileChars.ReplaceAllString(name, "_")
		}
	}
	return unsafeFileChars.ReplaceAllString(ref, "_") + ".grad.tar.gz"
}

// Download streams an artifact bundle (.grad.tar.gz) to dest, verifying its SHA-256
// against X-Artifact-Sha256 while writing a temp file next to it, then renames it into
// place. dest may be a file path, or a directory (existing, or ending in a separator)
// that receives <name>-<version>.grad.tar.gz. On mismatch nothing is left behind and
// the error matches ErrChecksumMismatch. With Extract, dest is a directory that receives the
// bundle's verified files instead.
func (s *ArtifactsService) Download(ctx context.Context, ref, dest string, opts ...DownloadOption) (*Download, error) {
	cfg := &downloadConfig{verify: true}
	for _, opt := range opts {
		opt(cfg)
	}
	if dest == "" {
		dest = "."
	}
	if cfg.extract {
		if err := checkExtractDest(dest); err != nil {
			return nil, err
		}
	}
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	resp, err := api.DownloadArtifact(ctx, ref)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	expected := ""
	if cfg.verify {
		if expected, err = expectedSHA(resp); err != nil {
			return nil, err
		}
	}

	final := dest
	if cfg.extract {
		final = filepath.Join(filepath.Dir(filepath.Clean(dest)), downloadFileName(resp, ref))
	} else if info, statErr := os.Stat(dest); (statErr == nil && info.IsDir()) || strings.HasSuffix(dest, string(filepath.Separator)) || strings.HasSuffix(dest, "/") {
		final = filepath.Join(dest, downloadFileName(resp, ref))
	}
	dir := filepath.Dir(final)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".grad-download-*")
	if err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	keep := false
	defer func() {
		if !keep {
			tmp.Close()
			os.Remove(tmp.Name())
		}
	}()
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(tmp, h), resp.Body)
	if err != nil {
		return nil, err
	}
	if err := tmp.Sync(); err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	actual := hex.EncodeToString(h.Sum(nil))
	if cfg.verify && actual != expected {
		return nil, &ChecksumMismatchError{GradError: &GradError{Code: "checksum_mismatch", RequestID: resp.RequestID,
			Message: fmt.Sprintf("grad: artifact %s SHA-256 mismatch: expected %s, got %s; the download was discarded", ref, expected, actual)}, Expected: expected, Actual: actual}
	}
	if cfg.extract {
		if err := extractInto(tmp.Name(), dest); err != nil {
			return nil, err
		}
		return &Download{Path: dest, SHA256: actual, SizeBytes: n}, nil
	}
	if err := os.Chmod(tmp.Name(), 0o644); err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	if err := os.Rename(tmp.Name(), final); err != nil {
		return nil, fmt.Errorf("grad: %w", err)
	}
	keep = true
	if d, err := os.Open(dir); err == nil {
		_ = d.Sync()
		d.Close()
	}
	return &Download{Path: final, SHA256: actual, SizeBytes: n}, nil
}

// ArtifactStream is an open artifact download; reading to EOF verifies the SHA-256.
type ArtifactStream struct {
	// Body returns *ChecksumMismatchError instead of io.EOF when the bytes don't match.
	Body io.ReadCloser
	// SHA256 is the expected digest from X-Artifact-Sha256.
	SHA256 string
	// FileName is the server's suggested file name.
	FileName string
	// SizeBytes is the Content-Length (-1 when unknown).
	SizeBytes int64
}

type verifyingReader struct {
	body     io.ReadCloser
	h        hash.Hash
	expected string
	ref      string
	done     bool
}

func (v *verifyingReader) Read(p []byte) (int, error) {
	n, err := v.body.Read(p)
	v.h.Write(p[:n])
	if errors.Is(err, io.EOF) && !v.done {
		v.done = true
		if actual := hex.EncodeToString(v.h.Sum(nil)); actual != v.expected {
			return n, &ChecksumMismatchError{GradError: &GradError{Code: "checksum_mismatch",
				Message: fmt.Sprintf("grad: artifact %s SHA-256 mismatch: expected %s, got %s", v.ref, v.expected, actual)}, Expected: v.expected, Actual: actual}
		}
	}
	return n, err
}

func (v *verifyingReader) Close() error { return v.body.Close() }

// Open streams an artifact without writing it to disk (verification happens at EOF).
func (s *ArtifactsService) Open(ctx context.Context, ref string) (*ArtifactStream, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	resp, err := api.DownloadArtifact(ctx, ref)
	if err != nil {
		return nil, err
	}
	expected, err := expectedSHA(resp)
	if err != nil {
		resp.Body.Close()
		return nil, err
	}
	size := int64(-1)
	if n, perr := fmt.Sscan(resp.Header.Get("Content-Length"), &size); n != 1 || perr != nil {
		size = -1
	}
	return &ArtifactStream{Body: &verifyingReader{body: resp.Body, h: sha256.New(), expected: expected, ref: ref}, SHA256: expected, FileName: downloadFileName(resp, ref), SizeBytes: size}, nil
}

// Download streams this artifact to dest; see ArtifactsService.Download.
func (a *Artifact) Download(ctx context.Context, dest string, opts ...DownloadOption) (*Download, error) {
	return a.c.Artifacts.Download(ctx, a.ID, dest, opts...)
}

// DownloadURL returns a presigned URL of the artifact's bundle (valid 15 minutes), to
// download straight from storage; verify the bundle against SHA256.
func (s *ArtifactsService) DownloadURL(ctx context.Context, ref string) (*ArtifactDownloadURL, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.GetArtifactDownloadURL(ctx, ref)
}

// ModelsService lists trainable models.
type ModelsService struct{ c *Client }

// List returns the trainable model catalog.
func (s *ModelsService) List(ctx context.Context) ([]TrainableModel, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	resp, err := api.ListBaseModels(ctx)
	if err != nil {
		return nil, err
	}
	return resp.Data, nil
}

// Get returns one catalog model by id, or *NotFoundError (code "model_not_found") if absent.
func (s *ModelsService) Get(ctx context.Context, modelID string) (*TrainableModel, error) {
	models, err := s.List(ctx)
	if err != nil {
		return nil, err
	}
	for i := range models {
		if models[i].ID == modelID {
			m := models[i]
			return &m, nil
		}
	}
	detail := fmt.Sprintf("Model %q is not in this server's catalog (see client.Models.List).", modelID)
	return nil, &NotFoundError{APIError: &APIError{
		GradError: &GradError{Status: 404, Code: "model_not_found", Message: "grad: " + detail},
		Title:     "Model not found",
		Detail:    detail,
		Type:      "https://gradiated.com/problems/model_not_found",
		Method:    "GET",
		URL:       s.c.baseURL + "/v1/base-models",
	}}
}

// KeysService manages scoped API keys.
type KeysService struct{ c *Client }

// Create mints a scoped key; Secret is shown only once. It always sends the
// scopes, so an empty list is refused (422) rather than becoming an admin key:
// use CreateUnscoped for that.
func (s *KeysService) Create(ctx context.Context, name string, scopes ...string) (*CreatedAPIKey, error) {
	return s.create(ctx, &generated.CreateAPIKeyRequest{Name: name, Scopes: []generated.APIKeyScope{}}, scopes)
}

// CreateUnscoped mints a key without scopes: an admin key on a self-hosted
// server, or one with the caller's role on Gradiated Cloud (after `grad login`).
func (s *KeysService) CreateUnscoped(ctx context.Context, name string) (*CreatedAPIKey, error) {
	return s.create(ctx, &generated.CreateAPIKeyRequest{Name: name}, nil)
}

// CreateExpiring mints an unscoped key that stops working at expiresAt
// (Gradiated Cloud only; a self-hosted server answers 422 key_expiry_unsupported).
func (s *KeysService) CreateExpiring(ctx context.Context, name string, expiresAt time.Time) (*CreatedAPIKey, error) {
	at := expiresAt.UTC().Format(time.RFC3339)
	return s.create(ctx, &generated.CreateAPIKeyRequest{Name: name, ExpiresAt: &at}, nil)
}

func (s *KeysService) create(ctx context.Context, req *generated.CreateAPIKeyRequest, scopes []string) (*CreatedAPIKey, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	// A nil Scopes is dropped by `omitzero`; an empty one is sent as [].
	for _, sc := range scopes {
		req.Scopes = append(req.Scopes, generated.APIKeyScope(sc))
	}
	return api.CreateAPIKey(ctx, req)
}

// Get fetches a workspace API key by id (metadata only).
func (s *KeysService) Get(ctx context.Context, id string) (*APIKey, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.GetAPIKey(ctx, id)
}

// List iterates over keys.
func (s *KeysService) List(ctx context.Context) iter.Seq2[*APIKey, error] {
	return paginate(ctx, func(ctx context.Context, cursor *string) ([]*APIKey, *string, error) {
		api, err := s.c.api()
		if err != nil {
			return nil, nil, err
		}
		page, err := api.ListAPIKeys(ctx, &generated.ListAPIKeysParams{Cursor: cursor})
		if err != nil {
			return nil, nil, err
		}
		return pointers(page.Data), page.NextCursor, nil
	})
}

// Revoke disables a key.
func (s *KeysService) Revoke(ctx context.Context, id string) (*APIKey, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.RevokeAPIKey(ctx, id)
}
