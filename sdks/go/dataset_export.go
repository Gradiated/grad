package grad

import (
	"compress/gzip"
	"context"
	"crypto/rand"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// waitReady polls the dataset until version is readable (its fold job ran).
// A new version is pending for seconds on a small dataset and up to a few
// minutes on a large or constantly syncing one.
func (s *DatasetsService) waitReady(ctx context.Context, name string, version int, opts ...WaitOption) (*Dataset, error) {
	w := newWaitConfig(opts)
	var out *Dataset
	err := s.c.poll(ctx, w, fmt.Sprintf("dataset %s version %d", name, version), func(ctx context.Context) (string, bool, error) {
		d, err := s.Get(ctx, name)
		if err != nil {
			return "", false, err
		}
		out = d
		if d.ReadyVersion >= version {
			return "ready", true, nil
		}
		return "pending", false, nil
	})
	return out, err
}

// ready returns d once its current version is readable.
func (s *DatasetsService) ready(ctx context.Context, d *Dataset) (*Dataset, error) {
	if d.ReadyVersion >= d.Version {
		return d, nil
	}
	return s.waitReady(ctx, d.Name, d.Version)
}

// DownloadFormat is the file format of DatasetsService.Download.
type DownloadFormat string

const (
	// DownloadJSONL writes JSON Lines, one record per line as Records yields
	// them (gzip-compressed when the path ends in .gz).
	DownloadJSONL DownloadFormat = "jsonl"
	// DownloadParquet writes the grad.dataset/2 columns without seq and kind
	// (docs/DATASET_STORAGE.md); several files go into the directory path.
	DownloadParquet DownloadFormat = "parquet"
)

// DownloadOptions configure DatasetsService.Download.
type DownloadOptions struct {
	// Format: DownloadJSONL (default) or DownloadParquet.
	Format DownloadFormat
	// Version to download (default: the latest ready version).
	Version int
	// IncludeRaw exports stored provider payloads.
	IncludeRaw bool
	// Wait configures polling of the export job.
	Wait []WaitOption
}

// Download exports a version of the dataset server-side and writes it to
// path: one file, or for a Parquet export of several files, a directory of
// part-NNNNN.parquet files. It returns path. Each file is published separately.
// If the process is killed, a private .grad-export-*.part directory may remain by the
// destination. Remove abandoned staging directories only after downloads have stopped.
func (s *DatasetsService) Download(ctx context.Context, name, path string, o DownloadOptions) (string, error) {
	format := o.Format
	if format == "" {
		format = DownloadJSONL
	}
	if format != DownloadJSONL && format != DownloadParquet {
		return "", newError("invalid_argument", "format must be jsonl or parquet, got %q", format)
	}
	api, err := s.c.api()
	if err != nil {
		return "", err
	}
	wf := generated.DatasetExportFormat(format)
	req := &generated.CreateDatasetExportRequest{Version: optInt(o.Version), Format: &wf}
	if o.IncludeRaw {
		req.IncludeRaw = ptr(true)
	}
	e, err := api.CreateDatasetExport(ctx, name, req)
	if err != nil {
		return "", err
	}
	finished := func(e *generated.DatasetExport) bool {
		return e.Status != generated.DatasetExportStatusQueued && e.Status != generated.DatasetExportStatusRunning
	}
	if !finished(e) {
		id := e.ID
		err = s.c.poll(ctx, newWaitConfig(o.Wait), "export "+id, func(ctx context.Context) (string, bool, error) {
			got, err := api.GetDatasetExport(ctx, name, id)
			if err != nil {
				return "", false, err
			}
			e = got
			return string(got.Status), finished(got), nil
		})
		if err != nil {
			return "", err
		}
	}
	if e.Status != generated.DatasetExportStatusCompleted {
		msg := deref(e.Error)
		if msg == "" {
			msg = "no detail"
		}
		return "", newError("export_failed", "export %s of %q %s: %s", e.ID, name, e.Status, msg)
	}
	// The URLs last an hour: after the first file, each one is fetched fresh.
	id := e.ID
	urlOf := func(ctx context.Context, i int) (string, error) {
		if i == 0 {
			return e.Files[0].URL, nil
		}
		fresh, err := api.GetDatasetExport(ctx, name, id)
		if err != nil {
			return "", err
		}
		if i >= len(fresh.Files) {
			return "", newError("export_changed", "export %s lists %d files, not %d", id, len(fresh.Files), len(e.Files))
		}
		return fresh.Files[i].URL, nil
	}
	if err := s.writeExport(ctx, len(e.Files), urlOf, path, format); err != nil {
		return "", err
	}
	return path, nil
}

// writeExport writes an export's count files to path; urlOf gives file i's presigned URL.
func (s *DatasetsService) writeExport(ctx context.Context, count int, urlOf func(context.Context, int) (string, error), path string, format DownloadFormat) error {
	if format == DownloadParquet && count != 1 {
		if err := os.MkdirAll(path, 0o755); err != nil {
			return fmt.Errorf("grad: %w", err)
		}
		// Keep the directory literal for both publishing and cleanup. Join
		// would simplify symlink/.. and Glob would interpret pattern characters.
		dir := path
		driveRelative := len(dir) == 2 && dir == filepath.VolumeName(dir) && dir[1] == ':'
		if len(dir) > 0 && !os.IsPathSeparator(dir[len(dir)-1]) && !driveRelative {
			dir += string(os.PathSeparator)
		}
		for i := 0; i < count; i++ {
			u, err := urlOf(ctx, i)
			if err != nil {
				return err
			}
			target := dir + fmt.Sprintf("part-%05d.parquet", i)
			if err := stageExportFile(target, func(out io.Writer) error {
				return s.fetchInto(ctx, u, out, false)
			}); err != nil {
				return err
			}
		}
		// Parts left by an earlier, bigger download.
		old, _ := os.ReadDir(path)
		for _, entry := range old {
			var n int
			name := entry.Name()
			if _, err := fmt.Sscanf(name, "part-%d.parquet", &n); err == nil && n >= count &&
				!entry.IsDir() && name == fmt.Sprintf("part-%05d.parquet", n) {
				_ = os.Remove(dir + name)
			}
		}
		return nil
	}
	// gzip members concatenate into one valid gzip file; plain JSONL is gunzipped.
	gunzip := format == DownloadJSONL && !strings.HasSuffix(path, ".gz")
	return stageExportFile(path, func(out io.Writer) error {
		for i := 0; i < count; i++ {
			u, err := urlOf(ctx, i)
			if err != nil {
				return err
			}
			if err := s.fetchInto(ctx, u, out, gunzip); err != nil {
				return err
			}
		}
		return nil
	})
}

func stageExportFile(path string, write func(io.Writer) error) error {
	// Split preserves symlink/.. components and drive-relative paths for Rename.
	dir, _ := filepath.Split(path)
	if dir != "" && dir != filepath.VolumeName(path) {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("grad: %w", err)
		}
	}
	// Hide partial data while retaining the caller's umask on the finished
	// file. Only clean up this download's own staging directory.
	stage := dir + ".grad-export-" + rand.Text() + ".part"
	if err := os.Mkdir(stage, 0o700); err != nil {
		return fmt.Errorf("grad: %w", err)
	}
	defer os.Remove(stage)
	tmp := stage + string(os.PathSeparator) + "data"
	out, err := os.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("grad: %w", err)
	}
	defer os.Remove(tmp)
	defer out.Close()
	if err := write(out); err != nil {
		return err
	}
	if err := out.Close(); err != nil {
		return fmt.Errorf("grad: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		return fmt.Errorf("grad: %w", err)
	}
	return nil
}

// fetchInto writes a presigned URL's body to out (gunzipped if asked).
// It sends no grad credentials: the URL carries its own signature.
func (s *DatasetsService) fetchInto(ctx context.Context, url string, out io.Writer, gunzip bool) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return fmt.Errorf("grad: %w", err)
	}
	resp, err := s.c.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("grad: download: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return newError("download_failed", "download failed: HTTP %d", resp.StatusCode)
	}
	var body io.Reader = resp.Body
	if gunzip {
		zr, err := gzip.NewReader(resp.Body)
		if err != nil {
			return fmt.Errorf("grad: download: %w", err)
		}
		defer zr.Close()
		body = zr
	}
	if _, err := io.Copy(out, body); err != nil {
		return fmt.Errorf("grad: download: %w", err)
	}
	return nil
}

// Download writes this dataset's records to path (see DatasetsService.Download).
func (d *Dataset) Download(ctx context.Context, path string, o DownloadOptions) (string, error) {
	return d.c.Datasets.Download(ctx, d.Name, path, o)
}
