package grad

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
)

func TestWindowsLoginCLI(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	cwd := filepath.Join(root, "checkout")
	nested := filepath.Join(cwd, "bin")
	bin := filepath.Join(root, "installed tools")
	for _, dir := range []string{cwd, nested, bin} {
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "grad.exe"), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	t.Chdir(cwd)
	sep := string(os.PathListSeparator)
	local := strings.Join([]string{"", ".", "bin", cwd, nested, filepath.Join(root, "missing")}, sep)
	if _, err := findLoginCLI(local, true, os.Stat); !errors.Is(err, exec.ErrNotFound) {
		t.Fatalf("expected no usable helper, got %v", err)
	}
	checkInstalled := func(t *testing.T, path string) {
		t.Helper()
		got, err := findLoginCLI(path+sep+bin, true, os.Stat)
		if err != nil {
			t.Fatal(err)
		}
		want, err := filepath.EvalSymlinks(filepath.Join(bin, "grad.exe"))
		if err != nil || got != want {
			t.Fatalf("expected installed helper %q, got %q (%v)", want, got, err)
		}
	}
	checkInstalled(t, local)
	t.Run("restricted ancestor", func(t *testing.T) {
		restricted := filepath.Join(root, "restricted")
		installed := filepath.Join(restricted, "bin")
		if err := os.MkdirAll(installed, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(installed, "grad.exe"), nil, 0600); err != nil {
			t.Fatal(err)
		}
		denied := func(path string) (os.FileInfo, error) {
			if strings.EqualFold(path, restricted) || strings.EqualFold(path, cwd) {
				return nil, os.ErrPermission
			}
			return os.Stat(path)
		}
		entry := installed
		if runtime.GOOS == "windows" {
			// Exercise case normalization on case-insensitive volumes.
			mixed := filepath.Join(root, "Restricted", "Bin")
			if info, err := os.Stat(mixed); err == nil && info.IsDir() {
				entry = mixed
			}
		}
		got, err := findLoginCLI(nested+sep+entry, true, denied)
		want, resolveErr := resolveLoginPath(filepath.Join(installed, "grad.exe"))
		if err != nil || resolveErr != nil || got != want {
			t.Fatalf("expected verified external helper, got %q (%v)", got, err)
		}
	})
	link := func(t *testing.T, target, name string) {
		t.Helper()
		if err := os.Symlink(target, name); err != nil {
			// Windows reports ERROR_PRIVILEGE_NOT_HELD without symlink privileges.
			if errors.Is(err, os.ErrPermission) || (runtime.GOOS == "windows" && errors.Is(err, syscall.Errno(1314))) {
				t.Skip("creating symlinks requires permission")
			}
			t.Fatal(err)
		}
	}
	t.Run("checkout directory link to external install", func(t *testing.T) {
		alias := filepath.Join(cwd, "alias")
		link(t, bin, alias)
		if _, err := findLoginCLI(alias, true, os.Stat); !errors.Is(err, exec.ErrNotFound) {
			t.Fatalf("expected checkout alias to be skipped, got %v", err)
		}
	})
	t.Run("helper link into checkout", func(t *testing.T) {
		shim := t.TempDir()
		link(t, filepath.Join(nested, "grad.exe"), filepath.Join(shim, "grad.exe"))
		checkInstalled(t, shim)
	})
	t.Run("directory link into checkout and executable link back out", func(t *testing.T) {
		inside := filepath.Join(cwd, "shims")
		if err := os.Mkdir(inside, 0700); err != nil {
			t.Fatal(err)
		}
		external := filepath.Join(root, "untrusted.exe")
		if err := os.WriteFile(external, nil, 0600); err != nil {
			t.Fatal(err)
		}
		alias := filepath.Join(root, "alias")
		link(t, inside, alias)
		link(t, external, filepath.Join(inside, "grad.exe"))
		checkInstalled(t, alias)
	})
}
