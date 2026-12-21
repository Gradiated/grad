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
	root := t.TempDir()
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
	if _, err := windowsLoginCLI(local); !errors.Is(err, exec.ErrNotFound) {
		t.Fatalf("expected no usable helper, got %v", err)
	}
	checkInstalled := func(t *testing.T, path string) {
		t.Helper()
		got, err := windowsLoginCLI(path + sep + bin)
		if err != nil {
			t.Fatal(err)
		}
		want, err := filepath.EvalSymlinks(filepath.Join(bin, "grad.exe"))
		if err != nil || got != want {
			t.Fatalf("expected installed helper %q, got %q (%v)", want, got, err)
		}
	}
	checkInstalled(t, local)
	t.Run("helper link into checkout", func(t *testing.T) {
		shim := t.TempDir()
		if err := os.Symlink(filepath.Join(nested, "grad.exe"), filepath.Join(shim, "grad.exe")); err != nil {
			// Windows reports ERROR_PRIVILEGE_NOT_HELD without symlink privileges.
			if errors.Is(err, os.ErrPermission) || (runtime.GOOS == "windows" && errors.Is(err, syscall.Errno(1314))) {
				t.Skip("creating symlinks requires permission")
			}
			t.Fatal(err)
		}
		checkInstalled(t, shim)
	})
}
