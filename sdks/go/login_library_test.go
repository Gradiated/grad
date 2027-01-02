//go:build !windows

package grad

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestLoginLibraryPaths(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	dir := func(name string) string {
		t.Helper()
		path := filepath.Join(root, name)
		if err := os.MkdirAll(path, 0700); err != nil {
			t.Fatal(err)
		}
		return path
	}
	link := func(name, target string) string {
		t.Helper()
		path := filepath.Join(root, name)
		if err := os.Symlink(target, path); err != nil {
			t.Fatal(err)
		}
		return path
	}
	cwd := dir("checkout")
	nested := dir("checkout/lib")
	lib := dir("installed libs")
	second := dir("second")
	external := link("external", lib)
	file := filepath.Join(root, "file")
	if err := os.WriteFile(file, nil, 0600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(cwd)
	t.Setenv("HOME", cwd) // The nested CLI exception never applies to libraries.

	unsafe := strings.Join([]string{
		"", ".", "lib", "../second", cwd, nested, file, filepath.Join(root, "missing"),
		cwd + "/../second", link("alias", cwd), link("nested", nested), link("checkout/out", lib),
		link("colon", dir("bad:path")), link("semicolon", dir("bad;path")),
		link("substitution", dir("$ORIGIN")), link("$LIB", second), "",
	}, ":")
	env := []string{
		"PATH=/bin", "LD_PRELOAD=" + lib, "LD_AUDIT=" + lib, "DYLD_INSERT_LIBRARIES=" + lib,
		"LD_LIBRARY_PATH=" + unsafe + external + ";" + second + ":" + lib + ":",
		"DYLD_LIBRARY_PATH=" + unsafe + external + ":" + second + ":" + lib + ":",
		"DYLD_FALLBACK_LIBRARY_PATH=" + second,
	}
	check := func(platform string, input []string, paths ...string) {
		t.Helper()
		want := append([]string{"GRAD_SDK_PENDING_SESSION=fixture", "PATH=/bin"}, paths...)
		if got := loginEnvironment(input, "fixture", platform); !slices.Equal(got, want) {
			t.Errorf("%s: got %q, want %q", platform, got, want)
		}
	}
	check("linux", env, "LD_LIBRARY_PATH="+lib+":"+second)
	check("darwin", env, "DYLD_LIBRARY_PATH="+lib+":"+second, "DYLD_FALLBACK_LIBRARY_PATH="+second)
	check("windows", env)
	excluded := []string{"PATH=/bin", "LD_LIBRARY_PATH=" + unsafe, "DYLD_LIBRARY_PATH=" + unsafe,
		"DYLD_FALLBACK_LIBRARY_PATH=" + lib + ";" + second}
	check("linux", excluded)
	check("darwin", excluded)
	identity, err := os.Stat(".")
	if err != nil {
		t.Fatal(err)
	}
	lookup := loginLookup{cwd: identity, stat: func(path string) (os.FileInfo, error) {
		if path == root {
			return nil, os.ErrPermission
		}
		return os.Stat(path)
	}}
	if lookup.outsideCheckout(lib, true) {
		t.Fatal("library directories need verifiable ancestors")
	}
	t.Chdir("/")
	check("linux", env)
	check("darwin", env)
}
