package grad

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoginPathByHandle(t *testing.T) {
	dir := t.TempDir()
	if len(filepath.VolumeName(dir)) != 2 {
		t.Skip("requires a local drive")
	}
	helper := filepath.Join(dir, "grad.exe")
	if err := os.WriteFile(helper, nil, 0600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{dir, helper} {
		got, err := loginPathByHandle(path)
		if err != nil {
			t.Fatal(err)
		}
		want, err := filepath.EvalSymlinks(path)
		if err != nil || got != want {
			t.Fatalf("expected %q, got %q (%v)", want, got, err)
		}
	}
}
