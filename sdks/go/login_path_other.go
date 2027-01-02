//go:build !windows

package grad

import "path/filepath"

// The Windows PATH search is also exercised by the portable SDK tests.
func resolveLoginPath(path string) (string, error) {
	return filepath.EvalSymlinks(path)
}
