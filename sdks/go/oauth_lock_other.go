//go:build !unix && !windows

package grad

import "os"

func flockExclusive(_ *os.File) error { return nil }
func flockUnlock(_ *os.File) error    { return nil }
