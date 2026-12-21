package grad

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

var finalLoginPath = syscall.NewLazyDLL("kernel32.dll").NewProc("GetFinalPathNameByHandleW")

func resolveLoginPath(path string) (string, error) {
	resolved, err := filepath.EvalSymlinks(path)
	if !errors.Is(err, os.ErrPermission) {
		return resolved, err
	}
	return loginPathByHandle(path)
}

// EvalSymlinks inspects every parent. A traversable local installation can
// still be verified through a handle to the directory or executable itself.
func loginPathByHandle(path string) (string, error) {
	name, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return "", err
	}
	const share = syscall.FILE_SHARE_READ | syscall.FILE_SHARE_WRITE | syscall.FILE_SHARE_DELETE
	h, err := syscall.CreateFile(name, 0, share, nil, syscall.OPEN_EXISTING, syscall.FILE_FLAG_BACKUP_SEMANTICS, 0)
	if err != nil {
		return "", err
	}
	defer syscall.CloseHandle(h)
	buf := make([]uint16, 32768)
	n, _, callErr := finalLoginPath.Call(uintptr(h), uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)), 0)
	if n == 0 {
		return "", callErr
	}
	if n >= uintptr(len(buf)) {
		return "", syscall.ENAMETOOLONG
	}
	// Restrict this fallback to ordinary local drive names. Never reinterpret
	// a UNC, device or extended-only path as a different launch target.
	local, ok := strings.CutPrefix(syscall.UTF16ToString(buf[:n]), `\\?\`)
	if !ok || len(filepath.VolumeName(local)) != 2 || !filepath.IsAbs(local) {
		return "", os.ErrPermission
	}
	original, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(local)
	if err != nil || !os.SameFile(original, info) {
		return "", os.ErrPermission
	}
	return local, nil
}
