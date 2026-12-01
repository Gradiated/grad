//go:build windows

package grad

import (
	"os"
	"syscall"
	"unsafe"
)

var (
	kernel32DLL   = syscall.NewLazyDLL("kernel32.dll")
	procLockEx    = kernel32DLL.NewProc("LockFileEx")
	procUnlockEx  = kernel32DLL.NewProc("UnlockFileEx")
)

const lockfileExclusiveLock = 0x00000002

func flockExclusive(f *os.File) error {
	var ol syscall.Overlapped
	r1, _, err := procLockEx.Call(
		uintptr(f.Fd()),
		uintptr(lockfileExclusiveLock),
		0,
		1,
		0,
		uintptr(unsafe.Pointer(&ol)),
	)
	if r1 == 0 {
		return err
	}
	return nil
}

func flockUnlock(f *os.File) error {
	var ol syscall.Overlapped
	r1, _, err := procUnlockEx.Call(
		uintptr(f.Fd()),
		0,
		1,
		0,
		uintptr(unsafe.Pointer(&ol)),
	)
	if r1 == 0 {
		return err
	}
	return nil
}
