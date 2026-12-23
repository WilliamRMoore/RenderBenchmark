package main

import (
	"fmt"
	"os"
	"strings"
	"syscall"
	"unsafe"
)

// ShmClient wraps the host-owned POSIX shared memory segment and control pipes.
// Zero-copy: pure Go os.OpenFile("/dev/shm/...") + syscall.Mmap (no cgo required!).
type ShmClient struct {
	file         *os.File
	mapped       []byte
	header       *RbShmHeader
	fb0          []uint32
	fb1          []uint32
	cmdFD        int
	ackFD        int
	Width        uint32
	Height       uint32
	Stride       uint32
	StridePixels uint32
	PID          uint32

	cmdBuf [rbCmdSize]byte
	ackBuf [rbAckSize]byte
}

func openShmClient(shmName string, cmdFD, ackFD int) (*ShmClient, error) {
	// On Linux, POSIX shm_open("/name") maps directly to /dev/shm/name.
	devPath := "/dev/shm/" + strings.TrimPrefix(shmName, "/")
	f, err := os.OpenFile(devPath, os.O_RDWR, 0)
	if err != nil {
		return nil, fmt.Errorf("open shm %q: %w", devPath, err)
	}

	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("stat shm %q: %w", devPath, err)
	}
	totalSize := int(st.Size())
	if totalSize < rbShmHeaderSize {
		f.Close()
		return nil, fmt.Errorf("shm %q too small (%d bytes)", devPath, totalSize)
	}

	mapped, err := syscall.Mmap(int(f.Fd()), 0, totalSize, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("mmap shm %q: %w", devPath, err)
	}

	hdr := (*RbShmHeader)(unsafe.Pointer(&mapped[0]))
	if hdr.Magic != rbShmMagic || hdr.Version != rbShmVersion {
		_ = syscall.Munmap(mapped)
		f.Close()
		return nil, fmt.Errorf("invalid SHM header magic/version (0x%08x / %d)", hdr.Magic, hdr.Version)
	}

	pid := uint32(os.Getpid())
	hdr.WorkerPID = pid

	fbBytes := int(hdr.Stride) * int(hdr.Height)
	fbU32Len := fbBytes >> 2
	fb0Ptr := (*uint32)(unsafe.Pointer(&mapped[int(hdr.FB0Offset)]))
	fb1Ptr := (*uint32)(unsafe.Pointer(&mapped[int(hdr.FB1Offset)]))

	return &ShmClient{
		file:         f,
		mapped:       mapped,
		header:       hdr,
		fb0:          unsafe.Slice(fb0Ptr, fbU32Len),
		fb1:          unsafe.Slice(fb1Ptr, fbU32Len),
		cmdFD:        cmdFD,
		ackFD:        ackFD,
		Width:        hdr.Width,
		Height:       hdr.Height,
		Stride:       hdr.Stride,
		StridePixels: hdr.Stride >> 2,
		PID:          pid,
	}, nil
}

func (c *ShmClient) Close() {
	if c.mapped != nil {
		_ = syscall.Munmap(c.mapped)
		c.mapped = nil
	}
	if c.file != nil {
		_ = c.file.Close()
		c.file = nil
	}
}

func (c *ShmClient) FramebufferU32(bufIdx uint32) []uint32 {
	if (bufIdx & 1) == 0 {
		return c.fb0
	}
	return c.fb1
}

// ReadCmd reads one exact 32-byte RbCmd from cmdFD. Returns ok=false on clean EOF.
func (c *ShmClient) ReadCmd(out *RbCmd) (bool, error) {
	got := 0
	for got < rbCmdSize {
		n, err := syscall.Read(c.cmdFD, c.cmdBuf[got:])
		if n > 0 {
			got += n
		} else if n == 0 {
			if err == nil {
				return false, nil
			}
			if err == syscall.EINTR {
				continue
			}
			return false, err
		} else {
			if err == syscall.EINTR {
				continue
			}
			return false, err
		}
	}
	decodeCmdLE(c.cmdBuf[:], out)
	return true, nil
}

// WriteAck writes one exact 64-byte RbAck to ackFD.
func (c *ShmClient) WriteAck(ack *RbAck) error {
	encodeAckLE(c.ackBuf[:], ack)
	sent := 0
	for sent < rbAckSize {
		n, err := syscall.Write(c.ackFD, c.ackBuf[sent:])
		if n > 0 {
			sent += n
		} else if err == syscall.EINTR {
			continue
		} else if err != nil {
			return err
		} else {
			return fmt.Errorf("short write to ack pipe")
		}
	}
	return nil
}
