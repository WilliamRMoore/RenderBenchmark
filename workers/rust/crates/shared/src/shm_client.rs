//! POSIX shared-memory & control-pipe IPC client.
//!
//! Mirrors `workers/cpp/src/shm_client.cpp` and `workers/c#/shared/ShmClient.cs`.
//! This is the ONLY file in the Safe build that contains `unsafe` code (OS FFI
//! for `shm_open`/`fstat`/`mmap`/`read`/`write`). It exposes safe `&mut [u32]`
//! framebuffer slices so `rb-worker-rs-safe` can enforce `#![forbid(unsafe_code)]`.

use std::ffi::CString;
use std::io;
use std::mem::MaybeUninit;
use std::slice;

use crate::protocol::{RB_SHM_MAGIC, RB_SHM_VERSION, RbAck, RbCmd, RbShmHeader};

pub struct ShmClient {
    fd: libc::c_int,
    base: *mut u8,
    total_size: usize,

    pub cmd_fd: libc::c_int,
    pub ack_fd: libc::c_int,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub stride_pixels: usize,
    pub pid: u32,

    fb0_offset: usize,
    fb1_offset: usize,
    fb_u32_len: usize,
}

impl ShmClient {
    /// Open the host-owned POSIX shared memory segment and map it R/W.
    pub fn open(shm_name: &str, cmd_fd: libc::c_int, ack_fd: libc::c_int) -> io::Result<Self> {
        let c_name = CString::new(shm_name)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "SHM name contains NUL"))?;

        let fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDWR, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        let mut st = MaybeUninit::<libc::stat>::uninit();
        if unsafe { libc::fstat(fd, st.as_mut_ptr()) } != 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }
        let total_size = unsafe { st.assume_init().st_size } as usize;

        let mapped = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }

        let base = mapped.cast::<u8>();
        let hdr = unsafe { &mut *(base.cast::<RbShmHeader>()) };
        if hdr.magic != RB_SHM_MAGIC || hdr.version != RB_SHM_VERSION {
            unsafe {
                libc::munmap(mapped, total_size);
                libc::close(fd);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SHM header magic/version",
            ));
        }

        let pid = unsafe { libc::getpid() } as u32;
        hdr.worker_pid = pid;

        let fb_bytes = (hdr.stride as usize) * (hdr.height as usize);
        Ok(Self {
            fd,
            base,
            total_size,
            cmd_fd,
            ack_fd,
            width: hdr.width,
            height: hdr.height,
            stride: hdr.stride,
            stride_pixels: (hdr.stride as usize) >> 2,
            pid,
            fb0_offset: hdr.fb0_offset as usize,
            fb1_offset: hdr.fb1_offset as usize,
            fb_u32_len: fb_bytes >> 2,
        })
    }

    #[inline(always)]
    pub fn header(&self) -> &RbShmHeader {
        unsafe { &*(self.base.cast::<RbShmHeader>()) }
    }

    #[inline(always)]
    pub fn header_mut(&mut self) -> &mut RbShmHeader {
        unsafe { &mut *(self.base.cast::<RbShmHeader>()) }
    }

    /// Safe mutable view over the active SHM framebuffer (`buf_idx` = 0 or 1).
    /// Zero-copy: writes go directly into host-mapped RGBA8 memory.
    #[inline(always)]
    pub fn framebuffer_u32_mut(&mut self, buf_idx: u32) -> &mut [u32] {
        let off = if (buf_idx & 1) == 0 {
            self.fb0_offset
        } else {
            self.fb1_offset
        };
        unsafe {
            let ptr = self.base.add(off).cast::<u32>();
            slice::from_raw_parts_mut(ptr, self.fb_u32_len)
        }
    }

    /// Read one exact 32-byte `RbCmd` from the control pipe.
    /// Returns `Ok(None)` on clean EOF.
    pub fn read_cmd(&self) -> io::Result<Option<RbCmd>> {
        let mut cmd = RbCmd::default();
        let bytes = unsafe {
            slice::from_raw_parts_mut(
                (&mut cmd as *mut RbCmd).cast::<u8>(),
                core::mem::size_of::<RbCmd>(),
            )
        };
        if !read_exact_fd(self.cmd_fd, bytes)? {
            return Ok(None);
        }
        Ok(Some(cmd))
    }

    /// Write one exact 64-byte `RbAck` to the control pipe.
    pub fn write_ack(&self, ack: &RbAck) -> io::Result<bool> {
        let bytes = unsafe {
            slice::from_raw_parts(
                (ack as *const RbAck).cast::<u8>(),
                core::mem::size_of::<RbAck>(),
            )
        };
        write_exact_fd(self.ack_fd, bytes)
    }
}

impl Drop for ShmClient {
    fn drop(&mut self) {
        if !self.base.is_null() {
            unsafe { libc::munmap(self.base.cast::<libc::c_void>(), self.total_size) };
            self.base = core::ptr::null_mut();
        }
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
            self.fd = -1;
        }
    }
}

fn read_exact_fd(fd: libc::c_int, buf: &mut [u8]) -> io::Result<bool> {
    let mut got = 0usize;
    while got < buf.len() {
        let r = unsafe { libc::read(fd, buf[got..].as_mut_ptr().cast(), buf.len() - got) };
        if r > 0 {
            got += r as usize;
        } else if r == 0 {
            return Ok(false);
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
    Ok(true)
}

fn write_exact_fd(fd: libc::c_int, buf: &[u8]) -> io::Result<bool> {
    let mut sent = 0usize;
    while sent < buf.len() {
        let r = unsafe { libc::write(fd, buf[sent..].as_ptr().cast(), buf.len() - sent) };
        if r > 0 {
            sent += r as usize;
        } else if r == 0 {
            return Ok(false);
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
    Ok(true)
}
