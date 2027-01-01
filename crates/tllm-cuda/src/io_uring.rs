//! Zero-dependency raw Linux `io_uring` batched read engine.
//!
//! Ported from `magnitudedev/magnitude` (`inference/seismic/io/src/scheduler/uring.rs`),
//! licensed under the Apache License, Version 2.0.
//!
//! Submits multiple positional reads (`IORING_OP_READ`) or scatter-gather reads
//! (`IORING_OP_READV`) in a single `io_uring_enter` syscall so cold MoE expert loads
//! run at high NVMe queue depth instead of QD=1 synchronous `pread`.
//!
//! Gracefully returns `None` from [`IoUring::try_new`] when running on non-Linux
//! targets, unsupported architectures, older kernels without `IORING_OP_READ` /
//! `IORING_OP_READV`, or restricted environments (`ENOSYS` / `EPERM` / `EACCES`).

#[cfg(unix)]
use std::os::fd::RawFd;

/// One positional read request for [`IoUring::read_batch_results`].
#[cfg(unix)]
pub(crate) struct ReadOp<'a> {
    pub fd: RawFd,
    pub offset: u64,
    pub dst: &'a mut [u8],
}

/// One scatter-gather positional read request (`IORING_OP_READV`).
#[cfg(all(test, unix))]
pub(crate) struct ReadvOp<'a> {
    pub fd: RawFd,
    pub offset: u64,
    pub bufs: Vec<&'a mut [u8]>,
}

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "loongarch64",
        target_arch = "s390x",
        target_arch = "powerpc64",
    )
))]
mod imp {
    use super::ReadOp;
    use std::ffi::{c_int, c_long, c_uint, c_void};
    use std::io;
    use std::mem::size_of;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Mutex, OnceLock};

    // Generic Linux syscall numbers (Linux 5.1+, identical across 64-bit arches above).
    const SYS_IO_URING_SETUP: c_long = 425;
    const SYS_IO_URING_ENTER: c_long = 426;
    const SYS_IO_URING_REGISTER: c_long = 427;

    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_SHARED: c_int = 0x1;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    const MAP_POPULATE: c_int = 0x8000;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const MAP_POPULATE: c_int = 0;
    const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;

    // Generic Linux errno constants across the 64-bit arches above.
    const EPERM: i32 = 1;
    const EINTR: i32 = 4;
    const EAGAIN: i32 = 11;
    const EACCES: i32 = 13;
    const EBUSY: i32 = 16;
    const ENOSYS: i32 = 38;

    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x8000_0000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;

    const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
    const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
    const IORING_REGISTER_PROBE: c_uint = 8;
    const IO_URING_OP_SUPPORTED: u16 = 1 << 0;

    const IORING_OP_READV: u8 = 1;
    const IORING_OP_READ: u8 = 22;

    const DEFAULT_SHARED_RING_ENTRIES: u32 = 64;
    const PROBE_OPS_LEN: usize = 32;

    extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        op_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        addr3: u64,
        resv: u64,
    }

    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct IoUringProbeOp {
        op: u8,
        resv: u8,
        flags: u16,
        resv2: u32,
    }

    #[repr(C)]
    struct IoUringProbe {
        last_op: u8,
        ops_len: u8,
        resv: u16,
        resv2: [u32; 3],
        ops: [IoUringProbeOp; PROBE_OPS_LEN],
    }

    #[cfg(test)]
    #[repr(C)]
    #[derive(Copy, Clone)]
    struct IoVec {
        iov_base: *mut c_void,
        iov_len: usize,
    }

    const _: () = assert!(size_of::<IoSqringOffsets>() == 40);
    const _: () = assert!(size_of::<IoCqringOffsets>() == 40);
    const _: () = assert!(size_of::<IoUringParams>() == 120);
    const _: () = assert!(size_of::<IoUringSqe>() == 64);
    const _: () = assert!(size_of::<IoUringCqe>() == 16);

    static RING_UNAVAILABLE: AtomicBool = AtomicBool::new(false);
    static SHARED_RING: OnceLock<Option<Mutex<IoUring>>> = OnceLock::new();

    fn sys_io_uring_setup(entries: u32, params: &mut IoUringParams) -> io::Result<OwnedFd> {
        // SAFETY: `params` is a valid mutable `IoUringParams` struct for the syscall.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — raw Linux io_uring_setup syscall
        let fd = unsafe { syscall(SYS_IO_URING_SETUP, entries, params as *mut IoUringParams) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `io_uring_setup` returned a fresh file descriptor owned by us.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — wraps newly created io_uring fd
        Ok(unsafe { OwnedFd::from_raw_fd(fd as RawFd) })
    }

    fn sys_io_uring_register_probe(ring_fd: RawFd) -> io::Result<IoUringProbe> {
        let mut probe = IoUringProbe {
            last_op: 0,
            ops_len: 0,
            resv: 0,
            resv2: [0; 3],
            ops: [IoUringProbeOp::default(); PROBE_OPS_LEN],
        };
        // SAFETY: `probe` holds `PROBE_OPS_LEN` trailing `IoUringProbeOp` entries.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — raw Linux io_uring_register probe
        let ret = unsafe {
            syscall(
                SYS_IO_URING_REGISTER,
                ring_fd,
                IORING_REGISTER_PROBE,
                (&raw mut probe).cast::<c_void>(),
                PROBE_OPS_LEN as c_uint,
            )
        };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(probe)
    }

    fn probe_supports_read_ops(ring_fd: RawFd) -> io::Result<()> {
        let probe = sys_io_uring_register_probe(ring_fd)?;
        let supported = |op: u8| -> bool {
            let idx = op as usize;
            idx < usize::from(probe.ops_len)
                && idx < PROBE_OPS_LEN
                && (probe.ops[idx].flags & IO_URING_OP_SUPPORTED) != 0
        };
        if supported(IORING_OP_READ) && supported(IORING_OP_READV) {
            Ok(())
        } else {
            Err(io::Error::from_raw_os_error(ENOSYS))
        }
    }

    /// Returns whether an `io_uring` failure means the runtime cannot use `io_uring`
    /// (`ENOSYS`, `EPERM`, `EACCES`).
    fn is_unavailable_err(err: &io::Error) -> bool {
        matches!(err.raw_os_error(), Some(ENOSYS | EPERM | EACCES))
    }

    /// Owned Linux `io_uring` ring supporting synchronous batched `IORING_OP_READ`
    /// and `IORING_OP_READV` submission.
    pub(crate) struct IoUring {
        fd: OwnedFd,
        sq_ptr: *mut u8,
        sq_size: usize,
        cq_ptr: *mut u8,
        cq_size: usize,
        single_mmap: bool,
        sqes_ptr: *mut IoUringSqe,
        sqes_size: usize,

        sq_head: *const AtomicU32,
        sq_tail_kernel: *const AtomicU32,
        sq_mask: u32,
        sq_entries: u32,
        sq_array: *mut u32,
        sq_tail: u32,
        pending_sqes: u32,

        cq_head_kernel: *const AtomicU32,
        cq_tail: *const AtomicU32,
        cq_mask: u32,
        cqes: *const IoUringCqe,
        cq_head: u32,
    }

    // SAFETY: `IoUring` owns its fd and mapped ring pages exclusively; callers must
    // synchronize access (e.g., via `Mutex<IoUring>`).
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — exclusive owner of io_uring ring mappings
    unsafe impl Send for IoUring {}

    impl IoUring {
        /// Try to create a ring with at least `entries` submission queue slots.
        /// Returns `None` if `io_uring` is unavailable (`ENOSYS` / `EPERM` / `EACCES`)
        /// or kernel probing fails.
        pub(crate) fn try_new(entries: u32) -> Option<Self> {
            if RING_UNAVAILABLE.load(Ordering::Relaxed) {
                return None;
            }
            match Self::new(entries) {
                Ok(ring) => Some(ring),
                Err(err) => {
                    if is_unavailable_err(&err) {
                        RING_UNAVAILABLE.store(true, Ordering::Relaxed);
                    }
                    tracing::debug!(error = %err, "io_uring unavailable; falling back to pread");
                    None
                }
            }
        }

        /// Create and mmap a new `io_uring` ring with `entries` (rounded up to a power of two).
        pub(crate) fn new(entries: u32) -> io::Result<Self> {
            let entries = entries.max(2).next_power_of_two();
            let mut params = IoUringParams::default();
            let fd = sys_io_uring_setup(entries, &mut params)?;
            probe_supports_read_ops(fd.as_raw_fd())?;

            let sq_size = params.sq_off.array as usize + params.sq_entries as usize * size_of::<u32>();
            let cq_size = params.cq_off.cqes as usize + params.cq_entries as usize * size_of::<IoUringCqe>();
            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            let sq_map_size = if single_mmap { sq_size.max(cq_size) } else { sq_size };

            let mmap_ring = |size: usize, offset: i64| -> io::Result<*mut u8> {
                // SAFETY: mapping kernel-provided io_uring ring region on our owned `fd`.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — mmap kernel io_uring ring
                let ptr = unsafe {
                    mmap(
                        ptr::null_mut(),
                        size,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE,
                        fd.as_raw_fd(),
                        offset,
                    )
                };
                if ptr == MAP_FAILED {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(ptr.cast::<u8>())
                }
            };

            let sq_ptr = mmap_ring(sq_map_size, IORING_OFF_SQ_RING)?;
            let cq_ptr = if single_mmap {
                sq_ptr
            } else {
                match mmap_ring(cq_size, IORING_OFF_CQ_RING) {
                    Ok(ptr) => ptr,
                    Err(err) => {
                        // SAFETY: `sq_ptr` was just mapped with `sq_map_size`.
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — munmap on error unwind
                        unsafe { munmap(sq_ptr.cast(), sq_map_size) };
                        return Err(err);
                    }
                }
            };

            let sqes_size = params.sq_entries as usize * size_of::<IoUringSqe>();
            let sqes_ptr = match mmap_ring(sqes_size, IORING_OFF_SQES) {
                Ok(ptr) => ptr.cast::<IoUringSqe>(),
                Err(err) => {
                    if !single_mmap {
                        // SAFETY: `cq_ptr` was mapped with `cq_size`.
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — munmap on error unwind
                        unsafe { munmap(cq_ptr.cast(), cq_size) };
                    }
                    // SAFETY: `sq_ptr` was mapped with `sq_map_size`.
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — munmap on error unwind
                    unsafe { munmap(sq_ptr.cast(), sq_map_size) };
                    return Err(err);
                }
            };

            // SAFETY: all offsets are kernel-validated byte offsets inside the mapped ring regions.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — kernel-provided io_uring ring offsets
            unsafe {
                let sq_head = sq_ptr.add(params.sq_off.head as usize).cast::<AtomicU32>();
                let sq_tail_kernel = sq_ptr.add(params.sq_off.tail as usize).cast::<AtomicU32>();
                let sq_mask = *sq_ptr.add(params.sq_off.ring_mask as usize).cast::<u32>();
                let sq_entries = *sq_ptr.add(params.sq_off.ring_entries as usize).cast::<u32>();
                let sq_array = sq_ptr.add(params.sq_off.array as usize).cast::<u32>();
                let sq_tail = (*sq_tail_kernel).load(Ordering::Acquire);

                let cq_head_kernel = cq_ptr.add(params.cq_off.head as usize).cast::<AtomicU32>();
                let cq_tail = cq_ptr.add(params.cq_off.tail as usize).cast::<AtomicU32>();
                let cq_mask = *cq_ptr.add(params.cq_off.ring_mask as usize).cast::<u32>();
                let cqes = cq_ptr.add(params.cq_off.cqes as usize).cast::<IoUringCqe>();
                let cq_head = (*cq_head_kernel).load(Ordering::Acquire);

                Ok(Self {
                    fd,
                    sq_ptr,
                    sq_size: sq_map_size,
                    cq_ptr,
                    cq_size,
                    single_mmap,
                    sqes_ptr,
                    sqes_size,
                    sq_head,
                    sq_tail_kernel,
                    sq_mask,
                    sq_entries,
                    sq_array,
                    sq_tail,
                    pending_sqes: 0,
                    cq_head_kernel,
                    cq_tail,
                    cq_mask,
                    cqes,
                    cq_head,
                })
            }
        }

        fn sq_space(&self) -> usize {
            // SAFETY: `sq_head` points into the live SQ ring mapping.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — atomic read of io_uring SQ head
            let head = unsafe { (*self.sq_head).load(Ordering::Acquire) };
            self.sq_entries.saturating_sub(self.sq_tail.wrapping_sub(head)) as usize
        }

        fn push_sqe(&mut self, sqe: IoUringSqe) -> bool {
            if self.sq_space() == 0 {
                return false;
            }
            let sq_seq = self.sq_tail;
            let idx = (sq_seq & self.sq_mask) as usize;
            // SAFETY: `idx < sq_entries`; exclusive producer of SQEs.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — write SQE into owned ring slot
            unsafe {
                ptr::write(self.sqes_ptr.add(idx), sqe);
                ptr::write(self.sq_array.add(idx), idx as u32);
            }
            self.sq_tail = self.sq_tail.wrapping_add(1);
            self.pending_sqes += 1;
            true
        }

        fn drain_cqes(&mut self, out: &mut Vec<IoUringCqe>) {
            out.clear();
            // SAFETY: `cq_tail` and `cqes` point into the live CQ ring mapping.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — read completed io_uring CQEs
            let tail = unsafe { (*self.cq_tail).load(Ordering::Acquire) };
            let mut head = self.cq_head;
            while head != tail {
                let idx = (head & self.cq_mask) as usize;
                // SAFETY: `idx <= cq_mask < cq_entries`.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — read CQE at masked ring index
                let cqe = unsafe { ptr::read(self.cqes.add(idx)) };
                out.push(cqe);
                head = head.wrapping_add(1);
            }
            if head != self.cq_head {
                self.cq_head = head;
                // SAFETY: `cq_head_kernel` points into the live CQ ring mapping.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — release consumed CQEs to kernel
                unsafe { (*self.cq_head_kernel).store(head, Ordering::Release) };
            }
        }

        fn submit_and_wait(&mut self, min_complete: u32) -> io::Result<()> {
            if self.pending_sqes > 0 {
                // SAFETY: publishes all SQEs written up to `sq_tail` to the kernel.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — publish SQ tail to kernel
                unsafe { (*self.sq_tail_kernel).store(self.sq_tail, Ordering::Release) };
            }
            loop {
                let to_submit = self.pending_sqes;
                if to_submit == 0 && min_complete == 0 {
                    return Ok(());
                }
                let flags = if min_complete > 0 { IORING_ENTER_GETEVENTS } else { 0 };
                // SAFETY: valid `io_uring_enter` syscall on our owned `fd`.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — raw Linux io_uring_enter syscall
                let ret = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER,
                        self.fd.as_raw_fd(),
                        to_submit,
                        min_complete,
                        flags,
                        ptr::null::<c_void>(),
                        0usize,
                    )
                };
                if ret >= 0 {
                    let submitted = ret as u32;
                    self.pending_sqes = self.pending_sqes.saturating_sub(submitted);
                    if self.pending_sqes == 0 {
                        return Ok(());
                    }
                    continue;
                }
                let err = io::Error::last_os_error();
                match err.raw_os_error() {
                    Some(EINTR | EAGAIN | EBUSY) => continue,
                    _ => return Err(err),
                }
            }
        }

        /// Submit all `ops` via `IORING_OP_READ` in high-QD waves (bounded by ring capacity),
        /// handling short reads and `EINTR`, and return per-op `io::Result<()>`.
        ///
        /// Every in-flight CQE is reaped before returning so caller buffers are never dropped
        /// or aliased while the kernel still holds pointers to them.
        pub(crate) fn read_batch_results(&mut self, ops: &mut [ReadOp<'_>]) -> io::Result<Vec<io::Result<()>>> {
            let n = ops.len();
            let mut results: Vec<io::Result<()>> = (0..n).map(|_| Ok(())).collect();
            if n == 0 {
                return Ok(results);
            }
            let mut done = vec![0usize; n];
            let mut pending: Vec<usize> = (0..n).filter(|&i| !ops[i].dst.is_empty()).collect();
            let mut cqes = Vec::with_capacity(self.sq_entries as usize);
            let mut in_flight = 0usize;

            while !pending.is_empty() || in_flight > 0 {
                while self.sq_space() > 0 {
                    let Some(idx) = pending.pop() else { break };
                    let op = &mut ops[idx];
                    let off = op.offset + done[idx] as u64;
                    let rem = op.dst.len() - done[idx];
                    let chunk = rem.min(u32::MAX as usize) as u32;
                    // SAFETY: `done[idx] < op.dst.len()`; buffer remains pinned until CQE arrives.
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — destination slice pointer for in-flight io_uring read
                    let addr = unsafe { op.dst.as_mut_ptr().add(done[idx]) } as u64;
                    let sqe = IoUringSqe {
                        opcode: IORING_OP_READ,
                        fd: op.fd,
                        off,
                        addr,
                        len: chunk,
                        user_data: idx as u64,
                        ..IoUringSqe::default()
                    };
                    let pushed = self.push_sqe(sqe);
                    debug_assert!(pushed);
                    in_flight += 1;
                }

                let min_complete = if in_flight > 0 { 1 } else { 0 };
                if let Err(err) = self.submit_and_wait(min_complete) {
                    if in_flight == 0 {
                        return Err(err);
                    }
                    // Cannot return safely while the kernel may still write to `ops` buffers.
                    panic!("io_uring_enter failed with {in_flight} in-flight reads: {err}");
                }

                self.drain_cqes(&mut cqes);
                for cqe in &cqes {
                    in_flight -= 1;
                    let idx = cqe.user_data as usize;
                    if cqe.res < 0 {
                        let errno = -cqe.res;
                        if errno == EINTR || errno == EAGAIN {
                            pending.push(idx);
                        } else {
                            results[idx] = Err(io::Error::from_raw_os_error(errno));
                        }
                    } else if cqe.res == 0 {
                        results[idx] =
                            Err(io::Error::new(io::ErrorKind::UnexpectedEof, "io_uring read hit unexpected EOF"));
                    } else {
                        done[idx] += cqe.res as usize;
                        if done[idx] < ops[idx].dst.len() {
                            pending.push(idx);
                        }
                    }
                }
            }

            Ok(results)
        }

        /// Submit all `ops` via `IORING_OP_READV` (scatter-gather) in high-QD waves.
        #[cfg(test)]
        pub(crate) fn readv_batch_results(
            &mut self,
            ops: &mut [super::ReadvOp<'_>],
        ) -> io::Result<Vec<io::Result<()>>> {
            let n = ops.len();
            let mut results: Vec<io::Result<()>> = (0..n).map(|_| Ok(())).collect();
            if n == 0 {
                return Ok(results);
            }

            let mut iovecs: Vec<Box<[IoVec]>> = ops
                .iter_mut()
                .map(|op| {
                    op.bufs
                        .iter_mut()
                        .filter(|b| !b.is_empty())
                        .map(|b| IoVec { iov_base: b.as_mut_ptr().cast(), iov_len: b.len() })
                        .collect::<Vec<_>>()
                        .into_boxed_slice()
                })
                .collect();
            let mut iov_idx = vec![0usize; n];
            let mut done = vec![0usize; n];
            let totals: Vec<usize> = iovecs.iter().map(|v| v.iter().map(|iv| iv.iov_len).sum()).collect();
            let mut pending: Vec<usize> = (0..n).filter(|&i| totals[i] > 0).collect();
            let mut cqes = Vec::with_capacity(self.sq_entries as usize);
            let mut in_flight = 0usize;

            while !pending.is_empty() || in_flight > 0 {
                while self.sq_space() > 0 {
                    let Some(idx) = pending.pop() else { break };
                    let rem = &iovecs[idx][iov_idx[idx]..];
                    let sqe = IoUringSqe {
                        opcode: IORING_OP_READV,
                        fd: ops[idx].fd,
                        off: ops[idx].offset + done[idx] as u64,
                        addr: rem.as_ptr() as u64,
                        len: rem.len() as u32,
                        user_data: idx as u64,
                        ..IoUringSqe::default()
                    };
                    let pushed = self.push_sqe(sqe);
                    debug_assert!(pushed);
                    in_flight += 1;
                }

                let min_complete = if in_flight > 0 { 1 } else { 0 };
                if let Err(err) = self.submit_and_wait(min_complete) {
                    if in_flight == 0 {
                        return Err(err);
                    }
                    panic!("io_uring_enter failed with {in_flight} in-flight readv ops: {err}");
                }

                self.drain_cqes(&mut cqes);
                for cqe in &cqes {
                    in_flight -= 1;
                    let idx = cqe.user_data as usize;
                    if cqe.res < 0 {
                        let errno = -cqe.res;
                        if errno == EINTR || errno == EAGAIN {
                            pending.push(idx);
                        } else {
                            results[idx] = Err(io::Error::from_raw_os_error(errno));
                        }
                    } else if cqe.res == 0 {
                        results[idx] =
                            Err(io::Error::new(io::ErrorKind::UnexpectedEof, "io_uring readv hit unexpected EOF"));
                    } else {
                        let mut adv = cqe.res as usize;
                        done[idx] += adv;
                        while adv > 0 && iov_idx[idx] < iovecs[idx].len() {
                            let cur = &mut iovecs[idx][iov_idx[idx]];
                            if adv >= cur.iov_len {
                                adv -= cur.iov_len;
                                cur.iov_len = 0;
                                iov_idx[idx] += 1;
                            } else {
                                // SAFETY: `adv < cur.iov_len`, stays within the buffer slice.
                                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — advance iovec after short readv
                                cur.iov_base = unsafe { cur.iov_base.cast::<u8>().add(adv).cast() };
                                cur.iov_len -= adv;
                                adv = 0;
                            }
                        }
                        if done[idx] < totals[idx] {
                            pending.push(idx);
                        }
                    }
                }
            }

            Ok(results)
        }
    }

    impl Drop for IoUring {
        fn drop(&mut self) {
            // SAFETY: all pointers were mapped in `IoUring::new` with these exact sizes.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — unmap io_uring ring mappings
            unsafe {
                munmap(self.sqes_ptr.cast(), self.sqes_size);
                if !self.single_mmap {
                    munmap(self.cq_ptr.cast(), self.cq_size);
                }
                munmap(self.sq_ptr.cast(), self.sq_size);
            }
        }
    }

    /// Execute `ops` via the process-wide shared `io_uring` ring if available.
    /// Returns `None` when `io_uring` is unavailable so callers can fall back cleanly
    /// to `FileExt::read_exact_at`.
    pub(crate) fn try_read_batch_results(ops: &mut [ReadOp<'_>]) -> Option<io::Result<Vec<io::Result<()>>>> {
        if ops.is_empty() {
            return Some(Ok(Vec::new()));
        }
        let ring_mutex = SHARED_RING.get_or_init(|| IoUring::try_new(DEFAULT_SHARED_RING_ENTRIES).map(Mutex::new));
        let mutex = ring_mutex.as_ref()?;
        let mut ring = mutex.lock().unwrap_or_else(|e| e.into_inner());
        Some(ring.read_batch_results(ops))
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "loongarch64",
        target_arch = "s390x",
        target_arch = "powerpc64",
    )
)))]
mod imp {
    #[cfg(unix)]
    use super::ReadOp;
    #[cfg(unix)]
    use std::io;

    #[allow(dead_code)]
    pub(crate) struct IoUring;

    #[allow(dead_code)]
    impl IoUring {
        pub(crate) fn try_new(_entries: u32) -> Option<Self> {
            None
        }

        #[cfg(unix)]
        pub(crate) fn read_batch_results(&mut self, _ops: &mut [ReadOp<'_>]) -> io::Result<Vec<io::Result<()>>> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "io_uring requires 64-bit Linux"))
        }

        #[cfg(all(test, unix))]
        pub(crate) fn readv_batch_results(
            &mut self,
            _ops: &mut [super::ReadvOp<'_>],
        ) -> io::Result<Vec<io::Result<()>>> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "io_uring requires 64-bit Linux"))
        }
    }

    #[cfg(unix)]
    pub(crate) fn try_read_batch_results(_ops: &mut [ReadOp<'_>]) -> Option<io::Result<Vec<io::Result<()>>>> {
        None
    }
}

#[cfg(unix)]
pub(crate) use imp::try_read_batch_results;
#[allow(unused_imports)]
pub(crate) use imp::IoUring;

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_file(tag: &str, data: &[u8]) -> (PathBuf, File) {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test scratch file
        let path = std::env::temp_dir().join(format!("tllm_io_uring_{tag}_{}_{id}.bin", std::process::id()));
        std::fs::write(&path, data).expect("write temp file");
        let file = File::open(&path).expect("open temp file");
        (path, file)
    }

    #[test]
    fn read_batch_scattered_aligned_slices() {
        const BLOCK: usize = 4096;
        const N_BLOCKS: usize = 16;
        let data: Vec<u8> = (0..BLOCK * N_BLOCKS).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        let (path, file) = temp_file("aligned", &data);
        let fd = file.as_raw_fd();

        let offsets: Vec<u64> = [15, 3, 12, 0, 7, 14, 1, 9].into_iter().map(|b| (b * BLOCK) as u64).collect();
        let mut bufs: Vec<Vec<u8>> = (0..offsets.len()).map(|_| vec![0u8; BLOCK]).collect();

        {
            let mut ops: Vec<ReadOp<'_>> =
                offsets.iter().zip(bufs.iter_mut()).map(|(&offset, buf)| ReadOp { fd, offset, dst: buf }).collect();

            match IoUring::try_new(16) {
                Some(mut ring) => {
                    let results = ring.read_batch_results(&mut ops).expect("io_uring read_batch_results");
                    for r in results {
                        r.expect("per-op io_uring read");
                    }
                }
                None => {
                    // Graceful fallback when restricted by seccomp / kernel policy / non-Linux.
                    for op in ops {
                        file.read_exact_at(op.dst, op.offset).expect("fallback read_exact_at");
                    }
                }
            }
        }

        for (off, buf) in offsets.iter().zip(bufs.iter()) {
            let start = *off as usize;
            assert_eq!(buf.as_slice(), &data[start..start + BLOCK], "mismatch at offset {start}");
        }
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn read_batch_unaligned_and_wave_wrap() {
        let total = 4096 * 12 + 321;
        let data: Vec<u8> = (0..total).map(|i| ((i * 29 + 11) & 0xff) as u8).collect();
        let (path, file) = temp_file("waves", &data);
        let fd = file.as_raw_fd();

        let ranges: Vec<(u64, usize)> = (0..20)
            .map(|i| {
                let len = if i == 5 { 0 } else { (i * 197 + 13) % 3500 + 1 };
                let off = (i * 2111 + 37) % (total - len);
                (off as u64, len)
            })
            .collect();
        let mut bufs: Vec<Vec<u8>> = ranges.iter().map(|&(_, len)| vec![0u8; len]).collect();

        {
            let mut ops: Vec<ReadOp<'_>> =
                ranges.iter().zip(bufs.iter_mut()).map(|(&(offset, _), buf)| ReadOp { fd, offset, dst: buf }).collect();

            match IoUring::try_new(8) {
                Some(mut ring) => {
                    let results = ring.read_batch_results(&mut ops).expect("io_uring wave batch");
                    for r in results {
                        r.expect("per-op wave read");
                    }
                }
                None => {
                    for op in ops {
                        file.read_exact_at(op.dst, op.offset).expect("fallback read_exact_at");
                    }
                }
            }
        }

        for (&(off, len), buf) in ranges.iter().zip(bufs.iter()) {
            let s = off as usize;
            assert_eq!(buf.as_slice(), &data[s..s + len], "mismatch at [{s}, {})", s + len);
        }
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn readv_batch_scatter_gather() {
        let total = 4096 * 8;
        let data: Vec<u8> = (0..total).map(|i| ((i * 53 + 7) & 0xff) as u8).collect();
        let (path, file) = temp_file("readv", &data);
        let fd = file.as_raw_fd();

        let mut a0 = vec![0u8; 512];
        let mut a1 = vec![0u8; 1024];
        let mut a2 = vec![0u8; 256];
        let mut b0 = vec![0u8; 2048];
        let mut b1 = vec![0u8; 2048];
        let off_a = 4096u64 * 5 + 123;
        let off_b = 4096u64;

        match IoUring::try_new(8) {
            Some(mut ring) => {
                let mut ops = vec![
                    ReadvOp { fd, offset: off_a, bufs: vec![a0.as_mut_slice(), a1.as_mut_slice(), a2.as_mut_slice()] },
                    ReadvOp { fd, offset: off_b, bufs: vec![b0.as_mut_slice(), b1.as_mut_slice()] },
                ];
                let results = ring.readv_batch_results(&mut ops).expect("io_uring readv_batch_results");
                for r in results {
                    r.expect("per-op io_uring readv");
                }
            }
            None => {
                let a_off = off_a as usize;
                file.read_exact_at(&mut a0, a_off as u64).unwrap();
                file.read_exact_at(&mut a1, (a_off + a0.len()) as u64).unwrap();
                file.read_exact_at(&mut a2, (a_off + a0.len() + a1.len()) as u64).unwrap();
                file.read_exact_at(&mut b0, off_b).unwrap();
                file.read_exact_at(&mut b1, off_b + b0.len() as u64).unwrap();
            }
        }

        let sa = off_a as usize;
        assert_eq!(&a0[..], &data[sa..sa + 512]);
        assert_eq!(&a1[..], &data[sa + 512..sa + 1536]);
        assert_eq!(&a2[..], &data[sa + 1536..sa + 1792]);
        let sb = off_b as usize;
        assert_eq!(&b0[..], &data[sb..sb + 2048]);
        assert_eq!(&b1[..], &data[sb + 2048..sb + 4096]);

        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn shared_try_read_batch_helper() {
        let data: Vec<u8> = (0..8192).map(|i| ((i * 13 + 3) & 0xff) as u8).collect();
        let (path, file) = temp_file("shared", &data);
        let fd = file.as_raw_fd();
        let mut b0 = vec![0u8; 4096];
        let mut b1 = vec![0u8; 4096];
        {
            let mut ops = vec![ReadOp { fd, offset: 4096, dst: &mut b0 }, ReadOp { fd, offset: 0, dst: &mut b1 }];
            match try_read_batch_results(&mut ops) {
                Some(Ok(results)) => {
                    for r in results {
                        r.expect("shared io_uring read");
                    }
                }
                Some(Err(err)) => panic!("shared io_uring batch failed: {err}"),
                None => {
                    for op in ops {
                        file.read_exact_at(op.dst, op.offset).expect("fallback read_exact_at");
                    }
                }
            }
        }
        assert_eq!(&b0[..], &data[4096..8192]);
        assert_eq!(&b1[..], &data[0..4096]);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}
