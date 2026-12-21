//! Raw CUDA access: the driver API, NVRTC (runtime compilation of CUDA C) and cuBLAS, all
//! loaded at runtime with `dlopen`/`LoadLibrary`. Nothing is linked at build time, so the
//! crate builds on a machine without CUDA.
//!
//! This is the only module in the crate that uses `unsafe`. Each `unsafe` block calls one
//! driver, NVRTC or cuBLAS function, and the rest of the crate reaches the device only
//! through [`Device`] and [`Buf`]. A [`Buf`] owns its device memory and frees it on drop.
//! A [`Device`] is tied to one thread (CUDA contexts are current per thread), so it is
//! neither `Send` nor `Sync`.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt;
use std::rc::Rc;

use tpt_gpu_primitives::vendor::dynlink::Library;

use crate::kernels::{KERNEL_NAMES, SOURCE};

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
/// A device address, as the driver API defines `CUdeviceptr`.
pub type DevPtr = u64;
type CublasHandle = *mut c_void;
type NvrtcProgram = *mut c_void;

const CUDA_SUCCESS: CuResult = 0;
const CUBLAS_STATUS_SUCCESS: c_int = 0;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const NVRTC_SUCCESS: c_int = 0;
/// Target architecture for the PTX. The driver JIT-compiles it for the installed GPU, so
/// this is a floor, not the exact device.
const PTX_ARCH: &[u8] = b"--gpu-architecture=compute_70\0";

/// A failure from the CUDA stack. Every failure in this module is one of these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    /// The library or device is not present on this machine.
    Unavailable(String),
    /// A driver, NVRTC or cuBLAS call returned an error code.
    Call {
        /// The function that failed.
        call: &'static str,
        /// Its return code.
        code: i32,
    },
    /// The CUDA C source did not compile. The compiler's log is included.
    Compile(String),
    /// The arguments do not fit the model or the device (bad shape, id out of range).
    Invalid(String),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CudaError::Unavailable(m) => write!(f, "CUDA unavailable: {m}"),
            CudaError::Call { call, code } => write!(f, "{call} failed with code {code}"),
            CudaError::Compile(log) => write!(f, "CUDA C did not compile:\n{log}"),
            CudaError::Invalid(m) => write!(f, "invalid GPU request: {m}"),
        }
    }
}

impl std::error::Error for CudaError {}

fn check(call: &'static str, code: CuResult) -> Result<(), CudaError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::Call { call, code })
    }
}

fn load(candidates: &[&str]) -> Result<Library, CudaError> {
    let mut last = String::new();
    for name in candidates {
        match Library::open(name) {
            Ok(lib) => return Ok(lib),
            Err(e) => last = format!("{e:?}"),
        }
    }
    Err(CudaError::Unavailable(format!(
        "none of {candidates:?} could be loaded ({last})"
    )))
}

/// The driver entry points used here. Resolved once, when the device opens.
struct Driver {
    _lib: Library,
    cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cu_primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    cu_primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut DevPtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(DevPtr) -> CuResult,
    cu_memcpy_htod: unsafe extern "C" fn(DevPtr, *const c_void, usize) -> CuResult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, DevPtr, usize) -> CuResult,
    cu_memset_d32: unsafe extern "C" fn(DevPtr, c_uint, usize) -> CuResult,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    cu_module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
}

struct Nvrtc {
    _lib: Library,
    create: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    compile: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int,
    log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int,
    ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int,
    ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut NvrtcProgram) -> c_int,
}

struct Blas {
    _lib: Library,
    create: unsafe extern "C" fn(*mut CublasHandle) -> c_int,
    destroy: unsafe extern "C" fn(CublasHandle) -> c_int,
    sgemm: unsafe extern "C" fn(
        CublasHandle,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        DevPtr,
        c_int,
        DevPtr,
        c_int,
        *const f32,
        DevPtr,
        c_int,
    ) -> c_int,
}

/// One GPU, its primary context, the compiled kernels and a cuBLAS handle.
///
/// Open one with [`Device::open`]. Every [`Buf`] and every operation holds an `Rc` to it, so
/// the context outlives the memory allocated in it.
pub struct Device {
    driver: Driver,
    blas: Blas,
    handle: CublasHandle,
    module: CuModule,
    dev: CuDevice,
    functions: Vec<(&'static str, CuFunction)>,
    name: String,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device").field("name", &self.name).finish()
    }
}

impl Device {
    /// Opens GPU number `ordinal`: loads the libraries, retains the primary context, compiles
    /// the kernels and creates a cuBLAS handle. Fails with [`CudaError::Unavailable`] when
    /// CUDA is not installed or the ordinal does not exist.
    pub fn open(ordinal: i32) -> Result<Rc<Device>, CudaError> {
        let cuda = load(&["nvcuda.dll", "libcuda.so.1", "libcuda.so"])?;
        let cublas = load(&[
            "cublas64_12.dll",
            "libcublas.so.12",
            "cublas64_11.dll",
            "libcublas.so.11",
        ])?;
        let nvrtc = load(&[
            "nvrtc64_120_0.dll",
            "nvrtc64_121_0.dll",
            "nvrtc64_12.dll",
            "libnvrtc.so.12",
            "libnvrtc.so",
        ])?;

        let driver = Driver {
            cu_init: sym(&cuda, b"cuInit\0")?,
            cu_device_get: sym(&cuda, b"cuDeviceGet\0")?,
            cu_primary_ctx_retain: sym(&cuda, b"cuDevicePrimaryCtxRetain\0")?,
            cu_primary_ctx_release: sym(&cuda, b"cuDevicePrimaryCtxRelease\0")?,
            cu_ctx_set_current: sym(&cuda, b"cuCtxSetCurrent\0")?,
            cu_mem_alloc: sym(&cuda, b"cuMemAlloc_v2\0")?,
            cu_mem_free: sym(&cuda, b"cuMemFree_v2\0")?,
            cu_memcpy_htod: sym(&cuda, b"cuMemcpyHtoD_v2\0")?,
            cu_memcpy_dtoh: sym(&cuda, b"cuMemcpyDtoH_v2\0")?,
            cu_memset_d32: sym(&cuda, b"cuMemsetD32_v2\0")?,
            cu_module_load_data: sym(&cuda, b"cuModuleLoadData\0")?,
            cu_module_unload: sym(&cuda, b"cuModuleUnload\0")?,
            cu_module_get_function: sym(&cuda, b"cuModuleGetFunction\0")?,
            cu_launch_kernel: sym(&cuda, b"cuLaunchKernel\0")?,
            _lib: cuda,
        };
        let blas = Blas {
            create: sym(&cublas, b"cublasCreate_v2\0")?,
            destroy: sym(&cublas, b"cublasDestroy_v2\0")?,
            sgemm: sym(&cublas, b"cublasSgemm_v2\0")?,
            _lib: cublas,
        };
        let nv = Nvrtc {
            create: sym(&nvrtc, b"nvrtcCreateProgram\0")?,
            compile: sym(&nvrtc, b"nvrtcCompileProgram\0")?,
            log_size: sym(&nvrtc, b"nvrtcGetProgramLogSize\0")?,
            log: sym(&nvrtc, b"nvrtcGetProgramLog\0")?,
            ptx_size: sym(&nvrtc, b"nvrtcGetPTXSize\0")?,
            ptx: sym(&nvrtc, b"nvrtcGetPTX\0")?,
            destroy: sym(&nvrtc, b"nvrtcDestroyProgram\0")?,
            _lib: nvrtc,
        };

        // SAFETY: all calls below pass pointers to live locals or NUL-terminated buffers.
        unsafe {
            check("cuInit", (driver.cu_init)(0))?;
            let mut dev: CuDevice = 0;
            check("cuDeviceGet", (driver.cu_device_get)(&mut dev, ordinal))?;
            let mut ctx: CuContext = std::ptr::null_mut();
            check(
                "cuDevicePrimaryCtxRetain",
                (driver.cu_primary_ctx_retain)(&mut ctx, dev),
            )?;
            check("cuCtxSetCurrent", (driver.cu_ctx_set_current)(ctx))?;

            let mut handle: CublasHandle = std::ptr::null_mut();
            let code = (blas.create)(&mut handle);
            if code != CUBLAS_STATUS_SUCCESS {
                return Err(CudaError::Call {
                    call: "cublasCreate",
                    code,
                });
            }

            let ptx = compile_ptx(&nv)?;
            let mut module: CuModule = std::ptr::null_mut();
            check(
                "cuModuleLoadData",
                (driver.cu_module_load_data)(&mut module, ptx.as_ptr().cast()),
            )?;
            let mut functions = Vec::new();
            for name in KERNEL_NAMES {
                let c = CString::new(*name).expect("kernel names have no NUL");
                let mut f: CuFunction = std::ptr::null_mut();
                check(
                    "cuModuleGetFunction",
                    (driver.cu_module_get_function)(&mut f, module, c.as_ptr()),
                )?;
                functions.push((*name, f));
            }
            Ok(Rc::new(Device {
                driver,
                blas,
                handle,
                module,
                dev,
                functions,
                name: format!("CUDA device {ordinal}"),
            }))
        }
    }

    /// Human-readable device name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Allocates `len` f32 values on the device, uninitialised. Zero-length buffers get one
    /// element so they still have an address.
    pub fn alloc(self: &Rc<Self>, len: usize) -> Result<Buf, CudaError> {
        let bytes = len.max(1) * 4;
        let mut ptr: DevPtr = 0;
        // SAFETY: `ptr` is a live local; the driver writes one address into it.
        check("cuMemAlloc", unsafe {
            (self.driver.cu_mem_alloc)(&mut ptr, bytes)
        })?;
        Ok(Buf {
            dev: Rc::clone(self),
            ptr,
            len,
        })
    }

    /// Copies host values to a new device buffer.
    pub fn upload(self: &Rc<Self>, host: &[f32]) -> Result<Buf, CudaError> {
        let buf = self.alloc(host.len())?;
        buf.write_f32(host)?;
        Ok(buf)
    }

    /// Copies host token ids to a new device buffer of 32-bit integers.
    pub fn upload_ids(self: &Rc<Self>, ids: &[i32]) -> Result<Buf, CudaError> {
        let buf = self.alloc(ids.len())?;
        // SAFETY: `buf` holds at least `ids.len()` four-byte elements (alloc gave len.max(1)).
        check("cuMemcpyHtoD", unsafe {
            (self.driver.cu_memcpy_htod)(buf.ptr, ids.as_ptr().cast(), ids.len() * 4)
        })?;
        Ok(buf)
    }

    /// A device buffer of `len` zeros.
    pub fn zeros(self: &Rc<Self>, len: usize) -> Result<Buf, CudaError> {
        let buf = self.alloc(len)?;
        if len > 0 {
            // SAFETY: the buffer holds `len` four-byte elements; the pattern is 0.0f32's bits.
            check("cuMemsetD32", unsafe {
                (self.driver.cu_memset_d32)(buf.ptr, 0, len)
            })?;
        }
        Ok(buf)
    }

    /// `out = op(a) · op(b) + beta · out`, row-major, all on the device. `dims` is `(m, k, n)`:
    /// `op(a)` is `m×k`, `op(b)` is `k×n`, `out` is `m×n`. A transposed operand is stored as its
    /// row-major transpose (`k×m` for `a`, `n×k` for `b`).
    ///
    /// cuBLAS is column-major. A row-major `r×c` matrix is a column-major `c×r` matrix, so the
    /// call computes `outᵀ = op(b)ᵀ · op(a)ᵀ` with the operands swapped.
    pub fn gemm_ex(
        &self,
        a: Operand,
        b: Operand,
        out: DevPtr,
        dims: (usize, usize, usize),
        beta: f32,
    ) -> Result<(), CudaError> {
        let (m, k, n) = dims;
        let (m, k, n) = (
            i32::try_from(m).map_err(|_| too_large())?,
            i32::try_from(k).map_err(|_| too_large())?,
            i32::try_from(n).map_err(|_| too_large())?,
        );
        // Leading dimensions are the row-major row lengths of the stored matrices.
        let (lda, op_a) = if a.transposed {
            (m, CUBLAS_OP_T)
        } else {
            (k, CUBLAS_OP_N)
        };
        let (ldb, op_b) = if b.transposed {
            (k, CUBLAS_OP_T)
        } else {
            (n, CUBLAS_OP_N)
        };
        let alpha = 1.0f32;
        // SAFETY: the caller guarantees the device addresses hold the stored operand sizes and
        // `out` holds m·n floats (checked by `forward`); alpha and beta live for the call.
        let code = unsafe {
            (self.blas.sgemm)(
                self.handle,
                op_b,
                op_a,
                n,
                m,
                k,
                &alpha,
                b.ptr,
                ldb,
                a.ptr,
                lda,
                &beta,
                out,
                n,
            )
        };
        if code == CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(CudaError::Call {
                call: "cublasSgemm",
                code,
            })
        }
    }

    /// `out = a · b` for row-major `m×k` and `k×n` matrices.
    pub fn gemm(
        &self,
        a: DevPtr,
        b: DevPtr,
        out: DevPtr,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), CudaError> {
        self.gemm_ex(Operand::plain(a), Operand::plain(b), out, (m, k, n), 0.0)
    }

    /// Launches kernel `name` on the default stream. `args` are pointers to each argument,
    /// in the order the kernel declares them. The default stream runs launches in order, so
    /// a later launch or copy sees this launch's results.
    pub fn launch(
        &self,
        name: &'static str,
        grid: u32,
        block: u32,
        shared_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        let f = self
            .functions
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, f)| *f)
            .ok_or_else(|| CudaError::Invalid(format!("no kernel named {name}")))?;
        // SAFETY: `f` is a function handle from this module; `args` holds pointers to live
        // arguments whose types match the kernel's declaration (see kernels.rs).
        check("cuLaunchKernel", unsafe {
            (self.driver.cu_launch_kernel)(
                f,
                grid,
                1,
                1,
                block,
                1,
                1,
                shared_bytes,
                std::ptr::null_mut(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}

fn too_large() -> CudaError {
    CudaError::Invalid("dimension does not fit a 32-bit BLAS index".into())
}

fn lookup(e: tpt_gpu_primitives::TptpError) -> CudaError {
    CudaError::Unavailable(format!("{e:?}"))
}

/// Resolves one symbol and copies it out as a function pointer of type `T`. The library must
/// be kept alive by the caller for as long as the pointer is used.
fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, CudaError> {
    // SAFETY: `T` is always a function pointer whose signature matches the C declaration,
    // written next to each use in `Device::open`. The copy is taken while `lib` is alive.
    unsafe { Ok(*lib.get::<T>(name).map_err(lookup)?) }
}

/// Compiles [`SOURCE`] to PTX. The returned bytes end with a NUL, as the driver requires.
fn compile_ptx(nv: &Nvrtc) -> Result<Vec<u8>, CudaError> {
    let src = CString::new(SOURCE).expect("kernel source has no NUL");
    let name = c"tpt_llm_kernels.cu";
    let mut prog: NvrtcProgram = std::ptr::null_mut();
    let opts = [PTX_ARCH.as_ptr().cast::<c_char>()];
    // SAFETY: NUL-terminated strings and live pointers for every argument; the program is
    // destroyed on every path below.
    unsafe {
        if (nv.create)(
            &mut prog,
            src.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        ) != NVRTC_SUCCESS
        {
            return Err(CudaError::Call {
                call: "nvrtcCreateProgram",
                code: -1,
            });
        }
        let rc = (nv.compile)(prog, 1, opts.as_ptr());
        let mut log_len = 0usize;
        (nv.log_size)(prog, &mut log_len);
        let mut log = vec![0u8; log_len.max(1)];
        (nv.log)(prog, log.as_mut_ptr().cast());
        if rc != NVRTC_SUCCESS {
            (nv.destroy)(&mut prog);
            let text = String::from_utf8_lossy(&log)
                .trim_end_matches('\0')
                .to_string();
            return Err(CudaError::Compile(text));
        }
        let mut ptx_len = 0usize;
        (nv.ptx_size)(prog, &mut ptx_len);
        let mut ptx = vec![0u8; ptx_len.max(1)];
        (nv.ptx)(prog, ptx.as_mut_ptr().cast());
        (nv.destroy)(&mut prog);
        Ok(ptx)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the handles were created by this device and are released exactly once.
        // Errors are ignored: there is nothing useful to do with them during drop.
        unsafe {
            (self.blas.destroy)(self.handle);
            (self.driver.cu_module_unload)(self.module);
            (self.driver.cu_primary_ctx_release)(self.dev);
        }
    }
}

/// A matrix operand for [`Device::gemm_ex`]: a device address and whether it is used transposed.
#[derive(Clone, Copy, Debug)]
pub struct Operand {
    /// Device address of the row-major stored matrix.
    pub ptr: DevPtr,
    /// True when the product uses its transpose.
    pub transposed: bool,
}

impl Operand {
    /// The matrix as stored.
    pub fn plain(ptr: DevPtr) -> Self {
        Operand {
            ptr,
            transposed: false,
        }
    }

    /// The transpose of the matrix as stored.
    pub fn trans(ptr: DevPtr) -> Self {
        Operand {
            ptr,
            transposed: true,
        }
    }
}

/// A block of device memory holding f32 values (or i32 ids, see [`Device::upload_ids`]).
/// Freed when dropped.
pub struct Buf {
    dev: Rc<Device>,
    ptr: DevPtr,
    len: usize,
}

impl fmt::Debug for Buf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Buf").field("len", &self.len).finish()
    }
}

impl Buf {
    /// Number of 4-byte elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the buffer holds no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The device address, for passing to kernels and [`Device::gemm`].
    pub fn ptr(&self) -> DevPtr {
        self.ptr
    }

    /// The device address of element `offset`, for views into a larger buffer.
    pub fn at(&self, offset: usize) -> DevPtr {
        self.ptr + (offset as u64) * 4
    }

    /// The device this buffer lives on.
    pub fn device(&self) -> &Rc<Device> {
        &self.dev
    }

    /// Copies `host` into the buffer, which must hold exactly that many elements.
    pub fn write_f32(&self, host: &[f32]) -> Result<(), CudaError> {
        if host.len() != self.len {
            return Err(CudaError::Invalid(format!(
                "buffer holds {} values, got {}",
                self.len,
                host.len()
            )));
        }
        // SAFETY: the destination has `len` four-byte elements and `host` has the same count.
        check("cuMemcpyHtoD", unsafe {
            (self.dev.driver.cu_memcpy_htod)(self.ptr, host.as_ptr().cast(), host.len() * 4)
        })
    }

    /// Sets every element to zero.
    pub fn clear(&self) -> Result<(), CudaError> {
        if self.len > 0 {
            // SAFETY: the buffer holds `len` four-byte elements; the pattern is 0.0f32's bits.
            check("cuMemsetD32", unsafe {
                (self.dev.driver.cu_memset_d32)(self.ptr, 0, self.len)
            })?;
        }
        Ok(())
    }

    /// Copies the buffer back to the host. Waits for earlier launches on the default stream.
    pub fn read_f32(&self) -> Result<Vec<f32>, CudaError> {
        let mut host = vec![0f32; self.len];
        if self.len > 0 {
            // SAFETY: `host` has `len` four-byte elements; the copy waits for the stream.
            check("cuMemcpyDtoH", unsafe {
                (self.dev.driver.cu_memcpy_dtoh)(host.as_mut_ptr().cast(), self.ptr, self.len * 4)
            })?;
        }
        Ok(host)
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from cuMemAlloc in this device's context and is freed once.
        unsafe {
            (self.dev.driver.cu_mem_free)(self.ptr);
        }
    }
}
