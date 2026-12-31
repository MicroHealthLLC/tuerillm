//! Print register / local-memory / static-smem use of kernels in the committed sm_80 PTX (`fn_attrs name ...`).
use anyhow::Result;
use cudarc::driver::sys::CUfunction_attribute_enum as A;
use cudarc::driver::CudaContext;
use cudarc::nvrtc::Ptx;

fn main() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../tllm-kernels/ptx/kernels.sm_80.ptx"))?;
    let m = ctx.load_module(Ptx::from_src(src))?;
    for n in std::env::args().skip(1) {
        let f = m.load_function(&n)?;
        let g = |a| f.get_attribute(a).unwrap_or(-1);
        println!(
            "{n}: regs {} local {} smem {} maxthreads {}",
            g(A::CU_FUNC_ATTRIBUTE_NUM_REGS),
            g(A::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            g(A::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
            g(A::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
        );
    }
    Ok(())
}
