//! Lists the cooperative-matrix configurations each hardware adapter exposes (tensor-core GEMM feasibility).

fn main() {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL;
    let instance = wgpu::Instance::new(desc);
    for a in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all())) {
        let i = a.get_info();
        println!(
            "{} ({:?}) coopmat={} f16={}",
            i.name,
            i.backend,
            a.features().contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
            a.features().contains(wgpu::Features::SHADER_F16)
        );
        for p in a.cooperative_matrix_properties() {
            println!(
                "  {}x{}x{} ab={:?} cr={:?} sat={}",
                p.m_size, p.n_size, p.k_size, p.ab_type, p.cr_type, p.saturating_accumulation
            );
        }
    }
}
