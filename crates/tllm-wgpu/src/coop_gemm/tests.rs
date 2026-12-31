use super::*;
use crate::moe_shaders::TILED_TYPES;
use crate::shaders::iq_test_util::*;
use crate::shaders::WgpuComputePipelines;
use crate::tile_gemm::has_tiled_moe;

/// Every cooperative-matrix GEMM variant parses and validates in naga (runs everywhere, lavapipe included).
#[test]
fn coop_gemm_kernels_validate_with_naga() {
    let mut n = 0;
    for ty in TILED_TYPES {
        let Some(src) = coop_gemm_wgsl(ty) else { continue };
        let moe = coop_moe_gemm_wgsl(ty).expect("moe variant");
        for (name, src) in [("dense", &src), ("moe", &moe)] {
            validate(&format!("coop {name} {ty:?}"), src);
        }
        n += 1;
    }
    assert!(n >= 20, "expected a coop kernel for (nearly) every tiled type, got {n}");
}

/// Alternative tile shapes (the tuning grid) all generate valid WGSL, with and without the register prefetch.
#[test]
fn coop_gemm_tile_shapes_validate_with_naga() {
    for cfg in ["64x64x2x2", "128x64x4x2", "128x128x4x2", "128x128x2x4", "64x128x2x4"] {
        let cfg = CoopCfg::parse(cfg).unwrap();
        for ty in [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::NVFP4, GgmlType::IQ3S] {
            for dense in [true, false] {
                validate(&format!("coop {cfg:?} dense={dense} {ty:?}"), &gen(ty, dense, cfg).unwrap());
            }
        }
    }
}

fn validate(name: &str, src: &str) {
    use naga::valid::Capabilities as C;
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        C::SUBGROUP | C::SHADER_FLOAT16_IN_FLOAT32 | C::SHADER_FLOAT16 | C::COOPERATIVE_MATRIX,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("WGSL validation failed for {name}:\n{e:#?}"));
}

/// Tensor-core GEMM vs CPU dequant + dot for every tiled quant type, at partial row tiles, partial output tiles and
/// several workgroups in each direction. Skipped (with a note) when the adapter has no cooperative matrices, e.g.
/// lavapipe; `matmul_packed` then runs the FMA tile GEMM, which `dense_tiled_gemm_matches_cpu_dequant_dot` covers.
#[test]
fn coop_gemm_matches_cpu_dequant_dot() {
    let Some((device, queue)) = test_device() else {
        return;
    };
    if !crate::device::coopmat_enabled(&device) {
        eprintln!("coop_gemm parity: adapter has no cooperative matrices; skipped (FMA fallback covered elsewhere)");
        return;
    }
    let pipes = WgpuComputePipelines::compile(&device);
    let mut seed = 0xc00b_0001u64;
    for ty in TILED_TYPES {
        // 512 satisfies every type's K alignment; 70 x 37 is a partial 64x64 tile, 150 x 200 spans 3 x 4 tiles.
        for (n_in, n_out, n_rows) in [(512usize, 37usize, 70usize), (512, 200, 150)] {
            if !has_tiled_moe(ty, n_in) {
                continue;
            }
            assert!(pipes.gemm_pipeline(ty, n_in).is_some(), "{ty:?}");
            let row_bytes = ty.bytes_for(n_in as u64);
            let mut w = Vec::new();
            for _ in 0..n_out {
                w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
            }
            let buf = upload_at_offset(&device, "coop_gemm", &w, 352);
            let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
            let gpu = pipes.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, n_rows).unwrap();
            let mut deq = vec![0.0f32; n_in];
            let mut max_rel = 0.0f32;
            for o in 0..n_out {
                tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq).unwrap();
                for r in 0..n_rows {
                    let xr = &x[r * n_in..(r + 1) * n_in];
                    let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                    let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                    let e = rel_err(gpu[r * n_out + o], cpu, scale);
                    max_rel = max_rel.max(e);
                    // f16 operands: ~5e-4 relative per term; the error is relative to sum |a*b|.
                    assert!(e <= 3e-3, "{ty:?} r={r} o={o}: gpu={} cpu={cpu} rel={e}", gpu[r * n_out + o]);
                }
            }
            eprintln!("coop gemm {ty:?} {n_rows}x{n_out}x{n_in}: max rel err {max_rel:e}");
        }
    }
}

/// The 128x128 and 128x64 tile variants (picked by `coop_variant` for big shapes) against CPU dequant + dot on a
/// strided sample of outputs: 1024 x 3072 selects variant 0, 512 x 2560 variant 1.
#[test]
fn coop_gemm_large_tile_variants_match_cpu() {
    let Some((device, queue)) = test_device() else {
        return;
    };
    if !crate::device::coopmat_enabled(&device) {
        eprintln!("coop_gemm large tiles: adapter has no cooperative matrices; skipped");
        return;
    }
    let pipes = WgpuComputePipelines::compile(&device);
    let mut seed = 0xc00b_1a26u64;
    let n_in = 256usize;
    for ty in [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q6K, GgmlType::NVFP4] {
        for (n_rows, n_out, want) in [(1024usize, 3072usize, 0usize), (512, 2560, 1)] {
            assert_eq!(pipes.coop_variant_for_test(ty, n_out, n_rows), Some(want), "{ty:?} {n_rows}x{n_out}");
            let row_bytes = ty.bytes_for(n_in as u64);
            let mut w = Vec::new();
            for _ in 0..n_out {
                w.extend_from_slice(&random_blocks(ty, n_in, &mut seed));
            }
            let buf = upload_at_offset(&device, "coop_gemm_large", &w, 0);
            let x: Vec<f32> = (0..n_rows * n_in).map(|_| rnd(&mut seed) * 2.0).collect();
            let gpu = pipes.matmul_packed(&device, &queue, ty, &buf, &x, n_in, n_out, n_rows).unwrap();
            let mut deq = vec![0.0f32; n_in];
            let mut max_rel = 0.0f32;
            for o in (0..n_out).step_by(5) {
                tllm_core::ops::dequant_gguf_row(ty, &w[o * row_bytes..(o + 1) * row_bytes], &mut deq).unwrap();
                for r in (0..n_rows).step_by(3) {
                    let xr = &x[r * n_in..(r + 1) * n_in];
                    let cpu: f32 = deq.iter().zip(xr).map(|(a, b)| a * b).sum();
                    let scale: f32 = deq.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                    let e = rel_err(gpu[r * n_out + o], cpu, scale);
                    max_rel = max_rel.max(e);
                    assert!(e <= 3e-3, "{ty:?} {n_rows}x{n_out} r={r} o={o}: gpu={} cpu={cpu}", gpu[r * n_out + o]);
                }
            }
            eprintln!("coop gemm variant {want} {ty:?} {n_rows}x{n_out}x{n_in}: max rel err {max_rel:e}");
        }
    }
}
