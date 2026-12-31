//! MiMo-V2 GPU parity (lavapipe in CI): the resident graph against the CPU reference.

use crate::backend::WgpuBackend;
use crate::cpu::mimo2_test::build_synthetic_mimo2_gguf;
use crate::cpu::qwen4_test::item;
use crate::cpu::TieredBudget;
use tllm_core::engine::Backend;

fn agree(c: &[f32], g: &[f32], what: &str) {
    assert_eq!(c.len(), g.len(), "{what}: logits length");
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in c.iter().zip(g) {
        dot += a as f64 * b as f64;
        na += a as f64 * a as f64;
        nb += b as f64 * b as f64;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    let md = c.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
    assert!(cos >= 0.9999 && md < 5e-3, "{what}: cosine {cos}, max diff {md}");
    assert_eq!(am(c), am(g), "{what}: argmax");
}

/// The MiMo-V2 resident graph (split fused QKV, padded V, sink + sliding-window attention, value scale, sigmoid MoE)
/// must reproduce the CPU reference across prefill -> decode -> verify -> truncate -> decode.
#[test]
fn mimo2_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
    if crate::device::probe_adapters().is_empty() {
        eprintln!("mimo2 resident graph test SKIPPED: no wgpu adapter");
        return;
    }
    let path = build_synthetic_mimo2_gguf("gpu");
    let budget = TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
    let mut cpu = crate::cpu::CpuGgufBackend::load(&path, budget).unwrap();
    let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
    assert!(gpu.resident_decode_active(), "MiMo-V2 GPU graph must be active");
    // Longer than the sliding window (3) so the window and the sink path both matter.
    let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 21, 6, 2, 11, 13, 1, 5];
    let seq = 1u64;
    let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
    let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
    agree(&c[0], &g[0], "prefill");
    let mut pos = prompt.len();
    for tok in [6u32, 8, 10, 9, 11, 3] {
        let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
        let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
        agree(&c[0], &g[0], &format!("decode pos {pos}"));
        pos += 1;
    }
    let c_ver = cpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
    let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
    assert_eq!(g_ver.len(), 3);
    for i in 0..3 {
        agree(&c_ver[i], &g_ver[i], &format!("verify row {i}"));
    }
    pos += 1;
    cpu.truncate_seq(seq, pos);
    gpu.truncate_seq(seq, pos);
    for tok in [4u32, 12, 13] {
        let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
        let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
        agree(&c[0], &g[0], &format!("decode after truncate pos {pos}"));
        pos += 1;
    }
    cpu.truncate_seq(seq, pos - 2);
    gpu.truncate_seq(seq, pos - 2);
    let c = cpu.forward(&[item(seq, vec![12, 13, 2], pos - 2)]).unwrap();
    let g = gpu.forward(&[item(seq, vec![12, 13, 2], pos - 2)]).unwrap();
    agree(&c[0], &g[0], "chunk after truncate");
    gpu.forward(&[item(9, prompt[..9].to_vec(), 0)]).unwrap();
    let g2 = gpu.forward(&[item(9, prompt[9..].to_vec(), 9)]).unwrap();
    let c9 = cpu.forward(&[item(9, prompt.clone(), 0)]).unwrap();
    agree(&c9[0], &g2[0], "chunked prefill");
    gpu.truncate_seq(seq, 0);
    cpu.truncate_seq(seq, 0);
    let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
    let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
    agree(&c[0], &g[0], "re-prefill after truncate(0)");
    assert!(gpu.resident_decode_active());
}
