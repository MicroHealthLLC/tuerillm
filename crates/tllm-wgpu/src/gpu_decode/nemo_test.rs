//! NemoChonk GPU parity (lavapipe in CI): the resident graph against the CPU reference.

use crate::backend::WgpuBackend;
use crate::cpu::nemochonk_test::build_synthetic_nemochonk_gguf;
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

fn parity(fused_gdp: bool) {
    let budget = TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
    parity_with(fused_gdp, budget, false);
}

/// Returns false when the budget could not load a resident graph.
fn parity_with(fused_gdp: bool, budget: TieredBudget, require_split: bool) -> bool {
    if crate::device::probe_adapters().is_empty() {
        eprintln!("nemochonk resident graph test SKIPPED: no wgpu adapter");
        return false;
    }
    let path = build_synthetic_nemochonk_gguf(if fused_gdp { "gpu" } else { "gpu_generic" });
    let big = TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
    let mut cpu = crate::cpu::CpuGgufBackend::load(&path, big).unwrap();
    let Ok(mut gpu) = WgpuBackend::load(&path, budget, None) else { return false };
    if !gpu.nemochonk_decode_active() {
        eprintln!("graph inactive at this budget: {}", super::reject_reason());
        return false;
    }
    if require_split {
        let (n, _) = gpu.nemo_decoder.as_ref().unwrap().moe_split_stats();
        if n == 0 {
            eprintln!("no split at this budget");
            return false;
        }
    }
    if let Some(d) = gpu.nemo_decoder.as_mut() {
        d.set_fused_gdp(fused_gdp);
    }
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
    // Accept one draft token: the verify checkpoint restores the recurrent state.
    pos += 1;
    cpu.truncate_seq(seq, pos);
    gpu.truncate_seq(seq, pos);
    for tok in [4u32, 12, 13] {
        let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
        let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
        agree(&c[0], &g[0], &format!("decode after truncate pos {pos}"));
        pos += 1;
    }
    // Truncate to a point no checkpoint covers: the history is replayed.
    cpu.truncate_seq(seq, pos - 2);
    gpu.truncate_seq(seq, pos - 2);
    let c = cpu.forward(&[item(seq, vec![12, 13, 2], pos - 2)]).unwrap();
    let g = gpu.forward(&[item(seq, vec![12, 13, 2], pos - 2)]).unwrap();
    agree(&c[0], &g[0], "chunk after truncate (replay)");
    gpu.forward(&[item(9, prompt[..9].to_vec(), 0)]).unwrap();
    let g2 = gpu.forward(&[item(9, prompt[9..].to_vec(), 9)]).unwrap();
    let c9 = cpu.forward(&[item(9, prompt.clone(), 0)]).unwrap();
    agree(&c9[0], &g2[0], "chunked prefill");
    gpu.truncate_seq(seq, 0);
    cpu.truncate_seq(seq, 0);
    let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
    let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
    agree(&c[0], &g[0], "re-prefill after truncate(0)");
    if require_split {
        let st = gpu.nemo_decoder.as_ref().unwrap().expert_arena_stats();
        eprintln!("nemo split stats: {st:?}");
    }
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
    true
}

/// Experts that do not fit VRAM go through the arena/wave path and must still match the CPU.
#[test]
fn nemochonk_split_moe_matches_cpu() {
    let mut ran = 0;
    for kib in [320usize, 300, 280, 265] {
        let b = TieredBudget { vram_bytes: (kib * 1024) as u64, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        if parity_with(false, b, true) {
            eprintln!("nemo split budget {kib} KiB ok");
            ran += 1;
        }
    }
    if !crate::device::probe_adapters().is_empty() {
        assert!(ran > 0, "no budget produced a split MoE graph");
    }
}

#[test]
fn nemochonk_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
    parity(true);
}

/// The generic DeltaNet kernel chain: the path the real `dk = 128` geometry takes.
#[test]
fn nemochonk_resident_graph_generic_gdp_matches_cpu() {
    parity(false);
}

#[test]
fn nemo_kernels_parse_and_validate_with_naga() {
    for (name, src) in super::nemo::all_sources() {
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}

/// `forward_step` with on-GPU greedy sampling (the path `desktop serve` and `gen_bench` use) must return the CPU
/// argmax, resident and with experts split through the arena. It once hung forever waiting for a map callback.
#[test]
fn nemochonk_forward_step_greedy_matches_cpu_resident_and_split() {
    use tllm_core::engine::StepLogits;
    if crate::device::probe_adapters().is_empty() {
        return;
    }
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let d2 = done.clone();
    std::thread::spawn(move || {
        for _ in 0..1500 {
            std::thread::sleep(std::time::Duration::from_millis(200));
            if d2.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
        }
        eprintln!("forward_step greedy hung (>300 s)");
        std::process::abort();
    });
    let path = build_synthetic_nemochonk_gguf("greedy_step");
    let big = TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
    let small = TieredBudget { vram_bytes: 320 * 1024, ..big };
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
    for (name, budget, want_split) in [("resident", big, false), ("split", small, true)] {
        let mut cpu = crate::cpu::CpuGgufBackend::load(&path, big).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.nemochonk_decode_active(), "{name}: graph active");
        let split = gpu.nemo_decoder.as_ref().unwrap().moe_split_stats().0 > 0;
        assert_eq!(split, want_split, "{name}: split layers");
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 21, 6, 2, 11, 13, 1, 5];
        let c = cpu.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        let mut want = am(&c[0]);
        // Prefill is multi-token, so it returns full logits; decode steps return the GPU argmax.
        let StepLogits::Full(row) = &gpu.forward_step(&[item(1, prompt.clone(), 0)], &[true]).unwrap()[0] else {
            panic!("{name}: prefill returns full logits")
        };
        let mut got = am(row);
        assert_eq!(got, want, "{name}: prefill token");
        for (i, pos) in (prompt.len()..).take(5).enumerate() {
            let c = cpu.forward(&[item(1, vec![want], pos)]).unwrap();
            want = am(&c[0]);
            let StepLogits::GreedyToken(t) = gpu.forward_step(&[item(1, vec![got], pos)], &[true]).unwrap()[0] else {
                panic!("{name}: expected a greedy token")
            };
            got = t;
            assert_eq!(got, want, "{name}: decode step {i}");
        }
    }
    done.store(true, std::sync::atomic::Ordering::Relaxed);
}
