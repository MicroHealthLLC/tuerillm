//! Device-resident cross-rank greedy pick for the `NemoChonk` MTP draft chain, so drafted
//! tokens stay on the GPU between draft steps (no host sync per step; mistral.rs / candle keep
//! sampling on device, vLLM's spec decode keeps draft ids in device buffers between steps).
//!
//! Each TP rank holds the argmax `(val, id)` of its vocab shard. `nc_mtp_pack_best` lays the
//! pair out in an all-reduce buffer of `NC_PACK * world` floats (zero except this rank's slot),
//! a sum all-reduce gathers every rank's pair, and `nc_mtp_pick_best` picks the global argmax
//! identically on every rank, writing it as the next step's input id and into the draft list.
//!
//! The all-reduce may use a BF16 wire format, so every value is carried as base-256 digits
//! (integers `0..=255` are exact in BF16, and adding zeros is exact): the `f32` bits of `val`
//! as 4 digits and `id` as 3 digits (`id < 2^24`). The pick is therefore bit-exact and its
//! tie-break (first rank wins on equal values) matches the host reduction it replaces.

use core::arch::nvptx::*;

/// Floats per rank in the packed buffer (4 value digits, 3 id digits, 1 pad).
const NC_PACK: usize = 8;

/// One thread: zero `out[0 .. NC_PACK * world]`, then write rank `gi`'s digits.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nc_mtp_pack_best(
    out: *mut f32,
    best_id: *const u32,
    best_val: *const f32,
    gi: u32,
    world: u32,
) {
    if _thread_idx_x() != 0 || _block_idx_x() != 0 {
        return;
    }
    let n = NC_PACK * world as usize;
    let mut i = 0usize;
    while i < n {
        *out.add(i) = 0.0;
        i += 1;
    }
    let base = out.add(NC_PACK * gi as usize);
    let vb = (*best_val).to_bits();
    let id = *best_id;
    let mut d = 0usize;
    while d < 4 {
        *base.add(d) = ((vb >> (8 * d)) & 0xff) as f32;
        d += 1;
    }
    let mut d = 0usize;
    while d < 3 {
        *base.add(4 + d) = ((id >> (8 * d)) & 0xff) as f32;
        d += 1;
    }
}

/// One thread: decode every rank's `(val, id)` from the reduced buffer, take the first maximum,
/// and write the winning id to `ids_out[0]` (next draft step's embedding input) and
/// `draft_out[slot]`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn nc_mtp_pick_best(
    ids_out: *mut u32,
    draft_out: *mut u32,
    slot: u32,
    red: *const f32,
    world: u32,
) {
    if _thread_idx_x() != 0 || _block_idx_x() != 0 {
        return;
    }
    let mut best_v = f32::NEG_INFINITY;
    let mut best_id = 0u32;
    let mut have = false;
    let mut r = 0usize;
    while r < world as usize {
        let base = red.add(NC_PACK * r);
        let mut vb = 0u32;
        let mut d = 0usize;
        while d < 4 {
            vb |= ((*base.add(d) + 0.5) as u32 & 0xff) << (8 * d);
            d += 1;
        }
        let mut id = 0u32;
        let mut d = 0usize;
        while d < 3 {
            id |= ((*base.add(4 + d) + 0.5) as u32 & 0xff) << (8 * d);
            d += 1;
        }
        let v = f32::from_bits(vb);
        if !have || v > best_v {
            best_v = v;
            best_id = id;
            have = true;
        }
        r += 1;
    }
    *ids_out = best_id;
    *draft_out.add(slot as usize) = best_id;
}
