#!/usr/bin/env python3
"""Convert the Ripple-65B-Preview DFlash2 drafter (HF safetensors) to the `dflash` GGUF that tllm-cuda loads.

    ricursiveAI/Ripple-65B-Preview-DFlash2  (model.safetensors + config.json, BF16, 4.04B params)
      -> dflash-Ripple-65B-Preview.gguf     (arch `dflash`, DFlash2: dynamic convs + candidate selector)

Place the result NEXT TO the target GGUF (file name must contain `dflash`) or pass `--draft` to
`tuerillm serve`; the drafter is attached to the Ripple target on GPU 0.

Stdlib only for `--quant bf16` (the default; tensors are copied byte-for-byte). `--quant q8_0` needs numpy and
gives ~2x faster draft GEMVs plus the on-device selector walk (it needs the selector codebooks in Q8_0).

Mapping (HF -> GGUF), torch `[out, in]` -> GGUF dims `[in, out]` (reversed):
  layers.N.input_layernorm            -> blk.N.attn_norm              layers.N.self_attn.{q,k,v,o}_proj -> blk.N.attn_{q,k,v,output}
  layers.N.self_attn.{q,k}_norm       -> blk.N.attn_{q,k}_norm        layers.N.post_attention_layernorm -> blk.N.ffn_norm
  layers.N.attention_conv.base_kernel -> blk.N.attn_conv_base         ...attention_conv.kernel_projection -> blk.N.attn_conv_proj
  layers.N.mlp_conv.base_kernel       -> blk.N.ffn_conv_base          ...mlp_conv.kernel_projection       -> blk.N.ffn_conv_proj
  layers.N.mlp.{gate,up,down}_proj    -> blk.N.ffn_{gate,up,down}
  fc / hidden_norm / norm             -> fc / enc.output_norm / output_norm
  candidate_selector.hidden_projection / predecessor_codebook / successor_codebook
                                      -> selector_hidden / selector_predecessor / selector_successor

`target_layers` follows tllm's convention (the draft taps the INPUT of those target layers, i.e. HF
`hidden_states[id + 1]`, the output of layer `id`): HF `target_layer_ids [1, 20, 39, 58, 77]` -> `[2, 21, 40, 59, 78]`.
`sliding_window_pattern` / `rope_pattern` come from `layer_types` / `no_rope_layers` (Ripple draft layer 4 is global NoPE).
"""
import argparse
import json
import math
import os
import struct
import sys
import tempfile

GGML_F32, GGML_F16, GGML_Q8_0, GGML_BF16 = 0, 1, 8, 30
ALIGN = 32


# ---------------------------------------------------------------- safetensors (read)
class SafeTensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
            self.base = 8 + n
        self.header.pop("__metadata__", None)

    def names(self):
        return list(self.header)

    def info(self, name):
        h = self.header[name]
        return h["dtype"], h["shape"]

    def raw(self, name):
        h = self.header[name]
        a, b = h["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + a)
            return f.read(b - a)


def bf16_to_f32_bytes(raw):
    out = bytearray(len(raw) * 2)
    for i in range(0, len(raw), 2):
        out[2 * i + 2 : 2 * i + 4] = raw[i : i + 2]  # bf16 is the high half of an f32
    return bytes(out)


def to_f32_bytes(dtype, raw):
    if dtype == "BF16":
        return bf16_to_f32_bytes(raw)
    if dtype == "F32":
        return raw
    raise SystemExit(f"unsupported dtype {dtype} for an f32 tensor")


def q8_0_from_bf16(raw, n_in):
    import numpy as np

    u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    x = u.view(np.float32).reshape(-1, n_in // 32, 32)
    amax = np.abs(x).max(axis=2)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(x * inv[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty(x.shape[:2], dtype=[("d", "<f2"), ("q", "i1", 32)])
    out["d"] = d.astype(np.float16)
    out["q"] = q
    return out.tobytes()


# ---------------------------------------------------------------- GGUF (write)
def w_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv_bool(k, v):
    return w_str(k) + struct.pack("<IB", 7, int(bool(v)))


def kv_u32(k, v):
    return w_str(k) + struct.pack("<II", 4, v)


def kv_f32(k, v):
    return w_str(k) + struct.pack("<If", 6, v)


def kv_str(k, v):
    return w_str(k) + struct.pack("<I", 8) + w_str(v)


def kv_arr(k, elem_type, packed, n):
    return w_str(k) + struct.pack("<IIQ", 9, elem_type, n) + packed


def kv_u32_arr(k, vals):
    return kv_arr(k, 4, b"".join(struct.pack("<I", v) for v in vals), len(vals))


def kv_bool_arr(k, vals):
    return kv_arr(k, 7, b"".join(struct.pack("<B", 1 if v else 0) for v in vals), len(vals))


def pad(n):
    return (-n) % ALIGN


def write_gguf(path, kvs, tensors):
    """tensors: list of (name, dims, ggml_type, nbytes, bytes_or_callable)."""
    infos = bytearray()
    off = 0
    for name, dims, ty, nbytes, _ in tensors:
        infos += w_str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", ty, off)
        off += nbytes + pad(nbytes)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + bytes(infos)
    with open(path, "wb") as f:
        f.write(head)
        f.write(b"\0" * pad(len(head)))
        for _, _, _, nbytes, data in tensors:
            f.write(data() if callable(data) else data)
            f.write(b"\0" * pad(nbytes))


# ---------------------------------------------------------------- conversion
def convert(src_dir, out_path, quant):
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    df = cfg["dflash_config"]
    st = SafeTensors(os.path.join(src_dir, "model.safetensors"))
    n_layers = cfg["num_hidden_layers"]
    layer_types = cfg.get("layer_types") or ["sliding_attention"] * n_layers
    no_rope = set(cfg.get("no_rope_layers") or [])
    is_swa = [t == "sliding_attention" for t in layer_types]
    rope = [i not in no_rope for i in range(n_layers)]
    sliding_window = cfg.get("sliding_window") or 4096
    if cfg.get("model_type") != "qwen3" or "selector_rank" not in df:
        print("warning: unexpected drafter config (not a DFlash2 Qwen3 drafter)", file=sys.stderr)

    name_map = {
        "fc.weight": "fc.weight",
        "hidden_norm.weight": "enc.output_norm.weight",
        "norm.weight": "output_norm.weight",
        "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
        "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
        "candidate_selector.successor_codebook": "selector_successor.weight",
    }
    layer_map = {
        "input_layernorm.weight": "attn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "attention_conv.base_kernel": "attn_conv_base",
        "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "mlp_conv.base_kernel": "ffn_conv_base",
        "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
    }
    for i in range(n_layers):
        for k, v in layer_map.items():
            name_map[f"layers.{i}.{k}"] = f"blk.{i}.{v}"
    missing = [k for k in name_map if k not in st.header]
    if missing:
        raise SystemExit(f"checkpoint is missing tensors: {missing[:5]} ...")
    extra = [k for k in st.names() if k not in name_map]
    if extra:
        print(f"warning: ignoring unmapped tensors: {extra[:5]}", file=sys.stderr)

    tensors = []
    for hf, gg in name_map.items():
        dtype, shape = st.info(hf)
        dims = list(reversed(shape))
        n_el = math.prod(shape)
        is_matrix = len(shape) == 2 and not gg.endswith("norm.weight")
        if is_matrix and quant == "q8_0" and shape[1] % 32 == 0:
            n_in = shape[1]
            nbytes = n_el // 32 * 34
            tensors.append((gg, dims, GGML_Q8_0, nbytes, (lambda hf=hf, n_in=n_in: q8_0_from_bf16(st.raw(hf), n_in))))
        elif is_matrix and dtype == "BF16":
            tensors.append((gg, dims, GGML_BF16, n_el * 2, (lambda hf=hf: st.raw(hf))))
        else:  # norms and conv bases stay f32
            tensors.append((gg, dims, GGML_F32, n_el * 4, (lambda hf=hf, dtype=dtype: to_f32_bytes(dtype, st.raw(hf)))))

    a = "dflash"
    rope_base = cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta") or 10000.0
    mask_id = df["mask_token_id"]
    kvs = [
        kv_str("general.architecture", a),
        kv_str("general.name", "Ripple-65B-Preview-DFlash2"),
        kv_u32(f"{a}.block_count", n_layers),
        kv_u32(f"{a}.embedding_length", cfg["hidden_size"]),
        kv_u32(f"{a}.feed_forward_length", cfg["intermediate_size"]),
        kv_u32(f"{a}.attention.head_count", cfg["num_attention_heads"]),
        kv_u32(f"{a}.attention.head_count_kv", cfg["num_key_value_heads"]),
        kv_u32(f"{a}.attention.key_length", cfg["head_dim"]),
        kv_u32(f"{a}.attention.value_length", cfg["head_dim"]),
        kv_f32(f"{a}.rope.freq_base", float(rope_base)),
        kv_f32(f"{a}.attention.layer_norm_rms_epsilon", float(cfg["rms_norm_eps"])),
        kv_u32(f"{a}.attention.sliding_window", sliding_window),
        kv_bool_arr(f"{a}.attention.sliding_window_pattern", is_swa),
        kv_bool_arr(f"{a}.attention.rope_pattern", rope),
        kv_u32(f"{a}.context_length", cfg.get("max_position_embeddings", 131072)),
        # tllm taps are layer INPUTS = HF hidden_states[id + 1] (output of layer id).
        kv_u32_arr(f"{a}.target_layers", [i + 1 for i in df["target_layer_ids"]]),
        kv_u32(f"{a}.selector_rank", df["selector_rank"]),
        kv_u32(f"{a}.selector_top_k", df["selector_top_k"]),
        kv_u32(f"{a}.block_size", df["block_size"]),
        kv_u32(f"{a}.conv_kernel_size", df["conv_kernel_size"]),
        kv_u32(f"{a}.conv_group_size", df["conv_group_size"]),
        kv_u32("tokenizer.ggml.mask_token_id", mask_id),
    ]
    if cfg.get("is_causal"):
        kvs.append(kv_bool(f"{a}.attention.causal", True))
    write_gguf(out_path, kvs, tensors)
    print(f"wrote {out_path}: {len(tensors)} tensors, quant={quant}, target_layers="
          f"{[i + 1 for i in df['target_layer_ids']]}, rope_pattern={rope}")


# ---------------------------------------------------------------- self test (tiny synthetic drafter)
def self_test():
    h, hd, nq, nkv, ff, vocab, rank, kern, grp, blk = 64, 16, 4, 2, 96, 40, 8, 4, 16, 4
    n_layers = 3
    cfg = {
        "model_type": "qwen3", "hidden_size": h, "intermediate_size": ff, "num_attention_heads": nq,
        "num_key_value_heads": nkv, "head_dim": hd, "num_hidden_layers": n_layers, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "sliding_window": 128, "max_position_embeddings": 4096,
        "layer_types": ["sliding_attention", "sliding_attention", "full_attention"], "no_rope_layers": [2],
        "dflash_config": {"block_size": blk, "conv_group_size": grp, "conv_kernel_size": kern, "mask_token_id": 39,
                          "selector_rank": rank, "selector_top_k": 4, "target_layer_ids": [0, 1]},
    }
    shapes = {
        "fc.weight": [h, 2 * h], "hidden_norm.weight": [h], "norm.weight": [h],
        "candidate_selector.hidden_projection.weight": [rank, h],
        "candidate_selector.predecessor_codebook": [vocab, rank], "candidate_selector.successor_codebook": [vocab, rank],
    }
    for i in range(n_layers):
        p = f"layers.{i}."
        shapes.update({
            p + "input_layernorm.weight": [h], p + "post_attention_layernorm.weight": [h],
            p + "self_attn.q_proj.weight": [nq * hd, h], p + "self_attn.k_proj.weight": [nkv * hd, h],
            p + "self_attn.v_proj.weight": [nkv * hd, h], p + "self_attn.o_proj.weight": [h, nq * hd],
            p + "self_attn.q_norm.weight": [hd], p + "self_attn.k_norm.weight": [hd],
            p + "attention_conv.base_kernel": [2, kern, h], p + "attention_conv.kernel_projection.weight": [2 * kern * (h // grp), h],
            p + "mlp_conv.base_kernel": [2, kern, h], p + "mlp_conv.kernel_projection.weight": [2 * kern * (h // grp), h],
            p + "mlp.gate_proj.weight": [ff, h], p + "mlp.up_proj.weight": [ff, h], p + "mlp.down_proj.weight": [h, ff],
        })
    with tempfile.TemporaryDirectory() as d:
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
        hdr, blob = {}, bytearray()
        for k, shp in shapes.items():
            n = math.prod(shp)
            hdr[k] = {"dtype": "BF16", "shape": shp, "data_offsets": [len(blob), len(blob) + 2 * n]}
            blob += b"".join(struct.pack("<H", 0x3F80 + (i % 7)) for i in range(n))  # ~1.0 .. 1.05
        hb = json.dumps(hdr).encode()
        with open(os.path.join(d, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb + blob)
        out = os.path.join(d, "dflash.gguf")
        convert(d, out, "bf16")
        data = open(out, "rb").read()
        if data[:4] != b"GGUF" or struct.unpack("<I", data[4:8])[0] != 3:
            raise AssertionError("unexpected GGUF magic or version")
        n_t, n_kv = struct.unpack("<QQ", data[8:24])
        if n_t != len(shapes) or n_kv != 22:
            raise AssertionError((n_t, n_kv))
        for needle in (b"dflash.target_layers", b"dflash.attention.rope_pattern", b"attn_conv_base", b"selector_successor.weight"):
            if needle not in data:
                raise AssertionError(needle)
        print("self-test ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", help="directory with config.json + model.safetensors (ricursiveAI/Ripple-65B-Preview-DFlash2)")
    ap.add_argument("out", nargs="?", help="output .gguf (name it dflash-Ripple-65B-Preview.gguf)")
    ap.add_argument("--quant", choices=["bf16", "q8_0"], default="bf16")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.src and a.out:
        convert(a.src, a.out, a.quant)
    else:
        ap.error("need SRC and OUT (or --self-test)")
