#ifndef TLLM_W4_W8_SPEC_H
#define TLLM_W4_W8_SPEC_H

#include <stdint.h>

/* Canonical TLLM-W4 LUT selector (matches Rust `W4LutKind`). */
enum TllmW4LutKind {
    TLLM_W4_LUT_LINEAR_IQ3S = 0, /* w = (2*q4 - 15) * s  <=> (q4 - 7.5) * (2*s) */
    TLLM_W4_LUT_LINEAR_Q4_0 = 1, /* w = (q4 - 8) * s */
    TLLM_W4_LUT_LINEAR_AFF  = 2, /* w = q4 * s - min  (Q4_K, Q4_1) */
    TLLM_W4_LUT_IQ3XXS      = 3, /* 16 signed values {-62..62} */
    TLLM_W4_LUT_IQ4NL       = 4, /* 16 signed values (IQ4_NL, IQ4_XS) */
    TLLM_W4_LUT_IQ2         = 5, /* 6 signed values {-43,-25,-8,8,25,43} */
    TLLM_W4_LUT_MXFP4       = 6, /* 2*E2M1 integers {-12..12}, scale *= 0.5 */
};

/* Source GGUF type IDs (matches `tllm_gguf::GgmlType`). */
enum TllmGgmlType {
    TLLM_GGML_Q4_0   = 2,
    TLLM_GGML_Q4_1   = 3,
    TLLM_GGML_Q4_K   = 12,
    TLLM_GGML_IQ2XXS = 16,
    TLLM_GGML_IQ2XS  = 17,
    TLLM_GGML_IQ3XXS = 18,
    TLLM_GGML_IQ4NL  = 20,
    TLLM_GGML_IQ3S   = 21,
    TLLM_GGML_IQ2S   = 22,
    TLLM_GGML_IQ4XS  = 23,
    TLLM_GGML_MXFP4  = 39,
};

/* Signed integer codebooks for exact 4-bit -> f16 dequant (biased by +128 in u8 for 0x6400 trick). */
static const int8_t TLLM_LUT_IQ3XXS[16] = {
    -62, -52, -44, -36, -28, -20, -12, -4, 4, 12, 20, 28, 36, 44, 52, 62
};
static const int8_t TLLM_LUT_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static const int8_t TLLM_LUT_IQ2[16] = {
    -43, -25, -8, 8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};
static const int8_t TLLM_LUT_MXFP4_X2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

#endif /* TLLM_W4_W8_SPEC_H */
