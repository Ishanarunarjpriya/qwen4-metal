// Block layouts follow ggml (ggml/src/ggml-common.h). Fields are read by byte offset, so no struct packing is assumed.

#include "quant.h"
#include "gguf.h"
#include "quant_tables.h"

#include <math.h>
#include <pthread.h>
#include <string.h>

#define QK_K 256

static inline uint16_t rd16(const uint8_t * p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; }

float fp16_to_f32(uint16_t h) {
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float) f;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline void scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// q8_0: d f16 | qs[32] i8
static void dq_q8_0(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 34, y += 32) {
        const float d = fp16_to_f32(rd16(b));
        const int8_t * qs = (const int8_t *) (b + 2);
        for (int j = 0; j < 32; ++j) y[j] = qs[j] * d;
    }
}

// q4_K: d f16 | dmin f16 | scales[12] | qs[128]
static void dq_q4_K(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 144) {
        const float d = fp16_to_f32(rd16(b)), min = fp16_to_f32(rd16(b + 2));
        const uint8_t * sc = b + 4;
        const uint8_t * q = b + 16;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2, q += 32) {
            uint8_t s, m;
            scale_min_k4(is, sc, &s, &m);
            const float d1 = d * s, m1 = min * m;
            scale_min_k4(is + 1, sc, &s, &m);
            const float d2 = d * s, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        }
    }
}

// q5_K: d f16 | dmin f16 | scales[12] | qh[32] | qs[128]
static void dq_q5_K(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 176) {
        const float d = fp16_to_f32(rd16(b)), min = fp16_to_f32(rd16(b + 2));
        const uint8_t * sc = b + 4;
        const uint8_t * qh = b + 16;
        const uint8_t * ql = b + 48;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
            uint8_t s, m;
            scale_min_k4(is, sc, &s, &m);
            const float d1 = d * s, m1 = min * m;
            scale_min_k4(is + 1, sc, &s, &m);
            const float d2 = d * s, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        }
    }
}

// q6_K: ql[128] | qh[64] | scales[16] i8 | d f16
static void dq_q6_K(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 210) {
        const uint8_t * ql = b;
        const uint8_t * qh = b + 128;
        const int8_t  * sc = (const int8_t *) (b + 192);
        const float d = fp16_to_f32(rd16(b + 208));
        for (int n = 0; n < QK_K; n += 128, y += 128, ql += 64, qh += 32, sc += 8) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0]  = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
        }
    }
}

// iq3_xxs: d f16 | qs[64] grid indices | 8 x u32 (4 x 7-bit sign index, 4-bit scale)
static void dq_iq3_xxs(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 98) {
        const float d = fp16_to_f32(rd16(b));
        const uint8_t * qs = b + 2;
        const uint8_t * ss = b + 2 + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32, qs += 8) {
            const uint32_t aux = rd32(ss + 4 * ib32);
            const float db = d * (0.5f + (aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l, y += 8) {
                const uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
                const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t * g2 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
            }
        }
    }
}

// iq2_xxs: d f16 | qs[64]; per ib32: 4 grid indices, then u32 (4 x 7-bit sign index, 4-bit scale)
static void dq_iq2_xxs(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 66) {
        const float d = fp16_to_f32(rd16(b));
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32, y += 32) {
            const uint8_t * p = b + 2 + 8 * ib32;
            const uint32_t aux = rd32(p + 4);
            const float db = d * (0.5f + (float) (aux >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
                const uint32_t g0 = iq2xxs_grid_lo[p[l]], g1 = iq2xxs_grid_hi[p[l]];
                for (int j = 0; j < 8; ++j) {
                    const float v = (float) (((j < 4 ? g0 : g1) >> (8 * (j & 3))) & 0xff);
                    y[8 * l + j] = db * v * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
        }
    }
}

// iq2_xs: d f16 | qs[32] u16 (9-bit grid index | 7-bit sign index << 9) | scales[8]
static void dq_iq2_xs(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 74) {
        const float d = fp16_to_f32(rd16(b));
        const uint8_t * scales = b + 66;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32, y += 32) {
            const float db[2] = { d * (0.5f + (float) (scales[ib32] & 0xf)) * 0.25f,
                                  d * (0.5f + (float) (scales[ib32] >> 4)) * 0.25f };
            for (int l = 0; l < 4; ++l) {
                const uint16_t q = rd16(b + 2 + 2 * (4 * ib32 + l));
                const uint8_t signs = ksigns_iq2xs[q >> 9];
                const uint32_t g0 = iq2xs_grid_lo[q & 511], g1 = iq2xs_grid_hi[q & 511];
                for (int j = 0; j < 8; ++j) {
                    const float v = (float) (((j < 4 ? g0 : g1) >> (8 * (j & 3))) & 0xff);
                    y[8 * l + j] = db[l / 2] * v * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
        }
    }
}

// iq1_m: qs[32] | qh[16] | scales[8] (super-scale d in top 4 bits of each u16, 3-bit sub-scales in low 12 bits)
static void dq_iq1_m(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 56) {
        const uint16_t sc0 = rd16(b + 48), sc1 = rd16(b + 50), sc2 = rd16(b + 52), sc3 = rd16(b + 54);
        const uint16_t su = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
        const float d = fp16_to_f32(su);
        const uint8_t * qs = b;
        const uint8_t * qh = b + 32;
        for (int ib = 0; ib < QK_K / 32; ++ib, qs += 4, qh += 2) {
            const uint16_t sci = rd16(b + 48 + 2 * (ib / 2));
            const float dl1 = d * (2 * ((sci >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            const float dl2 = d * (2 * ((sci >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            const uint16_t idx[4] = {
                (uint16_t) (qs[0] | ((qh[0] << 8) & 0x700)),
                (uint16_t) (qs[1] | ((qh[0] << 4) & 0x700)),
                (uint16_t) (qs[2] | ((qh[1] << 8) & 0x700)),
                (uint16_t) (qs[3] | ((qh[1] << 4) & 0x700)),
            };
            const float delta[4] = {
                (qh[0] & 0x08) ? -0.125f : 0.125f,
                (qh[0] & 0x80) ? -0.125f : 0.125f,
                (qh[1] & 0x08) ? -0.125f : 0.125f,
                (qh[1] & 0x80) ? -0.125f : 0.125f,
            };
            for (int l = 0; l < 4; ++l, y += 8) {
                const float dl = l < 2 ? dl1 : dl2;
                const uint32_t g0 = iq1s_grid_lo[idx[l]], g1 = iq1s_grid_hi[idx[l]];
                for (int j = 0; j < 8; ++j) {
                    const int8_t v = (int8_t) (((j < 4 ? g0 : g1) >> (8 * (j & 3))) & 0xff);
                    y[j] = dl * (v + delta[l]);
                }
            }
        }
    }
}

// iq2_s: d f16 | qs[64] (grid lows[32] at +2, signs[32] at +34) | qh[8] | scales[8]
static void dq_iq2_s(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 82) {
        const float d = fp16_to_f32(rd16(b));
        const uint8_t * qs = b + 2;
        const uint8_t * signs = b + 34;
        const uint8_t * qh = b + 66;
        const uint8_t * scales = b + 74;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32, y += 32) {
            const float db[2] = { d * (0.5f + (float) (scales[ib32] & 0xf)) * 0.25f,
                                  d * (0.5f + (float) (scales[ib32] >> 4)) * 0.25f };
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = qs[4 * ib32 + l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
                const uint32_t g0 = iq2s_grid_lo[gi], g1 = iq2s_grid_hi[gi];
                for (int j = 0; j < 8; ++j) {
                    const float v = (float) (((j < 4 ? g0 : g1) >> (8 * (j & 3))) & 0xff);
                    y[8 * l + j] = db[l / 2] * v * (signs[4 * ib32 + l] & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
        }
    }
}

// iq3_s: d f16 | qs[64] | qh[8] | signs[32] | scales[4]
static void dq_iq3_s(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 110) {
        const float d = fp16_to_f32(rd16(b));
        const uint8_t * qs = b + 2;
        const uint8_t * qh = b + 66;
        const uint8_t * signs = b + 74;
        const uint8_t * scales = b + 106;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float dbs[2] = { d * (1 + 2 * (scales[ib32 / 2] & 0xf)), d * (1 + 2 * (scales[ib32 / 2] >> 4)) };
            for (int half = 0; half < 2; ++half) {
                for (int l = 0; l < 4; ++l, y += 8) {
                    const uint8_t * g1 = (const uint8_t *) (iq3s_grid + (qs[2 * l + 0] | ((qh[half] << (8 - 2 * l)) & 256)));
                    const uint8_t * g2 = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)));
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = dbs[half] * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = dbs[half] * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                }
                qs += 8;
                signs += 4;
            }
            qh += 2;
        }
    }
}

// iq4_nl: d f16 | qs[16]
static void dq_iq4_nl(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 18, y += 32) {
        const float d = fp16_to_f32(rd16(b));
        const uint8_t * qs = b + 2;
        for (int j = 0; j < 16; ++j) {
            y[j + 0]  = d * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

// iq4_xs: d f16 | scales_h u16 | scales_l[4] | qs[128]
static void dq_iq4_xs(const uint8_t * b, float * y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i, b += 136) {
        const float d = fp16_to_f32(rd16(b));
        const uint16_t sh = rd16(b + 2);
        const uint8_t * sl = b + 4;
        const uint8_t * qs = b + 8;
        for (int ib = 0; ib < QK_K / 32; ++ib, y += 32, qs += 16) {
            const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j + 0]  = dl * kvalues_iq4nl[qs[j] & 0xf];
                y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
            }
        }
    }
}

bool quant_supported(uint32_t t) {
    switch (t) {
        case GT_F32: case GT_F16: case GT_BF16: case GT_Q8_0: case GT_Q4_K: case GT_Q5_K: case GT_Q6_K:
        case GT_IQ3_XXS: case GT_IQ3_S: case GT_IQ4_NL: case GT_IQ4_XS: case GT_IQ2_XXS: case GT_IQ2_XS: case GT_IQ2_S:
        case GT_IQ1_M:
            return true;
        default:
            return false;
    }
}

bool dequant_row(uint32_t t, const void * src, float * dst, int64_t n) {
    const uint8_t * b = src;
    const int64_t blk = gtype_block(t);
    if (blk <= 0 || n % blk != 0) return false;
    const int64_t nb = n / blk;
    switch (t) {
        case GT_F32:  memcpy(dst, src, (size_t) n * 4); return true;
        case GT_F16:  for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(rd16(b + 2 * i)); return true;
        case GT_BF16: for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(rd16(b + 2 * i)); return true;
        case GT_Q8_0:    dq_q8_0(b, dst, nb);    return true;
        case GT_Q4_K:    dq_q4_K(b, dst, nb);    return true;
        case GT_Q5_K:    dq_q5_K(b, dst, nb);    return true;
        case GT_Q6_K:    dq_q6_K(b, dst, nb);    return true;
        case GT_IQ3_XXS: dq_iq3_xxs(b, dst, nb); return true;
        case GT_IQ3_S:   dq_iq3_s(b, dst, nb);   return true;
        case GT_IQ4_NL:  dq_iq4_nl(b, dst, nb);  return true;
        case GT_IQ4_XS:  dq_iq4_xs(b, dst, nb);  return true;
        case GT_IQ2_XXS: dq_iq2_xxs(b, dst, nb); return true;
        case GT_IQ2_XS:  dq_iq2_xs(b, dst, nb);  return true;
        case GT_IQ2_S:   dq_iq2_s(b, dst, nb);   return true;
        case GT_IQ1_M:   dq_iq1_m(b, dst, nb);   return true;
        default: return false;
    }
}

// ---- quantization (to make smaller copies of weights at load time)

uint16_t f32_to_fp16(float x) { _Float16 h = (_Float16) x; uint16_t v; memcpy(&v, &h, 2); return v; }

// nearest of the 16 sorted values; a table by integer part gives the value just below, then one compare
static int8_t g_iq4nl_below[256];
static void iq4nl_fill(void) {
    for (int i = 0; i < 256; ++i) {
        const float v = (float) (i - 128);
        int k = 0;
        while (k < 15 && kvalues_iq4nl[k + 1] <= v) ++k;
        g_iq4nl_below[i] = (int8_t) k;
    }
}
static void iq4nl_init(void) { static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, iq4nl_fill); }
static inline int iq4nl_index(float v) {
    if (v <= kvalues_iq4nl[0]) return 0;
    if (v >= kvalues_iq4nl[15]) return 15;
    const int lo = g_iq4nl_below[(int) floorf(v) + 128];
    return v - kvalues_iq4nl[lo] < kvalues_iq4nl[lo + 1] - v ? lo : lo + 1;
}

// iq4_nl, as ggml's quantizer without importance weights: try 15 scales around max/127 and keep the one with the
// least squared error, its scale refit by least squares
void quant_iq4_nl_row(const float * x, uint8_t * out, int64_t n) {
    iq4nl_init();
    for (int64_t ib = 0; ib < n / 32; ++ib, x += 32, out += 18) {
        float amax = 0, max = 0;
        for (int j = 0; j < 32; ++j) if (fabsf(x[j]) > amax) { amax = fabsf(x[j]); max = x[j]; }
        uint8_t L[32] = {0}, Lt[32];
        float d = 0;
        if (amax > 1e-30f) {
            float best = -1;
            for (int itry = -7; itry <= 7; ++itry) {
                const float id = (itry + kvalues_iq4nl[0]) / max;
                float sumqx = 0, sumq2 = 0;
                for (int j = 0; j < 32; ++j) {
                    Lt[j] = (uint8_t) iq4nl_index(id * x[j]);
                    const float q = kvalues_iq4nl[Lt[j]];
                    sumqx += x[j] * q;
                    sumq2 += q * q;
                }
                if (sumq2 > 0 && sumqx * sumqx > best * sumq2) {
                    d = sumqx / sumq2;
                    best = d * sumqx;
                    memcpy(L, Lt, 32);
                }
            }
        }
        const uint16_t dh = f32_to_fp16(d);
        memcpy(out, &dh, 2);
        for (int j = 0; j < 16; ++j) out[2 + j] = (uint8_t) (L[j] | (L[j + 16] << 4));
    }
}
