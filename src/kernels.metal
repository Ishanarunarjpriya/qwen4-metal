// Metal kernels for q4m. Block layouts follow ggml (see quant.c); quant.c is the reference they are tested against.

#include <metal_stdlib>
using namespace metal;

// ---- lookup tables (filled from quant_tables.h at build time)
#include "quant_tables_metal.h"

// ---- matrix-vector product: y[r] = W[r] . x
// One simdgroup per row. A row is cut into chunks of 32 values; lane i takes chunks i, i+32, ...
// Each type supplies chunk_dot(row, chunk, x): the dot product of 32 dequantized values with x.

struct mv_params {
    uint ne0;        // values per row
    uint ne1;        // rows
    ulong row_bytes;
};

// one matrix of a batched product: weights at w_off bytes, input and output at x_off and y_off floats
struct mv_id_entry { ulong w_off; uint x_off, y_off; };

static inline float h2f(device const uchar * p) { return float(*(device const half *) p); }

// q8_0: d f16 | qs[32] i8
// blocks are 34 bytes, so the quants are only 2-byte aligned: read them as char2
static inline float dot_q8_0(device const uchar * row, uint c, device const float * x) {
    device const uchar * b = row + c * 34;
    device const char2 * qs = (device const char2 *) (b + 2);
    device const float4 * x4 = (device const float4 *) x;
    float4 acc = 0;
    for (int j = 0; j < 8; ++j) {
        const char2 a = qs[2 * j], c2 = qs[2 * j + 1];
        acc += float4(a.x, a.y, c2.x, c2.y) * x4[j];
    }
    return (acc.x + acc.y + acc.z + acc.w) * h2f(b);
}

// iq4_nl: d f16 | qs[16]
static inline float dot_iq4_nl(device const uchar * row, uint c, device const float * x) {
    device const uchar * b = row + c * 18;
    device const uchar * qs = b + 2;
    float s = 0;
    for (int j = 0; j < 16; ++j) {
        s += float(kvalues_iq4nl[qs[j] & 0xf]) * x[j];
        s += float(kvalues_iq4nl[qs[j] >> 4]) * x[j + 16];
    }
    return s * h2f(b);
}

static inline void scale_min_k4(int j, device const uchar * q, thread uchar & d, thread uchar & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// q4_K: d | dmin | scales[12] | qs[128]; chunk j of 8: nibble half (j & 1) of qs[32*(j/2) ...]
static inline float dot_q4_K(device const uchar * row, uint c, device const float * x) {
    device const uchar * b = row + (c / 8) * 144;
    const int j = c % 8;
    uchar sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const float d = h2f(b) * sc, mn = h2f(b + 2) * m;
    device const uchar * q = b + 16 + 32 * (j / 2);
    const int sh = (j & 1) * 4;
    float s = 0, sx = 0;
    for (int l = 0; l < 32; ++l) {
        s += float((q[l] >> sh) & 0xF) * x[l];
        sx += x[l];
    }
    return d * s - mn * sx;
}

// q5_K: d | dmin | scales[12] | qh[32] | qs[128]; chunk j of 8: half (j & 1) of qs[32*(j/2)...],
// the 5th bit of each weight comes from qh[l] & (j even ? 1 << j : 2 << (j-1))
static inline float dot_q5_K(device const uchar * row, uint c, device const float * x) {
    device const uchar * b = row + (c / 8) * 176;
    const int j = c % 8;
    uchar sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const float d = h2f(b) * sc, mn = h2f(b + 2) * m;
    device const uchar * qh = b + 16;
    device const uchar * q = b + 48 + 32 * (j / 2);
    const int sh = (j & 1) * 4;
    const uint u = (j & 1) ? (2u << (j - 1)) : (1u << j);
    float s = 0, sx = 0;
    for (int l = 0; l < 32; ++l) {
        s += float(((q[l] >> sh) & 0xF) + ((qh[l] & u) ? 16 : 0)) * x[l];
        sx += x[l];
    }
    return d * s - mn * sx;
}

// the same with the 32 inputs in registers (few-token paths)
static inline float dotr_q5_K(device const uchar * row, uint c, thread const float4 * x4) {
    device const uchar * b = row + (c / 8) * 176;
    const int j = c % 8;
    uchar sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const float d = h2f(b) * sc, mn = h2f(b + 2) * m;
    device const uchar * qh = b + 16;
    device const uchar * q = b + 48 + 32 * (j / 2);
    const int sh = (j & 1) * 4;
    const uint u = (j & 1) ? (2u << (j - 1)) : (1u << j);
    float4 s = 0, sx = 0;
    for (int l = 0; l < 8; ++l) {
        const int i0 = 4 * l;
        const float4 w = float4(float((q[i0 + 0] >> sh) & 0xF) + ((qh[i0 + 0] & u) ? 16.0f : 0.0f),
                                float((q[i0 + 1] >> sh) & 0xF) + ((qh[i0 + 1] & u) ? 16.0f : 0.0f),
                                float((q[i0 + 2] >> sh) & 0xF) + ((qh[i0 + 2] & u) ? 16.0f : 0.0f),
                                float((q[i0 + 3] >> sh) & 0xF) + ((qh[i0 + 3] & u) ? 16.0f : 0.0f));
        s += w * x4[l];
        sx += x4[l];
    }
    return d * (s.x + s.y + s.z + s.w) - mn * (sx.x + sx.y + sx.z + sx.w);
}

// q6_K: ql[128] | qh[64] | scales[16] i8 | d; chunk j: half n = j/4, quarter qq = j%4
static inline float dot_q6_K(device const uchar * row, uint c, device const float * x) {
    device const uchar * b = row + (c / 8) * 210;
    const int j = c % 8, n = j / 4, qq = j % 4;
    device const uchar * ql = b + 64 * n + (qq & 1) * 32;
    device const uchar * qh = b + 128 + 32 * n;
    device const char * sc = (device const char *) (b + 192) + 8 * n + 2 * qq;
    const int lsh = (qq / 2) * 4, hsh = qq * 2;
    const float d = h2f(b + 208);
    float s0 = 0, s1 = 0;
    for (int l = 0; l < 16; ++l) {
        s0 += float(int(((ql[l] >> lsh) & 0xF) | (((qh[l] >> hsh) & 3) << 4)) - 32) * x[l];
        s1 += float(int(((ql[l + 16] >> lsh) & 0xF) | (((qh[l + 16] >> hsh) & 3) << 4)) - 32) * x[l + 16];
    }
    return d * (float(sc[0]) * s0 + float(sc[1]) * s1);
}

// sign bits of 4 values: true where the value is negative
static inline bool4 neg4(uint signs) { return (uint4(signs) & uint4(1, 2, 4, 8)) != 0; }

// iq3_xxs: d | qs[64] | 8 x u32 (sign indices + scale); chunk = one ib32
// the 8 sign bits are 7 stored bits plus a parity bit (ksigns_iq2xs[i] == i | parity(i) << 7)
template <typename X4, typename G> static inline float dot_iq3_xxs_g(device const uchar * row, uint c, X4 x4, G grid) {
    device const uchar * b = row + (c / 8) * 98;
    const int ib = c % 8;
    device const ushort * qs = (device const ushort *) (b + 2 + 8 * ib);
    device const ushort * ss = (device const ushort *) (b + 66 + 4 * ib);
    const uint aux = uint(ss[0]) | (uint(ss[1]) << 16);
    const float db = h2f(b) * (0.5f + float(aux >> 28)) * 0.5f;
    float4 acc = 0;
    for (int l = 0; l < 4; ++l) {
        const uint s7 = (aux >> (7 * l)) & 127, signs = s7 | ((popcount(s7) & 1) << 7);
        const uint q = qs[l];
        const float4 v1 = float4(as_type<uchar4>(grid[q & 0xff])), v2 = float4(as_type<uchar4>(grid[q >> 8]));
        acc += select(v1, -v1, neg4(signs)) * x4[2 * l] + select(v2, -v2, neg4(signs >> 4)) * x4[2 * l + 1];
    }
    return db * (acc.x + acc.y + acc.z + acc.w);
}

// iq3_s: d | qs[64] | qh[8] | signs[32] | scales[4]; chunk = one ib32
template <typename X4, typename G> static inline float dot_iq3_s_g(device const uchar * row, uint c, X4 x4, G grid) {
    device const uchar * b = row + (c / 8) * 110;
    const int ib = c % 8;
    device const ushort * qs = (device const ushort *) (b + 2 + 8 * ib);
    const uint qh = b[66 + ib];
    device const ushort * sg = (device const ushort *) (b + 74 + 4 * ib);
    const uint signs = uint(sg[0]) | (uint(sg[1]) << 16);
    const uchar scb = b[106 + ib / 2];
    const float db = h2f(b) * float(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0xf)));
    float4 acc = 0;
    for (int l = 0; l < 4; ++l) {
        const uint q = qs[l];
        const float4 v1 = float4(as_type<uchar4>(grid[(q & 0xff) | ((qh << (8 - 2 * l)) & 256)]));
        const float4 v2 = float4(as_type<uchar4>(grid[(q >> 8) | ((qh << (7 - 2 * l)) & 256)]));
        const uint sl = signs >> (8 * l);
        acc += select(v1, -v1, neg4(sl)) * x4[2 * l] + select(v2, -v2, neg4(sl >> 4)) * x4[2 * l + 1];
    }
    return db * (acc.x + acc.y + acc.z + acc.w);
}

// iq2_xxs: d | qs[64]; one ib32 = 4 grid bytes + u32 (7-bit sign index per l in the low 28 bits,
// extra scale in the top nibble); 8 values per grid byte, so 32 weights per chunk
// the 8 sign bits are 7 stored bits plus a parity bit (ksigns_iq2xs[i] == i | parity(i) << 7)
template <typename X4> static inline float dot_iq2_xxs_g(device const uchar * row, uint c, X4 x4) {
    device const uchar * b = row + (c / 8) * 66;
    const int ib = c % 8;
    device const uchar * p = b + 2 + 8 * ib;
    const uint aux = uint(p[4]) | (uint(p[5]) << 8) | (uint(p[6]) << 16) | (uint(p[7]) << 24);
    const float db = h2f(b) * (0.5f + float(aux >> 28)) * 0.25f;
    float4 acc = 0;
    for (int l = 0; l < 4; ++l) {
        const uint s7 = (aux >> (7 * l)) & 127, signs = s7 | ((popcount(s7) & 1) << 7);
        const uint gi = p[l];
        const float4 v1 = float4(as_type<uchar4>(iq2xxs_grid_lo[gi]));
        const float4 v2 = float4(as_type<uchar4>(iq2xxs_grid_hi[gi]));
        acc += select(v1, -v1, neg4(signs)) * x4[2 * l] + select(v2, -v2, neg4(signs >> 4)) * x4[2 * l + 1];
    }
    return db * (acc.x + acc.y + acc.z + acc.w);
}

static inline float dot_iq2_xxs(device const uchar * row, uint c, device const float * x) { return dot_iq2_xxs_g(row, c, (device const float4 *) x); }
static inline float dotr_iq2_xxs(device const uchar * row, uint c, thread const float4 * x4) { return dot_iq2_xxs_g(row, c, x4); }

// iq2_xs: d | qs[32] u16 (9-bit grid index, 7-bit sign index) | scales[8]; chunk = one ib32
// the 8 sign bits are 7 stored bits plus a parity bit (ksigns_iq2xs[i] == i | parity(i) << 7)
template <typename X4> static inline float dot_iq2_xs_g(device const uchar * row, uint c, X4 x4) {
    device const uchar * b = row + (c / 8) * 74;
    const int ib = c % 8;
    device const ushort * qs = (device const ushort *) (b + 2 + 8 * ib);
    const uint sc = b[66 + ib];
    const float db0 = h2f(b) * (0.5f + float(sc & 0xf)) * 0.25f;
    const float db1 = h2f(b) * (0.5f + float(sc >> 4)) * 0.25f;
    float4 acc = 0;
    for (int l = 0; l < 4; ++l) {
        const uint q = qs[l];
        const uint s7 = q >> 9, signs = s7 | ((popcount(s7) & 1) << 7);
        const uint gi = q & 511;
        const float4 v1 = float4(as_type<uchar4>(iq2xs_grid_lo[gi]));
        const float4 v2 = float4(as_type<uchar4>(iq2xs_grid_hi[gi]));
        const float db = l < 2 ? db0 : db1;
        acc += db * (select(v1, -v1, neg4(signs)) * x4[2 * l] + select(v2, -v2, neg4(signs >> 4)) * x4[2 * l + 1]);
    }
    return acc.x + acc.y + acc.z + acc.w;
}

static inline float dot_iq2_xs(device const uchar * row, uint c, device const float * x) { return dot_iq2_xs_g(row, c, (device const float4 *) x); }
static inline float dotr_iq2_xs(device const uchar * row, uint c, thread const float4 * x4) { return dot_iq2_xs_g(row, c, x4); }

// iq2_s: d | qs[64] (grid lows at +2, signs at +34) | qh[8] | scales[8]; chunk = one ib32
template <typename X4> static inline float dot_iq2_s_g(device const uchar * row, uint c, X4 x4) {
    device const uchar * b = row + (c / 8) * 82;
    const int ib = c % 8;
    device const uchar * qs = b + 2 + 4 * ib;
    device const uchar * sg = b + 34 + 4 * ib;
    const uint qh = b[66 + ib];
    const uint sc = b[74 + ib];
    const float db0 = h2f(b) * (0.5f + float(sc & 0xf)) * 0.25f;
    const float db1 = h2f(b) * (0.5f + float(sc >> 4)) * 0.25f;
    float4 acc = 0;
    for (int l = 0; l < 4; ++l) {
        const uint gi = qs[l] | ((qh << (8 - 2 * l)) & 0x300);
        const uint signs = sg[l];
        const float4 v1 = float4(as_type<uchar4>(iq2s_grid_lo[gi]));
        const float4 v2 = float4(as_type<uchar4>(iq2s_grid_hi[gi]));
        const float db = l < 2 ? db0 : db1;
        acc += db * (select(v1, -v1, neg4(signs)) * x4[2 * l] + select(v2, -v2, neg4(signs >> 4)) * x4[2 * l + 1]);
    }
    return acc.x + acc.y + acc.z + acc.w;
}

static inline float dot_iq2_s(device const uchar * row, uint c, device const float * x) { return dot_iq2_s_g(row, c, (device const float4 *) x); }
static inline float dotr_iq2_s(device const uchar * row, uint c, thread const float4 * x4) { return dot_iq2_s_g(row, c, x4); }

// iq1_m: qs[32] | qh[16] | scales[8] (super-scale d in top 4 bits of each u16, 3-bit sub-scales in low 12 bits); chunk = one ib32
template <typename X4> static inline float dot_iq1_m_g(device const uchar * row, uint c, X4 x4) {
    device const uchar * b = row + (c / 8) * 56;
    const int ib = c % 8;
    device const uchar * qs = b + 4 * ib;
    device const uchar * qh = b + 32 + 2 * ib;
    device const ushort * sc = (device const ushort *) (b + 48);
    const ushort su = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = float(as_type<half>(su));
    const uint sci = sc[ib / 2];
    const float dl0 = d * float(2 * ((sci >> (6 * (ib & 1) + 0)) & 0x7) + 1);
    const float dl1 = d * float(2 * ((sci >> (6 * (ib & 1) + 3)) & 0x7) + 1);
    float4 acc0 = 0, acc1 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint qhb = qh[l >> 1];
        const uint gi = uint(qs[l]) | ((qhb << ((l & 1) ? 4 : 8)) & 0x700);
        const float delta = (qhb & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
        const float4 v1 = float4(as_type<char4>(iq1s_grid_lo[gi])) + delta;
        const float4 v2 = float4(as_type<char4>(iq1s_grid_hi[gi])) + delta;
        const float4 p = v1 * x4[2 * l] + v2 * x4[2 * l + 1];
        if (l < 2) acc0 += p; else acc1 += p;
    }
    const float4 s = dl0 * acc0 + dl1 * acc1;
    return s.x + s.y + s.z + s.w;
}

static inline float dot_iq1_m(device const uchar * row, uint c, device const float * x) { return dot_iq1_m_g(row, c, (device const float4 *) x); }
static inline float dotr_iq1_m(device const uchar * row, uint c, thread const float4 * x4) { return dot_iq1_m_g(row, c, x4); }

static inline float dot_iq3_xxs(device const uchar * row, uint c, device const float * x) { return dot_iq3_xxs_g(row, c, (device const float4 *) x, iq3xxs_grid); }
static inline float dot_iq3_s(device const uchar * row, uint c, device const float * x) { return dot_iq3_s_g(row, c, (device const float4 *) x, iq3s_grid); }
static inline float dotr_iq3_xxs(device const uchar * row, uint c, thread const float4 * x4) { return dot_iq3_xxs_g(row, c, x4, iq3xxs_grid); }
static inline float dotr_iq3_s(device const uchar * row, uint c, thread const float4 * x4) { return dot_iq3_s_g(row, c, x4, iq3s_grid); }

// q6_K with the 32 inputs in registers
static inline float dotr_q6_K(device const uchar * row, uint c, thread const float4 * x4) {
    device const uchar * b = row + (c / 8) * 210;
    const int j = c % 8, n = j / 4, qq = j % 4;
    // blocks are 210 bytes, so only 2-byte loads are aligned
    device const ushort * ql = (device const ushort *) (b + 64 * n + (qq & 1) * 32);
    device const ushort * qh = (device const ushort *) (b + 128 + 32 * n);
    device const char * sc = (device const char *) (b + 192) + 8 * n + 2 * qq;
    const uint lsh = (qq / 2) * 4, hsh = qq * 2;
    float4 a0 = 0, a1 = 0;
    for (int l = 0; l < 4; ++l) {
        const uint4 lo0 = uint4(uchar4(as_type<uchar2>(ql[2 * l]), as_type<uchar2>(ql[2 * l + 1])));
        const uint4 hi0 = uint4(uchar4(as_type<uchar2>(qh[2 * l]), as_type<uchar2>(qh[2 * l + 1])));
        const uint4 lo1 = uint4(uchar4(as_type<uchar2>(ql[2 * l + 8]), as_type<uchar2>(ql[2 * l + 9])));
        const uint4 hi1 = uint4(uchar4(as_type<uchar2>(qh[2 * l + 8]), as_type<uchar2>(qh[2 * l + 9])));
        a0 += (float4(((lo0 >> lsh) & 0xF) | (((hi0 >> hsh) & 3) << 4)) - 32.0f) * x4[l];
        a1 += (float4(((lo1 >> lsh) & 0xF) | (((hi1 >> hsh) & 3) << 4)) - 32.0f) * x4[l + 4];
    }
    return h2f(b + 208) * (float(sc[0]) * (a0.x + a0.y + a0.z + a0.w) + float(sc[1]) * (a1.x + a1.y + a1.z + a1.w));
}

// iq4_xs: d | scales_h u16 | scales_l[4] | qs[128]; chunk = one ib of 32
static inline float dot_iq4_xs(device const uchar * row, uint c, device const float * x) {
    device const uchar * b = row + (c / 8) * 136;
    const int ib = c % 8;
    const uint sh = uint(b[2]) | (uint(b[3]) << 8);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    device const uchar * qs = b + 8 + 16 * ib;
    float s = 0;
    for (int j = 0; j < 16; ++j) {
        s += float(kvalues_iq4nl[qs[j] & 0xf]) * x[j];
        s += float(kvalues_iq4nl[qs[j] >> 4]) * x[j + 16];
    }
    return h2f(b) * float(ls - 32) * s;
}

static inline float dot_f32(device const uchar * row, uint c, device const float * x) {
    device const float * w = (device const float *) row + 32 * c;
    float s = 0;
    for (int j = 0; j < 32; ++j) s += w[j] * x[j];
    return s;
}

static inline float dot_f16(device const uchar * row, uint c, device const float * x) {
    device const half * w = (device const half *) row + 32 * c;
    float s = 0;
    for (int j = 0; j < 32; ++j) s += float(w[j]) * x[j];
    return s;
}

static inline float dot_bf16(device const uchar * row, uint c, device const float * x) {
    device const ushort * w = (device const ushort *) row + 32 * c;
    float s = 0;
    for (int j = 0; j < 32; ++j) s += as_type<float>(uint(w[j]) << 16) * x[j];
    return s;
}

#define MV_ROWS_PER_TG 4

// A row with fewer than 32 chunks shares its simdgroup with other rows: lpr lanes per row, 32 / lpr rows.
// n_chunks must then be a power of two (rows of 256 or 512 values here). All lanes reach the shuffles.
#define MV_BODY(T, WB, XB, YB)                                                               \
    const uint n_chunks = p.ne0 / 32;                                                        \
    const uint lpr = n_chunks >= 32 ? 32 : n_chunks;                                         \
    const uint r = (tg * MV_ROWS_PER_TG + sg) * (32 / lpr) + lane / lpr;                     \
    const uint sub = lane % lpr;                                                             \
    float s = 0;                                                                             \
    if (r < p.ne1) {                                                                         \
        device const uchar * row = (WB) + (ulong) r * p.row_bytes;                           \
        for (uint c = sub; c < n_chunks; c += lpr) s += dot_##T(row, c, (XB) + 32 * c);      \
    }                                                                                        \
    for (uint o = lpr / 2; o > 0; o /= 2) s += simd_shuffle_xor(s, o);                       \
    if (sub == 0 && r < p.ne1) (YB)[r] = s;

// Several rows per simdgroup (MVR_ROWS): each lane loads its 32 inputs once into registers and uses them for
// every row. For the low-bit types, whose rows are a tenth of the inputs' size, reading x was the limit.
#define MVR_ROWS 4
#define MVR_BODY_R(T, WB, XB, YB, RR)                                                                  \
    const uint n_chunks = p.ne0 / 32;                                                        \
    const uint lpr = n_chunks >= 32 ? 32 : n_chunks;                                         \
    const uint r0 = ((tg * MV_ROWS_PER_TG + sg) * (32 / lpr) + lane / lpr) * RR;       \
    const uint sub = lane % lpr;                                                             \
    float s[RR];                                                                             \
    for (uint k = 0; k < RR; ++k) s[k] = 0.0f;                                                      \
    for (uint c = sub; c < n_chunks; c += lpr) {                                             \
        float4 xr[8];                                                                        \
        device const float4 * xc = (device const float4 *) ((XB) + 32 * c);                  \
        for (int j = 0; j < 8; ++j) xr[j] = xc[j];                                           \
        for (uint k = 0; k < RR; ++k)                                                  \
            if (r0 + k < p.ne1) s[k] += dotr_##T((WB) + (ulong) (r0 + k) * p.row_bytes, c, xr); \
    }                                                                                        \
    for (uint k = 0; k < RR; ++k) {                                                    \
        float v = s[k];                                                                      \
        for (uint o = lpr / 2; o > 0; o /= 2) v += simd_shuffle_xor(v, o);                   \
        if (sub == 0 && r0 + k < p.ne1) (YB)[r0 + k] = v;                                    \
    }

#define MVR_BODY(T, WB, XB, YB) MVR_BODY_R(T, WB, XB, YB, MVR_ROWS)

#define MVR_KERNEL(T)                                                                        \
kernel void mv_##T(device const uchar * W [[buffer(0)]],                                     \
                   device const float * x [[buffer(1)]],                                     \
                   device float * y [[buffer(2)]],                                           \
                   constant mv_params & p [[buffer(3)]],                                     \
                   uint tg [[threadgroup_position_in_grid]],                                 \
                   uint sg [[simdgroup_index_in_threadgroup]],                               \
                   uint lane [[thread_index_in_simdgroup]]) {                                \
    MVR_BODY(T, W, x, y)                                                                     \
}                                                                                            \
kernel void mvid_##T(device const uchar * W [[buffer(0)]],                                   \
                     device const float * x [[buffer(1)]],                                   \
                     device float * y [[buffer(2)]],                                         \
                     device const mv_id_entry * ent [[buffer(3)]],                           \
                     constant mv_params & p [[buffer(4)]],                                   \
                     uint2 tg2 [[threadgroup_position_in_grid]],                             \
                     uint sg [[simdgroup_index_in_threadgroup]],                             \
                     uint lane [[thread_index_in_simdgroup]]) {                              \
    const uint tg = tg2.x;                                                                   \
    const mv_id_entry e = ent[tg2.y];                                                        \
    MVR_BODY(T, W + e.w_off, x + e.x_off, y + e.y_off)                                       \
}

#define MV_KERNEL(T)                                                                         \
kernel void mv_##T(device const uchar * W [[buffer(0)]],                                     \
                   device const float * x [[buffer(1)]],                                     \
                   device float * y [[buffer(2)]],                                           \
                   constant mv_params & p [[buffer(3)]],                                     \
                   uint tg [[threadgroup_position_in_grid]],                                 \
                   uint sg [[simdgroup_index_in_threadgroup]],                               \
                   uint lane [[thread_index_in_simdgroup]]) {                                \
    MV_BODY(T, W, x, y)                                                                      \
}                                                                                            \
kernel void mvid_##T(device const uchar * W [[buffer(0)]],                                   \
                     device const float * x [[buffer(1)]],                                   \
                     device float * y [[buffer(2)]],                                         \
                     device const mv_id_entry * ent [[buffer(3)]],                           \
                     constant mv_params & p [[buffer(4)]],                                   \
                     uint2 tg2 [[threadgroup_position_in_grid]],                             \
                     uint sg [[simdgroup_index_in_threadgroup]],                             \
                     uint lane [[thread_index_in_simdgroup]]) {                              \
    const uint tg = tg2.x;                                                                   \
    const mv_id_entry e = ent[tg2.y];                                                        \
    MV_BODY(T, W + e.w_off, x + e.x_off, y + e.y_off)                                        \
}

MV_KERNEL(q8_0)
MV_KERNEL(iq4_nl)
MV_KERNEL(q4_K)
MVR_KERNEL(q6_K)
MVR_KERNEL(iq3_xxs)
MVR_KERNEL(iq3_s)
// one row per simdgroup, for comparison (Q4M_NO_MVR=1)
#define dot_q6_K_1 dot_q6_K
#define dot_iq3_xxs_1 dot_iq3_xxs
#define dot_iq3_s_1 dot_iq3_s
MV_KERNEL(q5_K)
MV_KERNEL(q6_K_1)
MV_KERNEL(iq3_xxs_1)
MV_KERNEL(iq3_s_1)
MV_KERNEL(iq2_xxs)
MV_KERNEL(iq2_xs)
MV_KERNEL(iq2_s)
MV_KERNEL(iq1_m)
MV_KERNEL(iq4_xs)
MV_KERNEL(f32)
MV_KERNEL(f16)
MV_KERNEL(bf16)

// ---------------------------------------------------------------------------------------------
// One-token building blocks of the forward pass. Shapes are for a single token; see forward.c for the math.

static inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu(float x) { return x / (1.0f + exp(-x)); }

// sum over the whole threadgroup; sh needs one float per simdgroup
static inline float tg_sum(float v, threadgroup float * sh, uint tid, uint ntg) {
    const uint lane = tid % 32, sg = tid / 32, nsg = (ntg + 31) / 32;
    v = simd_sum(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0;
    for (uint i = 0; i < nsg; ++i) r += sh[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

static inline float tg_max(float v, threadgroup float * sh, uint tid, uint ntg) {
    const uint lane = tid % 32, sg = tid / 32, nsg = (ntg + 31) / 32;
    v = simd_max(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = -INFINITY;
    for (uint i = 0; i < nsg; ++i) r = max(r, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// RMS (or L2) norm of n_groups vectors of n values; one threadgroup per vector.
// y[g*y_stride + i] = x[g*x_stride + i] * scale * w[g*w_stride + i]
struct norm_params { uint n, x_stride, y_stride, w_stride, has_w, l2; float eps; };

kernel void rmsnorm_g(device const float * x [[buffer(0)]], device const float * w [[buffer(1)]],
                      device float * y [[buffer(2)]], constant norm_params & p [[buffer(3)]],
                      uint g [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    device const float * xg = x + g * p.x_stride;
    float ss = 0;
    for (uint i = tid; i < p.n; i += ntg) ss += xg[i] * xg[i];
    ss = tg_sum(ss, sh, tid, ntg);
    const float scale = p.l2 ? rsqrt(ss + p.eps) : rsqrt(ss / p.n + p.eps);
    for (uint i = tid; i < p.n; i += ntg) {
        const float wi = p.has_w ? w[g * p.w_stride + i] : 1.0f;
        y[g * p.y_stride + i] = xg[i] * scale * wi;
    }
}

// after the hc down projection: lo[0, n_lo) = silu(lo / hc), lo[n_lo, n_lo + hc) = inject / hc
struct hc_params { uint n, hc, n_lo; };

kernel void hc_act(device float * lo [[buffer(0)]], constant hc_params & p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n_lo + p.hc) return;
    const float v = lo[i] / float(p.hc);
    lo[i] = i < p.n_lo ? silu(v) : v;
}

// mixed[e] = mean over streams of xn[s][e] * sigmoid(gate[s][e])
kernel void hc_collapse(device const float * xn [[buffer(0)]], device const float * gate [[buffer(1)]],
                        device float * mixed [[buffer(2)]], constant hc_params & p [[buffer(3)]],
                        uint e [[thread_position_in_grid]]) {
    if (e >= p.n) return;
    float acc = 0;
    for (uint s = 0; s < p.hc; ++s) acc += xn[s * p.n + e] * sigm(gate[s * p.n + e]);
    mixed[e] = acc / float(p.hc);
}

// R[s][e] += out[e] * 2 * sigmoid(inject[s])
kernel void hc_combine(device float * R [[buffer(0)]], device const float * out [[buffer(1)]],
                       device const float * inject [[buffer(2)]], constant hc_params & p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.hc) return;
    const uint s = i / p.n, e = i % p.n;
    R[i] += out[e] * 2.0f * sigm(inject[s]);
}

// GDN causal conv + silu over C channels, history of K-1 inputs per channel (oldest first, shifted in place);
// threads below Hv also make beta = sigmoid(b) and g = softplus(a + dt) * ssm_a
struct gdn_conv_params { uint C, K, Hv; };

kernel void gdn_conv(device const float * qkv [[buffer(0)]], device float * hist [[buffer(1)]],
                     device const float * w [[buffer(2)]], device float * out [[buffer(3)]],
                     device const float * ba [[buffer(4)]], device const float * dt [[buffer(5)]],
                     device const float * ssm_a [[buffer(6)]], device float * beta_g [[buffer(7)]],
                     constant gdn_conv_params & p [[buffer(8)]], uint c [[thread_position_in_grid]]) {
    if (c < p.Hv) {
        beta_g[c] = sigm(ba[c]);
        const float a = ba[p.Hv + c] + dt[c];
        beta_g[p.Hv + c] = (a > 20.0f ? a : (a < -15.0f ? exp(a) : log(1.0f + exp(a)))) * ssm_a[c];
    }
    if (c >= p.C) return;
    device const float * wc = w + c * p.K;
    float acc = wc[p.K - 1] * qkv[c];
    for (uint k = 0; k + 1 < p.K; ++k) acc += wc[k] * hist[k * p.C + c];
    for (uint k = 0; k + 2 < p.K; ++k) hist[k * p.C + c] = hist[(k + 1) * p.C + c];
    hist[(p.K - 2) * p.C + c] = qkv[c];
    out[c] = silu(acc);
}

// delta rule for one value head per threadgroup; thread j owns row j of the transposed state M[j][i] = S[i][j]
struct gdn_step_params { uint S, Hk; float scale; };

kernel void gdn_step(device const float * q [[buffer(0)]], device const float * k [[buffer(1)]],
                     device const float * v [[buffer(2)]], device const float * beta_g [[buffer(3)]],
                     device float * state [[buffer(4)]], device float * o [[buffer(5)]],
                     constant gdn_step_params & p [[buffer(6)]], constant uint & Hv [[buffer(7)]],
                     uint h [[threadgroup_position_in_grid]], uint j [[thread_position_in_threadgroup]]) {
    threadgroup float qs[256], ks[256];
    const uint S = p.S, hk = h % p.Hk;
    for (uint i = j; i < S; i += 128) { qs[i] = q[hk * S + i]; ks[i] = k[hk * S + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= S) return;

    const float beta = beta_g[h], decay = exp(beta_g[Hv + h]);
    device float * M = state + ((ulong) h * S + j) * S;
    float d = 0;
    for (uint i = 0; i < S; ++i) {
        const float m = M[i] * decay;
        M[i] = m;
        d += m * ks[i];
    }
    const float delta = (v[h * S + j] - d) * beta;
    float acc = 0;
    for (uint i = 0; i < S; ++i) {
        const float m = M[i] + delta * ks[i];
        M[i] = m;
        acc += m * qs[i];
    }
    o[h * S + j] = acc * p.scale;
}

// y = y * sigmoid(z), elementwise
kernel void mul_sigmoid(device float * y [[buffer(0)]], device const float * z [[buffer(1)]],
                        constant uint & n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] *= sigm(z[i]);
}

// full attention: per-head RMSNorm and NEOX RoPE on q and k, then k and v go to the cache at pos.
// threadgroups [0, H) are query heads (read from the [q | gate] pairs), [H, H + Hkv) key heads.
struct attn_params { uint D, H, Hkv, rope_dim, pos, n_kv; float base, eps, scale; };

kernel void attn_prep(device const float * qg [[buffer(0)]], device const float * kin [[buffer(1)]],
                      device const float * vin [[buffer(2)]], device const float * q_norm [[buffer(3)]],
                      device const float * k_norm [[buffer(4)]], device float * q [[buffer(5)]],
                      device float * kc [[buffer(6)]], device float * vc [[buffer(7)]],
                      constant attn_params & p [[buffer(8)]],
                      uint g [[threadgroup_position_in_grid]], uint i [[thread_position_in_threadgroup]],
                      uint ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float buf[512];
    const bool is_q = g < p.H;
    const uint h = is_q ? g : g - p.H;
    device const float * src = is_q ? qg + h * 2 * p.D : kin + h * p.D;
    device const float * w = is_q ? q_norm : k_norm;

    const float xi = i < p.D ? src[i] : 0.0f;
    const float ss = tg_sum(xi * xi, sh, i, ntg);
    const float scale = rsqrt(ss / p.D + p.eps);
    if (i < p.D) buf[i] = xi * scale * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float r = i < p.D ? buf[i] : 0.0f;
    const uint half_d = p.rope_dim / 2;
    if (i < p.rope_dim) {
        const uint pi = i % half_d;
        const float theta = float(p.pos) * pow(p.base, -2.0f * float(pi) / float(p.rope_dim));
        const float c = cos(theta), s = sin(theta);
        const float x0 = buf[pi], x1 = buf[pi + half_d];
        r = i < half_d ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    if (i >= p.D) return;
    if (is_q) {
        q[h * p.D + i] = r;
    } else {
        const ulong row = (ulong) p.pos * p.Hkv * p.D + h * p.D;
        kc[row + i] = r;
        vc[row + i] = vin[h * p.D + i];
    }
}

// one query head per threadgroup: softmax(q . k_t * scale) over the cache, times v, then times sigmoid(gate)
kernel void attn_decode(device const float * q [[buffer(0)]], device const float * qg [[buffer(1)]],
                        device const float * kc [[buffer(2)]], device const float * vc [[buffer(3)]],
                        device float * o [[buffer(4)]], constant attn_params & p [[buffer(5)]],
                        uint h [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                        uint ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float sc[4096];
    threadgroup float qs[512];
    const uint D = p.D, hk = h / (p.H / p.Hkv), row = p.Hkv * D;
    for (uint i = tid; i < D; i += ntg) qs[i] = q[h * D + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = -INFINITY;
    for (uint t = tid; t < p.n_kv; t += ntg) {
        device const float * kt = kc + (ulong) t * row + hk * D;
        float d = 0;
        for (uint i = 0; i < D; ++i) d += qs[i] * kt[i];
        d *= p.scale;
        sc[t] = d;
        mx = max(mx, d);
    }
    mx = tg_max(mx, sh, tid, ntg);
    float sum = 0;
    for (uint t = tid; t < p.n_kv; t += ntg) {
        const float e = exp(sc[t] - mx);
        sc[t] = e;
        sum += e;
    }
    sum = tg_sum(sum, sh, tid, ntg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < D; i += ntg) {
        float acc = 0;
        for (uint t = 0; t < p.n_kv; ++t) acc += sc[t] * vc[(ulong) t * row + hk * D + i];
        o[h * D + i] = acc / sum * sigm(qg[h * 2 * D + D + i]);
    }
}

// h = silu(g) * u for n values
kernel void swiglu(device const float * g [[buffer(0)]], device const float * u [[buffer(1)]],
                   device float * h [[buffer(2)]], constant uint & n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) h[i] = silu(g[i]) * u[i];
}

// y[e] = sum_k w[k] * d[k][e] for the routed experts, plus sigmoid(shared_logit) * d[n_used][e]
struct moe_params { uint n, n_used; };

kernel void moe_sum(device const float * d [[buffer(0)]], device const float * w [[buffer(1)]],
                    device const float * sh_logit [[buffer(2)]], device float * y [[buffer(3)]],
                    constant moe_params & p [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    if (e >= p.n) return;
    float acc = 0;
    for (uint k = 0; k < p.n_used; ++k) acc += w[k] * d[k * p.n + e];
    y[e] = acc + sigm(sh_logit[0]) * d[p.n_used * p.n + e];
}

// engram gate per stream: sigmoid(signed sqrt(<key_s, query_s> / sqrt(n))); key and query already normed
kernel void ple_gate(device const float * key [[buffer(0)]], device const float * query [[buffer(1)]],
                     device float * gate [[buffer(2)]], constant hc_params & p [[buffer(3)]],
                     uint s [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                     uint ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    float d = 0;
    for (uint e = tid; e < p.n; e += ntg) d += key[s * p.n + e] * query[s * p.n + e];
    d = tg_sum(d, sh, tid, ntg) / sqrt(float(p.n));
    const float mag = sqrt(max(abs(d), 1e-6f));
    if (tid == 0) gate[s] = sigm(d > 0 ? mag : (d < 0 ? -mag : 0.0f));
}

// engram output per stream: gated = value * gate[s]; normed = rmsnorm(gated) * w;
// conv over the history (dilation ngram, kernel K), silu; R += gated + conv; history shifted in place
struct ple_params { uint n, hc, K, NG; float eps; };

kernel void ple_apply(device const float * value [[buffer(0)]], device const float * gate [[buffer(1)]],
                      device const float * w_norm [[buffer(2)]], device const half * conv_w [[buffer(3)]],
                      device float * hist [[buffer(4)]], device float * R [[buffer(5)]],
                      constant ple_params & p [[buffer(6)]],
                      uint s [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const float gs = gate[s];
    float ss = 0;
    for (uint e = tid; e < p.n; e += ntg) { const float v = value[e] * gs; ss += v * v; }
    ss = tg_sum(ss, sh, tid, ntg);
    const float scale = rsqrt(ss / p.n + p.eps);

    const uint hcd = p.n * p.hc, n_hist = (p.K - 1) * p.NG;
    for (uint e = tid; e < p.n; e += ntg) {
        const uint c = s * p.n + e;
        const float gated = value[e] * gs;
        const float normed = gated * scale * w_norm[c];
        device const half * wc = conv_w + c * p.K;
        float acc = float(wc[p.K - 1]) * normed;
        for (uint k = 0; k + 1 < p.K; ++k) acc += float(wc[k]) * hist[(n_hist - (p.K - 1 - k) * p.NG) * hcd + c];
        for (uint i = 0; i + 1 < n_hist; ++i) hist[i * hcd + c] = hist[(i + 1) * hcd + c];
        hist[(n_hist - 1) * hcd + c] = normed;
        R[c] += gated + silu(acc);
    }
}

kernel void copy_f32(device const float * x [[buffer(0)]], device float * y [[buffer(1)]],
                     constant uint & n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = x[i];
}

// ---------------------------------------------------------------------------------------------
// Matrix-matrix products for many tokens: Y[t][r] = sum_k W[r][k] X[t][k].
// deq_T writes the 32 values of chunk c of a row; the same block layouts as dot_T above.

typedef threadgroup float * tgf;

template <typename O> static inline void deq_q8_0(device const uchar * row, uint c, O o) {
    device const uchar * b = row + c * 34;
    device const char * qs = (device const char *) (b + 2);
    const float d = h2f(b);
    for (int j = 0; j < 32; ++j) o[j] = float(qs[j]) * d;
}

template <typename O> static inline void deq_iq4_nl(device const uchar * row, uint c, O o) {
    device const uchar * b = row + c * 18;
    const float d = h2f(b);
    for (int j = 0; j < 16; ++j) {
        o[j] = d * float(kvalues_iq4nl[b[2 + j] & 0xf]);
        o[j + 16] = d * float(kvalues_iq4nl[b[2 + j] >> 4]);
    }
}

template <typename O> static inline void deq_q4_K(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 144;
    const int j = c % 8;
    uchar sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const float d = h2f(b) * sc, mn = h2f(b + 2) * m;
    device const uchar * q = b + 16 + 32 * (j / 2);
    const int sh = (j & 1) * 4;
    for (int l = 0; l < 32; ++l) o[l] = d * float((q[l] >> sh) & 0xF) - mn;
}

template <typename O> static inline void deq_q5_K(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 176;
    const int j = c % 8;
    uchar sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const float d = h2f(b) * sc, mn = h2f(b + 2) * m;
    device const uchar * qh = b + 16;
    device const uchar * q = b + 48 + 32 * (j / 2);
    const int sh = (j & 1) * 4;
    const uint u = (j & 1) ? (2u << (j - 1)) : (1u << j);
    for (int l = 0; l < 32; ++l) o[l] = d * float(((q[l] >> sh) & 0xF) + ((qh[l] & u) ? 16 : 0)) - mn;
}

template <typename O> static inline void deq_q6_K(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 210;
    const int j = c % 8, n = j / 4, qq = j % 4;
    device const uchar * ql = b + 64 * n + (qq & 1) * 32;
    device const uchar * qh = b + 128 + 32 * n;
    device const char * sc = (device const char *) (b + 192) + 8 * n + 2 * qq;
    const int lsh = (qq / 2) * 4, hsh = qq * 2;
    const float d = h2f(b + 208);
    for (int l = 0; l < 32; ++l) {
        o[l] = d * float(sc[l / 16]) * float(int(((ql[l] >> lsh) & 0xF) | (((qh[l] >> hsh) & 3) << 4)) - 32);
    }
}

template <typename O> static inline void deq_iq3_xxs(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 98;
    const int ib = c % 8;
    device const uchar * qs = b + 2 + 8 * ib;
    device const uchar * ss = b + 2 + 64 + 4 * ib;
    const uint aux = uint(ss[0]) | (uint(ss[1]) << 8) | (uint(ss[2]) << 16) | (uint(ss[3]) << 24);
    const float db = h2f(b) * (0.5f + float(aux >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
        const uchar signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const uint g1 = iq3xxs_grid[qs[2 * l + 0]], g2 = iq3xxs_grid[qs[2 * l + 1]];
        for (int k = 0; k < 4; ++k) {
            const float v1 = float((g1 >> (8 * k)) & 0xff), v2 = float((g2 >> (8 * k)) & 0xff);
            o[8 * l + k]     = db * (signs & kmask_iq2xs[k]     ? -v1 : v1);
            o[8 * l + k + 4] = db * (signs & kmask_iq2xs[k + 4] ? -v2 : v2);
        }
    }
}

template <typename O> static inline void deq_iq2_xxs(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 66;
    const int ib = c % 8;
    device const uchar * p = b + 2 + 8 * ib;
    const uint aux = uint(p[4]) | (uint(p[5]) << 8) | (uint(p[6]) << 16) | (uint(p[7]) << 24);
    const float db = h2f(b) * (0.5f + float(aux >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uchar signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const uint g0 = iq2xxs_grid_lo[p[l]], g1 = iq2xxs_grid_hi[p[l]];
        for (int k = 0; k < 8; ++k) {
            const float v = float(((k < 4 ? g0 : g1) >> (8 * (k & 3))) & 0xff);
            o[8 * l + k] = db * (signs & kmask_iq2xs[k] ? -v : v);
        }
    }
}

template <typename O> static inline void deq_iq2_xs(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 74;
    const int ib = c % 8;
    device const ushort * qs = (device const ushort *) (b + 2 + 8 * ib);
    const uint sc = b[66 + ib];
    const float db0 = h2f(b) * (0.5f + float(sc & 0xf)) * 0.25f;
    const float db1 = h2f(b) * (0.5f + float(sc >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint q = qs[l];
        const uchar signs = ksigns_iq2xs[q >> 9];
        const uint gi = q & 511;
        const uint g0 = iq2xs_grid_lo[gi], g1 = iq2xs_grid_hi[gi];
        const float db = l < 2 ? db0 : db1;
        for (int k = 0; k < 8; ++k) {
            const float v = float(((k < 4 ? g0 : g1) >> (8 * (k & 3))) & 0xff);
            o[8 * l + k] = db * (signs & kmask_iq2xs[k] ? -v : v);
        }
    }
}

template <typename O> static inline void deq_iq2_s(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 82;
    const int ib = c % 8;
    device const uchar * qs = b + 2 + 4 * ib;
    device const uchar * sg = b + 34 + 4 * ib;
    const uint qh = b[66 + ib];
    const uint sc = b[74 + ib];
    const float db0 = h2f(b) * (0.5f + float(sc & 0xf)) * 0.25f;
    const float db1 = h2f(b) * (0.5f + float(sc >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint gi = qs[l] | ((qh << (8 - 2 * l)) & 0x300);
        const uint g0 = iq2s_grid_lo[gi], g1 = iq2s_grid_hi[gi];
        const float db = l < 2 ? db0 : db1;
        for (int k = 0; k < 8; ++k) {
            const float v = float(((k < 4 ? g0 : g1) >> (8 * (k & 3))) & 0xff);
            o[8 * l + k] = db * (sg[l] & kmask_iq2xs[k] ? -v : v);
        }
    }
}

template <typename O> static inline void deq_iq1_m(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 56;
    const int ib = c % 8;
    device const uchar * qs = b + 4 * ib;
    device const uchar * qh = b + 32 + 2 * ib;
    device const ushort * sc = (device const ushort *) (b + 48);
    const ushort su = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = float(as_type<half>(su));
    const uint sci = sc[ib / 2];
    const float dl0 = d * float(2 * ((sci >> (6 * (ib & 1) + 0)) & 0x7) + 1);
    const float dl1 = d * float(2 * ((sci >> (6 * (ib & 1) + 3)) & 0x7) + 1);
    for (int l = 0; l < 4; ++l) {
        const float dl = l < 2 ? dl0 : dl1;
        const uint qhb = qh[l >> 1];
        const uint gi = uint(qs[l]) | ((qhb << ((l & 1) ? 4 : 8)) & 0x700);
        const float delta = (qhb & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
        const uint g0 = iq1s_grid_lo[gi], g1 = iq1s_grid_hi[gi];
        for (int k = 0; k < 8; ++k) {
            const int v = int(char(((k < 4 ? g0 : g1) >> (8 * (k & 3))) & 0xff));
            o[8 * l + k] = dl * (float(v) + delta);
        }
    }
}

template <typename O> static inline void deq_iq3_s(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 110;
    const int ib = c % 8;
    device const uchar * qs = b + 2 + 8 * ib;
    const uint qh = b[66 + ib];
    device const uchar * signs = b + 74 + 4 * ib;
    const uchar scb = b[106 + ib / 2];
    const float db = h2f(b) * float(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0xf)));
    for (int l = 0; l < 4; ++l) {
        const uint g1 = iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256)];
        const uint g2 = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
        for (int k = 0; k < 4; ++k) {
            const float v1 = float((g1 >> (8 * k)) & 0xff), v2 = float((g2 >> (8 * k)) & 0xff);
            o[8 * l + k]     = db * (signs[l] & kmask_iq2xs[k]     ? -v1 : v1);
            o[8 * l + k + 4] = db * (signs[l] & kmask_iq2xs[k + 4] ? -v2 : v2);
        }
    }
}

template <typename O> static inline void deq_iq4_xs(device const uchar * row, uint c, O o) {
    device const uchar * b = row + (c / 8) * 136;
    const int ib = c % 8;
    const uint sh = uint(b[2]) | (uint(b[3]) << 8);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    device const uchar * qs = b + 8 + 16 * ib;
    const float d = h2f(b) * float(ls - 32);
    for (int j = 0; j < 16; ++j) {
        o[j] = d * float(kvalues_iq4nl[qs[j] & 0xf]);
        o[j + 16] = d * float(kvalues_iq4nl[qs[j] >> 4]);
    }
}

template <typename O> static inline void deq_f32(device const uchar * row, uint c, O o) {
    device const float * w = (device const float *) row + 32 * c;
    for (int j = 0; j < 32; ++j) o[j] = w[j];
}

template <typename O> static inline void deq_f16(device const uchar * row, uint c, O o) {
    device const half * w = (device const half *) row + 32 * c;
    for (int j = 0; j < 32; ++j) o[j] = float(w[j]);
}

template <typename O> static inline void deq_bf16(device const uchar * row, uint c, O o) {
    device const ushort * w = (device const ushort *) row + 32 * c;
    for (int j = 0; j < 32; ++j) o[j] = as_type<float>(uint(w[j]) << 16);
}

// 16-element half-chunk decoders for MM_CORE (all 128 threads decode 64 rows x 32 weights in parallel, writing half4/float4)
static inline void deq16_q8_0(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + c * 34;
    device const char2 * qs = (device const char2 *) (b + 2 + wh * 16);
    const float d = h2f(b);
    for (int j = 0; j < 4; ++j) {
        const char2 a = qs[2 * j], c2 = qs[2 * j + 1];
        o[j] = half4(float4(a.x, a.y, c2.x, c2.y) * d);
    }
}
static inline void deq16_q8_0(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_q8_0(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_iq4_nl(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + c * 18;
    const float d = h2f(b);
    device const uchar2 * q = (device const uchar2 *) (b + 2);
    const uint sh = wh * 4;
    for (int j = 0; j < 4; ++j) {
        const uchar2 a = q[2 * j], c2 = q[2 * j + 1];
        const float4 v = float4(kvalues_iq4nl[(a.x >> sh) & 0xf], kvalues_iq4nl[(a.y >> sh) & 0xf],
                                kvalues_iq4nl[(c2.x >> sh) & 0xf], kvalues_iq4nl[(c2.y >> sh) & 0xf]);
        o[j] = half4(v * d);
    }
}
static inline void deq16_iq4_nl(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_iq4_nl(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_q4_K(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 144;
    const int j = c % 8;
    uchar sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const float d = h2f(b) * sc, mn = h2f(b + 2) * m;
    device const uchar2 * q = (device const uchar2 *) (b + 16 + 32 * (j / 2) + wh * 16);
    const int sh = (j & 1) * 4;
    for (int l = 0; l < 4; ++l) {
        const uchar2 a = q[2 * l], c2 = q[2 * l + 1];
        const float4 v = float4((a.x >> sh) & 0xF, (a.y >> sh) & 0xF, (c2.x >> sh) & 0xF, (c2.y >> sh) & 0xF);
        o[l] = half4(d * v - mn);
    }
}
static inline void deq16_q4_K(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_q4_K(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_q5_K(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 176;
    const int j = c % 8;
    uchar sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const float d = h2f(b) * sc, mn = h2f(b + 2) * m;
    device const uchar * qh = b + 16 + wh * 16;
    device const uchar * q = b + 48 + 32 * (j / 2) + wh * 16;
    const int sh = (j & 1) * 4;
    const uint u = (j & 1) ? (2u << (j - 1)) : (1u << j);
    for (int l = 0; l < 4; ++l) {
        const int i0 = 4 * l;
        const float4 v = float4(float((q[i0 + 0] >> sh) & 0xF) + ((qh[i0 + 0] & u) ? 16.0f : 0.0f),
                                float((q[i0 + 1] >> sh) & 0xF) + ((qh[i0 + 1] & u) ? 16.0f : 0.0f),
                                float((q[i0 + 2] >> sh) & 0xF) + ((qh[i0 + 2] & u) ? 16.0f : 0.0f),
                                float((q[i0 + 3] >> sh) & 0xF) + ((qh[i0 + 3] & u) ? 16.0f : 0.0f));
        o[l] = half4(d * v - mn);
    }
}
static inline void deq16_q5_K(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_q5_K(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_q6_K(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 210;
    const int j = c % 8, n = j / 4, qq = j % 4;
    device const ushort * ql = (device const ushort *) (b + 64 * n + (qq & 1) * 32 + wh * 16);
    device const ushort * qh = (device const ushort *) (b + 128 + 32 * n + wh * 16);
    const char sc = ((device const char *) (b + 192))[8 * n + 2 * qq + wh];
    const uint lsh = (qq / 2) * 4, hsh = qq * 2;
    const float d = h2f(b + 208) * float(sc);
    for (int l = 0; l < 4; ++l) {
        const uint4 lo = uint4(uchar4(as_type<uchar2>(ql[2 * l]), as_type<uchar2>(ql[2 * l + 1])));
        const uint4 hi = uint4(uchar4(as_type<uchar2>(qh[2 * l]), as_type<uchar2>(qh[2 * l + 1])));
        o[l] = half4((float4(((lo >> lsh) & 0xF) | (((hi >> hsh) & 3) << 4)) - 32.0f) * d);
    }
}
static inline void deq16_q6_K(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_q6_K(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_iq3_xxs(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 98;
    const int ib = c % 8;
    device const ushort * qs = (device const ushort *) (b + 2 + 8 * ib + wh * 4);
    device const ushort * ss = (device const ushort *) (b + 66 + 4 * ib);
    const uint aux = uint(ss[0]) | (uint(ss[1]) << 16);
    const float db = h2f(b) * (0.5f + float(aux >> 28)) * 0.5f;
    for (int ll = 0; ll < 2; ++ll) {
        const int l = int(wh) * 2 + ll;
        const uint s7 = (aux >> (7 * l)) & 127, signs = s7 | ((popcount(s7) & 1) << 7);
        const uint q = qs[ll];
        const float4 v1 = float4(as_type<uchar4>(iq3xxs_grid[q & 0xff]));
        const float4 v2 = float4(as_type<uchar4>(iq3xxs_grid[q >> 8]));
        o[2 * ll + 0] = half4(select(v1, -v1, neg4(signs)) * db);
        o[2 * ll + 1] = half4(select(v2, -v2, neg4(signs >> 4)) * db);
    }
}
static inline void deq16_iq3_xxs(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_iq3_xxs(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_iq1_m(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 56;
    const int ib = c % 8;
    device const uchar * qs = b + 4 * ib + wh * 2;
    const uint qhb = b[32 + 2 * ib + wh];
    device const ushort * sc = (device const ushort *) (b + 48);
    const ushort su = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = float(as_type<half>(su));
    const uint sci = sc[ib / 2];
    const float dl = d * float(2 * ((sci >> (6 * (ib & 1) + 3 * int(wh))) & 0x7) + 1);
    for (int ll = 0; ll < 2; ++ll) {
        const uint gi = uint(qs[ll]) | ((qhb << (ll ? 4 : 8)) & 0x700);
        const float delta = (qhb & (ll ? 0x80 : 0x08)) ? -0.125f : 0.125f;
        const float4 v1 = float4(as_type<char4>(iq1s_grid_lo[gi])) + delta;
        const float4 v2 = float4(as_type<char4>(iq1s_grid_hi[gi])) + delta;
        o[2 * ll + 0] = half4(v1 * dl);
        o[2 * ll + 1] = half4(v2 * dl);
    }
}
static inline void deq16_iq1_m(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_iq1_m(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_iq2_xxs(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 66;
    const int ib = c % 8;
    device const uchar * p = b + 2 + 8 * ib;
    const uint aux = uint(p[4]) | (uint(p[5]) << 8) | (uint(p[6]) << 16) | (uint(p[7]) << 24);
    const float db = h2f(b) * (0.5f + float(aux >> 28)) * 0.25f;
    for (int ll = 0; ll < 2; ++ll) {
        const int l = int(wh) * 2 + ll;
        const uint s7 = (aux >> (7 * l)) & 127, signs = s7 | ((popcount(s7) & 1) << 7);
        const uint gi = p[l];
        const float4 v1 = float4(as_type<uchar4>(iq2xxs_grid_lo[gi]));
        const float4 v2 = float4(as_type<uchar4>(iq2xxs_grid_hi[gi]));
        o[2 * ll + 0] = half4(select(v1, -v1, neg4(signs)) * db);
        o[2 * ll + 1] = half4(select(v2, -v2, neg4(signs >> 4)) * db);
    }
}
static inline void deq16_iq2_xxs(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_iq2_xxs(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}


static inline void deq16_iq2_xs(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 74;
    const int ib = c % 8;
    device const ushort * qs = (device const ushort *) (b + 2 + 8 * ib + wh * 4);
    const uint sc = b[66 + ib];
    const float db = h2f(b) * (0.5f + float(wh ? (sc >> 4) : (sc & 0xf))) * 0.25f;
    for (int ll = 0; ll < 2; ++ll) {
        const uint q = qs[ll];
        const uint s7 = q >> 9, signs = s7 | ((popcount(s7) & 1) << 7);
        const uint gi = q & 511;
        const float4 v1 = float4(as_type<uchar4>(iq2xs_grid_lo[gi]));
        const float4 v2 = float4(as_type<uchar4>(iq2xs_grid_hi[gi]));
        o[2 * ll + 0] = half4(select(v1, -v1, neg4(signs)) * db);
        o[2 * ll + 1] = half4(select(v2, -v2, neg4(signs >> 4)) * db);
    }
}
static inline void deq16_iq2_xs(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_iq2_xs(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}


static inline void deq16_iq2_s(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 82;
    const int ib = c % 8;
    device const uchar * qs = b + 2 + 4 * ib + wh * 2;
    device const uchar * sg = b + 34 + 4 * ib + wh * 2;
    const uint qh = b[66 + ib];
    const uint sc = b[74 + ib];
    const float db = h2f(b) * (0.5f + float(wh ? (sc >> 4) : (sc & 0xf))) * 0.25f;
    for (int ll = 0; ll < 2; ++ll) {
        const int l = int(wh) * 2 + ll;
        const uint gi = qs[ll] | ((qh << (8 - 2 * l)) & 0x300);
        const uint signs = sg[ll];
        const float4 v1 = float4(as_type<uchar4>(iq2s_grid_lo[gi]));
        const float4 v2 = float4(as_type<uchar4>(iq2s_grid_hi[gi]));
        o[2 * ll + 0] = half4(select(v1, -v1, neg4(signs)) * db);
        o[2 * ll + 1] = half4(select(v2, -v2, neg4(signs >> 4)) * db);
    }
}
static inline void deq16_iq2_s(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_iq2_s(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}


static inline void deq16_iq3_s(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 110;
    const int ib = c % 8;
    device const ushort * qs = (device const ushort *) (b + 2 + 8 * ib + wh * 4);
    const uint qh = b[66 + ib];
    device const ushort * sg = (device const ushort *) (b + 74 + 4 * ib + wh * 2);
    const uint signs = uint(sg[0]);
    const uchar scb = b[106 + ib / 2];
    const float db = h2f(b) * float(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0xf)));
    for (int ll = 0; ll < 2; ++ll) {
        const int l = int(wh) * 2 + ll;
        const uint q = qs[ll];
        const float4 v1 = float4(as_type<uchar4>(iq3s_grid[(q & 0xff) | ((qh << (8 - 2 * l)) & 256)]));
        const float4 v2 = float4(as_type<uchar4>(iq3s_grid[(q >> 8) | ((qh << (7 - 2 * l)) & 256)]));
        const uint sl = signs >> (8 * ll);
        o[2 * ll + 0] = half4(select(v1, -v1, neg4(sl)) * db);
        o[2 * ll + 1] = half4(select(v2, -v2, neg4(sl >> 4)) * db);
    }
}
static inline void deq16_iq3_s(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_iq3_s(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_iq4_xs(device const uchar * row, uint c, uint wh, thread half4 * o) {
    device const uchar * b = row + (c / 8) * 136;
    const int ib = c % 8;
    const uint sh = uint(b[2]) | (uint(b[3]) << 8);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    device const uchar2 * q = (device const uchar2 *) (b + 8 + 16 * ib);
    const float d = h2f(b) * float(ls - 32);
    const uint s = wh * 4;
    for (int j = 0; j < 4; ++j) {
        const uchar2 a = q[2 * j], c2 = q[2 * j + 1];
        const float4 v = float4(kvalues_iq4nl[(a.x >> s) & 0xf], kvalues_iq4nl[(a.y >> s) & 0xf],
                                kvalues_iq4nl[(c2.x >> s) & 0xf], kvalues_iq4nl[(c2.y >> s) & 0xf]);
        o[j] = half4(v * d);
    }
}
static inline void deq16_iq4_xs(device const uchar * row, uint c, uint wh, threadgroup half * o) {
    half4 t[4];
    deq16_iq4_xs(row, c, wh, t);
    for (int l = 0; l < 4; ++l) ((threadgroup half4 *) o)[l] = t[l];
}

static inline void deq16_f32(device const uchar * row, uint c, uint wh, threadgroup float * o) {
    device const float4 * w = (device const float4 *) (row + (32 * c + wh * 16) * 4);
    for (int j = 0; j < 4; ++j) ((threadgroup float4 *) o)[j] = w[j];
}

static inline void deq16_f16(device const uchar * row, uint c, uint wh, threadgroup float * o) {
    device const half4 * w = (device const half4 *) (row + (32 * c + wh * 16) * 2);
    for (int j = 0; j < 4; ++j) ((threadgroup float4 *) o)[j] = float4(w[j]);
}

static inline void deq16_bf16(device const uchar * row, uint c, uint wh, threadgroup float * o) {
    device const ushort4 * w = (device const ushort4 *) (row + (32 * c + wh * 16) * 2);
    for (int j = 0; j < 4; ++j) ((threadgroup float4 *) o)[j] = as_type<float4>(uint4(w[j]) << 16);
}

struct mm_params {
    uint ne0, ne1;       // values per weight row, weight rows
    ulong row_bytes;
    uint n_tok;          // tokens (mm) or unused (mm_id)
    uint x_stride, y_stride;
};

// one expert's share of a batched product: weights at w_off; pair rows [p0, p0 + cnt) of the output,
// whose inputs are rows ids[p] of x
struct mm_entry { ulong w_off; uint p0, cnt; };
struct mm_tile { uint ent_idx, t0; };

// 64 weight rows x 32 tokens per threadgroup of 4 simdgroups; each simdgroup makes 16 tokens x 32 rows. Per step
// of 32 values of k, all 128 threads decode 16 weights each into threadgroup memory (type WT) and load the
// 32 tokens' inputs (f32); then 32 matrix multiplies per simdgroup, accumulating in f32.
// Ws/Xs and Cs share threadgroup memory so occupancy stays under 16 KB (2+ threadgroups/core), and in-bounds
// tiles store directly to YROW.
#define MM_LDW 40   // weight row stride in threadgroup memory (32 + padding)
#define MM_LDX 36   // input row stride

#define MM_CORE(T, WB, XROW, YROW, NT, WT)                                                   \
    threadgroup union {                                                                      \
        struct { WT Ws[64 * MM_LDW]; float Xs[32 * MM_LDX]; } s;                             \
        float Cs[32 * 64];                                                                   \
    } shm;                                                                                   \
    const uint sr = sg % 2, st = sg / 2;                                                     \
    simdgroup_float8x8 acc[2][4];                                                            \
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    const uint wr = tid / 2, wh = tid & 1, r = r0 + wr;                                      \
    threadgroup WT * wd = shm.s.Ws + wr * MM_LDW + wh * 16;                                  \
    device const uchar * wrow = (WB) + (ulong) r * p.row_bytes;                              \
    for (uint k0 = 0; k0 < p.ne0; k0 += 32) {                                                \
        if (r < p.ne1) deq16_##T(wrow, k0 / 32, wh, wd);                                     \
        else for (int j = 0; j < 16; ++j) wd[j] = WT(0);                                     \
        for (uint u = tid; u < 256; u += 128) {                                              \
            const uint tt = u / 8, off = (u % 8) * 4;                                        \
            threadgroup float4 * xd = (threadgroup float4 *) (shm.s.Xs + tt * MM_LDX + off); \
            if (t0 + tt < (NT)) *xd = *(device const float4 *) (XROW(t0 + tt) + k0 + off);   \
            else *xd = 0.0f;                                                                 \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        for (uint kk = 0; kk < 32; kk += 8) {                                                \
            simdgroup_float8x8 a[2];                                                         \
            simdgroup_matrix<WT, 8, 8> b[4];                                                 \
            for (int i = 0; i < 2; ++i) simdgroup_load(a[i], shm.s.Xs + (st * 16 + i * 8) * MM_LDX + kk, MM_LDX); \
            for (int j = 0; j < 4; ++j) simdgroup_load(b[j], shm.s.Ws + (sr * 32 + j * 8) * MM_LDW + kk, MM_LDW, ulong2(0, 0), true); \
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]); \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    }                                                                                        \
    if (t0 + 32 <= (NT) && r0 + 64 <= p.ne1) {                                               \
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j)                              \
            simdgroup_store(acc[i][j], YROW(t0 + st * 16 + i * 8) + r0 + sr * 32 + j * 8, p.y_stride); \
    } else {                                                                                 \
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j)                              \
            simdgroup_store(acc[i][j], shm.Cs + (st * 16 + i * 8) * 64 + sr * 32 + j * 8, 64); \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        for (uint i = tid; i < 32 * 64; i += 128) {                                          \
            const uint tt = i / 64, rr = i % 64;                                             \
            if (t0 + tt < (NT) && r0 + rr < p.ne1) YROW(t0 + tt)[r0 + rr] = shm.Cs[i];      \
        }                                                                                    \
    }

// The same tile (64 weight rows x 32 tokens, 4 simdgroups) laid out as llama.cpp's kernel_mul_mm: weights half and
// inputs f32 (MM2_X) in threadgroup memory, each 8x8 block stored whole (64 consecutive values) so every simdgroup_load reads
// 128 bytes in a row; a thread decodes its 16 weights into registers before the barrier, so the reads of the next
// step overlap the other simdgroups' products. Quantized weights only (WT half); Q4M_OLD_MM=1 keeps MM_CORE.
#ifndef MM2_XD
#define MM2_XD float   // input precision in threadgroup memory, dense products (mm_*)
#endif
#ifndef MM2_XI
#define MM2_XI float   // and expert products (mmid_*, mmidt_*)
#endif
#define MM2_CORE(T, WB, XROW, YROW, NT, XT)                                                       \
    threadgroup union {                                                                      \
        struct { half sa[64 * 32]; XT sb[32 * 32]; } s;                                      \
        float Cs[32 * 64];                                                                   \
    } shm;                                                                                   \
    simdgroup_float8x8 mc[8];                                                                \
    for (int i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);     \
    const uint lr0 = tid / 2, wh = tid % 2, r = r0 + lr0;                                    \
    const uint lr1 = tid / 4, iy = 8 * (tid % 4);                                            \
    device const uchar * wrow = (WB) + (ulong) min(r, p.ne1 - 1) * p.row_bytes;              \
    const bool xin = t0 + lr1 < (NT);                                                        \
    device const float * xrow = xin ? XROW(t0 + lr1) : x;                                    \
    for (uint k0 = 0; k0 < p.ne0; k0 += 32) {                                                \
        half4 tw[4];                                                                         \
        deq16_##T(wrow, k0 / 32, wh, tw);                                                    \
        if (r >= p.ne1) for (int l = 0; l < 4; ++l) tw[l] = half4(0);                        \
        float4 xa = 0.0f, xb = 0.0f;                                                         \
        if (xin) { xa = *(device const float4 *) (xrow + k0 + iy); xb = *(device const float4 *) (xrow + k0 + iy + 4); } \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        for (int i = 0; i < 16; ++i) {                                                       \
            const uint sx = 2 * wh + i / 8, sy = lr0 / 8, lx = lr0 % 8, ly = i % 8;          \
            shm.s.sa[64 * (8 * sx + sy) + 8 * ly + lx] = tw[i / 4][i % 4];                   \
        }                                                                                    \
        {                                                                                    \
            const uint sx = tid % 4, sy = lr1 / 8, ly = lr1 % 8;                             \
            threadgroup vec<XT, 4> * d4 = (threadgroup vec<XT, 4> *) (shm.s.sb + 64 * (4 * sx + sy) + 8 * ly); \
            d4[0] = vec<XT, 4>(xa); d4[1] = vec<XT, 4>(xb);                                      \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        threadgroup const half * lsma = shm.s.sa + 4 * 64 * (sg % 2);                        \
        threadgroup const XT * lsmb = shm.s.sb + 2 * 64 * (sg / 2);                          \
        for (int ik = 0; ik < 4; ++ik) {                                                     \
            simdgroup_half8x8 ma[4];                                                         \
            simdgroup_matrix<XT, 8, 8> mb[2];                                                \
            for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + 64 * i, 8);             \
            for (int i = 0; i < 2; ++i) simdgroup_load(mb[i], lsmb + 64 * i, 8);             \
            for (int i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]); \
            lsma += 8 * 64;                                                                  \
            lsmb += 4 * 64;                                                                  \
        }                                                                                    \
    }                                                                                        \
    if (t0 + 32 <= (NT) && r0 + 64 <= p.ne1) {                                               \
        for (int i = 0; i < 8; ++i)                                                          \
            simdgroup_store(mc[i], YROW(t0 + 16 * (sg / 2) + 8 * (i / 4)) + r0 + 32 * (sg % 2) + 8 * (i % 4), p.y_stride); \
    } else {                                                                                 \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        for (int i = 0; i < 8; ++i)                                                          \
            simdgroup_store(mc[i], shm.Cs + (16 * (sg / 2) + 8 * (i / 4)) * 64 + 32 * (sg % 2) + 8 * (i % 4), 64); \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        for (uint i = tid; i < 32 * 64; i += 128) {                                          \
            const uint tt = i / 64, rr = i % 64;                                             \
            if (t0 + tt < (NT) && r0 + rr < p.ne1) YROW(t0 + tt)[r0 + rr] = shm.Cs[i];      \
        }                                                                                    \
    }

#ifndef MM_OLD
#define MM_OLD 0
#endif
#if MM_OLD
#define MM_KERNEL(T) MM_KERNEL_W(T, half)
#else
#define MM_KERNEL(T) MM_KERNEL_X(T, MM2_CORE(T, W, MM_XROW_D, MM_YROW_D, p.n_tok, MM2_XD), MM2_CORE(T, WE, MM_XROW_I, MM_YROW_I, e.cnt, MM2_XI))
#endif
#define MM_KERNEL_W(T, WT)                                                                       \
kernel void mm_##T(device const uchar * W [[buffer(0)]],                                     \
                   device const float * x [[buffer(1)]],                                     \
                   device float * y [[buffer(2)]],                                           \
                   constant mm_params & p [[buffer(3)]],                                     \
                   uint2 tg [[threadgroup_position_in_grid]],                                \
                   uint tid [[thread_index_in_threadgroup]],                                 \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                             \
    const uint r0 = tg.x * 64, t0 = tg.y * 32;                                               \
    MM_CORE(T, W, MM_XROW_D, MM_YROW_D, p.n_tok, WT)                                             \
}                                                                                            \
kernel void mmid_##T(device const uchar * W [[buffer(0)]],                                   \
                     device const float * x [[buffer(1)]],                                   \
                     device float * y [[buffer(2)]],                                         \
                     device const mm_entry * ent [[buffer(3)]],                              \
                     device const uint * ids [[buffer(4)]],                                  \
                     constant mm_params & p [[buffer(5)]],                                   \
                     uint3 tg [[threadgroup_position_in_grid]],                              \
                     uint tid [[thread_index_in_threadgroup]],                               \
                     uint sg [[simdgroup_index_in_threadgroup]]) {                           \
    const mm_entry e = ent[tg.z];                                                            \
    const uint r0 = tg.x * 64, t0 = tg.y * 32;                                               \
    if (t0 >= e.cnt) return;                                                                 \
    device const uchar * WE = W + e.w_off;                                                   \
    MM_CORE(T, WE, MM_XROW_I, MM_YROW_I, e.cnt, WT)                                              \
}                                                                                            \
kernel void mmidt_##T(device const uchar * W [[buffer(0)]],                                  \
                      device const float * x [[buffer(1)]],                                  \
                      device float * y [[buffer(2)]],                                        \
                      device const mm_entry * ent [[buffer(3)]],                             \
                      device const uint * ids [[buffer(4)]],                                 \
                      device const mm_tile * tiles [[buffer(5)]],                            \
                      constant mm_params & p [[buffer(6)]],                                  \
                      uint2 tg [[threadgroup_position_in_grid]],                             \
                      uint tid [[thread_index_in_threadgroup]],                              \
                      uint sg [[simdgroup_index_in_threadgroup]]) {                          \
    const mm_tile tl = tiles[tg.y];                                                          \
    const mm_entry e = ent[tl.ent_idx];                                                      \
    const uint r0 = tg.x * 64, t0 = tl.t0;                                                   \
    device const uchar * WE = W + e.w_off;                                                   \
    MM_CORE(T, WE, MM_XROW_I, MM_YROW_I, e.cnt, WT)                                          \
}

#define MM_KERNEL_X(T, CORE_D, CORE_I)                                                                         \
kernel void mm_##T(device const uchar * W [[buffer(0)]],                                     \
                   device const float * x [[buffer(1)]],                                     \
                   device float * y [[buffer(2)]],                                           \
                   constant mm_params & p [[buffer(3)]],                                     \
                   uint2 tg [[threadgroup_position_in_grid]],                                \
                   uint tid [[thread_index_in_threadgroup]],                                 \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                             \
    const uint r0 = tg.x * 64, t0 = tg.y * 32;                                               \
    CORE_D                                                                                   \
}                                                                                            \
kernel void mmid_##T(device const uchar * W [[buffer(0)]],                                   \
                     device const float * x [[buffer(1)]],                                   \
                     device float * y [[buffer(2)]],                                         \
                     device const mm_entry * ent [[buffer(3)]],                              \
                     device const uint * ids [[buffer(4)]],                                  \
                     constant mm_params & p [[buffer(5)]],                                   \
                     uint3 tg [[threadgroup_position_in_grid]],                              \
                     uint tid [[thread_index_in_threadgroup]],                               \
                     uint sg [[simdgroup_index_in_threadgroup]]) {                           \
    const mm_entry e = ent[tg.z];                                                            \
    const uint r0 = tg.x * 64, t0 = tg.y * 32;                                               \
    if (t0 >= e.cnt) return;                                                                 \
    device const uchar * WE = W + e.w_off;                                                   \
    CORE_I                                                                                   \
}                                                                                            \
kernel void mmidt_##T(device const uchar * W [[buffer(0)]],                                  \
                      device const float * x [[buffer(1)]],                                  \
                      device float * y [[buffer(2)]],                                        \
                      device const mm_entry * ent [[buffer(3)]],                             \
                      device const uint * ids [[buffer(4)]],                                 \
                      device const mm_tile * tiles [[buffer(5)]],                            \
                      constant mm_params & p [[buffer(6)]],                                  \
                      uint2 tg [[threadgroup_position_in_grid]],                             \
                      uint tid [[thread_index_in_threadgroup]],                              \
                      uint sg [[simdgroup_index_in_threadgroup]]) {                          \
    const mm_tile tl = tiles[tg.y];                                                          \
    const mm_entry e = ent[tl.ent_idx];                                                      \
    const uint r0 = tg.x * 64, t0 = tl.t0;                                                   \
    device const uchar * WE = W + e.w_off;                                                   \
    CORE_I                                                                                   \
}

#define MM_XROW_D(t) (x + (ulong) (t) * p.x_stride)
#define MM_YROW_D(t) (y + (ulong) (t) * p.y_stride)
#define MM_XROW_I(t) (x + (ulong) ids[e.p0 + (t)] * p.x_stride)
#define MM_YROW_I(t) (y + (ulong) (e.p0 + (t)) * p.y_stride)

// Fused gate + up + silu(gate)*up -> y: reads Xs once per k0 step and skips G/U global memory writes.
#define MM_GU_CORE(T, WG, WU, XROW, YROW, NT)                                                \
    threadgroup union {                                                                      \
        struct { half Wg[64 * MM_LDW], Wu[64 * MM_LDW]; float Xs[32 * MM_LDX]; } s;          \
        struct { float Cg[32 * 64], Cu[32 * 64]; } c;                                        \
    } shm;                                                                                   \
    const uint sr = sg % 2, st = sg / 2;                                                     \
    simdgroup_float8x8 accg[2][4], accu[2][4];                                               \
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) {                                \
        accg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                        \
        accu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                        \
    }                                                                                        \
    const uint wr = tid / 2, wh = tid & 1, r = r0 + wr;                                      \
    threadgroup half * wdg = shm.s.Wg + wr * MM_LDW + wh * 16;                               \
    threadgroup half * wdu = shm.s.Wu + wr * MM_LDW + wh * 16;                               \
    device const uchar * wgr = (WG) + (ulong) r * p.row_bytes;                               \
    device const uchar * wur = (WU) + (ulong) r * p.row_bytes;                               \
    for (uint k0 = 0; k0 < p.ne0; k0 += 32) {                                                \
        if (r < p.ne1) {                                                                     \
            deq16_##T(wgr, k0 / 32, wh, wdg);                                                \
            deq16_##T(wur, k0 / 32, wh, wdu);                                                \
        } else {                                                                             \
            for (int j = 0; j < 16; ++j) { wdg[j] = half(0); wdu[j] = half(0); }             \
        }                                                                                    \
        for (uint u = tid; u < 256; u += 128) {                                              \
            const uint tt = u / 8, off = (u % 8) * 4;                                        \
            threadgroup float4 * xd = (threadgroup float4 *) (shm.s.Xs + tt * MM_LDX + off); \
            if (t0 + tt < (NT)) *xd = *(device const float4 *) (XROW(t0 + tt) + k0 + off);   \
            else *xd = 0.0f;                                                                 \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        for (uint kk = 0; kk < 32; kk += 8) {                                                \
            simdgroup_float8x8 a[2];                                                         \
            simdgroup_matrix<half, 8, 8> bg[4], bu[4];                                       \
            for (int i = 0; i < 2; ++i) simdgroup_load(a[i], shm.s.Xs + (st * 16 + i * 8) * MM_LDX + kk, MM_LDX); \
            for (int j = 0; j < 4; ++j) {                                                    \
                simdgroup_load(bg[j], shm.s.Wg + (sr * 32 + j * 8) * MM_LDW + kk, MM_LDW, ulong2(0, 0), true); \
                simdgroup_load(bu[j], shm.s.Wu + (sr * 32 + j * 8) * MM_LDW + kk, MM_LDW, ulong2(0, 0), true); \
            }                                                                                \
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) {                        \
                simdgroup_multiply_accumulate(accg[i][j], a[i], bg[j], accg[i][j]);          \
                simdgroup_multiply_accumulate(accu[i][j], a[i], bu[j], accu[i][j]);          \
            }                                                                                \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    }                                                                                        \
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) {                                \
        simdgroup_store(accg[i][j], shm.c.Cg + (st * 16 + i * 8) * 64 + sr * 32 + j * 8, 64); \
        simdgroup_store(accu[i][j], shm.c.Cu + (st * 16 + i * 8) * 64 + sr * 32 + j * 8, 64); \
    }                                                                                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    for (uint i = tid; i < 32 * 64; i += 128) {                                              \
        const uint tt = i / 64, rr = i % 64;                                                 \
        if (t0 + tt < (NT) && r0 + rr < p.ne1) YROW(t0 + tt)[r0 + rr] = silu(shm.c.Cg[i]) * shm.c.Cu[i]; \
    }

// The same product in MM2_CORE's layout: a threadgroup does 32 rows of gate (rows 0-31 of the weight tile, the even
// simdgroups) and the same 32 rows of up (rows 32-63, the odd ones), so each simdgroup keeps 8 accumulators like a
// plain product instead of 16. Needs one threadgroup per MM_GU_ROWS rows. Q4M_OLD_GU=1 keeps MM_GU_CORE.
#define MM_GU2_CORE(T, WG, WU, XROW, YROW, NT)                                               \
    threadgroup union {                                                                      \
        struct { half sa[64 * 32]; float sb[32 * 32]; } s;                                   \
        float Cs[32 * 64];                                                                   \
    } shm;                                                                                   \
    simdgroup_float8x8 mc[8];                                                                \
    for (int i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);     \
    const uint lr0 = tid / 2, wh = tid % 2, r = r0 + lr0 % 32;                               \
    const uint lr1 = tid / 4, iy = 8 * (tid % 4);                                            \
    device const uchar * wrow = (lr0 < 32 ? (WG) : (WU)) + (ulong) min(r, p.ne1 - 1) * p.row_bytes;\
    const bool xin = t0 + lr1 < (NT);                                                        \
    device const float * xrow = xin ? XROW(t0 + lr1) : x;                                    \
    for (uint k0 = 0; k0 < p.ne0; k0 += 32) {                                                \
        half4 tw[4];                                                                         \
        deq16_##T(wrow, k0 / 32, wh, tw);                                                    \
        float4 xa = 0.0f, xb = 0.0f;                                                         \
        if (xin) { xa = *(device const float4 *) (xrow + k0 + iy); xb = *(device const float4 *) (xrow + k0 + iy + 4); }\
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        for (int i = 0; i < 16; ++i) {                                                       \
            const uint sx = 2 * wh + i / 8, sy = lr0 / 8, lx = lr0 % 8, ly = i % 8;          \
            shm.s.sa[64 * (8 * sx + sy) + 8 * ly + lx] = tw[i / 4][i % 4];                   \
        }                                                                                    \
        {                                                                                    \
            const uint sx = tid % 4, sy = lr1 / 8, ly = lr1 % 8;                             \
            threadgroup float4 * d4 = (threadgroup float4 *) (shm.s.sb + 64 * (4 * sx + sy) + 8 * ly);\
            d4[0] = xa; d4[1] = xb;                                                          \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        threadgroup const half * lsma = shm.s.sa + 4 * 64 * (sg % 2);                        \
        threadgroup const float * lsmb = shm.s.sb + 2 * 64 * (sg / 2);                       \
        for (int ik = 0; ik < 4; ++ik) {                                                     \
            simdgroup_half8x8 ma[4];                                                         \
            simdgroup_float8x8 mb[2];                                                        \
            for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + 64 * i, 8);             \
            for (int i = 0; i < 2; ++i) simdgroup_load(mb[i], lsmb + 64 * i, 8);             \
            for (int i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);\
            lsma += 8 * 64;                                                                  \
            lsmb += 4 * 64;                                                                  \
        }                                                                                    \
    }                                                                                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    for (int i = 0; i < 8; ++i)                                                              \
        simdgroup_store(mc[i], shm.Cs + (16 * (sg / 2) + 8 * (i / 4)) * 64 + 32 * (sg % 2) + 8 * (i % 4), 64);\
    threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
    for (uint i = tid; i < 32 * 32; i += 128) {                                              \
        const uint tt = i / 32, rr = i % 32;                                                 \
        if (t0 + tt < (NT) && r0 + rr < p.ne1) YROW(t0 + tt)[r0 + rr] = silu(shm.Cs[tt * 64 + rr]) * shm.Cs[tt * 64 + 32 + rr];\
    }

#ifndef GU_OLD
#define GU_OLD 0
#endif
#if GU_OLD
#define MM_GU_ROWS 64
#define MM_GU MM_GU_CORE
#else
#define MM_GU_ROWS 32
#define MM_GU MM_GU2_CORE
#endif

#define MM_GU_KERNEL(T)                                                                      \
kernel void mm_gu_##T(device const uchar * Wg [[buffer(0)]],                                 \
                      device const uchar * Wu [[buffer(1)]],                                 \
                      device const float * x [[buffer(2)]],                                  \
                      device float * y [[buffer(3)]],                                        \
                      constant mm_params & p [[buffer(4)]],                                  \
                      uint2 tg [[threadgroup_position_in_grid]],                             \
                      uint tid [[thread_index_in_threadgroup]],                              \
                      uint sg [[simdgroup_index_in_threadgroup]]) {                          \
    const uint r0 = tg.x * MM_GU_ROWS, t0 = tg.y * 32;                                       \
    MM_GU(T, Wg, Wu, MM_XROW_D, MM_YROW_D, p.n_tok)                                          \
}                                                                                            \
kernel void mmidt_gu_##T(device const uchar * W [[buffer(0)]],                               \
                         device const float * x [[buffer(1)]],                               \
                         device float * y [[buffer(2)]],                                     \
                         device const mm_entry * ent [[buffer(3)]],                          \
                         device const uint * ids [[buffer(4)]],                              \
                         device const mm_tile * tiles [[buffer(5)]],                         \
                         constant mm_params & p [[buffer(6)]],                               \
                         constant uint & ent_stride [[buffer(7)]],                           \
                         uint2 tg [[threadgroup_position_in_grid]],                          \
                         uint tid [[thread_index_in_threadgroup]],                           \
                         uint sg [[simdgroup_index_in_threadgroup]]) {                       \
    const mm_tile tl = tiles[tg.y];                                                          \
    const mm_entry e = ent[tl.ent_idx];                                                      \
    const mm_entry eu = ent[tl.ent_idx + ent_stride];                                        \
    const uint r0 = tg.x * MM_GU_ROWS, t0 = tl.t0;                                           \
    MM_GU(T, W + e.w_off, W + eu.w_off, MM_XROW_I, MM_YROW_I, e.cnt)                         \
}

MM_KERNEL(q8_0)
MM_KERNEL(iq4_nl)
MM_KERNEL(q4_K)
MM_KERNEL(q6_K)
MM_KERNEL(q5_K)
MM_KERNEL(iq3_xxs)
MM_KERNEL(iq3_s)
MM_KERNEL(iq2_xxs)
MM_KERNEL(iq2_xs)
MM_KERNEL(iq2_s)
MM_KERNEL(iq1_m)
MM_KERNEL(iq4_xs)
MM_KERNEL_W(f32, float)
MM_KERNEL_W(f16, float)
MM_KERNEL_W(bf16, float)
MM_GU_KERNEL(q8_0)
MM_GU_KERNEL(iq4_nl)
MM_GU_KERNEL(q4_K)
MM_GU_KERNEL(q6_K)
MM_GU_KERNEL(q5_K)
MM_GU_KERNEL(iq3_xxs)
MM_GU_KERNEL(iq3_s)
MM_GU_KERNEL(iq2_xxs)
MM_GU_KERNEL(iq2_xs)
MM_GU_KERNEL(iq2_s)
MM_GU_KERNEL(iq1_m)
MM_GU_KERNEL(iq4_xs)

// ---------------------------------------------------------------------------------------------
// Many-token versions. Activations are [T][per-token size]; the recurrent pieces step through the tokens in order.

struct bnorm_params { uint n, groups, x_stride, y_stride, w_stride, has_w, l2, xt, yt; float eps; };

// as rmsnorm_g, for groups vectors per token at x + t*xt + g*x_stride; grid (groups, T)
kernel void rmsnorm_b(device const float * x [[buffer(0)]], device const float * w [[buffer(1)]],
                      device float * y [[buffer(2)]], constant bnorm_params & p [[buffer(3)]],
                      uint2 gt [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint2 ntg2 [[threads_per_threadgroup]]) {
    const uint ntg = ntg2.x;
    threadgroup float sh[32];
    const uint g = gt.x, t = gt.y;
    device const float * xg = x + t * p.xt + g * p.x_stride;
    device float * yg = y + t * p.yt + g * p.y_stride;
    float ss = 0;
    for (uint i = tid; i < p.n; i += ntg) ss += xg[i] * xg[i];
    ss = tg_sum(ss, sh, tid, ntg);
    const float scale = p.l2 ? rsqrt(ss + p.eps) : rsqrt(ss / p.n + p.eps);
    for (uint i = tid; i < p.n; i += ntg) yg[i] = xg[i] * scale * (p.has_w ? w[g * p.w_stride + i] : 1.0f);
}

struct bhc_params { uint n, hc, n_lo, lo_stride, T; };

kernel void hc_act_b(device float * lo [[buffer(0)]], constant bhc_params & p [[buffer(1)]], uint2 it [[thread_position_in_grid]]) {
    const uint i = it.x, t = it.y;
    if (i >= p.n_lo + p.hc || t >= p.T) return;
    device float * l = lo + t * p.lo_stride;
    const float v = l[i] / float(p.hc);
    l[i] = i < p.n_lo ? silu(v) : v;
}

kernel void hc_collapse_b(device const float * xn [[buffer(0)]], device const float * gate [[buffer(1)]],
                          device float * mixed [[buffer(2)]], constant bhc_params & p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.T) return;
    const uint t = i / p.n, e = i % p.n, hcd = p.n * p.hc;
    float acc = 0;
    for (uint s = 0; s < p.hc; ++s) acc += xn[t * hcd + s * p.n + e] * sigm(gate[t * hcd + s * p.n + e]);
    mixed[i] = acc / float(p.hc);
}

kernel void hc_combine_b(device float * R [[buffer(0)]], device const float * out [[buffer(1)]],
                         device const float * lo [[buffer(2)]], constant bhc_params & p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    const uint hcd = p.n * p.hc;
    if (i >= hcd * p.T) return;
    const uint t = i / hcd, s = (i % hcd) / p.n, e = i % p.n;
    R[i] += out[t * p.n + e] * 2.0f * sigm(lo[t * p.lo_stride + p.n_lo + s]);
}

struct bgdn_conv_params { uint C, K, Hv, T, qkv_stride, ba_stride, snap_rows, snap_stride; };

// per channel, token by token: conv over [history | tokens], then the new tail becomes the history
kernel void gdn_conv_b(device const float * qkv [[buffer(0)]], device float * hist [[buffer(1)]],
                       device const float * w [[buffer(2)]], device float * out [[buffer(3)]],
                       device const float * ba [[buffer(4)]], device const float * dt [[buffer(5)]],
                       device const float * ssm_a [[buffer(6)]], device float * beta_g [[buffer(7)]],
                       device float * hsnap [[buffer(8)]],
                       constant bgdn_conv_params & p [[buffer(9)]], uint c [[thread_position_in_grid]]) {
    if (c < p.Hv) {
        for (uint t = 0; t < p.T; ++t) {
            device const float * b = ba + t * p.ba_stride;
            beta_g[t * 2 * p.Hv + c] = sigm(b[c]);
            const float a = b[p.Hv + c] + dt[c];
            beta_g[t * 2 * p.Hv + p.Hv + c] = (a > 20.0f ? a : (a < -15.0f ? exp(a) : log(1.0f + exp(a)))) * ssm_a[c];
        }
    }
    if (c >= p.C) return;
    device const float * wc = w + c * p.K;
    float h[8];
    for (uint k = 0; k + 1 < p.K; ++k) h[k] = hist[k * p.C + c];
    for (uint t = 0; t < p.T; ++t) {
        const float xin = qkv[t * p.qkv_stride + c];
        float acc = wc[p.K - 1] * xin;
        for (uint k = 0; k + 1 < p.K; ++k) acc += wc[k] * h[k];
        for (uint k = 0; k + 2 < p.K; ++k) h[k] = h[k + 1];
        h[p.K - 2] = xin;
        out[t * p.C + c] = silu(acc);
        // checking drafts: the history after each row but the last, so the state can go back to any row
        if (t < p.snap_rows) for (uint k = 0; k + 1 < p.K; ++k) hsnap[(ulong) t * p.snap_stride + k * p.C + c] = h[k];
    }
    for (uint k = 0; k + 1 < p.K; ++k) hist[k * p.C + c] = h[k];
}

struct bgdn_step_params { uint S, Hk, Hv, T, C, key_dim, o_stride; float scale; uint snap_rows, snap_stride; };

// The same for a state size of 128, with the state in registers: four lanes per state row (rows are independent:
// row j only feeds output j), 32 rows per threadgroup, four threadgroups per value head. The state is read once
// and written once per call instead of twice per token.
kernel void gdn_step_r(device const float * conv [[buffer(0)]], device const float * beta_g [[buffer(1)]],
                       device float * state [[buffer(2)]], device float * o [[buffer(3)]],
                       device float * snap [[buffer(4)]],
                       constant bgdn_step_params & p [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint S = 128, h = tg / 4, j = (tg % 4) * 32 + tid / 4, part = tid % 4, hk = h % p.Hk;
    device float4 * Mrow = (device float4 *) (state + ((ulong) h * S + j) * S + part * 32);
    float4 M[8];
    for (int i = 0; i < 8; ++i) M[i] = Mrow[i];
    for (uint t = 0; t < p.T; ++t) {
        device const float * ct = conv + (ulong) t * p.C;
        device const float4 * q4 = (device const float4 *) (ct + hk * S + part * 32);
        device const float4 * k4 = (device const float4 *) (ct + p.key_dim + hk * S + part * 32);
        const float beta = beta_g[t * 2 * p.Hv + h], decay = exp(beta_g[t * 2 * p.Hv + p.Hv + h]);
        float4 kr[8];
        float d = 0;
        for (int i = 0; i < 8; ++i) { kr[i] = k4[i]; M[i] *= decay; d += dot(M[i], kr[i]); }
        d += simd_shuffle_xor(d, 1);
        d += simd_shuffle_xor(d, 2);
        const float delta = (ct[2 * p.key_dim + h * S + j] - d) * beta;
        float acc = 0;
        for (int i = 0; i < 8; ++i) { M[i] += delta * kr[i]; acc += dot(M[i], q4[i]); }
        acc += simd_shuffle_xor(acc, 1);
        acc += simd_shuffle_xor(acc, 2);
        if (part == 0) o[(ulong) t * p.o_stride + h * S + j] = acc * p.scale;
        if (t < p.snap_rows) {
            device float4 * D = (device float4 *) (snap + (ulong) t * p.snap_stride + ((ulong) h * S + j) * S + part * 32);
            for (int i = 0; i < 8; ++i) D[i] = M[i];
        }
    }
    for (int i = 0; i < 8; ++i) Mrow[i] = M[i];
}

// one value head per threadgroup, tokens in order; q, k, v of token t are in conv[t]
kernel void gdn_step_b(device const float * conv [[buffer(0)]], device const float * beta_g [[buffer(1)]],
                       device float * state [[buffer(2)]], device float * o [[buffer(3)]],
                       device float * snap [[buffer(4)]],
                       constant bgdn_step_params & p [[buffer(5)]],
                       uint h [[threadgroup_position_in_grid]], uint j [[thread_position_in_threadgroup]]) {
    threadgroup float qs[256], ks[256];
    const uint S = p.S, hk = h % p.Hk;
    device float * M = state + ((ulong) h * S + min(j, S - 1)) * S;
    for (uint t = 0; t < p.T; ++t) {
        device const float * ct = conv + (ulong) t * p.C;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = j; i < S; i += 128) { qs[i] = ct[hk * S + i]; ks[i] = ct[p.key_dim + hk * S + i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j >= S) continue;
        const float beta = beta_g[t * 2 * p.Hv + h], decay = exp(beta_g[t * 2 * p.Hv + p.Hv + h]);
        float d = 0;
        for (uint i = 0; i < S; ++i) {
            const float m = M[i] * decay;
            M[i] = m;
            d += m * ks[i];
        }
        const float delta = (ct[2 * p.key_dim + h * S + j] - d) * beta;
        float acc = 0;
        for (uint i = 0; i < S; ++i) {
            const float m = M[i] + delta * ks[i];
            M[i] = m;
            acc += m * qs[i];
        }
        o[(ulong) t * p.o_stride + h * S + j] = acc * p.scale;
        if (t < p.snap_rows) {
            device float * D = snap + (ulong) t * p.snap_stride + ((ulong) h * S + j) * S;
            for (uint i = 0; i < S; ++i) D[i] = M[i];
        }
    }
}

struct bmul_params { uint n, T, y_stride, z_stride; };

kernel void mul_sigmoid_b(device float * y [[buffer(0)]], device const float * z [[buffer(1)]],
                          constant bmul_params & p [[buffer(2)]], uint2 it [[thread_position_in_grid]]) {
    if (it.x < p.n && it.y < p.T) y[it.y * p.y_stride + it.x] *= sigm(z[it.y * p.z_stride + it.x]);
}

struct battn_params { uint D, H, Hkv, rope_dim, pos0, T, n_ctx, blk, top_blocks, sel_stride, n_split, kv_q8; float base, eps, scale; };

// grid (H + Hkv, T): RMSNorm + RoPE of q heads (from [q | gate] pairs) and k heads; k and v go to the cache at pos0 + t
kernel void attn_prep_b(device const float * qg [[buffer(0)]], device const float * kin [[buffer(1)]],
                        device const float * vin [[buffer(2)]], device const float * q_norm [[buffer(3)]],
                        device const float * k_norm [[buffer(4)]], device float * q [[buffer(5)]],
                        device half * kc [[buffer(6)]], device half * vc [[buffer(7)]],
                        constant battn_params & p [[buffer(8)]],
                        uint2 gt [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                        uint2 ntg2 [[threads_per_threadgroup]]) {
    const uint ntg = ntg2.x;
    threadgroup float sh[32];
    threadgroup float buf[512];
    const uint g = gt.x, t = gt.y, pos = p.pos0 + t;
    const bool is_q = g < p.H;
    const uint h = is_q ? g : g - p.H;
    device const float * src = is_q ? qg + (ulong) t * 2 * p.H * p.D + h * 2 * p.D : kin + (ulong) t * p.Hkv * p.D + h * p.D;
    device const float * w = is_q ? q_norm : k_norm;

    const float xi = i < p.D ? src[i] : 0.0f;
    const float ss = tg_sum(xi * xi, sh, i, ntg);
    const float scale = rsqrt(ss / p.D + p.eps);
    if (i < p.D) buf[i] = xi * scale * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float r = i < p.D ? buf[i] : 0.0f;
    const uint half_d = p.rope_dim / 2;
    if (i < p.rope_dim) {
        const uint pi = i % half_d;
        const float theta = float(pos) * pow(p.base, -2.0f * float(pi) / float(p.rope_dim));
        const float c = cos(theta), s = sin(theta);
        const float x0 = buf[pi], x1 = buf[pi + half_d];
        r = i < half_d ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    if (i >= p.D) return;
    if (is_q) {
        q[(ulong) t * p.H * p.D + h * p.D + i] = r;
    } else if (p.kv_q8) {
        // q8_0 blocks of 32: {half d; uchar q[32]}, 34 bytes; block b = i >> 5, lane i & 31 (one simdgroup)
        const uint nb = p.D / 32, b = i >> 5, lane = i & 31;
        const ulong blk = ((ulong) pos * p.Hkv + h) * nb + b;
        const float vv = vin[(ulong) t * p.Hkv * p.D + h * p.D + i];
        const float ak = simd_max(fabs(r)), av = simd_max(fabs(vv));
        const float dk = ak > 0 ? (float) (half) (ak / 127.0f) : 0.0f;
        const float dv = av > 0 ? (float) (half) (av / 127.0f) : 0.0f;
        const int qk = (int) clamp(round(r * (ak > 0 ? 127.0f / ak : 0.0f)), -127.0f, 127.0f);
        const int qv = (int) clamp(round(vv * (av > 0 ? 127.0f / av : 0.0f)), -127.0f, 127.0f);
        device uchar * kb = (device uchar *) kc + blk * 34, * vb = (device uchar *) vc + blk * 34;
        if (lane == 0) { *(device half *) kb = (half) dk; *(device half *) vb = (half) dv; }
        kb[2 + lane] = (uchar) (qk & 255);
        vb[2 + lane] = (uchar) (qv & 255);
    } else {
        const ulong row = (ulong) pos * p.Hkv * p.D + h * p.D;
        kc[row + i] = half(r);
        vc[row + i] = (half) vin[(ulong) t * p.Hkv * p.D + h * p.D + i];
    }
}

// causal attention for the query heads of kv head hk at token t: one simdgroup per query head (H / Hkv = 8), and
// the cells' K and V pass through threadgroup memory once for all of them. Below top_blocks complete blocks it reads
// every cell [0, pos]; above, the cells of the token's selected blocks (sel, cnt from idx_select_b) and its tail.
#define ATT_TILE 16
// Attention for many tokens with the 8x8 matrix units, for head size 256 and 8 query heads per KV head: 4 simdgroups
// (128 threads) per (KV head, token), splitting D=256 into 64-dim slices; its 8 query heads are the 8 rows of
// each matrix. Cells go ATT_BM_BC at a time: K and V share a half buffer in threadgroup memory, online softmax
// runs across the 4 simdgroups' partial scores, and O is rescaled in threadgroup memory. Same math as attn_b.
#define ATT_BM_BC 8
#define ATT_BM_LDK 264   // 256 + 8 halves
#define ATT_BM_LDO 260   // 256 + 4 floats
kernel void attn_bm(device const float * q [[buffer(0)]], device const float * qg [[buffer(1)]],
                    device const half * kc [[buffer(2)]], device const half * vc [[buffer(3)]],
                    device float * o [[buffer(4)]], device const uint * sel [[buffer(5)]],
                    device const uint * cnt [[buffer(6)]], device float * part [[buffer(7)]],
                    constant battn_params & p [[buffer(8)]],
                    uint3 kt2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half KVs[ATT_BM_BC * ATT_BM_LDK];
    threadgroup float Os[8 * ATT_BM_LDO], Ss[4 * 8 * ATT_BM_BC], Corr[8];
    threadgroup uint cells[ATT_BM_BC];
    const uint hk = kt2.x, t = kt2.y, D = 256, row = p.Hkv * D;
    const uint pos = p.pos0 + t, nv = p.blk ? (pos + 1) / p.blk : 0;
    const bool sparse = p.blk > 0 && nv > p.top_blocks;
    const uint n_blk = sparse ? cnt[t] : 0, n_tail = sparse ? (pos + 1) % p.blk : 0;
    const uint n_cells = sparse ? n_blk * p.blk + n_tail : pos + 1;
    device const uint * st = sel + (ulong) t * p.sel_stride;

    simdgroup_float8x8 Q[8];
    device const float * qb = q + (ulong) t * p.H * D + hk * 8 * D + sg * 64;
    for (int k = 0; k < 8; ++k) simdgroup_load(Q[k], qb + 8 * k, D);
    float m = -INFINITY, l = 0;   // tid < 8: row (query head) tid
    // split z of n_split takes an equal share of the cells (whole tiles); its partial result goes to part for attn_merge
    const uint share = (n_cells + p.n_split * ATT_BM_BC - 1) / (p.n_split * ATT_BM_BC) * ATT_BM_BC;
    const uint c_lo = min(n_cells, kt2.z * share), c_hi = min(n_cells, c_lo + share);

    for (uint j0 = c_lo; j0 < c_hi; j0 += ATT_BM_BC) {
        const uint nt = min((uint) ATT_BM_BC, c_hi - j0);
        if (tid < ATT_BM_BC) {
            const uint j = j0 + min(tid, nt - 1);
            uint c = j;
            if (sparse) c = j < n_blk * p.blk ? st[j / p.blk] * p.blk + j % p.blk : pos - (j - n_blk * p.blk);
            cells[tid] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.kv_q8) {
            const uint nb = D / 32;
            for (uint i = tid; i < ATT_BM_BC * nb; i += 128) {
                const uint r = i / nb, b = i % nb;
                const ulong blk = ((ulong) cells[r] * p.Hkv + hk) * nb + b;
                const device uchar * bp = (device const uchar *) kc + blk * 34;
                const float d = float(*((const device half *) bp));
                threadgroup half * dst = KVs + r * ATT_BM_LDK + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] = (half) (float (int (bp[2 + j]) - (bp[2 + j] >= 128 ? 256 : 0)) * d);
            }
        } else {
            for (uint i = tid; i < ATT_BM_BC * 64; i += 128) {
                const uint r = i / 64, c4 = i % 64;
                const ulong src = (ulong) cells[r] * row + hk * D;
                ((threadgroup half4 *) (KVs + r * ATT_BM_LDK))[c4] = ((device const half4 *) (kc + src))[c4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = 0; c < ATT_BM_BC / 8; ++c) {
            simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int k = 0; k < 8; ++k) {
                simdgroup_matrix<half, 8, 8> Kt;
                simdgroup_load(Kt, KVs + (c * 8) * ATT_BM_LDK + sg * 64 + 8 * k, ATT_BM_LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S, Q[k], Kt, S);
            }
            simdgroup_store(S, Ss + sg * 8 * ATT_BM_BC + c * 8, ATT_BM_BC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8) {
            float sv[ATT_BM_BC], mx = -INFINITY;
            for (uint c = 0; c < ATT_BM_BC; ++c) {
                float s = 0;
                if (c < nt) {
                    for (uint qg_sg = 0; qg_sg < 4; ++qg_sg) s += Ss[(qg_sg * 8 + tid) * ATT_BM_BC + c];
                    s *= p.scale;
                } else {
                    s = -INFINITY;
                }
                sv[c] = s;
                mx = max(mx, s);
            }
            const float mn = max(m, mx), corr = exp(m - mn);
            float sum = 0;
            for (uint c = 0; c < ATT_BM_BC; ++c) {
                const float e = exp(sv[c] - mn);
                Ss[tid * ATT_BM_BC + c] = e;
                sum += e;
            }
            l = l * corr + sum;
            m = mn;
            Corr[tid] = corr;
        }
        if (p.kv_q8) {
            const uint nb = D / 32;
            for (uint i = tid; i < ATT_BM_BC * nb; i += 128) {
                const uint r = i / nb, b = i % nb;
                const ulong blk = ((ulong) cells[r] * p.Hkv + hk) * nb + b;
                const device uchar * bp = (device const uchar *) vc + blk * 34;
                const float d = float(*((const device half *) bp));
                threadgroup half * dst = KVs + r * ATT_BM_LDK + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] = (half) (float (int (bp[2 + j]) - (bp[2 + j] >= 128 ? 256 : 0)) * d);
            }
        } else {
            for (uint i = tid; i < ATT_BM_BC * 64; i += 128) {
                const uint r = i / 64, c4 = i % 64;
                const ulong src = (ulong) cells[r] * row + hk * D;
                ((threadgroup half4 *) (KVs + r * ATT_BM_LDK))[c4] = ((device const half4 *) (vc + src))[c4];
            }
        }
        if (j0 > c_lo) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 8 * 64; i += 128) {
                const uint r = i / 64, c4 = i % 64;
                ((threadgroup float4 *) (Os + r * ATT_BM_LDO))[c4] *= Corr[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 P[ATT_BM_BC / 8];
        for (int c = 0; c < ATT_BM_BC / 8; ++c) simdgroup_load(P[c], Ss + c * 8, ATT_BM_BC);
        for (int k = 0; k < 8; ++k) {
            simdgroup_float8x8 O = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (j0 > c_lo) simdgroup_load(O, Os + sg * 64 + 8 * k, ATT_BM_LDO);
            for (int c = 0; c < ATT_BM_BC / 8; ++c) {
                simdgroup_matrix<half, 8, 8> Vb;
                simdgroup_load(Vb, KVs + (c * 8) * ATT_BM_LDK + sg * 64 + 8 * k, ATT_BM_LDK);
                simdgroup_multiply_accumulate(O, P[c], Vb, O);
            }
            simdgroup_store(O, Os + sg * 64 + 8 * k, ATT_BM_LDO);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.n_split > 1) {   // same partial layout as attn_b: running max, sum, unnormalized output; l = 0 if no cells
        for (uint i = tid; i < 8 * (256 + 2); i += 128) {
            const uint r = i / 258, d = i % 258, h = hk * 8 + r;
            device float * pr = part + ((ulong) (t * p.H + h) * p.n_split + kt2.z) * (D + 2);
            if (d >= 2) pr[d] = c_hi > c_lo ? Os[r * ATT_BM_LDO + d - 2] : 0.0f;
        }
        if (tid < 8) {
            device float * pr = part + ((ulong) (t * p.H + hk * 8 + tid) * p.n_split + kt2.z) * (D + 2);
            pr[0] = m; pr[1] = l;
        }
        return;
    }
    if (tid < 8) Corr[tid] = 1.0f / l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 8 * 256; i += 128) {
        const uint r = i / 256, d = i % 256, h = hk * 8 + r;
        const float gate = qg[(ulong) t * 2 * p.H * D + h * 2 * D + D + d];
        o[(ulong) t * p.H * D + h * D + d] = Os[r * ATT_BM_LDO + d] * Corr[r] * sigm(gate);
    }
}

kernel void attn_b(device const float * q [[buffer(0)]], device const float * qg [[buffer(1)]],
                   device const half * kc [[buffer(2)]], device const half * vc [[buffer(3)]],
                   device float * o [[buffer(4)]], device const uint * sel [[buffer(5)]],
                   device const uint * cnt [[buffer(6)]], device float * part [[buffer(7)]],
                   constant battn_params & p [[buffer(8)]],
                   uint3 kt2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half Ks[ATT_TILE * 256], Vs[ATT_TILE * 256];
    threadgroup uint cells[ATT_TILE];
    const uint hk = kt2.x, t = kt2.y, D = p.D, G = p.H / p.Hkv, h = hk * G + sg, row = p.Hkv * D;
    const uint pos = p.pos0 + t, nv = p.blk ? (pos + 1) / p.blk : 0, per = D / 32;
    const bool sparse = p.blk > 0 && nv > p.top_blocks;
    const uint n_blk = sparse ? cnt[t] : 0, n_tail = sparse ? (pos + 1) % p.blk : 0;
    const uint n_cells = sparse ? n_blk * p.blk + n_tail : pos + 1;
    device const uint * st = sel + (ulong) t * p.sel_stride;
    const bool active = sg < G;

    float qv[8], acc[8];
    device const float * qh = q + (ulong) t * p.H * D + h * D + lane * per;
    for (uint j = 0; j < per; ++j) { qv[j] = active ? qh[j] * p.scale : 0.0f; acc[j] = 0; }
    float m = -INFINITY, l = 0;
    // split z of n_split takes an equal share of the cells (whole tiles)
    const uint share = (n_cells + p.n_split * ATT_TILE - 1) / (p.n_split * ATT_TILE) * ATT_TILE;
    const uint c_lo = kt2.z * share, c_hi = min(n_cells, c_lo + share);
    for (uint j0 = c_lo; j0 < c_hi; j0 += ATT_TILE) {
        const uint nt = min((uint) ATT_TILE, c_hi - j0);
        if (tid < nt) {
            const uint j = j0 + tid;
            uint c = j;
            if (sparse) c = j < n_blk * p.blk ? st[j / p.blk] * p.blk + j % p.blk : pos - (j - n_blk * p.blk);
            cells[tid] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 256 threads copy nt rows of D halves for K and V, 4 halves at a time (or the q8_0 blocks)
        if (p.kv_q8) {
            const uint nb = D / 32;
            for (uint i = tid; i < nt * nb; i += 256) {
                const uint r = i / nb, b = i % nb;
                const ulong blk = ((ulong) cells[r] * p.Hkv + hk) * nb + b;
                const device uchar * kb = (device const uchar *) kc + blk * 34, * vb = (device const uchar *) vc + blk * 34;
                const float dk = float(*((const device half *) kb)), dv = float(*((const device half *) vb));
                threadgroup half * kd = Ks + r * D + b * 32, * vd = Vs + r * D + b * 32;
                for (int j = 0; j < 32; ++j) {
                    kd[j] = (half) (float (int (kb[2 + j]) - (kb[2 + j] >= 128 ? 256 : 0)) * dk);
                    vd[j] = (half) (float (int (vb[2 + j]) - (vb[2 + j] >= 128 ? 256 : 0)) * dv);
                }
            }
        } else {
            for (uint i = tid; i < nt * D / 4; i += 256) {
                const uint r = i / (D / 4), c4 = i % (D / 4);
                const ulong src = (ulong) cells[r] * row + hk * D;
                ((threadgroup half4 *) Ks)[r * (D / 4) + c4] = ((device const half4 *) (kc + src))[c4];
                ((threadgroup half4 *) Vs)[r * (D / 4) + c4] = ((device const half4 *) (vc + src))[c4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint r = 0; r < nt; ++r) {
                threadgroup const half * kr = Ks + r * D + lane * per;
                float d = 0;
                for (uint i = 0; i < per; ++i) d += qv[i] * float(kr[i]);
                d = simd_sum(d);
                const float mn = max(m, d), corr = exp(m - mn), e = exp(d - mn);
                threadgroup const half * vr = Vs + r * D + lane * per;
                for (uint i = 0; i < per; ++i) acc[i] = acc[i] * corr + e * float(vr[i]);
                l = l * corr + e;
                m = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    if (p.n_split > 1) {
        // partial result: running max, sum and unnormalized output, merged by attn_merge
        device float * pr = part + ((ulong) (t * p.H + h) * p.n_split + kt2.z) * (D + 2);
        if (lane == 0) { pr[0] = m; pr[1] = l; }
        for (uint j = 0; j < per; ++j) pr[2 + lane * per + j] = acc[j];
        return;
    }
    device const float * gate = qg + (ulong) t * 2 * p.H * D + h * 2 * D + D + lane * per;
    device float * oh = o + (ulong) t * p.H * D + h * D + lane * per;
    for (uint j = 0; j < per; ++j) oh[j] = acc[j] / l * sigm(gate[j]);
}

// grid (H, T), 32 threads: combines the n_split partial results of each head
kernel void attn_merge(device const float * part [[buffer(0)]], device const float * qg [[buffer(1)]],
                       device float * o [[buffer(2)]], constant battn_params & p [[buffer(3)]],
                       uint2 ht [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint h = ht.x, t = ht.y, D = p.D, per = D / 32;
    device const float * pr = part + (ulong) (t * p.H + h) * p.n_split * (D + 2);
    float mx = -INFINITY;
    for (uint z = 0; z < p.n_split; ++z) if (pr[z * (D + 2) + 1] > 0) mx = max(mx, pr[z * (D + 2)]);
    float lt = 0, out[8];
    for (uint j = 0; j < per; ++j) out[j] = 0;
    for (uint z = 0; z < p.n_split; ++z) {
        device const float * q = pr + z * (D + 2);
        if (q[1] == 0) continue;
        const float f = exp(q[0] - mx);
        lt += q[1] * f;
        for (uint j = 0; j < per; ++j) out[j] += q[2 + lane * per + j] * f;
    }
    device const float * gate = qg + (ulong) t * 2 * p.H * D + h * 2 * D + D + lane * per;
    device float * oh = o + (ulong) t * p.H * D + h * D + lane * per;
    for (uint j = 0; j < per; ++j) oh[j] = out[j] / lt * sigm(gate[j]);
}

// ---- sparse attention indexer (QSA)
struct idx_params { uint H, Dq, rope_dim, pos0, T, blk, top_blocks, nb_stride, sel_stride, raw_q8; float base, eps, scale; };

static inline float rope_at(threadgroup const float * buf, uint i, uint rope_dim, float pos, float base) {
    const uint half_d = rope_dim / 2, pi = i % half_d;
    const float theta = pos * pow(base, -2.0f * float(pi) / float(rope_dim));
    const float c = cos(theta), s = sin(theta);
    const float x0 = buf[pi], x1 = buf[pi + half_d];
    return i < half_d ? x0 * c - x1 * s : x0 * s + x1 * c;
}

// grid (H + 1, T), Dq threads: query heads get RMSNorm + RoPE; the last group stores the raw key at its cell
kernel void idx_prep_b(device const float * qp [[buffer(0)]], device const float * kp [[buffer(1)]],
                       device const float * qn [[buffer(2)]], device float * qo [[buffer(3)]],
                       device half * raw [[buffer(4)]], constant idx_params & p [[buffer(5)]],
                       uint2 gt [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                       uint2 ntg2 [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float buf[256];
    const uint g = gt.x, t = gt.y, pos = p.pos0 + t;
    if (g == p.H) {
        if (!p.raw_q8) {
            if (i < p.Dq) raw[(ulong) pos * p.Dq + i] = half(kp[(ulong) t * p.Dq + i]);
            return;
        }
        // q8_0 blocks of 32: {half d; uchar q[32]}, 34 bytes; block b = i >> 5, lane i & 31 (one simdgroup)
        const uint nb = p.Dq / 32, b = i >> 5, lane = i & 31;
        const float x = i < p.Dq ? kp[(ulong) t * p.Dq + i] : 0.0f;
        const float am = simd_max(fabs(x));
        const int qv = (int) clamp(round(x * (am > 0 ? 127.0f / am : 0.0f)), -127.0f, 127.0f);
        device uchar * rb = (device uchar *) raw + ((ulong) pos * nb + b) * 34;
        if (lane == 0) *(device half *) rb = (half) (am > 0 ? (float) (half) (am / 127.0f) : 0.0f);
        rb[2 + lane] = (uchar) (qv & 255);
        return;
    }
    device const float * src = qp + (ulong) t * p.H * p.Dq + g * p.Dq;
    const float x = i < p.Dq ? src[i] : 0.0f;
    const float ss = tg_sum(x * x, sh, i, ntg2.x);
    if (i < p.Dq) buf[i] = x * rsqrt(ss / p.Dq + p.eps) * qn[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.Dq) return;
    const float r = i < p.rope_dim ? rope_at(buf, i, p.rope_dim, float(pos), p.base) : buf[i];
    qo[(ulong) t * p.H * p.Dq + g * p.Dq + i] = r;
}

// grid (T), Dq threads: a token that completes block b makes its pooled key: mean of the block's raw keys,
// RMSNorm, RoPE at the block's first cell
kernel void idx_pool_b(device const half * raw [[buffer(0)]], device const float * kn [[buffer(1)]],
                       device float * pooled [[buffer(2)]], constant idx_params & p [[buffer(3)]],
                       uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                       uint ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float buf[256];
    const uint pos = p.pos0 + t;
    if ((pos + 1) % p.blk != 0) return;
    const uint b = pos / p.blk;
    float x = 0;
    if (i < p.Dq) {
        const uint nb = p.Dq / 32;
        for (uint k = 0; k < p.blk; ++k) {
            if (p.raw_q8) {
                const device uchar * rb = (device const uchar *) raw + ((ulong) (b * p.blk + k) * nb + (i >> 5)) * 34;
                const int q = (int) rb[2 + (i & 31)];
                x += float(*(device const half *) rb) * float(q >= 128 ? q - 256 : q);
            } else {
                x += float(raw[(ulong) (b * p.blk + k) * p.Dq + i]);
            }
        }
        x /= float(p.blk);
    }
    const float ss = tg_sum(x * x, sh, i, ntg);
    if (i < p.Dq) buf[i] = x * rsqrt(ss / p.Dq + p.eps) * kn[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.Dq) return;
    pooled[(ulong) b * p.Dq + i] = i < p.rope_dim ? rope_at(buf, i, p.rope_dim, float(b * p.blk), p.base) : buf[i];
}

// block scores: score[t][b] = scale * sum_h relu(q[t][h] . pooled[b]) for the blocks visible to t, -inf after.
// grid (blocks / 32, rows / 32) where rows are (token, head) pairs; 4 simdgroups of 8 rows x 32 blocks
kernel void idx_score_b(device const float * q [[buffer(0)]], device const float * pooled [[buffer(1)]],
                        device float * score [[buffer(2)]], constant idx_params & p [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Cs[32 * 32];
    const uint b0 = tg.x * 32, r0 = tg.y * 32;
    simdgroup_float8x8 acc[4];
    for (int j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const float * qa = q + (ulong) (r0 + sg * 8) * p.Dq;
    for (uint k = 0; k < p.Dq; k += 8) {
        simdgroup_float8x8 a;
        simdgroup_load(a, qa + k, p.Dq);
        for (int j = 0; j < 4; ++j) {
            simdgroup_float8x8 bm;
            simdgroup_load(bm, pooled + (ulong) (b0 + j * 8) * p.Dq + k, p.Dq, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[j], a, bm, acc[j]);
        }
    }
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[j], Cs + sg * 8 * 32 + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tpt = 32 / p.H;              // tokens per tile
    for (uint o = tid; o < tpt * 32; o += 128) {
        const uint tt = o / 32, bb = o % 32, t = r0 / p.H + tt, b = b0 + bb;
        if (t >= p.T) continue;
        const uint nv = (p.pos0 + t + 1) / p.blk;
        float sc = 0;
        for (uint h = 0; h < p.H; ++h) sc += max(Cs[(tt * p.H + h) * 32 + bb], 0.0f);
        score[(ulong) t * p.nb_stride + b] = b < nv ? sc * p.scale : -INFINITY;
    }
}

// the top_blocks best visible blocks of token t, in block order (ties go to the earlier block).
// radix select on the score bits (scores are >= 0, so their bits order like the values), then an ordered compaction
kernel void idx_select_b(device const float * score [[buffer(0)]], device uint * sel [[buffer(1)]],
                         device uint * cnt [[buffer(2)]], constant idx_params & p [[buffer(3)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint state[3];               // prefix, mask, still needed
    threadgroup uint n_gt[256], n_eq[256];
    const uint pos = p.pos0 + t, nv = (pos + 1) / p.blk, K = p.top_blocks;
    if (nv <= K) { if (tid == 0) cnt[t] = nv; return; }
    device const uint * key = (device const uint *) (score + (ulong) t * p.nb_stride);
    if (tid == 0) { state[0] = 0; state[1] = 0; state[2] = K; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = state[0], mask = state[1];
        for (uint b = tid; b < nv; b += 256) {
            const uint k = key[b];
            if ((k & mask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 255], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint need = state[2], above = 0;
            int d = 255;
            for (; d > 0; --d) {
                const uint c = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (above + c >= need) break;
                above += c;
            }
            state[0] = prefix | (uint(d) << shift);
            state[1] = mask | (255u << shift);
            state[2] = need - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = state[0], take_eq = state[2];
    // each thread owns a contiguous range of blocks; prefix sums give every thread its write positions
    const uint per = (nv + 255) / 256, lo = min(tid * per, nv), hi = min(lo + per, nv);
    uint g = 0, e = 0;
    for (uint b = lo; b < hi; ++b) { const uint k = key[b]; g += k > thr; e += k == thr; }
    n_gt[tid] = g; n_eq[tid] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint sg = 0, se = 0;
        for (uint i = 0; i < 256; ++i) {
            const uint a = n_gt[i], c = n_eq[i];
            n_gt[i] = sg; n_eq[i] = se;
            sg += a; se += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // equal keys are taken in block order up to take_eq; output in block order: a block's slot is the
    // number of chosen blocks before it
    uint eq_before = n_eq[tid], gt_before = n_gt[tid];
    device uint * out = sel + (ulong) t * p.sel_stride;
    for (uint b = lo; b < hi; ++b) {
        const uint k = key[b];
        const bool chosen = k > thr || (k == thr && eq_before < take_eq);
        if (chosen) out[gt_before + min(eq_before, take_eq)] = b;
        gt_before += k > thr;
        eq_before += k == thr;
    }
    if (tid == 0) cnt[t] = K;
}

struct bmoe_params { uint n, n_used, T; };

// out[t][e] = sum_k w[t][k] * D[pair[t][k]][e] + sigmoid(shl[t]) * Ds[t][e]
kernel void moe_combine_b(device const float * Dp [[buffer(0)]], device const float * Ds [[buffer(1)]],
                          device const float * w [[buffer(2)]], device const uint * pair [[buffer(3)]],
                          device const float * shl [[buffer(4)]], device float * out [[buffer(5)]],
                          constant bmoe_params & p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.T) return;
    const uint t = i / p.n, e = i % p.n;
    float acc = 0;
    for (uint k = 0; k < p.n_used; ++k) acc += w[t * p.n_used + k] * Dp[(ulong) pair[t * p.n_used + k] * p.n + e];
    out[i] = acc + sigm(shl[t]) * Ds[(ulong) t * p.n + e];
}

// engram gate per (stream, token)
kernel void ple_gate_b(device const float * key [[buffer(0)]], device const float * query [[buffer(1)]],
                       device float * gate [[buffer(2)]], constant bhc_params & p [[buffer(3)]],
                       uint2 st [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint2 ntg2 [[threads_per_threadgroup]]) {
    const uint ntg = ntg2.x;
    threadgroup float sh[32];
    const uint s = st.x, t = st.y, hcd = p.n * p.hc;
    float d = 0;
    for (uint e = tid; e < p.n; e += ntg) d += key[t * hcd + s * p.n + e] * query[t * hcd + s * p.n + e];
    d = tg_sum(d, sh, tid, ntg) / sqrt(float(p.n));
    const float mag = sqrt(max(abs(d), 1e-6f));
    if (tid == 0) gate[t * p.hc + s] = sigm(d > 0 ? mag : (d < 0 ? -mag : 0.0f));
}

struct bple_params { uint n, hc, K, NG, T; float eps; uint snap_rows, snap_stride; };

// engram output, token by token per stream (the conv history runs through the tokens in order)
kernel void ple_apply_b(device const float * value [[buffer(0)]], device const float * gate [[buffer(1)]],
                        device const float * w_norm [[buffer(2)]], device const half * conv_w [[buffer(3)]],
                        device float * hist [[buffer(4)]], device float * R [[buffer(5)]],
                        device float * hsnap [[buffer(6)]],
                        constant bple_params & p [[buffer(7)]],
                        uint s [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                        uint ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const uint hcd = p.n * p.hc, n_hist = (p.K - 1) * p.NG;
    for (uint t = 0; t < p.T; ++t) {
        const float gs = gate[t * p.hc + s];
        device const float * val = value + (ulong) t * p.n;
        float ss = 0;
        for (uint e = tid; e < p.n; e += ntg) { const float v = val[e] * gs; ss += v * v; }
        ss = tg_sum(ss, sh, tid, ntg);
        const float scale = rsqrt(ss / p.n + p.eps);
        for (uint e = tid; e < p.n; e += ntg) {
            const uint c = s * p.n + e;
            const float gated = val[e] * gs;
            const float normed = gated * scale * w_norm[c];
            device const half * wc = conv_w + c * p.K;
            float acc = float(wc[p.K - 1]) * normed;
            for (uint k = 0; k + 1 < p.K; ++k) acc += float(wc[k]) * hist[(n_hist - (p.K - 1 - k) * p.NG) * hcd + c];
            for (uint i = 0; i + 1 < n_hist; ++i) hist[i * hcd + c] = hist[(i + 1) * hcd + c];
            hist[(n_hist - 1) * hcd + c] = normed;
            R[(ulong) t * hcd + c] += gated + silu(acc);
            if (t < p.snap_rows) for (uint i = 0; i < n_hist; ++i) hsnap[(ulong) t * p.snap_stride + i * hcd + c] = hist[i * hcd + c];
        }
    }
}

// The same in three passes, every token and channel at once (the norm does not look at the history, and the conv
// reads only earlier tokens of its own channel):
// 1. ple_scale_b, grid (hc, T): the rms scale of token t in stream s
kernel void ple_scale_b(device const float * value [[buffer(0)]], device const float * gate [[buffer(1)]],
                        device float * scale [[buffer(2)]], constant bple_params & p [[buffer(3)]],
                        uint2 st [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint2 ntg2 [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const uint ntg = ntg2.x;
    const uint s = st.x, t = st.y;
    const float gs = gate[t * p.hc + s];
    device const float * val = value + (ulong) t * p.n;
    float ss = 0;
    for (uint e = tid; e < p.n; e += ntg) { const float v = val[e] * gs; ss += v * v; }
    ss = tg_sum(ss, sh, tid, ntg);
    if (tid == 0) scale[t * p.hc + s] = rsqrt(ss / p.n + p.eps);
}

// the normed value of channel c (stream s, element e) at token t; t < 0 is the history, whose last row is t = -1
static inline float ple_normed(int t, uint s, uint e, uint c, uint hcd, int n_hist, device const float * value,
                               device const float * gate, device const float * scale, device const float * w_norm,
                               device const float * hist, constant bple_params & p) {
    if (t < 0) return hist[(ulong) (n_hist + t) * hcd + c];
    return value[(ulong) t * p.n + e] * gate[t * p.hc + s] * scale[t * p.hc + s] * w_norm[c];
}

// 2. ple_conv_b, one thread per (channel, token): adds the engram output to R
kernel void ple_conv_b(device const float * value [[buffer(0)]], device const float * gate [[buffer(1)]],
                       device const float * scale [[buffer(2)]], device const float * w_norm [[buffer(3)]],
                       device const half * conv_w [[buffer(4)]], device const float * hist [[buffer(5)]],
                       device float * R [[buffer(6)]], constant bple_params & p [[buffer(7)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                       uint2 ntg2 [[threads_per_threadgroup]]) {
    const uint hcd = p.n * p.hc, c = tg.x * ntg2.x + i, t = tg.y;
    if (c >= hcd) return;
    const uint s = c / p.n, e = c % p.n;
    const int n_hist = (p.K - 1) * p.NG;
    device const half * wc = conv_w + c * p.K;
    float acc = float(wc[p.K - 1]) * ple_normed(t, s, e, c, hcd, n_hist, value, gate, scale, w_norm, hist, p);
    for (uint k = 0; k + 1 < p.K; ++k)
        acc += float(wc[k]) * ple_normed(int(t) - int((p.K - 1 - k) * p.NG), s, e, c, hcd, n_hist, value, gate, scale, w_norm, hist, p);
    R[(ulong) t * hcd + c] += value[(ulong) t * p.n + e] * gate[t * p.hc + s] + silu(acc);
}

// 3. ple_hist_b, one thread per channel: the history after each row a rollback may return to, then after the last
kernel void ple_hist_b(device const float * value [[buffer(0)]], device const float * gate [[buffer(1)]],
                       device const float * scale [[buffer(2)]], device const float * w_norm [[buffer(3)]],
                       device float * hist [[buffer(4)]], device float * hsnap [[buffer(5)]],
                       constant bple_params & p [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    const uint hcd = p.n * p.hc;
    if (c >= hcd) return;
    const uint s = c / p.n, e = c % p.n;
    const int n_hist = (p.K - 1) * p.NG;
    for (uint t = 0; t < p.snap_rows; ++t) for (int i = 0; i < n_hist; ++i)
        hsnap[(ulong) t * p.snap_stride + i * hcd + c] =
            ple_normed(int(t) + 1 - n_hist + i, s, e, c, hcd, n_hist, value, gate, scale, w_norm, hist, p);
    // rows move towards 0, so going up never reads a row already written
    for (int i = 0; i < n_hist; ++i)
        hist[i * hcd + c] = ple_normed(int(p.T) - n_hist + i, s, e, c, hcd, n_hist, value, gate, scale, w_norm, hist, p);
}

// MTP input: for every token t and hc stream s, [e_t ; h_t,s] (2n values), from e [T][n] and h [T][hc][n]
struct mtp_cat_params { uint n, hc, T; };
kernel void mtp_concat(device const float * e [[buffer(0)]], device const float * h [[buffer(1)]],
                       device float * out [[buffer(2)]], constant mtp_cat_params & p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    const uint n2 = 2 * p.n;
    if (i >= p.T * p.hc * n2) return;
    const uint j = i % n2, ts = i / n2, s = ts % p.hc, t = ts / p.hc;
    out[i] = j < p.n ? e[t * p.n + j] : h[(t * p.hc + s) * p.n + (j - p.n)];
}

// ---------------------------------------------------------------------------------------------
// Products for a few tokens (NT <= 8), as in checking draft tokens: laid out like the matvec kernels (every lane
// works, rows share a simdgroup when short), but each 32-value chunk of a weight row is dequantized once into
// registers and multiplied by every token's x.
#define MVN_MAX 8

// one token's dot with 32 inputs in registers, for the types without their own (dequantize, then multiply)
#define DOTR_GENERIC(T)                                                                      \
static inline float dotr_##T(device const uchar * row, uint c, thread const float4 * x4) {   \
    float w[32];                                                                             \
    deq_##T(row, c, w);                                                                      \
    float4 a = 0.0f;                                                                         \
    for (int j = 0; j < 8; ++j) a += float4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]) * x4[j]; \
    return a.x + a.y + a.z + a.w;                                                            \
}
DOTR_GENERIC(q8_0)
DOTR_GENERIC(iq4_nl)
DOTR_GENERIC(q4_K)
DOTR_GENERIC(iq4_xs)
DOTR_GENERIC(f32)
DOTR_GENERIC(f16)
DOTR_GENERIC(bf16)

// MVNR_ROWS rows per row slot: each lane decodes its chunk of every row once (as half), then reads each token's
// 32 inputs once for all of them. Reading the inputs again per row and per token was the limit before.
#define MVNR_ROWS 2   // rows per row slot of the few-token kernels
#define MVNR_W half4   // decoded weights kept as
#define MVN_BODY(T, WB, XROW, YROW, NT)                                                      \
    const uint n_chunks = p.ne0 / 32;                                                        \
    const uint lpr = n_chunks >= 32 ? 32 : n_chunks;                                         \
    const uint r0 = ((tg * MV_ROWS_PER_TG + sg) * (32 / lpr) + lane / lpr) * MVNR_ROWS;      \
    const uint sub = lane % lpr;                                                             \
    float s[MVNR_ROWS][MVN_MAX];                                                             \
    for (int k = 0; k < MVNR_ROWS; ++k) for (int t = 0; t < MVN_MAX; ++t) s[k][t] = 0.0f;    \
    for (uint c = sub; c < n_chunks; c += lpr) {                                             \
        MVNR_W w[MVNR_ROWS][8];                                                               \
        for (uint k = 0; k < MVNR_ROWS; ++k) {                                               \
            float wf[32];                                                                    \
            if (r0 + k < p.ne1) deq_##T((WB) + (ulong) (r0 + k) * p.row_bytes, c, wf);       \
            else for (int j = 0; j < 32; ++j) wf[j] = 0.0f;                                  \
            for (int j = 0; j < 8; ++j) w[k][j] = MVNR_W(wf[4 * j], wf[4 * j + 1], wf[4 * j + 2], wf[4 * j + 3]); \
        }                                                                                    \
        for (uint t = 0; t < (NT); ++t) {                                                    \
            device const packed_float4 * xx = (device const packed_float4 *) (XROW(t) + 32 * c); \
            float4 xr[8];                                                                    \
            for (int j = 0; j < 8; ++j) xr[j] = float4(xx[j]);                               \
            for (uint k = 0; k < MVNR_ROWS; ++k) {                                           \
                float4 d = 0.0f;                                                             \
                for (int j = 0; j < 8; ++j) d += float4(w[k][j]) * xr[j];                    \
                s[k][t] += d.x + d.y + d.z + d.w;                                            \
            }                                                                                \
        }                                                                                    \
    }                                                                                        \
    for (uint k = 0; k < MVNR_ROWS; ++k)                                                     \
        for (uint t = 0; t < (NT); ++t) {                                                    \
            float v = s[k][t];                                                               \
            for (uint o = lpr / 2; o > 0; o /= 2) v += simd_shuffle_xor(v, o);               \
            if (sub == 0 && r0 + k < p.ne1) YROW(t)[r0 + k] = v;                             \
        }

#define MVN_KERNEL(T)                                                                        \
kernel void mvn_##T(device const uchar * W [[buffer(0)]],                                    \
                    device const float * x [[buffer(1)]],                                    \
                    device float * y [[buffer(2)]],                                          \
                    constant mm_params & p [[buffer(3)]],                                    \
                    uint tg [[threadgroup_position_in_grid]],                                \
                    uint sg [[simdgroup_index_in_threadgroup]],                              \
                    uint lane [[thread_index_in_simdgroup]]) {                               \
    MVN_BODY(T, W, MM_XROW_D, MM_YROW_D, p.n_tok)                                            \
}                                                                                            \
kernel void mvnid_##T(device const uchar * W [[buffer(0)]],                                  \
                      device const float * x [[buffer(1)]],                                  \
                      device float * y [[buffer(2)]],                                        \
                      device const mm_entry * ent [[buffer(3)]],                             \
                      device const uint * ids [[buffer(4)]],                                 \
                      constant mm_params & p [[buffer(5)]],                                  \
                      uint3 tg3 [[threadgroup_position_in_grid]],                            \
                      uint sg [[simdgroup_index_in_threadgroup]],                            \
                      uint lane [[thread_index_in_simdgroup]]) {                             \
    const uint tg = tg3.x;                                                                   \
    const mm_entry e = ent[tg3.z];                                                           \
    if (e.cnt == 0) return;   /* an unused entry of a pass queued before routing */          \
    device const uchar * WE = W + e.w_off;                                                   \
    /* one token (most experts when checking drafts): the one-token kernel's body */         \
    if (e.cnt == 1) { MVR_BODY_R(T, WE, MM_XROW_I(0), MM_YROW_I(0), MVNR_ROWS) return; }                  \
    MVN_BODY(T, WE, MM_XROW_I, MM_YROW_I, e.cnt)                                             \
}

MVN_KERNEL(q8_0)
MVN_KERNEL(iq4_nl)
MVN_KERNEL(q4_K)
MVN_KERNEL(q6_K)
MVN_KERNEL(q5_K)
MVN_KERNEL(iq3_xxs)
MVN_KERNEL(iq3_s)
MVN_KERNEL(iq2_xxs)
MVN_KERNEL(iq2_xs)
MVN_KERNEL(iq2_s)
MVN_KERNEL(iq1_m)
MVN_KERNEL(iq4_xs)
MVN_KERNEL(f32)
MVN_KERNEL(f16)
MVN_KERNEL(bf16)

// memory read speed test: each thread sums a strided set of float4s
kernel void bw_read(device const float4 * x [[buffer(0)]], device float * y [[buffer(1)]], constant uint & n4 [[buffer(2)]],
                    uint i [[thread_position_in_grid]], uint nt [[threads_per_grid]]) {
    float4 s = 0;
    for (uint j = i; j < n4; j += nt) s += x[j];
    if (s.x == 12345.0f) y[0] = s.y;
}

// GPU <-> CPU handshake through shared memory (experiment): set a flag, or spin until a flag reaches a value
kernel void flag_set(device atomic_uint * f [[buffer(0)]], constant uint & v [[buffer(1)]]) {
    atomic_store_explicit(f, v, memory_order_relaxed);
}
kernel void flag_wait(device atomic_uint * f [[buffer(0)]], constant uint & v [[buffer(1)]]) {
    while (atomic_load_explicit(f, memory_order_relaxed) < v) {}
}
// reads data[0..n) written by the CPU after the handshake; out[i] = sum, to catch stale caches
kernel void flag_read(device const uint * data [[buffer(0)]], device uint * out [[buffer(1)]], constant uint & i [[buffer(2)]],
                      uint t [[thread_position_in_grid]]) {
    if (t == 0) { uint s = 0; for (uint k = 0; k < 1024; ++k) s += data[k]; out[i] = s; }
}

// ---------------------------------------------------------------------------------------------
// DFlash2 block draft (dflash.c): the grouped dynamic causal conv, per-head norm + rotation, and attention over the
// draft's context ring plus the block's own rows.

// y[t][c] (= or +=) sum over taps o <= t of (base[side][o][c] + dyn[t][side][o][c / gs]) * x[t - o][c]
struct df_conv_p { uint n, T, K, G, gs, side, P, accum; };

kernel void df_conv(device const float * x [[buffer(0)]], device const float * dyn [[buffer(1)]],
                    device const float * base [[buffer(2)]], device float * y [[buffer(3)]],
                    constant df_conv_p & p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.T) return;
    const uint t = i / p.n, c = i % p.n;
    float acc = 0;
    for (uint o = 0; o < p.K && o <= t; ++o) {
        const uint ko = p.side * p.K + o;
        acc += (base[ko * p.n + c] + dyn[t * p.P + ko * p.G + c / p.gs]) * x[(t - o) * p.n + c];
    }
    if (p.accum) y[i] += acc; else y[i] = acc;
}

// rms norm of each head (weight w[D]) then NEOX rotation at position pos0 + t; grid (heads, T), D / 2 threads
struct df_qk_p { uint D, nh, stride, pos0; float eps, theta; };

kernel void df_qk(device float * x [[buffer(0)]], device const float * w [[buffer(1)]],
                  constant df_qk_p & p [[buffer(2)]], uint2 gt [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]], uint2 ntg2 [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const uint half_d = p.D / 2;
    device float * xh = x + gt.y * p.stride + gt.x * p.D;
    float a = xh[tid], b = xh[tid + half_d];
    const float ss = tg_sum(a * a + b * b, sh, tid, ntg2.x);
    const float r = rsqrt(ss / float(p.D) + p.eps);
    a *= r * w[tid];
    b *= r * w[tid + half_d];
    const float th = float(p.pos0 + gt.y) * pow(p.theta, -2.0f * float(tid) / float(p.D));
    const float c = cos(th), s = sin(th);
    xh[tid] = a * c - b * s;
    xh[tid + half_d] = a * s + b * c;
}

// one (head, row) per threadgroup: the context cells the window still sees (cpos[c] in [pos - win + 1 + t, pos)),
// then block rows 0..t; keys and values f32, rows ks floats apart
struct df_attn_p { uint D, H, Hkv, qs, ks, cells, win, pos; float scale; };
#define DF_ATTN_MAX 2080

kernel void df_attn(device const float * q [[buffer(0)]], device const float * kc [[buffer(1)]],
                    device const float * vc [[buffer(2)]], device const float * kb [[buffer(3)]],
                    device const float * vb [[buffer(4)]], device const int * cpos [[buffer(5)]],
                    device float * out [[buffer(6)]], constant df_attn_p & p [[buffer(7)]],
                    uint2 gt [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint2 ntg2 [[threads_per_threadgroup]]) {
    threadgroup float sc[DF_ATTN_MAX];
    threadgroup float qv[256];
    threadgroup float sh[32];
    const uint ntg = ntg2.x, h = gt.x, t = gt.y, kh = h / (p.H / p.Hkv), nk = p.cells + t + 1;
    const int qp = int(p.pos + t);
    for (uint i = tid; i < p.D; i += ntg) qv[i] = q[t * p.qs + h * p.D + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint k = tid; k < nk; k += ntg) {
        device const float * kr;
        if (k < p.cells) {
            const int cp = cpos[k];
            if (cp < 0 || cp >= int(p.pos) || qp - cp >= int(p.win)) { sc[k] = -INFINITY; continue; }
            kr = kc + k * p.ks + kh * p.D;
        } else {
            kr = kb + (k - p.cells) * p.ks + kh * p.D;
        }
        float s = 0;
        for (uint i = 0; i < p.D; ++i) s += qv[i] * kr[i];
        s *= p.scale;
        sc[k] = s;
        mx = max(mx, s);
    }
    mx = tg_max(mx, sh, tid, ntg);
    float sum = 0;
    for (uint k = tid; k < nk; k += ntg) { const float e = exp(sc[k] - mx); sc[k] = e; sum += e; }
    sum = tg_sum(sum, sh, tid, ntg);   // its barriers also order the writes to sc before the reads below
    for (uint d = tid; d < p.D; d += ntg) {
        float acc = 0;
        for (uint k = 0; k < p.cells; ++k) acc += sc[k] * vc[k * p.ks + kh * p.D + d];
        for (uint j = 0; j <= t; ++j) acc += sc[p.cells + j] * vb[j * p.ks + kh * p.D + d];
        out[t * p.qs + h * p.D + d] = acc / sum;
    }
}

// The same attention on the 8x8 matrix units, for D = 128 and a block of U = 8 rows: one threadgroup (4 simdgroups,
// each 32 of the 128 dims) per (head, split); the block's 8 rows are the 8 rows of each matrix, so every key and
// value cell is read once for all of them. Splits take equal runs of the cells + block rows; df_attn_merge combines
// them. Same cells, masks and online softmax as df_attn.
struct df_attnm_p { uint D, H, Hkv, qs, ks, cells, win, pos, U, n_split; float scale; };
#define DFA_LD 132
kernel void df_attn_m(device const float * q [[buffer(0)]], device const float * kc [[buffer(1)]],
                      device const float * vc [[buffer(2)]], device const float * kb [[buffer(3)]],
                      device const float * vb [[buffer(4)]], device const int * cpos [[buffer(5)]],
                      device float * out [[buffer(6)]], device float * part [[buffer(7)]],
                      constant df_attnm_p & p [[buffer(8)]],
                      uint2 gz [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float KV[8 * DFA_LD], Os[8 * DFA_LD], Ss[4 * 64], Ps[64], Corr[8];
    const uint h = gz.x, z = gz.y, kh = h / (p.H / p.Hkv), D = 128, nk = p.cells + p.U;
    simdgroup_float8x8 Q[4];
    for (int k = 0; k < 4; ++k) simdgroup_load(Q[k], q + h * D + sg * 32 + 8 * k, p.qs);
    float m = -INFINITY, l = 0;   // tid < 8: row tid
    const uint share = (nk + p.n_split * 8 - 1) / (p.n_split * 8) * 8;
    const uint c_lo = min(nk, z * share), c_hi = min(nk, c_lo + share);
    for (uint j0 = c_lo; j0 < c_hi; j0 += 8) {
        const uint nt = min(8u, c_hi - j0);
        for (uint i = tid; i < 8 * 32; i += 128) {
            const uint r = i / 32, c4 = i % 32, k = j0 + r;
            float4 v = 0.0f;
            if (r < nt) v = ((device const float4 *) (k < p.cells ? kc + k * p.ks + kh * D : kb + (k - p.cells) * p.ks + kh * D))[c4];
            ((threadgroup float4 *) (KV + r * DFA_LD))[c4] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k = 0; k < 4; ++k) {
            simdgroup_float8x8 Kt;
            simdgroup_load(Kt, KV + sg * 32 + 8 * k, DFA_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S, Q[k], Kt, S);
        }
        simdgroup_store(S, Ss + sg * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8) {
            const uint t = tid;
            const int qp = int(p.pos + t);
            float sv[8], mx = -INFINITY;
            for (uint c = 0; c < 8; ++c) {
                const uint k = j0 + c;
                float s = -INFINITY;
                if (c < nt) {
                    bool ok;
                    if (k < p.cells) { const int cp = cpos[k]; ok = cp >= 0 && cp < int(p.pos) && qp - cp < int(p.win); }
                    else ok = k - p.cells <= t;
                    if (ok) s = (Ss[t * 8 + c] + Ss[64 + t * 8 + c] + Ss[128 + t * 8 + c] + Ss[192 + t * 8 + c]) * p.scale;
                }
                sv[c] = s;
                mx = max(mx, s);
            }
            const float mn = max(m, mx), corr = m == -INFINITY ? 0.0f : exp(m - mn);
            float sum = 0;
            for (uint c = 0; c < 8; ++c) { const float e = sv[c] == -INFINITY ? 0.0f : exp(sv[c] - mn); Ps[t * 8 + c] = e; sum += e; }
            l = l * corr + sum;
            m = mn;
            Corr[t] = corr;
        }
        for (uint i = tid; i < 8 * 32; i += 128) {
            const uint r = i / 32, c4 = i % 32, k = j0 + r;
            float4 v = 0.0f;
            if (r < nt) v = ((device const float4 *) (k < p.cells ? vc + k * p.ks + kh * D : vb + (k - p.cells) * p.ks + kh * D))[c4];
            ((threadgroup float4 *) (KV + r * DFA_LD))[c4] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j0 > c_lo)
            for (uint i = tid; i < 8 * 32; i += 128) ((threadgroup float4 *) (Os + (i / 32) * DFA_LD))[i % 32] *= Corr[i / 32];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 P;
        simdgroup_load(P, Ps, 8);
        for (int k = 0; k < 4; ++k) {
            simdgroup_float8x8 O = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), Vb;
            if (j0 > c_lo) simdgroup_load(O, Os + sg * 32 + 8 * k, DFA_LD);
            simdgroup_load(Vb, KV + sg * 32 + 8 * k, DFA_LD);
            simdgroup_multiply_accumulate(O, P, Vb, O);
            simdgroup_store(O, Os + sg * 32 + 8 * k, DFA_LD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 8) Corr[tid] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 8 * (D + 2); i += 128) {
        const uint t = i / (D + 2), d = i % (D + 2);
        if (t >= p.U) continue;
        if (p.n_split > 1) {
            device float * pr = part + ((ulong) (t * p.H + h) * p.n_split + z) * (D + 2);
            if (d >= 2) pr[d] = c_hi > c_lo ? Os[t * DFA_LD + d - 2] : 0.0f;
        } else if (d >= 2) {
            out[t * p.qs + h * D + d - 2] = Corr[t] > 0 ? Os[t * DFA_LD + d - 2] / Corr[t] : 0.0f;
        }
    }
    if (p.n_split > 1 && tid < p.U) {
        device float * pr = part + ((ulong) (tid * p.H + h) * p.n_split + z) * (D + 2);
        pr[0] = m; pr[1] = l;
    }
}

// grid (H, U), 32 threads: combines df_attn_m's splits
kernel void df_attn_merge(device const float * part [[buffer(0)]], device float * out [[buffer(1)]],
                          constant df_attnm_p & p [[buffer(2)]],
                          uint2 ht [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint h = ht.x, t = ht.y, D = p.D, per = D / 32;
    device const float * pr = part + (ulong) (t * p.H + h) * p.n_split * (D + 2);
    float mx = -INFINITY;
    for (uint z = 0; z < p.n_split; ++z) if (pr[z * (D + 2) + 1] > 0) mx = max(mx, pr[z * (D + 2)]);
    float lt = 0, acc[8];
    for (uint j = 0; j < per; ++j) acc[j] = 0;
    for (uint z = 0; z < p.n_split; ++z) {
        device const float * r = pr + z * (D + 2);
        if (r[1] == 0) continue;
        const float f = exp(r[0] - mx);
        lt += r[1] * f;
        for (uint j = 0; j < per; ++j) acc[j] += r[2 + lane * per + j] * f;
    }
    for (uint j = 0; j < per; ++j) out[t * p.qs + h * D + lane * per + j] = lt > 0 ? acc[j] / lt : 0.0f;
}

// rows of n floats: y[r * ys + c] = x[r * xs + c]
struct df_copy_p { uint n, rows, xs, ys; };

kernel void df_copy2d(device const float * x [[buffer(0)]], device float * y [[buffer(1)]],
                      constant df_copy_p & p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.rows) return;
    const uint r = i / p.n, c = i % p.n;
    y[r * p.ys + c] = x[r * p.xs + c];
}

// the context ring: row r of k and v (ks floats) goes to cell (pos0 + r) % cells
struct df_store_p { uint ks, rows, cells, pos0; };

kernel void df_store(device const float * k [[buffer(0)]], device const float * v [[buffer(1)]],
                     device float * kc [[buffer(2)]], device float * vc [[buffer(3)]],
                     constant df_store_p & p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.ks * p.rows) return;
    const uint r = i / p.ks, c = i % p.ks, cell = (p.pos0 + r) % p.cells;
    kc[cell * p.ks + c] = k[i];
    vc[cell * p.ks + c] = v[i];
}

// ---------------------------------------------------------------------------------------------
// Products for a few tokens (NT <= 8) on the matrix units: 32 weight rows per threadgroup of 4 simdgroups, each
// simdgroup making 8 rows x 8 tokens. Per step of 128 values of k, the threadgroup stages the tokens' inputs (zero
// past NT) and each simdgroup decodes its 8 rows' 128 values once (lanes 4j..4j+3: row j, one chunk of 32 each)
// into threadgroup memory as half; then 16 8x8 multiplies accumulate in f32. The weights are read once for every
// token, where the mvn kernels above multiply each decoded weight by each token in turn. ne0 % 128 == 0.
#ifndef MVM_K
#define MVM_K 128     // values of k per step
#endif
#ifndef MVM_R
#define MVM_R 8       // weight rows per simdgroup (8 or 16)
#endif
#ifndef MVM_PADW
#define MVM_PADW 0
#endif
#define MVM_LDW (MVM_K + MVM_PADW)
#define MVM_LDX (MVM_K + 4)
#define MVM_BODY(T, WB, XROW, YROW, NT)                                                      \
    threadgroup half Ws[4][MVM_R * MVM_LDW];                                                 \
    threadgroup float Xs[8 * MVM_LDX];                                                       \
    threadgroup float Cs[4][8 * MVM_R];                                                      \
    const uint r0 = (tg * 4 + sg) * MVM_R;                                                   \
    simdgroup_float8x8 acc[MVM_R / 8];                                                       \
    for (int j = 0; j < MVM_R / 8; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    for (uint k0 = 0; k0 < p.ne0; k0 += MVM_K) {                                             \
        for (uint u = tid; u < 8 * MVM_K / 4; u += 128) {                                    \
            const uint tt = u / (MVM_K / 4), off = (u % (MVM_K / 4)) * 4;                    \
            threadgroup float4 * xd = (threadgroup float4 *) (Xs + tt * MVM_LDX + off);      \
            if (tt < (NT)) *xd = *(device const float4 *) (XROW(tt) + k0 + off);             \
            else *xd = 0.0f;                                                                 \
        }                                                                                    \
        for (uint u = lane; u < MVM_R * (MVM_K / 32); u += 32) {                             \
            const uint wr = u / (MVM_K / 32), wq = u % (MVM_K / 32), r = r0 + wr;            \
            threadgroup half * wd = Ws[sg] + wr * MVM_LDW + wq * 32;                         \
            if (r < p.ne1) deq_##T((WB) + (ulong) r * p.row_bytes, k0 / 32 + wq, wd);        \
            else for (int j = 0; j < 32; ++j) wd[j] = half(0);                               \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        for (uint kk = 0; kk < MVM_K; kk += 8) {                                             \
            simdgroup_float8x8 a;                                                            \
            simdgroup_load(a, Xs + kk, MVM_LDX);                                             \
            for (int j = 0; j < MVM_R / 8; ++j) {                                            \
                simdgroup_half8x8 b;                                                         \
                simdgroup_load(b, Ws[sg] + j * 8 * MVM_LDW + kk, MVM_LDW, ulong2(0, 0), true); \
                simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);                         \
            }                                                                                \
        }                                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    }                                                                                        \
    for (int j = 0; j < MVM_R / 8; ++j) simdgroup_store(acc[j], Cs[sg] + j * 8, MVM_R);     \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                           \
    for (uint i = lane; i < 8 * MVM_R; i += 32) {                                            \
        const uint tt = i / MVM_R, rr = i % MVM_R;                                           \
        if (tt < (NT) && r0 + rr < p.ne1) YROW(tt)[r0 + rr] = Cs[sg][i];                     \
    }

#define MVM_KERNEL(T)                                                                        \
kernel void mvm_##T(device const uchar * W [[buffer(0)]],                                    \
                    device const float * x [[buffer(1)]],                                    \
                    device float * y [[buffer(2)]],                                          \
                    constant mm_params & p [[buffer(3)]],                                    \
                    uint tg [[threadgroup_position_in_grid]],                                \
                    uint tid [[thread_index_in_threadgroup]],                                \
                    uint sg [[simdgroup_index_in_threadgroup]],                              \
                    uint lane [[thread_index_in_simdgroup]]) {                               \
    MVM_BODY(T, W, MM_XROW_D, MM_YROW_D, p.n_tok)                                            \
}

MVM_KERNEL(q8_0)
MVM_KERNEL(iq4_nl)
MVM_KERNEL(q4_K)
MVM_KERNEL(q6_K)
MVM_KERNEL(q5_K)
MVM_KERNEL(iq3_xxs)
MVM_KERNEL(iq3_s)
MVM_KERNEL(iq2_xxs)
MVM_KERNEL(iq2_xs)
MVM_KERNEL(iq2_s)
MVM_KERNEL(iq1_m)
MVM_KERNEL(iq4_xs)
MVM_KERNEL(f32)
MVM_KERNEL(f16)
MVM_KERNEL(bf16)

// ---------------------------------------------------------------------------------------------
// Top k of rows of logits (the DFlash2 selector's candidates): each threadgroup sorts a chunk of 1024 (value, id)
// pairs in threadgroup memory, largest value first and the smaller id first on ties (the order the CPU's insertion
// walk gives), and keeps its first k. Run again on the kept pairs until one chunk is left. Grid (chunks, rows),
// 512 threads; ids_in = 0: the ids are the positions in the row.
struct topk_p { uint n, k, in_stride, out_stride, ids_in; };
#define TOPK_CH 1024
kernel void topk_pass(device const float * vin [[buffer(0)]], device const int * iin [[buffer(1)]],
                      device float * vout [[buffer(2)]], device int * iout [[buffer(3)]],
                      constant topk_p & p [[buffer(4)]],
                      uint2 cr [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[TOPK_CH];
    threadgroup int id[TOPK_CH];
    const uint c = cr.x, r = cr.y;
    for (uint i = tid; i < TOPK_CH; i += 512) {
        const uint j = c * TOPK_CH + i;
        if (j < p.n) {
            v[i] = vin[(ulong) r * p.in_stride + j];
            id[i] = p.ids_in ? iin[(ulong) r * p.in_stride + j] : int(j);
        } else {
            v[i] = -INFINITY;
            id[i] = INT_MAX;
        }
    }
    for (uint size = 2; size <= TOPK_CH; size <<= 1) {
        for (uint stride = size / 2; stride > 0; stride >>= 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint lo = 2 * stride * (tid / stride) + tid % stride, hi = lo + stride;
            const float a = v[lo], b = v[hi];
            const int ia = id[lo], ib = id[hi];
            const bool a_first = a > b || (a == b && ia < ib), down = (lo & size) == 0;
            if (a_first != down) { v[lo] = b; v[hi] = a; id[lo] = ib; id[hi] = ia; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.k; i += 512) {
        vout[(ulong) r * p.out_stride + c * p.k + i] = v[i];
        iout[(ulong) r * p.out_stride + c * p.k + i] = id[i];
    }
}
