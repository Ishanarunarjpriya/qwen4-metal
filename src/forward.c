// Reference forward pass on the CPU, one token at a time, all math in f32.
// It defines what the Metal version must compute; speed is secondary.

#include "model.h"
#include "quant.h"
#include "gguf.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define MAX_ROW 16384

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float siluf(float x) { return x / (1.0f + expf(-x)); }
static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static float dot(const float * a, const float * b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Debug only (Q4M_EMULATE_Q8=1): round the input the way ggml's CPU dot products do, so a comparison
// with llama.cpp isolates real differences from activation rounding.
static int g_emulate = -1;

static void emulate_ggml_input(uint32_t wtype, const float * x, float * xq, int64_t n) {
    if (wtype == GT_F32) {
        memcpy(xq, x, n * sizeof(float));
    } else if (wtype == GT_F16) {
        for (int64_t i = 0; i < n; ++i) xq[i] = (float) (__fp16) x[i];
    } else if (wtype == GT_BF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint32_t u;
            memcpy(&u, &x[i], 4);
            u = (u + (0x7fff + ((u >> 16) & 1))) & 0xffff0000u;   // round to nearest even
            memcpy(&xq[i], &u, 4);
        }
    } else if (wtype == GT_Q8_0) {
        for (int64_t b = 0; b < n; b += 32) {
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[b + j]));
            const float d = (float) (__fp16) (amax / 127.0f);
            const float id = amax ? 127.0f / amax : 0.0f;
            for (int j = 0; j < 32; ++j) xq[b + j] = roundf(x[b + j] * id) * d;
        }
    } else {
        // q8_K: 256 values, scale from the value of largest magnitude, kept in f32
        for (int64_t b = 0; b < n; b += 256) {
            float amax = 0, mx = 0;
            for (int j = 0; j < 256; ++j) if (fabsf(x[b + j]) > amax) { amax = fabsf(x[b + j]); mx = x[b + j]; }
            if (amax == 0) { memset(xq + b, 0, 256 * sizeof(float)); continue; }
            const float iscale = -127.0f / mx;
            for (int j = 0; j < 256; ++j) {
                float l = roundf(iscale * x[b + j]);
                xq[b + j] = fminf(127.0f, l) / iscale;
            }
        }
    }
}

// Q4M_KVQ8=1: the reference rounds the attention cache like the GPU does (q8_0 blocks of 32), so the two
// agree again. Off by default: the cache stays f32 here and the GPU's f16 path is what the checks compare.
static int g_kvq8 = -1;
static void kv_q8_round(float * x, int n) {
    for (int b = 0; b < n; b += 32) {
        float amax = 0;
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[b + j]));
        const float d = amax > 0 ? (float) (__fp16) (amax / 127.0f) : 0.0f;
        const float id = amax > 0 ? 127.0f / amax : 0.0f;
        for (int j = 0; j < 32; ++j) {
            float q = roundf(x[b + j] * id);
            q = fmaxf(-127.0f, fminf(127.0f, q));
            x[b + j] = (float) (__fp16) (q * d);   // the GPU's tiles hold halves
        }
    }
}

// y[r] = row r of matrix e of w . x, for rows [0, w->ne1)
static void matvec(const wmat * w, int e, const float * x, float * y) {
    if (g_emulate < 0) g_emulate = getenv("Q4M_EMULATE_Q8") != NULL;
    float xq_buf[g_emulate ? w->ne0 : 1];
    if (g_emulate) {
        emulate_ggml_input(w->type, x, xq_buf, w->ne0);
        x = xq_buf;
    }
    const int64_t n_rows = w->ne1;
    const uint8_t * base = w->data + (uint64_t) e * n_rows * w->row_bytes;
    const int64_t chunk = 64;
    const int64_t n_chunks = (n_rows + chunk - 1) / chunk;
    dispatch_apply((size_t) n_chunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
        float row[MAX_ROW];
        const int64_t r1 = (int64_t) c * chunk + chunk < n_rows ? (int64_t) c * chunk + chunk : n_rows;
        for (int64_t r = (int64_t) c * chunk; r < r1; ++r) {
            dequant_row(w->type, base + r * w->row_bytes, row, w->ne0);
            y[r] = dot(row, x, (int) w->ne0);
        }
    });
}

static void rmsnorm(float * y, const float * x, const float * w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

// RMS over each of the hc streams of n values, times the [hc*n] gamma
static void grouped_norm(float * y, const float * x, const float * w, int hc, int n, float eps) {
    for (int s = 0; s < hc; ++s) rmsnorm(y + s * n, x + s * n, w + s * n, n, eps);
}

#define CAP(name, il, x, n) do { if (cap) cap(cap_ud, name, il, x, n); } while (0)

// hyper-connection mixer: collapses the hc streams of R into one n_embd vector; inject gets hc scatter logits
static void hc_mix(const model * m, const float * R, const float * w_norm, const wmat * w_down, const wmat * w_up,
                   float * mixed, float * inject) {
    const hparams * hp = &m->hp;
    const int hc = hp->hc, n = hp->n_embd, lr = hp->hc_lr;
    float xn[hc * n], lo[w_down->ne1], gate[hc * n];

    grouped_norm(xn, R, w_norm, hc, n, hp->eps);
    matvec(w_down, 0, xn, lo);
    for (int i = 0; i < w_down->ne1; ++i) lo[i] *= 1.0f / hc;
    if (inject) memcpy(inject, lo + lr, hc * sizeof(float));
    for (int i = 0; i < lr; ++i) lo[i] = siluf(lo[i]);
    matvec(w_up, 0, lo, gate);

    for (int e = 0; e < n; ++e) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) acc += xn[s * n + e] * sigmoidf(gate[s * n + e]);
        mixed[e] = acc / hc;
    }
}

static void hc_combine(const model * m, float * R, const float * out, const float * inject) {
    const int hc = m->hp.hc, n = m->hp.n_embd;
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f * sigmoidf(inject[s]);
        for (int e = 0; e < n; ++e) R[s * n + e] += out[e] * w;
    }
}

static void gdn(const model * m, seq_state * st, int il, const float * x, float * y, capture_fn cap, void * cap_ud) {
    const hparams * hp = &m->hp;
    const layer_w * L = &m->layers[il];
    const int S = hp->d_state, Hk = hp->n_k_heads, Hv = hp->n_v_heads;
    const int C = hp->conv_dim, K = hp->d_conv;

    float qkvz[C + hp->value_dim], ba[2 * Hv];
    matvec(&L->qkv_gate, 0, x, qkvz);
    matvec(&L->beta_alpha, 0, x, ba);
    const float * z = qkvz + C;
    CAP("linear_attn_qkv_mixed", il, qkvz, C);
    CAP("z", il, z, hp->value_dim);

    float beta[Hv], g[Hv];
    for (int h = 0; h < Hv; ++h) {
        beta[h] = sigmoidf(ba[h]);
        g[h] = softplusf(ba[Hv + h] + L->dt_bias[h]) * L->ssm_a[h];
    }
    CAP("beta_sigmoid", il, beta, Hv);
    CAP("gate", il, g, Hv);

    // causal conv over the last K inputs; the history holds K-1 of them, oldest first
    float * hist = st->gdn_conv + (size_t) il * (K - 1) * C;
    float conv[C];
    for (int c = 0; c < C; ++c) {
        const float * w = L->conv1d + (size_t) c * K;
        float acc = w[K - 1] * qkvz[c];
        for (int k = 0; k < K - 1; ++k) acc += w[k] * hist[k * C + c];
        conv[c] = siluf(acc);
    }
    memmove(hist, hist + C, (size_t) (K - 2) * C * sizeof(float));
    memcpy(hist + (size_t) (K - 2) * C, qkvz, C * sizeof(float));
    CAP("conv_output_silu", il, conv, C);

    float * q = conv, * k = conv + hp->key_dim, * v = conv + 2 * hp->key_dim;
    for (int h = 0; h < Hk; ++h) {
        float * qh = q + h * S, * kh = k + h * S;
        const float qs = 1.0f / sqrtf(dot(qh, qh, S) + hp->eps);
        const float ks = 1.0f / sqrtf(dot(kh, kh, S) + hp->eps);
        for (int i = 0; i < S; ++i) { qh[i] *= qs; kh[i] *= ks; }
    }
    CAP("q_conv_predelta", il, q, hp->key_dim);
    CAP("k_conv_predelta", il, k, hp->key_dim);
    CAP("v_conv_predelta", il, v, hp->value_dim);

    // delta rule per value head; value head h reads key head h % Hk
    float o[hp->value_dim];
    const float scale = 1.0f / sqrtf((float) S);
    float * state = st->gdn_state + (size_t) il * Hv * S * S;
    const float * gp = g, * bp = beta;
    float * op = o;
    dispatch_apply((size_t) Hv, DISPATCH_APPLY_AUTO, ^(size_t hh) {
        const int h = (int) hh;
        float * M = state + (size_t) h * S * S;
        const float * qh = q + (h % Hk) * S, * kh = k + (h % Hk) * S, * vh = v + h * S;
        const float decay = expf(gp[h]);
        for (int i = 0; i < S * S; ++i) M[i] *= decay;
        for (int j = 0; j < S; ++j) {
            float * Mj = M + j * S;
            const float delta = (vh[j] - dot(Mj, kh, S)) * bp[h];
            for (int i = 0; i < S; ++i) Mj[i] += delta * kh[i];
            op[h * S + j] = dot(Mj, qh, S) * scale;
        }
    });
    CAP("attn_output", il, o, hp->value_dim);

    for (int h = 0; h < Hv; ++h) {
        rmsnorm(o + h * S, o + h * S, L->ssm_norm, S, hp->eps);
        for (int i = 0; i < S; ++i) o[h * S + i] *= sigmoidf(z[h * S + i]);
    }
    CAP("final_output", il, o, hp->value_dim);

    matvec(&L->ssm_out, 0, o, y);
    CAP("linear_attn_out", il, y, hp->n_embd);
}

// NEOX rotation of the first rope_dim values of one head
static void rope(float * x, int pos, int rope_dim, float base) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float theta = pos * powf(base, -2.0f * i / rope_dim);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

static void attention(const model * m, seq_state * st, int il, int ia, const float * x, float * y,
                      capture_fn cap, void * cap_ud) {
    const hparams * hp = &m->hp;
    const layer_w * L = &m->layers[il];
    const int D = hp->head_dim, H = hp->n_head, Hkv = hp->n_head_kv, pos = st->pos;

    float qg[2 * H * D], q[H * D], gate[H * D];
    matvec(&L->wq, 0, x, qg);
    for (int h = 0; h < H; ++h) {
        memcpy(q + h * D, qg + h * 2 * D, D * sizeof(float));
        memcpy(gate + h * D, qg + h * 2 * D + D, D * sizeof(float));
    }

    const size_t row = (size_t) Hkv * D;
    float * kc = st->kv_k + ((size_t) ia * st->n_ctx) * row;
    float * vc = st->kv_v + ((size_t) ia * st->n_ctx) * row;
    float * k = kc + (size_t) pos * row, * v = vc + (size_t) pos * row;
    matvec(&L->wk, 0, x, k);
    matvec(&L->wv, 0, x, v);

    for (int h = 0; h < H; ++h) {
        rmsnorm(q + h * D, q + h * D, L->q_norm, D, hp->eps);
        rope(q + h * D, pos, hp->rope_dim, hp->rope_base);
    }
    for (int h = 0; h < Hkv; ++h) {
        rmsnorm(k + h * D, k + h * D, L->k_norm, D, hp->eps);
        rope(k + h * D, pos, hp->rope_dim, hp->rope_base);
    }
    if (g_kvq8 < 0) { const char * e = getenv("Q4M_KVQ8"); g_kvq8 = e && strcmp(e, "0") && (D % 32) == 0; }
    if (g_kvq8) for (int h = 0; h < Hkv; ++h) { kv_q8_round(k + h * D, D); kv_q8_round(v + h * D, D); }
    CAP("Qcur", il, q, H * D);
    CAP("Kcur", il, k, Hkv * D);
    CAP("Vcur", il, v, Hkv * D);

    // dense causal attention: below indexer_top_k cells the sparse selection keeps every cell
    float o[H * D];
    const float scale = 1.0f / sqrtf((float) D);
    const int n_kv = pos + 1;
    for (int h = 0; h < H; ++h) {
        const int hk = h / (H / Hkv);
        float sc[n_kv];
        float mx = -INFINITY;
        for (int t = 0; t < n_kv; ++t) {
            sc[t] = dot(q + h * D, kc + t * row + hk * D, D) * scale;
            if (sc[t] > mx) mx = sc[t];
        }
        float sum = 0.0f;
        for (int t = 0; t < n_kv; ++t) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
        float * oh = o + h * D;
        memset(oh, 0, D * sizeof(float));
        for (int t = 0; t < n_kv; ++t) {
            const float p = sc[t] / sum;
            const float * vt = vc + t * row + hk * D;
            for (int i = 0; i < D; ++i) oh[i] += p * vt[i];
        }
    }
    CAP("attn_pregate", il, o, H * D);
    for (int i = 0; i < H * D; ++i) o[i] *= sigmoidf(gate[i]);
    CAP("attn_gated", il, o, H * D);

    matvec(&L->wo, 0, o, y);
    CAP("attn_output", il, y, hp->n_embd);
}

static void swiglu_expert(const wmat * wg, const wmat * wu, const wmat * wd, int e, const float * x, float * out, int n_ff) {
    float g[n_ff], u[n_ff];
    matvec(wg, e, x, g);
    matvec(wu, e, x, u);
    for (int i = 0; i < n_ff; ++i) g[i] = siluf(g[i]) * u[i];
    matvec(wd, e, g, out);
}

static void moe(const model * m, int il, const float * x, float * y, capture_fn cap, void * cap_ud) {
    const hparams * hp = &m->hp;
    const layer_w * L = &m->layers[il];
    const int n = hp->n_embd, NE = hp->n_expert, NU = hp->n_expert_used;

    float p[NE];
    float mx = -INFINITY;
    for (int e = 0; e < NE; ++e) {
        p[e] = dot(L->router + (size_t) e * n, x, n);
        if (p[e] > mx) mx = p[e];
    }
    float sum = 0.0f;
    for (int e = 0; e < NE; ++e) { p[e] = expf(p[e] - mx); sum += p[e]; }
    for (int e = 0; e < NE; ++e) p[e] /= sum;

    int sel[NU];
    float w[NU], wsum = 0.0f;
    bool used[NE];
    memset(used, 0, sizeof(used));
    for (int k = 0; k < NU; ++k) {
        int best = -1;
        for (int e = 0; e < NE; ++e) if (!used[e] && (best < 0 || p[e] > p[best])) best = e;
        used[best] = true;
        sel[k] = best;
        w[k] = p[best];
        wsum += w[k];
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;

    float acc[n], out[n];
    memset(acc, 0, sizeof(acc));
    for (int k = 0; k < NU; ++k) {
        swiglu_expert(&L->gate_exps, &L->up_exps, &L->down_exps, sel[k], x, out, hp->n_ff_exp);
        const float wk = w[k] / wsum;
        for (int i = 0; i < n; ++i) acc[i] += wk * out[i];
    }
    CAP("ffn_moe_out", il, acc, n);

    swiglu_expert(&L->gate_shexp, &L->up_shexp, &L->down_shexp, 0, x, out, hp->n_ff_shexp);
    const float sg = sigmoidf(dot(L->shexp_gate, x, n));
    for (int i = 0; i < n; ++i) out[i] *= sg;
    CAP("ffn_shexp_gated", il, out, n);

    for (int i = 0; i < n; ++i) y[i] = acc[i] + out[i];
    CAP("ffn_out", il, y, n);
}

// engram: gather n-gram hash rows, gate them per stream, then a dilated causal conv
static void ple(const model * m, seq_state * st, int il, int tok, float * R, capture_fn cap, void * cap_ud) {
    const hparams * hp = &m->hp;
    const layer_w * L = &m->layers[il];
    const int hc = hp->hc, n = hp->n_embd, hcd = hc * n;
    const int NG = hp->ple_ngram, NH = hp->ple_n_heads, HD = hp->ple_head_dim;

    int64_t ctx[MAX_NGRAM];
    ctx[0] = tok;
    bool cut = false;
    for (int s = 1; s < NG; ++s) {
        const int t = cut ? -1 : st->prev_tok[s - 1];
        cut = cut || t < 0 || t == hp->ple_eos;
        ctx[s] = cut ? hp->ple_eos : t;
    }

    float emb[NH * HD];
    for (int ng = 2; ng <= NG; ++ng) {
        uint64_t mixed = (uint64_t) ctx[0] * hp->ple_mult[0];
        for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * hp->ple_mult[j];
        for (int g = 0; g < hp->ple_heads_per_ngram; ++g) {
            const int h = (ng - 2) * hp->ple_heads_per_ngram + g;
            const uint64_t row = mixed % hp->ple_vocab[h] + hp->ple_offset[h];
            dequant_row(m->ple_table.type, m->ple_table.data + row * m->ple_table.row_bytes, emb + h * HD, HD);
        }
    }
    CAP("ple_embd", -1, emb, NH * HD);

    float key[hcd], value[n], query[hcd];
    matvec(&L->ple_key, 0, emb, key);
    matvec(&L->ple_value, 0, emb, value);
    grouped_norm(key, key, L->ple_norm_key, hc, n, hp->eps);
    grouped_norm(query, R, L->ple_norm_query, hc, n, hp->eps);

    float gate[hc], gated[hcd], normed[hcd];
    for (int s = 0; s < hc; ++s) {
        const float sc = dot(key + s * n, query + s * n, n) / sqrtf((float) n);
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        gate[s] = sigmoidf(sc > 0 ? mag : (sc < 0 ? -mag : 0.0f));
        for (int e = 0; e < n; ++e) gated[s * n + e] = value[e] * gate[s];
    }
    CAP("ple_gate", il, gate, hc);
    grouped_norm(normed, gated, L->ple_norm_conv, hc, n, hp->eps);

    // out[c] = sum_k w[k,c] * x[c, t - (K-1-k)*NG]; the history keeps the last (K-1)*NG inputs, oldest first
    const int K = hp->ple_kernel, n_hist = (K - 1) * NG;
    float conv[hcd];
    for (int c = 0; c < hcd; ++c) {
        float w[K];
        dequant_row(L->ple_conv1d.type, L->ple_conv1d.data + (uint64_t) c * L->ple_conv1d.row_bytes, w, K);
        float acc = w[K - 1] * normed[c];
        for (int k = 0; k < K - 1; ++k) {
            const int back = (K - 1 - k) * NG;     // steps before the current token
            acc += w[k] * st->ple_hist[(size_t) (n_hist - back) * hcd + c];
        }
        conv[c] = siluf(acc);
    }
    memmove(st->ple_hist, st->ple_hist + hcd, (size_t) (n_hist - 1) * hcd * sizeof(float));
    memcpy(st->ple_hist + (size_t) (n_hist - 1) * hcd, normed, hcd * sizeof(float));
    CAP("ple_conv_out", il, conv, hcd);

    for (int i = 0; i < hcd; ++i) R[i] += gated[i] + conv[i];
}

void forward(const model * m, seq_state * st, int tok, float * logits, capture_fn cap, void * cap_ud) {
    const hparams * hp = &m->hp;
    const int n = hp->n_embd, hc = hp->hc;

    float emb[n];
    dequant_row(m->tok_embd.type, m->tok_embd.data + (uint64_t) tok * m->tok_embd.row_bytes, emb, n);
    CAP("model.input_embed", -1, emb, n);

    float R[hc * n];
    for (int s = 0; s < hc; ++s) memcpy(R + s * n, emb, n * sizeof(float));

    float mixed[n], out[n], inject[hc];
    int ia = 0;
    for (int il = 0; il < hp->n_layer; ++il) {
        const layer_w * L = &m->layers[il];
        if (L->ple) ple(m, st, il, tok, R, cap, cap_ud);

        hc_mix(m, R, L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, mixed, inject);
        CAP("hc_mixed_attn", il, mixed, n);
        if (L->recurrent) {
            gdn(m, st, il, mixed, out, cap, cap_ud);
        } else {
            attention(m, st, il, ia++, mixed, out, cap, cap_ud);
        }
        hc_combine(m, R, out, inject);

        hc_mix(m, R, L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, mixed, inject);
        CAP("hc_mixed", il, mixed, n);
        moe(m, il, mixed, out, cap, cap_ud);
        hc_combine(m, R, out, inject);
        CAP("l_last", il, R, hc * n);
    }

    hc_mix(m, R, m->hc_head_norm, &m->hc_head_down, &m->hc_head_up, mixed, NULL);
    CAP("result_norm", -1, mixed, n);
    matvec(&m->output, 0, mixed, logits);
    CAP("result_output", -1, logits, hp->n_vocab);

    for (int i = MAX_NGRAM - 1; i > 0; --i) st->prev_tok[i] = st->prev_tok[i - 1];
    st->prev_tok[0] = tok;
    st->pos++;
}
