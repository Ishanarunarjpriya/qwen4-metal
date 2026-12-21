// DFlash2 block draft, reference CPU version (see dflash.h).
#include "dflash.h"
#include "quant.h"
#include "metal.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DF_MAX_LAYERS 8

typedef struct {
    const float * attn_norm, * ffn_norm, * q_norm, * k_norm;
    const float * attn_conv_base, * ffn_conv_base;   // [2][kernel][n_embd]
    wmat attn_conv_proj, ffn_conv_proj;              // [n_embd -> 2 * kernel * groups]
    wmat wq, wk, wv, wo;
    wmat gate, up, down;
    // context keys and values: a ring of window - 1 cells, keys roped and normed
    float * ck, * cv;   // [win][n_kv * head_dim]
} df_layer;

struct dflash {
    gguf_model file;
    const model * tm;
    int n_embd, n_layer, n_head, n_kv, head_dim, n_ff, block, kernel, group, rank, top_k, win, mask_tok;
    int n_tap, taps[DFLASH_MAX_TAPS];
    float eps, rope_base;
    wmat fc, sel_hidden, sel_prev, sel_next;
    const float * enc_norm, * out_norm;
    df_layer L[DF_MAX_LAYERS];
    int * cpos;         // [win]: the position in each context cell, -1 when empty
    struct df_gpu * gp; // the GPU version (dflash_gpu below), NULL until first used
    int gpu_state;      // 0 not decided yet, 1 GPU, -1 CPU
    bool check;         // Q4M_DF_CHECK=1: run the CPU version too and compare
    // drafts come from tokens [0, nv_small) while the request's text keeps to them (no more than 3% of its text
    // tokens at or above nv_small), else from the whole vocabulary: the low IDs hold English and code (65536 lost
    // no kept drafts on either), but most CJK and a quarter of Spanish tokens are above. Q4M_DF_VOCAB=0: always whole
    int nv_full, nv_small, special_from;
    long n_text, n_high;
    bool prof;          // Q4M_DF_PROF=1: time each stage of a proposal, printed every 16 proposals
    int n_prop;
    double t_emb, t_hid, t_hid_gpu, t_lm, t_sel;
};
static void gpu_free_d(dflash * d);
static void gpu_reset_ctx(dflash * d);
static void gpu_truncate_ctx(dflash * d, int pos);

static double df_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static bool fail(const char * msg) { fprintf(stderr, "dflash: %s\n", msg); return false; }

static bool get_w(dflash * d, wmat * w, const char * name, int64_t ne0, int64_t ne1) {
    const gguf_tensor * t = gguf_find_tensor(&d->file, name);
    if (!t) { fprintf(stderr, "dflash: missing %s\n", name); return false; }
    if (!quant_supported(t->type) || t->ne[0] != ne0 || t->ne[1] != ne1) {
        fprintf(stderr, "dflash: %s is %s [%lld %lld], expected [%lld %lld]\n", name, gtype_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) ne0, (long long) ne1);
        return false;
    }
    *w = (wmat) { t->data, t->type, t->ne[0], t->ne[1], 1, gtype_row_bytes(t->type, t->ne[0]) };
    return true;
}

static bool get_f(dflash * d, const float ** out, const char * name, int64_t n) {
    const gguf_tensor * t = gguf_find_tensor(&d->file, name);
    if (!t) { fprintf(stderr, "dflash: missing %s\n", name); return false; }
    if (t->type != GT_F32 || t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] != n) {
        fprintf(stderr, "dflash: %s must be f32 with %lld values\n", name, (long long) n);
        return false;
    }
    *out = (const float *) t->data;
    return true;
}

static bool u32(dflash * d, const char * key, int * out) {
    uint32_t v;
    if (!gguf_get_u32(&d->file, key, &v)) { fprintf(stderr, "dflash: missing %s\n", key); return false; }
    *out = (int) v;
    return true;
}

dflash * dflash_load(const char * path, const model * tm) {
    dflash * d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    if (!gguf_open(&d->file, path)) { free(d); return NULL; }
    d->tm = tm;
    char arch[32] = "";
    gguf_get_str(&d->file, "general.architecture", arch, sizeof(arch));
    bool ok = strcmp(arch, "dflash") == 0 || fail("not a dflash draft");
    char feat[32] = "";
    gguf_get_str(&d->file, "dflash.target_feature", feat, sizeof(feat));
    ok = ok && (strcmp(feat, "hc_mixed") == 0 || fail("the draft must read the trunk's hc mix (dflash.target_feature hc_mixed)"));
    ok = ok && u32(d, "dflash.block_count", &d->n_layer) && u32(d, "dflash.embedding_length", &d->n_embd) &&
         u32(d, "dflash.feed_forward_length", &d->n_ff) && u32(d, "dflash.attention.head_count", &d->n_head) &&
         u32(d, "dflash.attention.head_count_kv", &d->n_kv) && u32(d, "dflash.attention.key_length", &d->head_dim) &&
         u32(d, "dflash.block_size", &d->block) && u32(d, "dflash.conv_kernel_size", &d->kernel) &&
         u32(d, "dflash.conv_group_size", &d->group) && u32(d, "dflash.selector_rank", &d->rank) &&
         u32(d, "dflash.selector_top_k", &d->top_k) && u32(d, "dflash.attention.sliding_window", &d->win) &&
         u32(d, "tokenizer.ggml.mask_token_id", &d->mask_tok);
    ok = ok && gguf_get_f32(&d->file, "dflash.attention.layer_norm_rms_epsilon", &d->eps) &&
         gguf_get_f32(&d->file, "dflash.rope.freq_base", &d->rope_base);
    if (!ok) { dflash_free(d); return NULL; }

    uint64_t tl[DFLASH_MAX_TAPS];
    const int64_t nt = gguf_get_arr_u64(&d->file, "dflash.target_layers", tl, DFLASH_MAX_TAPS);
    if (nt < 1 || nt > DFLASH_MAX_TAPS) { fail("bad dflash.target_layers"); dflash_free(d); return NULL; }
    d->n_tap = (int) nt;
    for (int j = 0; j < d->n_tap; ++j) d->taps[j] = (int) tl[j];

    const hparams * hp = &tm->hp;
    const int n = d->n_embd, groups = n / d->group, qd = d->n_head * d->head_dim, kd = d->n_kv * d->head_dim;
    if (n != hp->n_embd || d->n_layer > DF_MAX_LAYERS || d->block < 2 || d->block > 16 || n % d->group ||
        d->top_k > 64 || d->win < 2 || d->head_dim % 2 || d->n_head % d->n_kv) {
        fail("sizes do not fit this engine or target");
        dflash_free(d);
        return NULL;
    }
    for (int j = 0; j < d->n_tap; ++j)
        if (d->taps[j] < 0 || d->taps[j] >= hp->n_layer) { fail("a target layer is outside the trunk"); dflash_free(d); return NULL; }

    ok = get_w(d, &d->fc, "fc.weight", (int64_t) d->n_tap * n, n) &&
         get_f(d, &d->enc_norm, "enc.output_norm.weight", n) && get_f(d, &d->out_norm, "output_norm.weight", n) &&
         get_w(d, &d->sel_hidden, "selector_hidden.weight", n, d->rank) &&
         get_w(d, &d->sel_prev, "selector_predecessor.weight", d->rank, hp->n_vocab) &&
         get_w(d, &d->sel_next, "selector_successor.weight", d->rank, hp->n_vocab);
    char nm[96];
#define BLK(s) (snprintf(nm, sizeof(nm), "blk.%d." s, il), nm)
    for (int il = 0; ok && il < d->n_layer; ++il) {
        df_layer * L = &d->L[il];
        const int64_t base_n = 2 * (int64_t) d->kernel * n, proj = 2 * (int64_t) d->kernel * groups;
        ok = get_f(d, &L->attn_norm, BLK("attn_norm.weight"), n) && get_f(d, &L->ffn_norm, BLK("ffn_norm.weight"), n) &&
             get_f(d, &L->q_norm, BLK("attn_q_norm.weight"), d->head_dim) &&
             get_f(d, &L->k_norm, BLK("attn_k_norm.weight"), d->head_dim) &&
             get_f(d, &L->attn_conv_base, BLK("attn_conv_base"), base_n) &&
             get_f(d, &L->ffn_conv_base, BLK("ffn_conv_base"), base_n) &&
             get_w(d, &L->attn_conv_proj, BLK("attn_conv_proj.weight"), n, proj) &&
             get_w(d, &L->ffn_conv_proj, BLK("ffn_conv_proj.weight"), n, proj) &&
             get_w(d, &L->wq, BLK("attn_q.weight"), n, qd) && get_w(d, &L->wk, BLK("attn_k.weight"), n, kd) &&
             get_w(d, &L->wv, BLK("attn_v.weight"), n, kd) && get_w(d, &L->wo, BLK("attn_output.weight"), qd, n) &&
             get_w(d, &L->gate, BLK("ffn_gate.weight"), n, d->n_ff) && get_w(d, &L->up, BLK("ffn_up.weight"), n, d->n_ff) &&
             get_w(d, &L->down, BLK("ffn_down.weight"), d->n_ff, n);
        if (ok) {
            L->ck = malloc((size_t) d->win * kd * sizeof(float));
            L->cv = malloc((size_t) d->win * kd * sizeof(float));
            ok = L->ck && L->cv;
        }
    }
#undef BLK
    d->cpos = malloc((size_t) d->win * sizeof(int));
    if (!ok || !d->cpos) { dflash_free(d); return NULL; }
    d->check = getenv("Q4M_DF_CHECK") && getenv("Q4M_DF_CHECK")[0] == '1';
    d->prof = getenv("Q4M_DF_PROF") && getenv("Q4M_DF_PROF")[0] == '1';
    d->nv_full = tm->hp.n_vocab;
    d->nv_small = getenv("Q4M_DF_VOCAB") ? atoi(getenv("Q4M_DF_VOCAB")) : 65536;
    if (d->nv_small <= 0 || d->nv_small > d->nv_full) d->nv_small = d->nv_full;
    // text tokens: below the first of the control tokens at the end of the vocabulary
    d->special_from = d->nv_full;
    const gguf_kv * tt = gguf_find_kv(&tm->file, "tokenizer.ggml.token_type");
    if (tt && tt->type == GV_ARR && tt->arr_type == GV_I32 && (int) tt->arr_n == d->nv_full) {
        for (int i = d->nv_full - 1; i >= 0; --i) {
            int32_t v;
            memcpy(&v, (const int32_t *) tt->data + i, 4);
            if (v == 1) break;
            d->special_from = i;
        }
    }
    dflash_reset(d);
    return d;
}

void dflash_free(dflash * d) {
    if (!d) return;
    for (int il = 0; il < DF_MAX_LAYERS; ++il) { free(d->L[il].ck); free(d->L[il].cv); }
    free(d->cpos);
    gpu_free_d(d);
    gguf_close(&d->file);
    free(d);
}

int         dflash_block(const dflash * d) { return d->block; }
int         dflash_n_taps(const dflash * d) { return d->n_tap; }
const int * dflash_tap_layers(const dflash * d) { return d->taps; }

void dflash_reset(dflash * d) {
    for (int i = 0; i < d->win; ++i) d->cpos[i] = -1;
    gpu_reset_ctx(d);
}

void dflash_truncate(dflash * d, int pos) {
    if (pos <= 0) { dflash_reset(d); return; }
    for (int i = 0; i < d->win; ++i) if (d->cpos[i] >= pos) d->cpos[i] = -1;
    gpu_truncate_ctx(d, pos);
}

// ---- math helpers

// y[t][o] = W[o] . x[t] for T rows: weight rows are decoded in chunks on all cores, each chunk one sgemm
static void matmul(const wmat * w, const float * x, int T, float * y) {
    const int K = (int) w->ne0, N = (int) w->ne1, CH = 64;
    const int n_ch = (N + CH - 1) / CH;
    dispatch_apply((size_t) n_ch, DISPATCH_APPLY_AUTO, ^(size_t c) {
        const int o0 = (int) c * CH, no = N - o0 < CH ? N - o0 : CH;
        float * wc = malloc((size_t) no * K * sizeof(float)), * yc = malloc((size_t) T * no * sizeof(float));
        for (int o = 0; o < no; ++o) dequant_row(w->type, w->data + (uint64_t) (o0 + o) * w->row_bytes, wc + (size_t) o * K, K);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, no, K, 1.0f, x, K, wc, K, 0.0f, yc, no);
        for (int t = 0; t < T; ++t) memcpy(y + (size_t) t * N + o0, yc + (size_t) t * no, (size_t) no * sizeof(float));
        free(wc);
        free(yc);
    });
}

static void rmsnorm(const float * x, const float * w, float * y, int n, float eps) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += (double) x[i] * x[i];
    const float r = 1.0f / sqrtf((float) (s / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

// NEOX rotation of one head
static void rope(float * x, int pos, int dim, float base) {
    const int half = dim / 2;
    for (int i = 0; i < half; ++i) {
        const double theta = pos * pow(base, -2.0 * i / dim);
        const float c = (float) cos(theta), s = (float) sin(theta);
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

// the grouped dynamic causal conv of one side: y[t] = sum over taps o of (base[o] + dyn[t][o][group]) * x[t - o],
// with x before the block's first row taken as zero; dyn rows are [2][kernel][groups], side picks the half
static void dconv(const dflash * d, const float * x, const float * dyn, const float * base, int side, int T, float * y) {
    const int n = d->n_embd, G = n / d->group, K = d->kernel;
    for (int t = 0; t < T; ++t) {
        float * yt = y + (size_t) t * n;
        memset(yt, 0, (size_t) n * sizeof(float));
        for (int o = 0; o < K && o <= t; ++o) {
            const float * xs = x + (size_t) (t - o) * n;
            const float * b = base + ((size_t) side * K + o) * n;
            const float * dy = dyn + (size_t) t * 2 * K * G + ((size_t) side * K + o) * G;
            for (int c = 0; c < n; ++c) yt[c] += (b[c] + dy[c / d->group]) * xs[c];
        }
    }
}

// ---- context

static void cpu_ingest(dflash * d, const float * taps, size_t tap_stride, int nr, int pos0) {
    const int n = d->n_embd, kd = d->n_kv * d->head_dim, D = d->head_dim, cells = d->win - 1;
    // only the rows the window can still see
    if (nr > cells) { taps += (size_t) (nr - cells) * n; pos0 += nr - cells; nr = cells; }
    if (nr <= 0) return;
    const int ni = d->n_tap * n;
    float * cat = malloc((size_t) nr * ni * sizeof(float)), * h = malloc((size_t) nr * n * sizeof(float));
    float * k = malloc((size_t) nr * kd * sizeof(float)), * v = malloc((size_t) nr * kd * sizeof(float));
    for (int r = 0; r < nr; ++r)
        for (int j = 0; j < d->n_tap; ++j)
            memcpy(cat + (size_t) r * ni + (size_t) j * n, taps + j * tap_stride + (size_t) r * n, (size_t) n * sizeof(float));
    matmul(&d->fc, cat, nr, h);
    for (int r = 0; r < nr; ++r) rmsnorm(h + (size_t) r * n, d->enc_norm, h + (size_t) r * n, n, d->eps);
    for (int il = 0; il < d->n_layer; ++il) {
        df_layer * L = &d->L[il];
        matmul(&L->wk, h, nr, k);
        matmul(&L->wv, h, nr, v);
        for (int r = 0; r < nr; ++r) {
            const int pos = pos0 + r, cell = pos % cells;
            for (int hh = 0; hh < d->n_kv; ++hh) {
                float * kh = k + (size_t) r * kd + (size_t) hh * D;
                rmsnorm(kh, L->k_norm, kh, D, d->eps);
                rope(kh, pos, D, d->rope_base);
            }
            memcpy(L->ck + (size_t) cell * kd, k + (size_t) r * kd, (size_t) kd * sizeof(float));
            memcpy(L->cv + (size_t) cell * kd, v + (size_t) r * kd, (size_t) kd * sizeof(float));
        }
    }
    for (int r = 0; r < nr; ++r) d->cpos[(pos0 + r) % cells] = pos0 + r;
    free(cat); free(h); free(k); free(v);
}

// ---- the block

static float silu(float x) { return x / (1.0f + expf(-x)); }

// the block on the CPU: writes the final-normed hidden rows 1.. (the drafts) to hn
static void cpu_hidden(dflash * d, int anchor, int pos, float * hn) {
    const model * tm = d->tm;
    const int n = d->n_embd, B = d->block, D = d->head_dim, H = d->n_head, Hkv = d->n_kv;
    const int qd = H * D, kd = Hkv * D, G = n / d->group, P = 2 * d->kernel * G, cells = d->win - 1;
    float * h = malloc((size_t) B * n * 4), * xn = malloc((size_t) B * n * 4), * x1 = malloc((size_t) B * n * 4);
    float * dyn = malloc((size_t) B * P * 4), * q = malloc((size_t) B * qd * 4), * k = malloc((size_t) B * kd * 4);
    float * v = malloc((size_t) B * kd * 4), * ao = malloc((size_t) B * qd * 4), * o = malloc((size_t) B * n * 4);
    float * fg = malloc((size_t) B * d->n_ff * 4), * fu = malloc((size_t) B * d->n_ff * 4);
    float * sc = malloc((size_t) (cells + B) * 4);

    for (int t = 0; t < B; ++t) {
        const int tok = t == 0 ? anchor : d->mask_tok;
        dequant_row(tm->tok_embd.type, tm->tok_embd.data + (uint64_t) tok * tm->tok_embd.row_bytes, h + (size_t) t * n, n);
    }
    for (int il = 0; il < d->n_layer; ++il) {
        const df_layer * L = &d->L[il];
        // attention, wrapped in the conv
        for (int t = 0; t < B; ++t) rmsnorm(h + (size_t) t * n, L->attn_norm, xn + (size_t) t * n, n, d->eps);
        matmul(&L->attn_conv_proj, xn, B, dyn);
        dconv(d, xn, dyn, L->attn_conv_base, 0, B, x1);
        matmul(&L->wq, x1, B, q);
        matmul(&L->wk, x1, B, k);
        matmul(&L->wv, x1, B, v);
        for (int t = 0; t < B; ++t) {
            for (int hh = 0; hh < H; ++hh) {
                float * qh = q + (size_t) t * qd + (size_t) hh * D;
                rmsnorm(qh, L->q_norm, qh, D, d->eps);
                rope(qh, pos + t, D, d->rope_base);
            }
            for (int hh = 0; hh < Hkv; ++hh) {
                float * kh = k + (size_t) t * kd + (size_t) hh * D;
                rmsnorm(kh, L->k_norm, kh, D, d->eps);
                rope(kh, pos + t, D, d->rope_base);
            }
        }
        const float scale = 1.0f / sqrtf((float) D);
        for (int t = 0; t < B; ++t) {
            const int qp = pos + t;
            for (int hh = 0; hh < H; ++hh) {
                const int kh = hh / (H / Hkv);
                const float * qv = q + (size_t) t * qd + (size_t) hh * D;
                float mx = -INFINITY;
                // context cells the window still sees, then the block's rows up to this one
                for (int c = 0; c < cells; ++c) {
                    const int cp = d->cpos[c];
                    sc[c] = -INFINITY;
                    if (cp < 0 || cp >= pos || qp - cp >= d->win) continue;
                    float s = 0;
                    const float * kv = L->ck + (size_t) c * kd + (size_t) kh * D;
                    for (int i = 0; i < D; ++i) s += qv[i] * kv[i];
                    sc[c] = s * scale;
                    if (sc[c] > mx) mx = sc[c];
                }
                for (int j = 0; j <= t; ++j) {
                    float s = 0;
                    const float * kv = k + (size_t) j * kd + (size_t) kh * D;
                    for (int i = 0; i < D; ++i) s += qv[i] * kv[i];
                    sc[cells + j] = s * scale;
                    if (sc[cells + j] > mx) mx = sc[cells + j];
                }
                float sum = 0;
                float * y = ao + (size_t) t * qd + (size_t) hh * D;
                memset(y, 0, (size_t) D * sizeof(float));
                for (int c = 0; c <= cells + t; ++c) {
                    if (sc[c] == -INFINITY) continue;
                    const float p = expf(sc[c] - mx);
                    sum += p;
                    const float * vv = c < cells ? L->cv + (size_t) c * kd + (size_t) kh * D : v + (size_t) (c - cells) * kd + (size_t) kh * D;
                    for (int i = 0; i < D; ++i) y[i] += p * vv[i];
                }
                for (int i = 0; i < D; ++i) y[i] /= sum;
            }
        }
        matmul(&L->wo, ao, B, o);
        dconv(d, o, dyn, L->attn_conv_base, 1, B, x1);
        for (size_t i = 0; i < (size_t) B * n; ++i) h[i] += x1[i];

        // feed-forward, wrapped in the other conv
        for (int t = 0; t < B; ++t) rmsnorm(h + (size_t) t * n, L->ffn_norm, xn + (size_t) t * n, n, d->eps);
        matmul(&L->ffn_conv_proj, xn, B, dyn);
        dconv(d, xn, dyn, L->ffn_conv_base, 0, B, x1);
        matmul(&L->gate, x1, B, fg);
        matmul(&L->up, x1, B, fu);
        for (size_t i = 0; i < (size_t) B * d->n_ff; ++i) fg[i] = silu(fg[i]) * fu[i];
        matmul(&L->down, fg, B, o);
        dconv(d, o, dyn, L->ffn_conv_base, 1, B, x1);
        for (size_t i = 0; i < (size_t) B * n; ++i) h[i] += x1[i];
    }

    for (int t = 0; t < B - 1; ++t) rmsnorm(h + (size_t) (t + 1) * n, d->out_norm, hn + (size_t) t * n, n, d->eps);
    free(h); free(xn); free(x1); free(dyn); free(q); free(k); free(v); free(ao); free(o); free(fg); free(fu); free(sc);
}

// ---- GPU version: the same math in Metal kernels, weights copied once into one buffer

typedef struct { size_t off; uint32_t type, ne0, ne1; uint64_t rb; } dgw;
typedef struct {
    dgw attn_norm, ffn_norm, q_norm, k_norm, attn_conv_base, ffn_conv_base, attn_conv_proj, ffn_conv_proj;
    dgw wq, wk, wv, wo, gate, up, down;
} dg_layer;

typedef struct { uint32_t n, groups, x_stride, y_stride, w_stride, has_w, l2, xt, yt; float eps; } df_bnorm_p;
typedef struct { uint32_t n, T, K, G, gs, side, P, accum; } df_conv_p;
typedef struct { uint32_t D, nh, stride, pos0; float eps, theta; } df_qk_p;
typedef struct { uint32_t D, H, Hkv, qs, ks, cells, win, pos; float scale; } df_attn_p;
typedef struct { uint32_t D, H, Hkv, qs, ks, cells, win, pos, U, n_split; float scale; } df_attnm_p;
#define DF_ATTN_SPLITS 16   // df_attn_m: splits of the cells, each a threadgroup per head
typedef struct { uint32_t n, rows, xs, ys; } df_copy_p;
typedef struct { uint32_t ks, rows, cells, pos0; } df_store_p;

#define DF_IT 512   // context rows per GPU pass
#define DF_ATTN_MAX 2080

struct df_gpu {
    mtl_buf * w, * act, * ring, * cpos, * apart;
    dgw fc, enc_norm, out_norm, sel_hidden;
    dg_layer L[DF_MAX_LAYERS];
    // activation offsets in floats
    size_t h, xn, x1, dyn, q, k, v, ao, o, fg, fu, hn, hs, cat, hc, ik, iv;
    size_t ring_layer;   // floats per layer: keys then values, cells x kd each
    int k_norm, k_conv, k_qk, k_attn, k_copy2d, k_store, k_swiglu, k_attn_m, k_attn_merge;
};

static size_t g_wpos;
static void dg_put(dflash * d, dgw * dst, const uint8_t * src, uint32_t type, int64_t ne0, int64_t ne1) {
    const uint64_t rb = gtype_row_bytes(type, ne0), bytes = rb * (uint64_t) ne1;
    *dst = (dgw) { g_wpos, type, (uint32_t) ne0, (uint32_t) ne1, rb };
    memcpy((uint8_t *) mtl_contents(d->gp->w) + g_wpos, src, bytes);
    g_wpos += (bytes + 255) / 256 * 256;
}
static void dg_w(dflash * d, dgw * dst, const wmat * w) { dg_put(d, dst, w->data, w->type, w->ne0, w->ne1); }
static void dg_f(dflash * d, dgw * dst, const float * p, int64_t n) { dg_put(d, dst, (const uint8_t *) p, GT_F32, n, 1); }

static bool gpu_init(dflash * d) {
    struct df_gpu * gp = calloc(1, sizeof(*gp));
    if (!gp) return false;
    d->gp = gp;
    uint64_t total = 0;
    for (uint64_t i = 0; i < d->file.n_tensors; ++i) total += (d->file.tensors[i].nbytes + 255) / 256 * 256;
    gp->w = mtl_alloc(total);
    if (!gp->w) return false;
    g_wpos = 0;
    const int n = d->n_embd;
    dg_w(d, &gp->fc, &d->fc);
    dg_w(d, &gp->sel_hidden, &d->sel_hidden);
    dg_f(d, &gp->enc_norm, d->enc_norm, n);
    dg_f(d, &gp->out_norm, d->out_norm, n);
    for (int il = 0; il < d->n_layer; ++il) {
        const df_layer * L = &d->L[il];
        dg_layer * G = &gp->L[il];
        dg_f(d, &G->attn_norm, L->attn_norm, n);
        dg_f(d, &G->ffn_norm, L->ffn_norm, n);
        dg_f(d, &G->q_norm, L->q_norm, d->head_dim);
        dg_f(d, &G->k_norm, L->k_norm, d->head_dim);
        dg_f(d, &G->attn_conv_base, L->attn_conv_base, 2 * (int64_t) d->kernel * n);
        dg_f(d, &G->ffn_conv_base, L->ffn_conv_base, 2 * (int64_t) d->kernel * n);
        dg_w(d, &G->attn_conv_proj, &L->attn_conv_proj);
        dg_w(d, &G->ffn_conv_proj, &L->ffn_conv_proj);
        dg_w(d, &G->wq, &L->wq); dg_w(d, &G->wk, &L->wk); dg_w(d, &G->wv, &L->wv); dg_w(d, &G->wo, &L->wo);
        dg_w(d, &G->gate, &L->gate); dg_w(d, &G->up, &L->up); dg_w(d, &G->down, &L->down);
    }
    if (g_wpos > total) abort();

    const size_t B = (size_t) d->block, qd = (size_t) d->n_head * d->head_dim, kd = (size_t) d->n_kv * d->head_dim;
    const size_t P = 2 * (size_t) d->kernel * (n / d->group), ff = (size_t) d->n_ff, cells = (size_t) d->win - 1;
    size_t a = 0;
#define AL(f, sz) (gp->f = a, a += ((sz) + 63) / 64 * 64)
    AL(h, B * n); AL(xn, B * n); AL(x1, B * n); AL(dyn, B * P); AL(q, B * qd); AL(k, B * kd); AL(v, B * kd);
    AL(ao, B * qd); AL(o, B * n); AL(fg, B * ff); AL(fu, B * ff); AL(hn, B * n); AL(hs, B * (size_t) d->rank);
    AL(cat, (size_t) DF_IT * d->n_tap * n); AL(hc, (size_t) DF_IT * n); AL(ik, (size_t) DF_IT * kd); AL(iv, (size_t) DF_IT * kd);
#undef AL
    gp->act = mtl_alloc(a * 4);
    gp->ring_layer = 2 * cells * kd;
    gp->ring = mtl_alloc((size_t) d->n_layer * gp->ring_layer * 4);
    gp->cpos = mtl_alloc(cells * sizeof(int));
    if (!gp->act || !gp->ring || !gp->cpos) return false;
    for (size_t i = 0; i < cells; ++i) ((int *) mtl_contents(gp->cpos))[i] = -1;
    memset(mtl_contents(gp->ring), 0, (size_t) d->n_layer * gp->ring_layer * 4);   // empty cells weigh 0, never NaN
    gp->k_norm = mtl_kernel("rmsnorm_b");
    gp->k_conv = mtl_kernel("df_conv");
    gp->k_qk = mtl_kernel("df_qk");
    gp->k_attn = mtl_kernel("df_attn");
    // the matrix-unit attention (D = 128, blocks of 8): Q4M_DF_OLD_ATTN=1 keeps df_attn
    gp->k_attn_m = d->head_dim == 128 && d->block == 8 && !getenv("Q4M_DF_OLD_ATTN") ? mtl_kernel("df_attn_m") : -1;
    gp->k_attn_merge = gp->k_attn_m >= 0 ? mtl_kernel("df_attn_merge") : -1;
    if (gp->k_attn_m >= 0 && gp->k_attn_merge >= 0)
        gp->apart = mtl_alloc((size_t) B * d->n_head * DF_ATTN_SPLITS * (d->head_dim + 2) * 4);
    if (!gp->apart) gp->k_attn_m = -1;
    gp->k_copy2d = mtl_kernel("df_copy2d");
    gp->k_store = mtl_kernel("df_store");
    gp->k_swiglu = mtl_kernel("swiglu");
    if (gp->k_norm < 0 || gp->k_conv < 0 || gp->k_qk < 0 || gp->k_attn < 0 || gp->k_copy2d < 0 || gp->k_store < 0 ||
        gp->k_swiglu < 0 || cells + B > DF_ATTN_MAX || d->head_dim > 256)
        return false;
    fprintf(stderr, "dflash: draft on the GPU, %.0f MB of weights, %.0f MB of context and scratch\n", total / 1e6,
            ((double) a * 4 + (double) d->n_layer * gp->ring_layer * 4) / 1e6);
    return true;
}

static void gpu_reset_ctx(dflash * d) {
    if (!d->gp) return;
    int * cp = mtl_contents(d->gp->cpos);
    for (int i = 0; i < d->win - 1; ++i) cp[i] = -1;
}

static void gpu_truncate_ctx(dflash * d, int pos) {
    if (!d->gp) return;
    int * cp = mtl_contents(d->gp->cpos);
    for (int i = 0; i < d->win - 1; ++i) if (cp[i] >= pos) cp[i] = -1;
}

static void gpu_free_d(dflash * d) {
    struct df_gpu * gp = d->gp;
    if (!gp) return;
    if (gp->w) mtl_free(gp->w);
    if (gp->act) mtl_free(gp->act);
    if (gp->ring) mtl_free(gp->ring);
    if (gp->cpos) mtl_free(gp->cpos);
    if (gp->apart) mtl_free(gp->apart);
    free(gp);
    d->gp = NULL;
}

// whether the GPU version runs: on unless Q4M_DF_CPU=1, and only once the engine has set Metal up (lazily)
static bool use_gpu(dflash * d) {
    if (d->gpu_state == 0) {
        const char * e = getenv("Q4M_DF_CPU");
        d->gpu_state = (e && e[0] == '1') ? -1 : (gpu_init(d) ? 1 : -1);
        if (d->gpu_state < 0 && d->gp) { gpu_free_d(d); fprintf(stderr, "dflash: draft on the CPU\n"); }
    }
    return d->gpu_state > 0;
}

static inline mtl_arg DA(dflash * d, size_t off) { return (mtl_arg) { d->gp->act, off * 4 }; }
static inline mtl_arg DW(dflash * d, const dgw * w) { return (mtl_arg) { d->gp->w, w->off }; }

static void g_mm(dflash * d, const dgw * w, size_t x, size_t y, uint32_t T) {
    if (!mtl_matmul(w->type, d->gp->w, w->off, w->rb, w->ne0, w->ne1, d->gp->act, x * 4, w->ne0, d->gp->act, y * 4, w->ne1, T)) abort();
}
static void g_norm(dflash * d, size_t x, const dgw * w, size_t y, uint32_t n, uint32_t T) {
    const df_bnorm_p p = { n, 1, n, n, n, 1, 0, n, n, d->eps };
    const mtl_arg a[3] = { DA(d, x), DW(d, w), DA(d, y) };
    mtl_run2(d->gp->k_norm, a, 3, &p, sizeof(p), 1, T, 256);
}
static void g_conv(dflash * d, size_t x, size_t dyn, const dgw * base, int side, size_t y, bool accum, uint32_t T) {
    const uint32_t n = (uint32_t) d->n_embd, G = n / (uint32_t) d->group;
    const df_conv_p p = { n, T, (uint32_t) d->kernel, G, (uint32_t) d->group, (uint32_t) side, 2 * (uint32_t) d->kernel * G, accum };
    const mtl_arg a[4] = { DA(d, x), DA(d, dyn), DW(d, base), DA(d, y) };
    mtl_run(d->gp->k_conv, a, 4, &p, sizeof(p), NULL, 0, (n * T + 255) / 256, 256);
}
static void g_qk(dflash * d, size_t x, const dgw * w, uint32_t nh, uint32_t pos0, uint32_t T) {
    const df_qk_p p = { (uint32_t) d->head_dim, nh, nh * (uint32_t) d->head_dim, pos0, d->eps, d->rope_base };
    const mtl_arg a[2] = { DA(d, x), DW(d, w) };
    mtl_run2(d->gp->k_qk, a, 2, &p, sizeof(p), nh, T, (uint32_t) d->head_dim / 2);
}

static void gpu_ingest(dflash * d, const float * taps, size_t tap_stride, int nr, int pos0) {
    struct df_gpu * gp = d->gp;
    const int n = d->n_embd, ni = d->n_tap * n, cells = d->win - 1;
    const uint32_t kd = (uint32_t) (d->n_kv * d->head_dim);
    for (int r0 = 0; r0 < nr; r0 += DF_IT) {
        const int T = nr - r0 < DF_IT ? nr - r0 : DF_IT;
        float * cat = (float *) mtl_contents(gp->act) + gp->cat;
        for (int r = 0; r < T; ++r)
            for (int j = 0; j < d->n_tap; ++j)
                memcpy(cat + (size_t) r * ni + (size_t) j * n, taps + j * tap_stride + (size_t) (r0 + r) * n, (size_t) n * sizeof(float));
        mtl_begin();
        g_mm(d, &gp->fc, gp->cat, gp->hc, (uint32_t) T);
        g_norm(d, gp->hc, &gp->enc_norm, gp->hc, (uint32_t) n, (uint32_t) T);
        for (int il = 0; il < d->n_layer; ++il) {
            g_mm(d, &gp->L[il].wk, gp->hc, gp->ik, (uint32_t) T);
            g_mm(d, &gp->L[il].wv, gp->hc, gp->iv, (uint32_t) T);
            g_qk(d, gp->ik, &gp->L[il].k_norm, (uint32_t) d->n_kv, (uint32_t) (pos0 + r0), (uint32_t) T);
            const size_t rl = (size_t) il * gp->ring_layer;
            const df_store_p sp = { kd, (uint32_t) T, (uint32_t) cells, (uint32_t) (pos0 + r0) };
            const mtl_arg sa[4] = { DA(d, gp->ik), DA(d, gp->iv), { gp->ring, rl * 4 }, { gp->ring, (rl + (size_t) cells * kd) * 4 } };
            mtl_run(gp->k_store, sa, 4, &sp, sizeof(sp), NULL, 0, (kd * (uint32_t) T + 255) / 256, 256);
        }
        mtl_end();
        int * cp = mtl_contents(gp->cpos);
        for (int r = 0; r < T; ++r) cp[(pos0 + r0 + r) % cells] = pos0 + r0 + r;
    }
}

// the block on the GPU: final-normed hidden rows 1.. to hn, and the selector's projection of them to hs
static void gpu_hidden(dflash * d, int anchor, int pos, float * hn, float * hs) {
    struct df_gpu * gp = d->gp;
    const model * tm = d->tm;
    const int n = d->n_embd, B = d->block, cells = d->win - 1;
    const uint32_t D = (uint32_t) d->head_dim, H = (uint32_t) d->n_head, Hkv = (uint32_t) d->n_kv, U = (uint32_t) B;
    float * act = mtl_contents(gp->act);
    const double t0 = df_now();
    for (int t = 0; t < B; ++t) {
        const int tok = t == 0 ? anchor : d->mask_tok;
        dequant_row(tm->tok_embd.type, tm->tok_embd.data + (uint64_t) tok * tm->tok_embd.row_bytes, act + gp->h + (size_t) t * n, n);
    }
    d->t_emb += df_now() - t0;
    mtl_begin();
    for (int il = 0; il < d->n_layer; ++il) {
        const dg_layer * L = &gp->L[il];
        const size_t rl = (size_t) il * gp->ring_layer;
        g_norm(d, gp->h, &L->attn_norm, gp->xn, (uint32_t) n, U);
        g_mm(d, &L->attn_conv_proj, gp->xn, gp->dyn, U);
        g_conv(d, gp->xn, gp->dyn, &L->attn_conv_base, 0, gp->x1, false, U);
        g_mm(d, &L->wq, gp->x1, gp->q, U);
        g_mm(d, &L->wk, gp->x1, gp->k, U);
        g_mm(d, &L->wv, gp->x1, gp->v, U);
        g_qk(d, gp->q, &L->q_norm, H, (uint32_t) pos, U);
        g_qk(d, gp->k, &L->k_norm, Hkv, (uint32_t) pos, U);
        const df_attn_p ap = { D, H, Hkv, H * D, Hkv * D, (uint32_t) cells, (uint32_t) d->win, (uint32_t) pos, 1.0f / sqrtf((float) D) };
        const mtl_arg aa[7] = { DA(d, gp->q), { gp->ring, rl * 4 }, { gp->ring, (rl + (size_t) cells * Hkv * D) * 4 },
                                DA(d, gp->k), DA(d, gp->v), { gp->cpos, 0 }, DA(d, gp->ao) };
        if (gp->k_attn_m >= 0) {
            const df_attnm_p am = { D, H, Hkv, H * D, Hkv * D, (uint32_t) cells, (uint32_t) d->win, (uint32_t) pos, U, DF_ATTN_SPLITS, ap.scale };
            const mtl_arg am_a[8] = { aa[0], aa[1], aa[2], aa[3], aa[4], aa[5], aa[6], { gp->apart, 0 } };
            mtl_run2(gp->k_attn_m, am_a, 8, &am, sizeof(am), H, DF_ATTN_SPLITS, 128);
            const mtl_arg mg[2] = { { gp->apart, 0 }, aa[6] };
            mtl_run2(gp->k_attn_merge, mg, 2, &am, sizeof(am), H, U, 32);
        } else {
            mtl_run2(gp->k_attn, aa, 7, &ap, sizeof(ap), H, U, 128);
        }
        g_mm(d, &L->wo, gp->ao, gp->o, U);
        g_conv(d, gp->o, gp->dyn, &L->attn_conv_base, 1, gp->h, true, U);

        g_norm(d, gp->h, &L->ffn_norm, gp->xn, (uint32_t) n, U);
        g_mm(d, &L->ffn_conv_proj, gp->xn, gp->dyn, U);
        g_conv(d, gp->xn, gp->dyn, &L->ffn_conv_base, 0, gp->x1, false, U);
        g_mm(d, &L->gate, gp->x1, gp->fg, U);
        g_mm(d, &L->up, gp->x1, gp->fu, U);
        const uint32_t nf = U * (uint32_t) d->n_ff;
        const mtl_arg sa[3] = { DA(d, gp->fg), DA(d, gp->fu), DA(d, gp->fg) };
        mtl_run(gp->k_swiglu, sa, 3, &nf, sizeof(nf), NULL, 0, (nf + 255) / 256, 256);
        g_mm(d, &L->down, gp->fg, gp->o, U);
        g_conv(d, gp->o, gp->dyn, &L->ffn_conv_base, 1, gp->h, true, U);
    }
    g_norm(d, gp->h + (size_t) n, &gp->out_norm, gp->hn, (uint32_t) n, U - 1);
    g_mm(d, &gp->sel_hidden, gp->hn, gp->hs, U - 1);
    d->t_hid_gpu += mtl_end();
    memcpy(hn, act + gp->hn, (size_t) (B - 1) * n * sizeof(float));
    memcpy(hs, act + gp->hs, (size_t) (B - 1) * d->rank * sizeof(float));
}

// ---- entry points

void dflash_ingest(dflash * d, const float * taps, size_t tap_stride, int nr, int pos0) {
    const int n = d->n_embd, cells = d->win - 1;
    if (nr > cells) { taps += (size_t) (nr - cells) * n; pos0 += nr - cells; nr = cells; }
    if (nr <= 0) return;
    const bool g = use_gpu(d);
    if (g) gpu_ingest(d, taps, tap_stride, nr, pos0);
    if (!g || d->check) cpu_ingest(d, taps, tap_stride, nr, pos0);
}

void dflash_lang_reset(dflash * d) { d->n_text = d->n_high = 0; }

void dflash_lang_note(dflash * d, const int * toks, int n) {
    for (int i = 0; i < n; ++i) {
        if (toks[i] < 0 || toks[i] >= d->special_from) continue;
        d->n_text++;
        d->n_high += toks[i] >= d->nv_small;
    }
}

int dflash_vocab(const dflash * d) {
    return d->nv_small < d->nv_full && d->n_high * 100 <= 3 * d->n_text ? d->nv_small : d->nv_full;
}

int dflash_propose(dflash * d, int anchor, int pos, int * out, float * conf, dflash_lm_fn lm, void * ud) {
    const int n = d->n_embd, nd = d->block - 1;
    const int NV = d->nv_small < d->nv_full && d->n_high * 100 <= 3 * d->n_text ? d->nv_small : d->nv_full;
    float * hn = malloc((size_t) nd * n * 4), * hs = malloc((size_t) nd * d->rank * 4);
    const double t0 = df_now();
    if (use_gpu(d)) {
        gpu_hidden(d, anchor, pos, hn, hs);
        if (d->check) {   // Q4M_DF_CHECK=1: the CPU version alongside, and how far apart they are
            float * hc = malloc((size_t) nd * n * 4);
            cpu_hidden(d, anchor, pos, hc);
            double md = 0, mx = 0;
            for (size_t i = 0; i < (size_t) nd * n; ++i) { md = fmax(md, fabs(hc[i] - hn[i])); mx = fmax(mx, fabs(hc[i])); }
            fprintf(stderr, "dflash check at %d: GPU vs CPU hidden rows differ by at most %.2e (largest value %.2f)\n", pos, md, mx);
            free(hc);
        }
    } else {
        cpu_hidden(d, anchor, pos, hn);
        matmul(&d->sel_hidden, hn, nd, hs);
    }
    const double t1 = df_now();
    const int K = d->top_k < NV ? d->top_k : NV;
    float * lv = malloc((size_t) nd * K * 4);
    int * li = malloc((size_t) nd * K * sizeof(int));
    lm(ud, hn, nd, NV, K, lv, li);
    const double t2 = df_now();
    // the selector's walk: top_k candidates per row, scored by logit + predecessor . hidden . successor
    float * pv = malloc((size_t) d->rank * 4), * sv = malloc((size_t) d->rank * 4);
    int pred = anchor;
    for (int t = 0; t < nd; ++t) {
        const int * cand = li + (size_t) t * K;
        const float * cl = lv + (size_t) t * K;
        const int nc = K;
        dequant_row(d->sel_prev.type, d->sel_prev.data + (uint64_t) pred * d->sel_prev.row_bytes, pv, d->rank);
        for (int r = 0; r < d->rank; ++r) pv[r] *= hs[(size_t) t * d->rank + r];
        int best = 0;
        float best_s = -INFINITY, sc[64];
        for (int c = 0; c < nc; ++c) {
            dequant_row(d->sel_next.type, d->sel_next.data + (uint64_t) cand[c] * d->sel_next.row_bytes, sv, d->rank);
            float s = cl[c];
            for (int r = 0; r < d->rank; ++r) s += pv[r] * sv[r];
            sc[c] = s;
            if (s > best_s) { best_s = s; best = c; }
        }
        pred = cand[best];
        out[t] = pred;
        if (conf) {   // the chosen candidate's share of the softmax over the candidates' scores
            float z = 0;
            for (int c = 0; c < nc; ++c) z += expf(sc[c] - best_s);
            conf[t] = 1.0f / z;
        }
    }
    free(pv); free(sv); free(hn); free(hs); free(lv); free(li);
    if (d->prof) {
        d->t_hid += t1 - t0; d->t_lm += t2 - t1; d->t_sel += df_now() - t2;
        if (++d->n_prop % 16 == 0) {
            const double k = 1e3 / d->n_prop;
            fprintf(stderr, "dflash time per proposal over %d: draft layers %.2f ms (GPU %.2f, embeddings %.2f), "
                    "vocabulary scores %.2f ms (now %d tokens), selector %.2f ms\n", d->n_prop, d->t_hid * k,
                    d->t_hid_gpu * k, d->t_emb * k, d->t_lm * k, NV, d->t_sel * k);
        }
    }
    return nd;
}

