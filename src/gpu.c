#include "gpu.h"
#include <sys/sysctl.h>
#include <sys/mman.h>
#include <errno.h>
#include <signal.h>
#include <mach/mach.h>
#include <Accelerate/Accelerate.h>
#include "metal.h"
#include "ane.h"
#include "quant.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>

// a weight on the GPU: buffer + byte offset, and its matrix shape
typedef struct {
    mtl_buf * b;
    size_t   off;
    uint32_t type, ne0, ne1;
    uint64_t rb;
} gw;

// where one expert matrix comes from in the file, and where it goes inside a cache slot
typedef struct {
    const uint8_t * src;   // expert 0, in the mapping
    int      fd;           // the shard, opened again without the page cache
    uint64_t file_off;     // expert 0, in the shard file
    uint64_t bytes;        // per expert
    uint64_t slot_off;
    uint32_t type, ne0, ne1;
    uint64_t rb;
} exp_part;

typedef struct {
    gw hc_attn_norm, hc_attn_di, hc_attn_up, hc_ffn_norm, hc_ffn_di, hc_ffn_up;
    gw qkv_gate, beta_alpha, conv1d, dt, ssm_a, ssm_norm, ssm_out;
    gw wq, wk, wv, wo, q_norm, k_norm;
    gw idx_q, idx_k, idx_qn, idx_kn;
    gw ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv;
    gw router, shg, gate_sh, up_sh, down_sh;
    exp_part ex[3];        // gate, up, down
    int ia;                // index among the attention layers
} glayer;

typedef struct { uint64_t w_off; uint32_t x_off, y_off; } mv_entry;

#define ATT_SPLIT_T 8
#define ATT_SPLITS 32

// activation offsets, in floats, inside one scratch buffer
typedef struct {
    size_t R, xn, lo, hgate, mixed, out, qkvz, ba, conv, bg, o, qg, kx, vx, qr, ao, rlog, shl;
    size_t G, U, Hh, dd, ew, ple_emb, pkey, pval, pq, pgate, logits, iqp, ikp, iq, total;
} act_layout;

struct gpu_ctx {
    const model * m;
    int n_ctx, pos;

    mtl_buf * dense;
    mtl_buf * act;
    mtl_buf * slots;
    mtl_buf * gdn_conv, * gdn_state, * kv_k, * kv_v, * ple_hist, * snap;
    mtl_buf * idx_raw, * idx_pool;     // per attention layer: raw indexer keys [n_ctx] (Dq half or q8_0), pooled [nbs][Dq] float
    mtl_buf * iscore, * isel, * icnt;  // block scores [T][nbs], selected blocks [T][top_blocks], counts [T]
    uint32_t nbs, top_blocks;
    int k_idx_prep, k_idx_pool, k_idx_score, k_idx_select, k_attn_merge, k_topk;
    mtl_buf * tk_v[2], * tk_i[2];   // gpu_lm_topk's passes, made on first use
    mtl_buf * apart;                   // partial attention results [T <= 8][H][splits][D + 2]
    act_layout a;
    glayer L[MAX_LAYERS];
    gw hc_head_norm, hc_head_down, hc_head_up, output;

    // MTP draft: its head weights, the trunk residual it feeds on, the chain's own residual, its logits, and the
    // per-row logits and residuals of a verify batch
    gw mtp_eh_proj, mtp_enorm, mtp_hnorm, mtp_head_norm, mtp_head_down, mtp_head_up;
    mtl_buf * h_trunk, * mtp_h, * mtp_logits, * vh;
    int verify;              // a forward_chunk pass also writes per-row logits and h
    int has_mtp;
    int mtp_on;              // catch-up: every token the trunk reads also goes through the MTP layer
    // checking drafts: the recurrent state after each row but the last (GDN state and conv history, engram history),
    // so a check can keep any prefix of its rows without reading them again
    mtl_buf * rs_state, * rs_conv, * rs_ple;
    int rs_rows;             // rows the buffers hold (0 = none)
    int vpos0, vT, vtoks[GPU_VERIFY_ROWS], vprev[MAX_NGRAM];   // the last check: start, rows, tokens, n-gram window before
    // catch-up of a check is put off: it runs together with the next draft step (one MTP pass), or before the next
    // trunk pass. Tokens mpend_toks[0, mpend_n) at positions mpend_pos0.., h rows in b.mtp_hs.
    int mpend_n, mpend_pos0, mpend_toks[GPU_VERIFY_ROWS];
    int k_mtp_cat;

    // expert cache
    uint64_t slot_size;
    int n_slots, n_filled;
    int * slot_of;          // [n_layer * n_expert] -> slot or -1
    int * owner;            // [n_slots] -> layer * n_expert + expert
    uint64_t * last_use;    // [n_slots]
    int * use_score;        // [n_slots] tokens that routed this slot's expert in the last big chunk (0 = none)
    uint8_t * pf_flag;      // [n_slots] loaded by a prefetch and not used yet
    bool evict_mru;
    // Q4M_CACHE_POLICY=slru: a slot whose expert is used again while generating moves to a protected part (at most
    // Q4M_SLRU_PROT, default 0.8, of the slots); misses evict from the rest first, so experts read once (a prompt's,
    // a wrong guess-ahead) go before the ones decoding keeps coming back to
    bool slru;
    uint8_t * seg;          // [n_slots] 1 = protected
    uint8_t * uses;         // [n_slots] uses since loaded (capped)
    int n_prot, prot_cap;
    dispatch_group_t pend;  // background loads of the next layer's experts (prompt reading)
    dispatch_queue_t pend_q;
    int pend_e[256], pend_s[256], pend_n, pend_il;
    double pend_t;
    uint64_t tick;

    // this layer's routing
    int sel[16], sel_slot[16];
    mtl_buf * ent;          // batched expert products: gate, up, down entries of the current layer
    uint64_t ev;            // shared-event value at the start of the next token

    int k_norm, k_hc_act, k_hc_collapse, k_hc_combine, k_gdn_conv, k_gdn_step, k_gdn_step_r, k_mul_sigmoid;
    int k_attn_prep, k_attn_decode, k_swiglu, k_moe_sum, k_ple_gate, k_ple_apply, k_copy;

    // many-token path
    int T_max;
    mtl_buf * bact, * bint;  // float activations [T][...]; ints: pair ids, token ids, expert entries
    struct { size_t R, xn, lo, hgate, mixed, out, qkvz, ba, conv, bg, o, qg, kx, vx, qr, ao, rlog, shl,
                    G, Hh, U, dd, ew, ple_emb, pkey, pval, pq, pgate, pscale, logits, vlogits, iqp, ikp, iq, mtp_e, mtp_h, mtp_in, mtp_hs;
                    size_t R2, ple_emb2; } b;   // second R / ple_emb: the next chunk's inputs, staged while this one runs
    dispatch_group_t stage;  // staging of the next chunk's inputs (embedding rows, engram rows)
    dispatch_queue_t stage_q;
    int staged;              // 1: the next chunk's inputs are already in b.R2 / b.ple_emb2
    struct { size_t pair, ids, iota, ent, tiles; } bi;
    int b_small, b_tiles, b_small_pairs;
    int bk_norm, bk_hc_act, bk_hc_collapse, bk_hc_combine, bk_gdn_conv, bk_gdn_step, bk_gdn_step_r, bk_mul_sigmoid;
    int bk_attn_prep, bk_attn, bk_attn_m, bk_moe, bk_ple_gate, bk_ple_apply, bk_ple_scale, bk_ple_conv, bk_ple_hist;

    // Neural Engine (Q4M_ANE=dir of blk.<il>.mlmodelc): each recurrent layer's qkv+gate product for chunks of
    // exactly ane_T tokens; loaded in the background, used once ane_ready
    ane_model * ane[MAX_LAYERS];
    int ane_T;
    volatile int ane_ready;

    gpu_stats st;

    // block-draft taps (gpu_set_taps): the attention-side hc mix of a few layers, every row of the last pass
    int tap_of[MAX_LAYERS];  // layer -> tap index, -1 when none
    int n_tap;
    mtl_buf * taps;          // [n_tap][T_max][n_embd]
};

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

// ---- dense upload: first collect every tensor, then one buffer and one copy each

// a tensor is copied as is, or converted row by row (src_type -> dst->type) when it is uploaded
typedef struct { gw * dst; const void * src; uint64_t bytes; uint32_t src_type; uint64_t src_rb; int64_t rows; } upload;
typedef struct { upload * u; int n, cap; uint64_t total, saved; } upload_list;

// Q4M_DENSE: letters of the dense weights to store smaller on the GPU: 8 q8_0, 6 q6_K, b bf16/f16 -> iq4_nl;
// r the f32 router -> f16. The experts and the CPU's copy are untouched.
static const char * g_dense;
static bool dense_has(char c) { return g_dense && strchr(g_dense, c); }
// Q4M_KVQ8=1: the attention cache in q8_0 blocks (34 bytes per 32 values: half scale + 32 int8) instead of f16,
// 1.0625 bytes a value. The host and the CPU reference read the same switch (forward.c).
static int g_kvq8;
static size_t kv_row_bytes(const hparams * hp, int q8) {
    return q8 ? (size_t) hp->n_head_kv * (hp->head_dim / 32) * 34 : (size_t) hp->n_head_kv * hp->head_dim * 2;
}
// the indexer's raw keys use the same q8_0 blocks when Q4M_KVQ8 is set and Dq is a multiple of 32
static size_t idx_raw_row_bytes(const hparams * hp, int q8) {
    const size_t Dq = hp->idx_dim > 0 ? hp->idx_dim : 128;
    return q8 && Dq % 32 == 0 ? (Dq / 32) * 34 : Dq * 2;
}
// q8_0 by group: H hc mixers, O ssm_out, A attention, S shared expert, X the rest (ple, mtp)
static char g_grp = 'X';

static void up_conv(upload_list * ul, gw * dst, const void * src, uint32_t src_type, uint64_t src_rb, uint32_t type,
                    int64_t ne0, int64_t ne1, int64_t rows) {
    if (ul->n == ul->cap) { ul->cap = ul->cap ? 2 * ul->cap : 512; ul->u = realloc(ul->u, ul->cap * sizeof(upload)); }
    dst->off = ul->total;
    dst->type = type;
    dst->ne0 = (uint32_t) ne0;
    dst->ne1 = (uint32_t) ne1;
    dst->rb = gtype_row_bytes(type, ne0);
    const uint64_t bytes = dst->rb * rows;
    ul->u[ul->n++] = (upload) { dst, src, bytes, src_type, src_rb, rows };
    ul->total += (bytes + 255) / 256 * 256;
    ul->saved += src_rb * rows - bytes;
}

static void up_add(upload_list * ul, gw * dst, const void * src, uint64_t bytes, uint32_t type, int64_t ne0, int64_t ne1) {
    (void) bytes;
    up_conv(ul, dst, src, type, gtype_row_bytes(type, ne0), type, ne0, ne1, ne1);
}

static void up_w(upload_list * ul, gw * dst, const wmat * w) {
    const int64_t rows = w->ne1 * (w->ne2 ? w->ne2 : 1);
    const uint32_t t = w->type;
    const bool conv = w->ne0 % 32 == 0 && ((t == GT_Q8_0 && (dense_has('8') || dense_has(g_grp))) || (t == GT_Q6_K && dense_has('6')) ||
                                           ((t == GT_BF16 || t == GT_F16) && dense_has('b')));
    up_conv(ul, dst, w->data, t, w->row_bytes, conv ? GT_IQ4_NL : t, w->ne0, w->ne1, rows);
}

// a weight that a kernel reads as half, whatever the file stores (ple_apply's conv takes device const half *)
static void up_f16(upload_list * ul, gw * dst, const wmat * w) {
    const int64_t rows = w->ne1 * (w->ne2 ? w->ne2 : 1);
    up_conv(ul, dst, w->data, w->type, w->row_bytes, GT_F16, w->ne0, w->ne1, rows);
}

static void up_f(upload_list * ul, gw * dst, const float * p, int64_t n_in, int64_t n_rows) {
    up_add(ul, dst, p, (uint64_t) n_in * n_rows * 4, GT_F32, n_in, n_rows);
}

static void up_router(upload_list * ul, gw * dst, const float * p, int64_t n_in, int64_t n_rows) {
    up_conv(ul, dst, p, GT_F32, (uint64_t) n_in * 4, dense_has('r') ? GT_F16 : GT_F32, n_in, n_rows, n_rows);
}

// Converted weights are saved once to ~/.cache/q4m/dense-<hash>.bin and read back on later starts (converting
// takes ~20 s). Q4M_DENSE_CACHE=off turns that off. Bump DENSE_FORMAT when the conversion changes.
#define DENSE_FORMAT 1
static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    for (size_t i = 0; i < n; ++i) { h ^= ((const uint8_t *) p)[i]; h *= 1099511628211ull; }
    return h;
}
static bool dense_cache_path(const model * m, const upload_list * ul, char * out, size_t cap) {
    const char * off = getenv("Q4M_DENSE_CACHE"), * home = getenv("HOME");
    if (!ul->saved || (off && !strcmp(off, "off")) || !home) return false;
    uint64_t h = 1469598103934665603ull;
    const int fmt = DENSE_FORMAT;
    h = fnv(h, &fmt, sizeof(fmt));
    for (int i = 0; i < m->file.n_shards; ++i) h = fnv(h, &m->file.shards[i].size, sizeof(size_t));
    h = fnv(h, &m->file.n_tensors, sizeof(m->file.n_tensors));
    h = fnv(h, g_dense, strlen(g_dense));
    h = fnv(h, &ul->total, sizeof(ul->total));
    h = fnv(h, &ul->n, sizeof(ul->n));
    for (int i = 0; i < ul->n; ++i) h = fnv(h, &ul->u[i].dst->type, sizeof(ul->u[i].dst->type));
    snprintf(out, cap, "%s/.cache/q4m", home);
    mkdir(out, 0755);
    snprintf(out, cap, "%s/.cache/q4m/dense-%016llx.bin", home, (unsigned long long) h);
    return true;
}

// reads the whole file into dst in parallel; false unless it has exactly n bytes
static bool read_all(const char * path, uint8_t * dst, uint64_t n) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t) st.st_size != n) { close(fd); return false; }
    const uint64_t chunk = 64ull << 20;
    __block bool ok = true;
    dispatch_apply((size_t) ((n + chunk - 1) / chunk), DISPATCH_APPLY_AUTO, ^(size_t c) {
        const uint64_t o = c * chunk, len = n - o < chunk ? n - o : chunk;
        uint64_t done = 0;
        while (done < len) {
            const ssize_t r = pread(fd, dst + o + done, len - done, (off_t) (o + done));
            if (r <= 0) { ok = false; return; }
            done += (uint64_t) r;
        }
    });
    close(fd);
    return ok;
}

static void write_all(const char * path, const uint8_t * src, uint64_t n) {
    char tmp[1100];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE * f = fopen(tmp, "wb");
    if (!f) return;
    const bool ok = fwrite(src, 1, n, f) == n;
    if (fclose(f) == 0 && ok) rename(tmp, path); else unlink(tmp);
}

// one upload into dst: a copy, or rows converted in parallel
static void up_run(const upload * u, uint8_t * dst) {
    if (u->src_type == u->dst->type) { memcpy(dst, u->src, u->bytes); return; }
    const int64_t ne0 = u->dst->ne0, per = 64;
    dispatch_apply((size_t) ((u->rows + per - 1) / per), DISPATCH_APPLY_AUTO, ^(size_t c) {
        float * x = malloc((size_t) ne0 * sizeof(float));
        for (int64_t r = (int64_t) c * per; r < u->rows && r < (int64_t) (c + 1) * per; ++r) {
            const uint8_t * s = (const uint8_t *) u->src + (uint64_t) r * u->src_rb;
            uint8_t * d = dst + (uint64_t) r * u->dst->rb;
            if (u->src_type == GT_F32) memcpy(x, s, (size_t) ne0 * sizeof(float)); else dequant_row(u->src_type, s, x, ne0);
            if (u->dst->type == GT_IQ4_NL) quant_iq4_nl_row(x, d, ne0);
            else for (int64_t i = 0; i < ne0; ++i) { const uint16_t h = f32_to_fp16(x[i]); memcpy(d + 2 * i, &h, 2); }
        }
        free(x);
    });
}

// one uncached descriptor per shard, so expert loads are large direct SSD reads
static int g_nocache_fd[16] = { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };

static void locate(const model * m, const uint8_t * p, int * fd, uint64_t * off) {
    for (int i = 0; i < m->file.n_shards; ++i) {
        const gguf_shard * s = &m->file.shards[i];
        if (p >= s->base && p < s->base + s->size) {
            if (g_nocache_fd[i] < 0) {
                g_nocache_fd[i] = open(s->path, O_RDONLY);
                if (g_nocache_fd[i] >= 0 && !getenv("Q4M_PAGE_CACHE")) fcntl(g_nocache_fd[i], F_NOCACHE, 1);
            }
            *fd = g_nocache_fd[i];
            *off = (uint64_t) (p - s->base);
            return;
        }
    }
    *fd = -1;
    *off = 0;
}

// capture slots per layer in g->snap: the stages the CPU forward also captures, so Q4M gpucheck can name the first
// stage that differs. 0 hc_mixed_attn, 1 attention out, 2 hc_mixed (ffn input), 3 ffn_out, 4 l_last
#define G_SNAP_STAGES 5

static void set_part(const model * m, exp_part * e, const wmat * w, uint64_t slot_off) {
    locate(m, w->data, &e->fd, &e->file_off);
    e->src = w->data;
    e->type = w->type;
    e->ne0 = (uint32_t) w->ne0;
    e->ne1 = (uint32_t) w->ne1;
    e->rb = w->row_bytes;
    e->bytes = w->row_bytes * w->ne1;
    e->slot_off = slot_off;
}

static bool batch_init(gpu_ctx * g, int T_max);
static uint32_t hp_top_blocks(const gpu_ctx * g) { const hparams * hp = &g->m->hp; return hp->idx_block > 0 ? (uint32_t) (hp->idx_top_k / hp->idx_block) : 0; }

double gpu_ram_gb(void) {
    const char * e = getenv("Q4M_RAM_GB");
    if (e) return atof(e);
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) != 0 || !mem) return 18.0 * 1.073741824;
    return mem / 1e9;
}

static double pages_gb(const char * name) {
    unsigned int n = 0;
    size_t len = sizeof(n);
    return sysctlbyname(name, &n, &len, NULL, 0) == 0 ? (double) n * (double) vm_kernel_page_size / 1e9 : 0;
}

// sysctls rather than host_statistics64: macOS hands that one's callers old numbers when they ask often, and
// lock_more asks before every piece. Q4M_HOLD_GB leaves that much more to other apps (and tests low memory).
double gpu_mem_available_gb(void) {
    const char * h = getenv("Q4M_HOLD_GB");
    return pages_gb("vm.page_free_count") + pages_gb("vm.page_pageable_external_count") + pages_gb("vm.page_purgeable_count")
         - (h ? atof(h) : 0);
}

// this process's memory that is compressed or swapped out: it has to come back in before it can be locked
static double mem_swapped_gb(void) {
    task_vm_info_data_t t;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &t, &n) != KERN_SUCCESS) return 0;
    return (double) t.compressed / 1e9;
}

double gpu_ram_budget_gb(void) {
    const double ram = gpu_ram_gb();
    double b = ram - 8.05;   // 11.3 GB budget on an 18 GB Mac (memory for macOS, apps and file cache)
    if (b > 0.6 * ram) b = 0.6 * ram;
    return b;
}

gpu_ctx * gpu_create(const model * m, int n_ctx, double cache_gb) {
    const hparams * hp = &m->hp;

    mtl_info mi;
    if (!mtl_init(&mi)) return NULL;

    gpu_ctx * g = calloc(1, sizeof(*g));
    g->m = m;
    g->n_ctx = n_ctx;
    const int n = hp->n_embd, hcd = hp->hc * n;

    upload_list ul = {0};
    g_dense = getenv("Q4M_DENSE");
    if (g_dense && !strcmp(g_dense, "off")) g_dense = NULL;
    { const char * e = getenv("Q4M_KVQ8"); g_kvq8 = e && strcmp(e, "0") && hp->head_dim == 256; }
    int n_attn = 0;
    uint64_t slot = 0;
    for (int il = 0; il < hp->n_layer_all; ++il) {
        const layer_w * W = &m->layers[il];
        glayer * L = &g->L[il];
        up_f(&ul, &L->hc_attn_norm, W->hc_attn_norm, hcd, 1);
        g_grp = 'H';
        up_w(&ul, &L->hc_attn_di, &W->hc_attn_down_inject);
        up_w(&ul, &L->hc_attn_up, &W->hc_attn_up);
        up_f(&ul, &L->hc_ffn_norm, W->hc_ffn_norm, hcd, 1);
        up_w(&ul, &L->hc_ffn_di, &W->hc_ffn_down_inject);
        up_w(&ul, &L->hc_ffn_up, &W->hc_ffn_up);
        if (W->recurrent) {
            g_grp = 'X';
            up_w(&ul, &L->qkv_gate, &W->qkv_gate);
            up_w(&ul, &L->beta_alpha, &W->beta_alpha);
            up_f(&ul, &L->conv1d, W->conv1d, hp->d_conv, hp->conv_dim);
            up_f(&ul, &L->dt, W->dt_bias, hp->n_v_heads, 1);
            up_f(&ul, &L->ssm_a, W->ssm_a, hp->n_v_heads, 1);
            up_f(&ul, &L->ssm_norm, W->ssm_norm, hp->d_state, 1);
            g_grp = 'O';
            up_w(&ul, &L->ssm_out, &W->ssm_out);
            g_grp = 'X';
        } else {
            L->ia = n_attn++;
            g_grp = 'A';
            up_w(&ul, &L->wq, &W->wq);
            up_w(&ul, &L->wk, &W->wk);
            up_w(&ul, &L->wv, &W->wv);
            up_w(&ul, &L->wo, &W->wo);
            g_grp = 'X';
            up_f(&ul, &L->q_norm, W->q_norm, hp->head_dim, 1);
            up_f(&ul, &L->k_norm, W->k_norm, hp->head_dim, 1);
            if (W->qsa) {
                up_w(&ul, &L->idx_q, &W->idx_q);
                up_w(&ul, &L->idx_k, &W->idx_k);
                up_f(&ul, &L->idx_qn, W->idx_qn, hp->idx_dim, 1);
                up_f(&ul, &L->idx_kn, W->idx_kn, hp->idx_dim, 1);
            }
        }
        if (W->ple) {
            up_w(&ul, &L->ple_key, &W->ple_key);
            up_w(&ul, &L->ple_value, &W->ple_value);
            up_f(&ul, &L->ple_nk, W->ple_norm_key, hcd, 1);
            up_f(&ul, &L->ple_nq, W->ple_norm_query, hcd, 1);
            up_f(&ul, &L->ple_nc, W->ple_norm_conv, hcd, 1);
            up_f16(&ul, &L->ple_conv, &W->ple_conv1d);
        }
        up_router(&ul, &L->router, W->router, n, hp->n_expert);
        up_f(&ul, &L->shg, W->shexp_gate, n, 1);
        g_grp = 'S';
        up_w(&ul, &L->gate_sh, &W->gate_shexp);
        up_w(&ul, &L->up_sh, &W->up_shexp);
        up_w(&ul, &L->down_sh, &W->down_shexp);
        g_grp = 'X';

        set_part(m, &L->ex[0], &W->gate_exps, 0);
        set_part(m, &L->ex[1], &W->up_exps, (L->ex[0].bytes + 255) / 256 * 256);
        set_part(m, &L->ex[2], &W->down_exps, L->ex[1].slot_off + (L->ex[1].bytes + 255) / 256 * 256);
        const uint64_t need = L->ex[2].slot_off + (L->ex[2].bytes + 255) / 256 * 256;
        if (need > slot) slot = need;
    }
    up_f(&ul, &g->hc_head_norm, m->hc_head_norm, hcd, 1);
    g_grp = 'H';
    up_w(&ul, &g->hc_head_down, &m->hc_head_down);
    up_w(&ul, &g->hc_head_up, &m->hc_head_up);
    g_grp = 'X';
    up_w(&ul, &g->output, &m->output);
    g->has_mtp = hp->n_layer_all > hp->n_layer;
    if (g->has_mtp) {
        up_w(&ul, &g->mtp_eh_proj, &m->mtp_eh_proj);
        up_f(&ul, &g->mtp_enorm, m->mtp_enorm, n, 1);
        up_f(&ul, &g->mtp_hnorm, m->mtp_hnorm, hcd, 1);
        up_f(&ul, &g->mtp_head_norm, m->mtp_head_norm, hcd, 1);
        up_w(&ul, &g->mtp_head_down, &m->mtp_head_down);
        up_w(&ul, &g->mtp_head_up, &m->mtp_head_up);
    }

    const double t0 = now_s();
    g->dense = mtl_alloc(ul.total);
    if (!g->dense) { fprintf(stderr, "gpu: cannot allocate %.2f GB for dense weights\n", ul.total / 1e9); return NULL; }
    uint8_t * dst = mtl_contents(g->dense);
    const upload * U = ul.u;
    mtl_buf * dense = g->dense;
    char cpath[1024];
    const bool cached = dense_cache_path(m, &ul, cpath, sizeof(cpath));
    const bool from_file = cached && read_all(cpath, dst, ul.total);
    dispatch_apply((size_t) ul.n, DISPATCH_APPLY_AUTO, ^(size_t i) {
        if (!from_file) up_run(&U[i], dst + U[i].dst->off);
        U[i].dst->b = dense;
    });
    if (cached && !from_file) write_all(cpath, dst, ul.total);
    fprintf(stderr, "gpu: %.2f GB of dense weights uploaded in %.1f s", ul.total / 1e9, now_s() - t0);
    if (ul.saved) fprintf(stderr, " (stored smaller with Q4M_DENSE=%s: %.2f GB saved%s)", g_dense, ul.saved / 1e9,
                          from_file ? ", read from the saved copy" : cached ? ", copy saved for next time" : "");
    fprintf(stderr, "\n");
    g->st.dense_gb = ul.total / 1e9;
    free(ul.u);

    // expert cache
    g->slot_size = slot;
    const int n_total = hp->n_layer_all * hp->n_expert;
    if (cache_gb < 0) {
        // what is left of the budget after the dense weights, the context and the activations (~0.5 GB)
        const char * be = getenv("Q4M_BUDGET_GB");
        double budget = be ? atof(be) : gpu_ram_budget_gb();
        // and within what the GPU may keep resident (macOS: ~83% of memory on this Mac), less 1 GB for the rest
        const double ws = getenv("Q4M_RAM_GB") ? 0.83 * gpu_ram_gb() : mi.max_working_set / 1e9;
        if (ws > 0 && budget > ws - 1.0) budget = ws - 1.0;
        if (gpu_ram_gb() < 15.0)
            fprintf(stderr, "gpu: this Mac has %.0f GB of memory; the model needs about 16 GB, expect heavy swapping\n", gpu_ram_gb());
        const double Dq = hp->idx_dim > 0 ? hp->idx_dim : 128, blk = hp->idx_block > 0 ? hp->idx_block : 4;
        const double ctx_gb = (double) n_attn * n_ctx * (2.0 * hp->n_head_kv * hp->head_dim * (g_kvq8 ? 34.0 / 32.0 : 2.0) + (double) idx_raw_row_bytes(hp, g_kvq8) + Dq * 4 / blk) / 1e9
                            + 512.0 * n_ctx / blk * 4 / 1e9;
        cache_gb = budget - g->st.dense_gb - ctx_gb - 0.5;   // no upper cap: n_slots stops at all experts
        if (cache_gb < 2.0) cache_gb = 2.0;
        fprintf(stderr, "gpu: memory budget %.1f GB (%s, %.0f GB of memory)\n", budget,
                be ? "Q4M_BUDGET_GB" : "default", gpu_ram_gb());
    }
    g->n_slots = (int) (cache_gb * 1e9 / slot);
    if (g->n_slots > n_total) g->n_slots = n_total;
    if (g->n_slots < 2 * hp->n_expert_used) g->n_slots = 2 * hp->n_expert_used;
    g->slots = mtl_alloc((size_t) g->n_slots * slot);
    if (!g->slots) { fprintf(stderr, "gpu: cannot allocate the expert cache\n"); return NULL; }
    g->slot_of = malloc(n_total * sizeof(int));
    for (int i = 0; i < n_total; ++i) g->slot_of[i] = -1;
    g->owner = malloc(g->n_slots * sizeof(int));
    g->last_use = calloc(g->n_slots, sizeof(uint64_t));
    g->use_score = calloc(g->n_slots, sizeof(int));
    g->pf_flag = calloc(g->n_slots, 1);
    g->seg = calloc(g->n_slots, 1);
    g->uses = calloc(g->n_slots, 1);
    {
        const char * cp = getenv("Q4M_CACHE_POLICY");
        g->slru = cp && !strcmp(cp, "slru");
        const char * pe = getenv("Q4M_SLRU_PROT");
        const double f = pe ? atof(pe) : 0.8;
        g->prot_cap = (int) (g->n_slots * (f < 0 ? 0 : f > 0.95 ? 0.95 : f));
        if (g->slru) fprintf(stderr, "gpu: expert cache keeps experts used again in a protected part of %d slots\n", g->prot_cap);
    }
    g->pend = dispatch_group_create();
    g->pend_q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    g->st.n_slots = g->n_slots;
    g->st.cache_gb = (double) g->n_slots * slot / 1e9;
    fprintf(stderr, "gpu: expert cache %d slots x %.2f MB = %.2f GB (%.0f%% of all experts)\n",
            g->n_slots, slot / 1e6, g->st.cache_gb, 100.0 * g->n_slots / n_total);

    // activations
    act_layout * a = &g->a;
    size_t o = 0;
#define A(f, cnt) do { a->f = o; o += ((size_t) (cnt) + 63) / 64 * 64; } while (0)
    const int ff = hp->n_ff_exp > hp->n_ff_shexp ? hp->n_ff_exp : hp->n_ff_shexp;
    const int NU1 = hp->n_expert_used + 1;
    A(R, hcd); A(xn, hcd); A(lo, 1024); A(hgate, hcd); A(mixed, n); A(out, n);
    A(qkvz, hp->conv_dim + hp->value_dim); A(ba, 2 * hp->n_v_heads); A(conv, hp->conv_dim); A(bg, 2 * hp->n_v_heads);
    A(o, hp->value_dim); A(qg, 2 * hp->n_head * hp->head_dim); A(kx, hp->n_head_kv * hp->head_dim);
    A(vx, hp->n_head_kv * hp->head_dim); A(qr, hp->n_head * hp->head_dim); A(ao, hp->n_head * hp->head_dim);
    A(rlog, hp->n_expert); A(shl, 4); A(G, NU1 * ff); A(U, NU1 * ff); A(Hh, NU1 * ff); A(dd, NU1 * n);
    A(ew, 16); A(ple_emb, hp->ple_n_heads * hp->ple_head_dim); A(pkey, hcd); A(pval, n); A(pq, hcd); A(pgate, 16);
    A(logits, hp->n_vocab); A(iqp, 4 * 128); A(ikp, 128); A(iq, 32 * 128);
#undef A

    g->h_trunk = mtl_alloc((size_t) hcd * 4);
    g->mtp_h = mtl_alloc((size_t) hcd * 4);
    g->mtp_logits = mtl_alloc((size_t) hp->n_vocab * 4);
    g->vh = mtl_alloc((size_t) GPU_VERIFY_ROWS * hcd * 4);
    if (!g->h_trunk || !g->mtp_h || !g->mtp_logits || !g->vh) {
        fprintf(stderr, "gpu: cannot allocate the draft buffers\n");
        return NULL;
    }
    a->total = o;
    g->act = mtl_alloc(o * 4);

    // per-sequence state
    g->gdn_conv  = mtl_alloc((size_t) hp->n_layer * (hp->d_conv - 1) * hp->conv_dim * 4);
    g->gdn_state = mtl_alloc((size_t) hp->n_layer * hp->n_v_heads * hp->d_state * hp->d_state * 4);
    g->kv_k = mtl_alloc((size_t) (n_attn ? n_attn : 1) * n_ctx * kv_row_bytes(hp, g_kvq8));
    g->kv_v = mtl_alloc((size_t) (n_attn ? n_attn : 1) * n_ctx * kv_row_bytes(hp, g_kvq8));
    if (!g->kv_k || !g->kv_v) { fprintf(stderr, "gpu: cannot allocate the attention cache\n"); return NULL; }
    {
        const int blk = hp->idx_block > 0 ? hp->idx_block : 4, Dq = hp->idx_dim > 0 ? hp->idx_dim : 128;
        g->nbs = ((uint32_t) (n_ctx / blk) + 32) / 32 * 32;
        g->top_blocks = hp->idx_block > 0 ? (uint32_t) (hp->idx_top_k / hp->idx_block) : 0;
        // debugging: attend to every cell. (Was Q4M_DENSE, which since 2026-12-12 also names the smaller dense
        // weights that serve sets by default: sparse attention was off in serve until this was renamed.)
        if (getenv("Q4M_DENSE_ATTN")) g->top_blocks = 1u << 30;
        const int na = n_attn ? n_attn : 1;
        g->idx_raw = mtl_alloc((size_t) na * n_ctx * idx_raw_row_bytes(hp, g_kvq8));
        g->idx_pool = mtl_alloc((size_t) na * g->nbs * Dq * 4);
        memset(mtl_contents(g->idx_pool), 0, mtl_size(g->idx_pool));
        if (!g->idx_raw || !g->idx_pool) return NULL;
        fprintf(stderr, "gpu: context %d tokens: attention cache %.2f GB, indexer %.2f GB\n", n_ctx,
                2.0 * na * n_ctx * kv_row_bytes(hp, g_kvq8) / 1e9, (mtl_size(g->idx_raw) + mtl_size(g->idx_pool)) / 1e9);
    }
    g->ple_hist = mtl_alloc((size_t) (hp->ple_kernel - 1) * hp->ple_ngram * hcd * 4);
    g->snap = mtl_alloc((size_t) hp->n_layer * G_SNAP_STAGES * hcd * 4);
    g->ent = mtl_alloc(64 * sizeof(mv_entry));
    g->ev = mtl_event_value();
    memset(mtl_contents(g->gdn_conv), 0, mtl_size(g->gdn_conv));
    memset(mtl_contents(g->gdn_state), 0, mtl_size(g->gdn_state));
    memset(mtl_contents(g->ple_hist), 0, mtl_size(g->ple_hist));

    g->k_norm = mtl_kernel("rmsnorm_g");
    g->k_hc_act = mtl_kernel("hc_act");
    g->k_hc_collapse = mtl_kernel("hc_collapse");
    g->k_hc_combine = mtl_kernel("hc_combine");
    g->k_gdn_conv = mtl_kernel("gdn_conv");
    g->k_gdn_step = mtl_kernel("gdn_step");
    g->k_gdn_step_r = getenv("Q4M_OLD_GDN") ? -1 : mtl_kernel("gdn_step_r");
    g->k_mul_sigmoid = mtl_kernel("mul_sigmoid");
    g->k_attn_prep = mtl_kernel("attn_prep");
    g->k_attn_decode = mtl_kernel("attn_decode");
    g->k_swiglu = mtl_kernel("swiglu");
    g->k_moe_sum = mtl_kernel("moe_sum");
    g->k_ple_gate = mtl_kernel("ple_gate");
    g->k_ple_apply = mtl_kernel("ple_apply");
    g->k_copy = mtl_kernel("copy_f32");
    g->k_mtp_cat = mtl_kernel("mtp_concat");
    g->k_idx_prep = mtl_kernel("idx_prep_b");
    g->k_idx_pool = mtl_kernel("idx_pool_b");
    g->k_idx_score = mtl_kernel("idx_score_b");
    g->k_idx_select = mtl_kernel("idx_select_b");
    g->k_attn_merge = mtl_kernel("attn_merge");
    g->k_topk = mtl_kernel("topk_pass");
    if (g->k_idx_select < 0 || g->k_attn_merge < 0) return NULL;
    g->apart = mtl_alloc((size_t) ATT_SPLIT_T * hp->n_head * ATT_SPLITS * (hp->head_dim + 2) * 4);
    if (g->k_norm < 0 || g->k_ple_apply < 0 || g->k_copy < 0) return NULL;
    // how many prompt tokens go through the batch path at once: a bigger tile uses each expert for more tokens,
    // which pays off in the matmul tiles, but it needs more activation memory
    int t_max = 1024;
    const char * tm = getenv("Q4M_TMAX");
    if (tm && atoi(tm) >= 32 && atoi(tm) <= 4096) t_max = atoi(tm);
    if (!batch_init(g, t_max)) return NULL;
    g->iscore = mtl_alloc((size_t) g->T_max * g->nbs * 4);
    g->isel = mtl_alloc((size_t) g->T_max * (hp_top_blocks(g) ? hp_top_blocks(g) : 1) * 4);
    g->icnt = mtl_alloc((size_t) g->T_max * 4);
    if (!g->iscore || !g->isel || !g->icnt) return NULL;

    const char * ane_dir = getenv("Q4M_ANE");
    if (ane_dir && *ane_dir && strcmp(ane_dir, "off") != 0) {
        g->ane_T = getenv("Q4M_ANE_T") ? atoi(getenv("Q4M_ANE_T")) : 1024;
        char * dir = strdup(ane_dir);
        const bool wait = getenv("Q4M_ANE_WAIT") != NULL;
        dispatch_block_t load = ^{
            const double t0 = now_s();
            int n_ok = 0, n_want = 0;
            for (int il = 0; il < hp->n_layer; ++il) {
                if (!m->layers[il].recurrent) continue;
                char p[2048];
                snprintf(p, sizeof p, "%s/blk.%d.mlmodelc", dir, il);
                n_want++;
                if ((g->ane[il] = ane_load(p))) n_ok++;
            }
            if (n_ok == n_want) g->ane_ready = 1;
            fprintf(stderr, "gpu: Neural Engine: %d of %d layers loaded in %.1f s%s\n", n_ok, n_want, now_s() - t0,
                    n_ok == n_want ? "" : " (not used)");
            free(dir);
        };
        if (wait) load(); else dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), load);
    }
    return g;
}

// ---- wired memory (gpu.h). One pair of buffers per process; everything below runs on lk.q except the flags.
#define LOCK_PIECE (256ull << 20)
static struct {
    dispatch_queue_t q;
    dispatch_source_t src, test[2];
    mtl_buf * buf[2];
    size_t done[2];             // bytes locked from the start of each buffer
    _Atomic bool busy, stop;    // a request is running; let go as soon as possible
    _Atomic bool full;          // everything is locked
    bool told;                  // the first result was logged
} lk;

static void lock_release(const char * why) {
    size_t n = 0;
    for (int i = 0; i < 2; ++i) {
        if (lk.done[i]) munlock(mtl_contents(lk.buf[i]), lk.done[i]);
        n += lk.done[i];
        lk.done[i] = 0;
    }
    lk.full = false;
    if (n) fprintf(stderr, "gpu: %s: unlocked %.2f GB\n", why, n / 1e9);
}

static void lock_more(void) {
    size_t before = 0, now = 0, total = 0;
    const char * why = NULL;
    for (int i = 0; i < 2; ++i) before += lk.done[i];
    for (int i = 0; i < 2 && !why; ++i) {
        const size_t size = mtl_size(lk.buf[i]);
        while (lk.done[i] < size && !why) {
            const size_t len = size - lk.done[i] < LOCK_PIECE ? size - lk.done[i] : LOCK_PIECE;
            if (lk.stop) why = "memory pressure";
            else if (gpu_mem_available_gb() < GPU_MEM_RESERVE_GB + len / 1e9) why = "not enough free memory";
            else if (mlock((uint8_t *) mtl_contents(lk.buf[i]) + lk.done[i], len) != 0) why = strerror(errno);
            else lk.done[i] += len;
        }
    }
    for (int i = 0; i < 2; ++i) { now += lk.done[i]; total += mtl_size(lk.buf[i]); }
    if (now != before || (why && !lk.told))
        fprintf(stderr, "gpu: %.2f of %.2f GB locked in memory%s%s, %.1f GB still available\n", now / 1e9, total / 1e9,
                why ? "; stopped: " : "", why ? why : "", gpu_mem_available_gb());
    lk.told = true;
    lk.full = now == total;
}

static void lock_pressure(bool critical) {
    if (!critical && lk.busy) return;
    lk.stop = true;
    dispatch_async(lk.q, ^{ lock_release(critical ? "critical memory pressure" : "memory pressure while idle"); });
}

void gpu_lock_start(gpu_ctx * g) {
    if (lk.q || (getenv("Q4M_LOCK") && !strcmp(getenv("Q4M_LOCK"), "0"))) return;
    lk.buf[0] = g->dense;
    lk.buf[1] = g->slots;
    lk.q = dispatch_queue_create("q4m.lock", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    lk.src = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
                                    DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
                                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0));
    if (lk.src) {
        dispatch_source_set_event_handler(lk.src, ^{
            lock_pressure(dispatch_source_get_data(lk.src) & DISPATCH_MEMORYPRESSURE_CRITICAL);
        });
        dispatch_activate(lk.src);
    }
    if (getenv("Q4M_LOCK_TEST")) {   // SIGUSR1 stands in for a warning, SIGUSR2 for critical pressure
        for (int k = 0; k < 2; ++k) {
            signal(k ? SIGUSR2 : SIGUSR1, SIG_IGN);
            dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, k ? SIGUSR2 : SIGUSR1, 0,
                                                         dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0));
            dispatch_source_set_event_handler(t, ^{ lock_pressure(k == 1); });
            dispatch_activate(t);
            lk.test[k] = t;
        }
    }
    dispatch_async(lk.q, ^{ lock_more(); });
}

void gpu_lock_busy(gpu_ctx * g, bool busy) {
    (void) g;
    if (!lk.q) return;
    lk.busy = busy;
    if (!busy || lk.full) return;
    int level = 0;   // 1 normal, 2 warning, 4 critical
    size_t len = sizeof(level);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, NULL, 0) != 0 || level != 1) return;
    if (gpu_mem_available_gb() < GPU_MEM_RESERVE_GB + mem_swapped_gb()) return;
    lk.stop = false;
    dispatch_async(lk.q, ^{ lock_more(); });
}

void gpu_free(gpu_ctx * g) {
    if (!g) return;
    for (int i = 0; i < MAX_LAYERS; ++i) ane_free(g->ane[i]);
    for (int i = 0; i < 2; ++i) { if (g->tk_v[i]) mtl_free(g->tk_v[i]); if (g->tk_i[i]) mtl_free(g->tk_i[i]); }
    mtl_free(g->dense); mtl_free(g->act); mtl_free(g->slots);
    mtl_free(g->gdn_conv); mtl_free(g->gdn_state); mtl_free(g->kv_k); mtl_free(g->kv_v);
    mtl_free(g->ple_hist); mtl_free(g->snap); if (g->taps) mtl_free(g->taps);
    if (g->rs_rows) { mtl_free(g->rs_state); mtl_free(g->rs_conv); mtl_free(g->rs_ple); } mtl_free(g->ent); mtl_free(g->bact); mtl_free(g->bint);
    mtl_free(g->idx_raw); mtl_free(g->idx_pool); mtl_free(g->iscore); mtl_free(g->isel); mtl_free(g->icnt); mtl_free(g->apart);
    free(g->slot_of); free(g->owner); free(g->last_use); free(g->use_score); free(g->pf_flag); free(g->seg); free(g->uses);
    free(g);
}

gpu_stats gpu_get_stats(const gpu_ctx * g) {
    gpu_stats s = g->st;
    s.dispatches = mtl_dispatch_count();
    return s;
}

// ---- encoding helpers

// Q4M_SKIP=letters (timing experiments only, wrong output): leave out h hc mixers, g gdn, a attention,
// e routed experts, s shared expert, c combines/sums, r router, p ple
static const char * g_skip;
static bool skip(char c) { return g_skip && strchr(g_skip, c); }
// Q4M_PROF categories: hc mixers, gdn, attention, combines, router, experts, ple, other
const char gpu_prof_cats[] = "hgacrxpoQCNSOEDsPIK";
static void PM(char c) { mtl_prof_mark((int) (strchr(gpu_prof_cats, c) - gpu_prof_cats)); }

static inline mtl_arg A(gpu_ctx * g, size_t off) { return (mtl_arg) { g->act, off * 4 }; }
static inline mtl_arg W(const gw * w) { return (mtl_arg) { w->b, w->off }; }

static void mv(gpu_ctx * g, const gw * w, size_t x, size_t y) {
    mtl_matvec(w->type, w->b, w->off, w->rb, w->ne0, w->ne1, g->act, x * 4, g->act, y * 4);
}

typedef struct { uint32_t n, x_stride, y_stride, w_stride, has_w, l2; float eps; } norm_params;
typedef struct { uint32_t n, hc, n_lo; } hc_params;

static void norm(gpu_ctx * g, mtl_arg x, mtl_arg w, mtl_arg y, uint32_t n, uint32_t groups,
                 uint32_t xs, uint32_t ys, uint32_t ws, bool has_w, bool l2) {
    const norm_params p = { n, xs, ys, ws, has_w, l2, g->m->hp.eps };
    const mtl_arg args[3] = { x, w, y };
    mtl_run(g->k_norm, args, 3, &p, sizeof(p), NULL, 0, groups, n >= 256 ? 256 : 128);
}

static uint32_t groups_of(uint32_t n, uint32_t tg) { return (n + tg - 1) / tg; }

// the hc mixer: R -> mixed, inject logits left at lo + hc_lr
static void enc_hc_mix(gpu_ctx * g, const gw * wn, const gw * wdi, const gw * wup) {
    if (skip('h')) return;
    const hparams * hp = &g->m->hp;
    const uint32_t n = hp->n_embd;
    norm(g, A(g, g->a.R), W(wn), A(g, g->a.xn), n, hp->hc, n, n, n, true, false);
    mv(g, wdi, g->a.xn, g->a.lo);
    const hc_params p = { n, hp->hc, hp->hc_lr };
    const mtl_arg a1[1] = { A(g, g->a.lo) };
    mtl_run(g->k_hc_act, a1, 1, &p, sizeof(p), NULL, 0, groups_of(hp->hc_lr + hp->hc, 256), 256);
    mv(g, wup, g->a.lo, g->a.hgate);
    const mtl_arg a2[3] = { A(g, g->a.xn), A(g, g->a.hgate), A(g, g->a.mixed) };
    mtl_run(g->k_hc_collapse, a2, 3, &p, sizeof(p), NULL, 0, groups_of(n, 256), 256);
}

static void enc_hc_combine(gpu_ctx * g) {
    if (skip('c')) return;
    const hparams * hp = &g->m->hp;
    const hc_params p = { hp->n_embd, hp->hc, hp->hc_lr };
    const mtl_arg a[3] = { A(g, g->a.R), A(g, g->a.out), A(g, g->a.lo + hp->hc_lr) };
    mtl_run(g->k_hc_combine, a, 3, &p, sizeof(p), NULL, 0, groups_of(hp->n_embd * hp->hc, 256), 256);
}

static void enc_gdn(gpu_ctx * g, int il) {
    if (skip('g')) return;
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const uint32_t S = hp->d_state, C = hp->conv_dim;
    mtl_group_begin();
    mv(g, &L->qkv_gate, g->a.mixed, g->a.qkvz);
    mv(g, &L->beta_alpha, g->a.mixed, g->a.ba);
    mtl_group_end();
    PM('Q');

    struct { uint32_t C, K, Hv; } cp = { C, hp->d_conv, hp->n_v_heads };
    const mtl_arg ca[8] = {
        A(g, g->a.qkvz), { g->gdn_conv, (size_t) il * (hp->d_conv - 1) * C * 4 }, W(&L->conv1d), A(g, g->a.conv),
        A(g, g->a.ba), W(&L->dt), W(&L->ssm_a), A(g, g->a.bg),
    };
    mtl_run(g->k_gdn_conv, ca, 8, &cp, sizeof(cp), NULL, 0, groups_of(C, 256), 256);
    PM('C');

    // L2 norm of the q and k heads, which sit next to each other
    norm(g, A(g, g->a.conv), A(g, g->a.conv), A(g, g->a.conv), S, 2 * hp->n_k_heads, S, S, 0, false, true);
    PM('N');

    const uint32_t Hv = hp->n_v_heads;
    const mtl_arg state = { g->gdn_state, (size_t) il * Hv * S * S * 4 };
    if (S == 128 && g->k_gdn_step_r >= 0) {   // the many-token kernel with one token: the state read and written once
        struct { uint32_t S, Hk, Hv, T, C, key_dim, o_stride; float scale; uint32_t snap_rows, snap_stride; } sp =
            { S, hp->n_k_heads, Hv, 1, C, hp->key_dim, hp->value_dim, 1.0f / sqrtf((float) S), 0, 0 };
        const mtl_arg sa[5] = { A(g, g->a.conv), A(g, g->a.bg), state, A(g, g->a.o), state };
        mtl_run(g->k_gdn_step_r, sa, 5, &sp, sizeof(sp), NULL, 0, Hv * 4, 128);
    } else {
        struct { uint32_t S, Hk; float scale; } sp = { S, hp->n_k_heads, 1.0f / sqrtf((float) S) };
        const mtl_arg sa[6] = {
            A(g, g->a.conv), A(g, g->a.conv + hp->key_dim), A(g, g->a.conv + 2 * hp->key_dim), A(g, g->a.bg), state, A(g, g->a.o),
        };
        mtl_run(g->k_gdn_step, sa, 6, &sp, sizeof(sp), &Hv, sizeof(Hv), Hv, S);
    }
    PM('S');

    norm(g, A(g, g->a.o), W(&L->ssm_norm), A(g, g->a.o), S, Hv, S, S, 0, true, false);
    const uint32_t vd = hp->value_dim;
    const mtl_arg ma[2] = { A(g, g->a.o), A(g, g->a.qkvz + C) };
    mtl_run(g->k_mul_sigmoid, ma, 2, &vd, sizeof(vd), NULL, 0, groups_of(vd, 256), 256);
    PM('N');
    mv(g, &L->ssm_out, g->a.o, g->a.out);
}

typedef struct { uint32_t D, H, Hkv, rope_dim, pos, n_kv; float base, eps, scale; } attn_params;
typedef struct { uint32_t D, H, Hkv, rope_dim, pos0, T, n_ctx, blk, top_blocks, sel_stride, n_split, kv_q8; float base, eps, scale; } battn_params;
typedef struct { uint32_t H, Dq, rope_dim, pos0, T, blk, top_blocks, nb_stride, sel_stride, raw_q8; float base, eps, scale; } idx_params;

// sparse-attention indexer and attention for T tokens at g->pos. buf holds the activations: qp, kp the
// projections ([T][H*Dq], [T][Dq]), iq room for 32 query rows per tile; qg, kx, vx, qr, ao as in attention
static void enc_index(gpu_ctx * g, int il, mtl_buf * buf, size_t qp, size_t kp, size_t iq, uint32_t T) {
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const uint32_t H = hp->idx_heads, Dq = hp->idx_dim;
    const size_t raw_off = (size_t) L->ia * g->n_ctx * idx_raw_row_bytes(hp, g_kvq8), pool_off = (size_t) L->ia * g->nbs * Dq * 4;
    const idx_params p = { H, Dq, hp->rope_dim, (uint32_t) g->pos, T, hp->idx_block, g->top_blocks, g->nbs, g->top_blocks,
                           (uint32_t) (g_kvq8 && Dq % 32 == 0), hp->rope_base, hp->eps, 1.0f / sqrtf((float) Dq) };
    const mtl_arg pa[5] = { { buf, qp * 4 }, { buf, kp * 4 }, W(&L->idx_qn), { buf, iq * 4 }, { g->idx_raw, raw_off } };
    mtl_run2(g->k_idx_prep, pa, 5, &p, sizeof(p), H + 1, T, Dq);
    const mtl_arg oa[3] = { { g->idx_raw, raw_off }, W(&L->idx_kn), { g->idx_pool, pool_off } };
    mtl_run(g->k_idx_pool, oa, 3, &p, sizeof(p), NULL, 0, T, Dq);
    const uint32_t nv_max = (uint32_t) (g->pos + T) / hp->idx_block;
    if (nv_max <= g->top_blocks) return;   // every block is kept: no scores needed
    const mtl_arg sa[3] = { { buf, iq * 4 }, { g->idx_pool, pool_off }, { g->iscore, 0 } };
    mtl_run2(g->k_idx_score, sa, 3, &p, sizeof(p), (nv_max + 31) / 32, (T * H + 31) / 32, 128);
    const mtl_arg ca[3] = { { g->iscore, 0 }, { g->isel, 0 }, { g->icnt, 0 } };
    mtl_run(g->k_idx_select, ca, 3, &p, sizeof(p), NULL, 0, T, 256);
}

static void enc_attn_core(gpu_ctx * g, int il, mtl_buf * buf, size_t qg, size_t kx, size_t vx, size_t qr, size_t ao, uint32_t T) {
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const size_t cache_off = (size_t) L->ia * g->n_ctx * kv_row_bytes(hp, g_kvq8);
    // few tokens: split each head's cells over many threadgroups and merge, so the GPU is not left idle
    const uint32_t n_split = T <= ATT_SPLIT_T && g->pos + T > 64 ? ATT_SPLITS : 1;
    const battn_params p = { hp->head_dim, hp->n_head, hp->n_head_kv, hp->rope_dim, (uint32_t) g->pos, T, (uint32_t) g->n_ctx,
                             g->m->layers[il].qsa ? (uint32_t) hp->idx_block : 0, g->top_blocks, g->top_blocks, n_split,
                             (uint32_t) g_kvq8, hp->rope_base, hp->eps, 1.0f / sqrtf((float) hp->head_dim) };
    const mtl_arg pa[8] = {
        { buf, qg * 4 }, { buf, kx * 4 }, { buf, vx * 4 }, W(&L->q_norm), W(&L->k_norm), { buf, qr * 4 },
        { g->kv_k, cache_off }, { g->kv_v, cache_off },
    };
    mtl_run2(g->bk_attn_prep, pa, 8, &p, sizeof(p), hp->n_head + hp->n_head_kv, T, 256);
    const mtl_arg da[8] = { { buf, qr * 4 }, { buf, qg * 4 }, { g->kv_k, cache_off }, { g->kv_v, cache_off }, { buf, ao * 4 },
                            { g->isel, 0 }, { g->icnt, 0 }, { g->apart, 0 } };
    static int split_bm = -1;   // Q4M_OLD_SPLIT_ATTN=1: split attention (a few tokens) on attn_b as before
    if (split_bm < 0) split_bm = getenv("Q4M_OLD_SPLIT_ATTN") == NULL;
    if ((n_split == 1 || split_bm) && hp->head_dim == 256 && hp->n_head == 8 * hp->n_head_kv && g->bk_attn_m >= 0 && !getenv("Q4M_OLD_ATTN"))
        mtl_run3(g->bk_attn_m, da, 8, &p, sizeof(p), hp->n_head_kv, T, n_split, 128);   // matrix units, see attn_bm
    else
        mtl_run3(g->bk_attn, da, 8, &p, sizeof(p), hp->n_head_kv, T, n_split, 256);
    if (n_split > 1) {
        const mtl_arg ma[3] = { { g->apart, 0 }, { buf, qg * 4 }, { buf, ao * 4 } };
        mtl_run2(g->k_attn_merge, ma, 3, &p, sizeof(p), hp->n_head, T, 32);
    }
}

static void enc_attn(gpu_ctx * g, int il) {
    if (skip('a')) return;
    const glayer * L = &g->L[il];
    const bool qsa = g->m->layers[il].qsa;
    mtl_group_begin();
    mv(g, &L->wq, g->a.mixed, g->a.qg);
    mv(g, &L->wk, g->a.mixed, g->a.kx);
    mv(g, &L->wv, g->a.mixed, g->a.vx);
    if (qsa) {
        mv(g, &L->idx_q, g->a.mixed, g->a.iqp);
        mv(g, &L->idx_k, g->a.mixed, g->a.ikp);
    }
    mtl_group_end();
    if (qsa) enc_index(g, il, g->act, g->a.iqp, g->a.ikp, g->a.iq, 1);
    enc_attn_core(g, il, g->act, g->a.qg, g->a.kx, g->a.vx, g->a.qr, g->a.ao, 1);
    mv(g, &L->wo, g->a.ao, g->a.out);
}

static void enc_ple(gpu_ctx * g, int il) {
    if (skip('p')) return;
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const uint32_t n = hp->n_embd;
    mtl_group_begin();
    mv(g, &L->ple_key, g->a.ple_emb, g->a.pkey);
    mv(g, &L->ple_value, g->a.ple_emb, g->a.pval);
    norm(g, A(g, g->a.R), W(&L->ple_nq), A(g, g->a.pq), n, hp->hc, n, n, n, true, false);
    mtl_group_end();
    norm(g, A(g, g->a.pkey), W(&L->ple_nk), A(g, g->a.pkey), n, hp->hc, n, n, n, true, false);
    const hc_params hp_ = { n, hp->hc, 0 };
    const mtl_arg ga[3] = { A(g, g->a.pkey), A(g, g->a.pq), A(g, g->a.pgate) };
    mtl_run(g->k_ple_gate, ga, 3, &hp_, sizeof(hp_), NULL, 0, hp->hc, 256);
    struct { uint32_t n, hc, K, NG; float eps; } pp = { n, hp->hc, hp->ple_kernel, hp->ple_ngram, hp->eps };
    const mtl_arg aa[6] = {
        A(g, g->a.pval), A(g, g->a.pgate), W(&L->ple_nc), W(&L->ple_conv), { g->ple_hist, 0 }, A(g, g->a.R),
    };
    mtl_run(g->k_ple_apply, aa, 6, &pp, sizeof(pp), NULL, 0, hp->hc, 256);
}

// the shared expert of layer il: needs only the FFN input, so it runs while the CPU picks the routed experts
static void enc_shared(gpu_ctx * g, int il) {
    if (skip('s')) return;
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const int NU = hp->n_expert_used, ff = hp->n_ff_exp, n = hp->n_embd;
    mtl_group_begin();
    mv(g, &L->gate_sh, g->a.mixed, g->a.G + (size_t) NU * ff);
    mv(g, &L->up_sh, g->a.mixed, g->a.U + (size_t) NU * ff);
    mtl_group_end();
    const uint32_t nn = (uint32_t) ff;
    const mtl_arg sa[3] = { A(g, g->a.G + (size_t) NU * ff), A(g, g->a.U + (size_t) NU * ff), A(g, g->a.Hh + (size_t) NU * ff) };
    mtl_run(g->k_swiglu, sa, 3, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
    mv(g, &L->down_sh, g->a.Hh + (size_t) NU * ff, g->a.dd + (size_t) NU * n);
}

// routed experts of layer il (ids already in g->sel_slot) + the shared expert (done already unless with_shared)
// -> out, then the ffn combine
static void enc_experts_x(gpu_ctx * g, int il, bool with_shared);
static bool g_no_overlap;   // Q4M_NO_OVERLAP=1: the shared expert runs after the pause, as before (for comparison)
static void enc_experts(gpu_ctx * g, int il) { enc_experts_x(g, il, g_no_overlap); }
static void enc_experts_x(gpu_ctx * g, int il, bool with_shared) {
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const int NU = hp->n_expert_used, ff = hp->n_ff_exp, n = hp->n_embd;
    const exp_part * eg = &L->ex[0], * eu = &L->ex[1], * ed = &L->ex[2];

    mtl_group_begin();
    if (!skip('e')) {
        if (eg->type == eu->type && eg->ne0 == eu->ne0 && eg->ne1 == eu->ne1) {
            mtl_matvec_id(eg->type, g->slots, eg->rb, eg->ne0, eg->ne1, g->ent, 0, 2 * NU, g->act, g->act);
        } else {
            mtl_matvec_id(eg->type, g->slots, eg->rb, eg->ne0, eg->ne1, g->ent, 0, NU, g->act, g->act);
            mtl_matvec_id(eu->type, g->slots, eu->rb, eu->ne0, eu->ne1, g->ent, NU * sizeof(mv_entry), NU, g->act, g->act);
        }
    }
    if (with_shared && !skip('s')) {
        mv(g, &L->gate_sh, g->a.mixed, g->a.G + (size_t) NU * ff);
        mv(g, &L->up_sh, g->a.mixed, g->a.U + (size_t) NU * ff);
    }
    mtl_group_end();
    PM('E');

    const uint32_t nn = (uint32_t) (NU + (with_shared ? 1 : 0)) * ff;
    const mtl_arg sa[3] = { A(g, g->a.G), A(g, g->a.U), A(g, g->a.Hh) };
    if (!skip('c')) mtl_run(g->k_swiglu, sa, 3, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);

    mtl_group_begin();
    if (!skip('e')) mtl_matvec_id(ed->type, g->slots, ed->rb, ed->ne0, ed->ne1, g->ent, 2 * NU * sizeof(mv_entry), NU, g->act, g->act);
    if (with_shared && !skip('s')) mv(g, &L->down_sh, g->a.Hh + (size_t) NU * ff, g->a.dd + (size_t) NU * n);
    mtl_group_end();
    PM('D');

    struct { uint32_t n, n_used; } mp = { (uint32_t) n, (uint32_t) NU };
    const mtl_arg ma[4] = { A(g, g->a.dd), A(g, g->a.ew), A(g, g->a.shl), A(g, g->a.out) };
    if (!skip('c')) mtl_run(g->k_moe_sum, ma, 4, &mp, sizeof(mp), NULL, 0, groups_of(n, 256), 256);
    enc_hc_combine(g);
}

// ---- routing and the expert cache (CPU, between command buffers)

// Q4M_READERS=n (default 0: off): expert reads go to n reader threads of their own, each part cut into pieces of at
// most Q4M_READ_KB (default 256) KB, so more reads are in flight at once than GCD's one thread per core gives.
// (Splash measured 32 readers at 9.3 GB/s against 8.1 with fewer.)
typedef struct { int fd; uint8_t * dst; const uint8_t * src; uint64_t off, len; } rd_job;
static struct {
    pthread_mutex_t mu, run;
    pthread_cond_t go, done;
    int n_thr, gen, active, n_jobs;
    rd_job * jobs;
    atomic_int next;
} g_rd = { .mu = PTHREAD_MUTEX_INITIALIZER, .run = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER };
static int g_rd_want = -1, g_rd_piece = 0;

static void rd_do(const rd_job * j) {
    uint64_t done = 0;
    while (j->fd >= 0 && done < j->len) {
        const ssize_t r = pread(j->fd, j->dst + done, j->len - done, (off_t) (j->off + done));
        if (r <= 0) break;
        done += (uint64_t) r;
    }
    if (done < j->len) memcpy(j->dst + done, j->src + done, j->len - done);   // through the mapping instead
}

static void * rd_main(void * arg) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    pthread_mutex_lock(&g_rd.mu);
    int seen = 0;   // gen starts at 0: a batch handed out before this thread got here is still seen
    for (;;) {
        while (g_rd.gen == seen) pthread_cond_wait(&g_rd.go, &g_rd.mu);
        seen = g_rd.gen;
        pthread_mutex_unlock(&g_rd.mu);
        for (;;) {
            const int i = atomic_fetch_add(&g_rd.next, 1);
            if (i >= g_rd.n_jobs) break;
            rd_do(&g_rd.jobs[i]);
        }
        pthread_mutex_lock(&g_rd.mu);
        if (--g_rd.active == 0) pthread_cond_signal(&g_rd.done);
    }
    return NULL;
}

// 0 = use GCD; otherwise the reader threads are running
static int readers(void) {
    if (g_rd_want < 0) {
        const char * e = getenv("Q4M_READERS");
        g_rd_want = e ? atoi(e) : 0;
        if (g_rd_want > 64) g_rd_want = 64;
        g_rd_piece = (getenv("Q4M_READ_KB") ? atoi(getenv("Q4M_READ_KB")) : 256) * 1024;
        if (g_rd_piece < 16384) g_rd_piece = 16384;
        for (int i = 0; i < g_rd_want; ++i) {
            pthread_t t;
            if (pthread_create(&t, NULL, rd_main, NULL) != 0) break;
            pthread_detach(t);
            g_rd.n_thr++;
        }
        if (g_rd.n_thr) fprintf(stderr, "gpu: %d expert reader threads, reads of up to %d KB\n", g_rd.n_thr, g_rd_piece / 1024);
    }
    return g_rd.n_thr;
}

static void rd_run(rd_job * jobs, int n) {
    pthread_mutex_lock(&g_rd.run);   // one batch at a time (a background load and a foreground one never overlap, but)
    pthread_mutex_lock(&g_rd.mu);
    g_rd.jobs = jobs;
    g_rd.n_jobs = n;
    atomic_store(&g_rd.next, 0);
    g_rd.active = g_rd.n_thr;
    g_rd.gen++;
    pthread_cond_broadcast(&g_rd.go);
    while (g_rd.active) pthread_cond_wait(&g_rd.done, &g_rd.mu);
    pthread_mutex_unlock(&g_rd.mu);
    pthread_mutex_unlock(&g_rd.run);
}

// reads experts eid[i] of layer il into slot[i], in parallel direct reads
static double load_experts_raw(gpu_ctx * g, int il, const int * eid, const int * slot, int n) {
    if (n == 0) return 0;
    const double t0 = now_s();
    const glayer * L = &g->L[il];
    uint8_t * slots = mtl_contents(g->slots);
    const uint64_t ss = g->slot_size;
    if (readers() > 0) {
        int nj = 0;
        for (int p = 0; p < 3; ++p) nj += n * (int) ((L->ex[p].bytes + g_rd_piece - 1) / g_rd_piece);
        rd_job * jobs = malloc((size_t) nj * sizeof(rd_job));
        if (jobs) {
            nj = 0;
            for (int j = 0; j < n; ++j)
                for (int p = 0; p < 3; ++p) {
                    const exp_part * e = &L->ex[p];
                    uint8_t * dst = slots + (size_t) slot[j] * ss + e->slot_off;
                    const uint64_t off = e->file_off + (uint64_t) eid[j] * e->bytes;
                    const uint8_t * src = e->src + (uint64_t) eid[j] * e->bytes;
                    for (uint64_t o = 0; o < e->bytes; o += (uint64_t) g_rd_piece) {
                        const uint64_t len = e->bytes - o < (uint64_t) g_rd_piece ? e->bytes - o : (uint64_t) g_rd_piece;
                        jobs[nj++] = (rd_job) { e->fd, dst + o, src + o, off + o, len };
                    }
                }
            rd_run(jobs, nj);
            free(jobs);
            return now_s() - t0;
        }
    }
    // one task per part: the disk is the limit, and more readers reach it sooner (4 fixed threads: 5.6 s instead of
    // 4.4 s of expert reading for 2048 tokens; the Metal driver's ~1 s of late buffer starts did not improve either)
    dispatch_apply((size_t) n * 3, DISPATCH_APPLY_AUTO, ^(size_t i) {
        const int j = (int) (i / 3), part = (int) (i % 3);
        const exp_part * e = &L->ex[part];
        uint8_t * dst = slots + (size_t) slot[j] * ss + e->slot_off;
        const uint64_t off = e->file_off + (uint64_t) eid[j] * e->bytes;
        uint64_t done = 0;
        while (e->fd >= 0 && done < e->bytes) {
            const ssize_t r = pread(e->fd, dst + done, e->bytes - done, (off_t) (off + done));
            if (r <= 0) break;
            done += (uint64_t) r;
        }
        if (done < e->bytes) memcpy(dst + done, e->src + (uint64_t) eid[j] * e->bytes + done, e->bytes - done);
    });
    return now_s() - t0;
}

static void load_experts(gpu_ctx * g, int il, const int * eid, const int * slot, int n) {
    g->st.t_fill += load_experts_raw(g, il, eid, slot, n);
}

// slru: slot s was used again; over the protected part's size, its least recently used slot goes back to the rest
// (as if just used, so it gets a second chance there)
static void slru_promote(gpu_ctx * g, int s) {
    g->seg[s] = 1;
    g->n_prot++;
    if (g->n_prot <= g->prot_cap) return;
    int d = -1;
    for (int i = 0; i < g->n_slots; ++i)
        if (g->seg[i] && i != s && (d < 0 || g->last_use[i] < g->last_use[d])) d = i;
    if (d < 0) return;
    g->seg[d] = 0;
    g->n_prot--;
    g->last_use[d] = g->tick;
}

// makes experts eid[0..n) of layer il resident and returns their slots; prefetch only changes the counters.
// slots used at the current tick are never evicted, so the layer the GPU is running stays intact.
// plans the loads into miss_e / miss_s (room for n) and returns how many; ensure() loads them right away
static int ensure_plan(gpu_ctx * g, int il, const int * eid, int n, int * out_slot, bool prefetch, int * miss_e, int * miss_s) {
    const int NE = g->m->hp.n_expert;
    int n_miss = 0;
    // most recently used goes first below: keep the wanted experts already here (just guessed, so the most recent)
    // from being given away to a miss earlier in the list
    if (g->evict_mru)
        for (int k = 0; k < n; ++k) {
            const int s = g->slot_of[il * NE + eid[k]];
            if (s >= 0) g->last_use[s] = g->tick;
        }
    for (int k = 0; k < n; ++k) {
        const int key = il * NE + eid[k];
        int s = g->slot_of[key];
        if (s >= 0) {
            if (!prefetch) {
                g->st.hits++;
                if (g->pf_flag[s]) { g->st.prefetch_useful++; g->pf_flag[s] = 0; }
                if (g->uses[s] < 255) g->uses[s]++;
                if (g->slru && !g->evict_mru && !g->seg[s] && g->uses[s] >= 2) slru_promote(g, s);
            }
        } else {
            if (prefetch) g->st.prefetch_loads++; else g->st.misses++;
            if (g->n_filled < g->n_slots) {
                s = g->n_filled++;
            } else {
                // least recently used; while reading a prompt the most recently used instead: the layers come
                // round in a cycle longer than the cache, where LRU would evict every expert before its next use
                s = -1;
                for (int pass = g->slru ? 0 : 1; s < 0 && pass < 2; ++pass)   // slru: the unprotected slots first
                    for (int i = 0; i < g->n_slots; ++i) {
                        if (g->last_use[i] == g->tick || (pass == 0 && g->seg[i])) continue;
                        if (s < 0 || (g->evict_mru ? g->last_use[i] > g->last_use[s] : g->last_use[i] < g->last_use[s])) s = i;
                    }
                g->slot_of[g->owner[s]] = -1;
                if (g->seg[s]) { g->seg[s] = 0; g->n_prot--; }
            }
            g->uses[s] = prefetch ? 0 : 1;
            g->owner[s] = key;
            g->slot_of[key] = s;
            g->use_score[s] = 1;
            g->pf_flag[s] = prefetch;
            miss_e[n_miss] = eid[k];
            miss_s[n_miss] = s;
            n_miss++;
        }
        g->last_use[s] = g->tick;
        if (out_slot) out_slot[k] = s;
    }
    return n_miss;
}

// a background expert load (guess-ahead or a big chunk's next layer) writes slots the cache has already handed
// out: it must finish before the cache is planned again, or a slot could be given away while it is being written
static void pend_wait(gpu_ctx * g) {
    const double t0 = now_s();
    dispatch_group_wait(g->pend, DISPATCH_TIME_FOREVER);
    g->st.t_pf_wait += now_s() - t0;
}

static void ensure(gpu_ctx * g, int il, const int * eid, int n, int * out_slot, bool prefetch) {
    pend_wait(g);
    int miss_e[n], miss_s[n];
    const int n_miss = ensure_plan(g, il, eid, n, out_slot, prefetch, miss_e, miss_s);
    load_experts(g, il, miss_e, miss_s, n_miss);
}

// top-k of a softmax over logits; weights normalized to sum 1
static void top_k(const float * lg, int NE, int NU, int * sel, float * w) {
    float p[NE], mx = -INFINITY, sum = 0;
    for (int e = 0; e < NE; ++e) mx = fmaxf(mx, lg[e]);
    for (int e = 0; e < NE; ++e) { p[e] = expf(lg[e] - mx); sum += p[e]; }
    bool used[NE];
    memset(used, 0, sizeof(used));
    float wsum = 0;
    for (int k = 0; k < NU; ++k) {
        int best = -1;
        for (int e = 0; e < NE; ++e) if (!used[e] && (best < 0 || p[e] > p[best])) best = e;
        used[best] = true;
        sel[k] = best;
        w[k] = p[best] / sum;
        wsum += w[k];
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    for (int k = 0; k < NU; ++k) w[k] /= wsum;
}

static void route(gpu_ctx * g, int il) {
    const hparams * hp = &g->m->hp;
    const int NU = hp->n_expert_used;
    float * act = mtl_contents(g->act);

    top_k(act + g->a.rlog, hp->n_expert, NU, g->sel, act + g->a.ew);
    g->tick++;
    ensure(g, il, g->sel, NU, g->sel_slot, false);

    const glayer * L = &g->L[il];
    const int ff = hp->n_ff_exp, n = hp->n_embd;
    mv_entry * ent = mtl_contents(g->ent);
    for (int k = 0; k < NU; ++k) {
        const uint64_t base = (uint64_t) g->sel_slot[k] * g->slot_size;
        ent[k]          = (mv_entry) { base + L->ex[0].slot_off, (uint32_t) g->a.mixed, (uint32_t) (g->a.G + (size_t) k * ff) };
        ent[NU + k]     = (mv_entry) { base + L->ex[1].slot_off, (uint32_t) g->a.mixed, (uint32_t) (g->a.U + (size_t) k * ff) };
        ent[2 * NU + k] = (mv_entry) { base + L->ex[2].slot_off, (uint32_t) (g->a.Hh + (size_t) k * ff), (uint32_t) (g->a.dd + (size_t) k * n) };
    }
}

// Guess-ahead (default on; Q4M_PREFETCH=0 off): guesses layer il's experts by applying its router to the FFN inputs
// of the layer before (rows of X; the residual changes little from one layer to the next), and reads the guessed
// experts that are not cached on a background thread while the GPU works. The next cache planning waits for it.
// Q4M_PF_K (default 6) guesses per row: 4 gained little, 8 lost (wrong guesses evict useful experts).
static int g_pf_k = -1;
static void prefetch_async(gpu_ctx * g, int il, const float * X, int n_rows) {
    const hparams * hp = &g->m->hp;
    const int NE = hp->n_expert, n = hp->n_embd;
    if (g_pf_k < 0) {
        g_pf_k = getenv("Q4M_PF_K") ? atoi(getenv("Q4M_PF_K")) : 6;
        if (g_pf_k > 16) g_pf_k = 16;
    }
    if (g_pf_k == 0 || NE > 256 || n_rows > GPU_VERIFY_ROWS) return;
    pend_wait(g);
    float lg[GPU_VERIFY_ROWS * 256], w[16];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n_rows, NE, n, 1.0f, X, n, g->m->layers[il].router, n, 0.0f, lg, NE);
    int want[256], nw = 0, sel[16];
    bool seen[256] = { false };
    for (int r = 0; r < n_rows; ++r) {
        top_k(lg + (size_t) r * NE, NE, g_pf_k, sel, w);
        for (int k = 0; k < g_pf_k; ++k) if (!seen[sel[k]]) { seen[sel[k]] = true; want[nw++] = sel[k]; }
    }
    g->pend_n = ensure_plan(g, il, want, nw, NULL, true, g->pend_e, g->pend_s);
    g->pend_il = il;
    if (g->pend_n) dispatch_group_async(g->pend, g->pend_q, ^{
        load_experts_raw(g, g->pend_il, g->pend_e, g->pend_s, g->pend_n);
    });
}

// Short prompt chunks (64 <= T <= Q4M_GUESS_T, default 512, 0 = off; at 1024 it is no faster): load the experts layer il probably needs instead
// of all 256. The guess is prefetch_async's, over every row: layer il's router on the rows of the FFN input before
// it, top Q4M_GUESS_K (default 8) a row. b_route loads what the guess missed, so only the loading changes.
static uint32_t guess_max_t(void) {
    static int v = -1;
    if (v < 0) v = getenv("Q4M_GUESS_T") ? atoi(getenv("Q4M_GUESS_T")) : 512;
    return v > 0 ? (uint32_t) v : 0;
}

// fills want (room for 256) and returns how many
static int guess_experts(gpu_ctx * g, int il, const float * X, uint32_t T, int * want) {
    const int NE = g->m->hp.n_expert, n = g->m->hp.n_embd;
    static int K = -1;
    if (K < 0) {
        K = getenv("Q4M_GUESS_K") ? atoi(getenv("Q4M_GUESS_K")) : 8;
        K = K < 1 ? 1 : K > 16 ? 16 : K;
    }
    int nw = 0;
    float * lg = malloc((size_t) T * NE * sizeof(float));
    if (!lg) return 0;   // no guess: b_route loads them all
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) T, NE, n, 1.0f, X, n, g->m->layers[il].router, n, 0.0f, lg, NE);
    bool seen[256] = { false };
    for (uint32_t t = 0; t < T; ++t) {
        int sel[16];
        float w[16];
        top_k(lg + (size_t) t * NE, NE, K, sel, w);
        for (int k = 0; k < K; ++k) seen[sel[k]] = true;
    }
    free(lg);
    for (int e = 0; e < NE; ++e) if (seen[e]) want[nw++] = e;
    return nw;
}

static int g_prefetch_on = -1;
static bool prefetch_on(void) {
    if (g_prefetch_on < 0) g_prefetch_on = !(getenv("Q4M_PREFETCH") && !strcmp(getenv("Q4M_PREFETCH"), "0"));
    return g_prefetch_on;
}

// engram rows for this token: hash the last n-grams on the CPU and gather 16 rows of 128 values. The table is
// read through the file mapping, so a row not in memory is an SSD read: with par the 16 reads run in parallel
static void ple_rows_x(gpu_ctx * g, int tok, const int * prev, float * emb, bool par) {
    const model * m = g->m;
    const hparams * hp = &m->hp;
    int64_t ctx[MAX_NGRAM];
    ctx[0] = tok;
    bool cut = false;
    for (int s = 1; s < hp->ple_ngram; ++s) {
        const int t = cut ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == hp->ple_eos;
        ctx[s] = cut ? hp->ple_eos : t;
    }
    const int nh = (hp->ple_ngram - 1) * hp->ple_heads_per_ngram;
    uint64_t rows[64];
    for (int ng = 2; ng <= hp->ple_ngram; ++ng) {
        uint64_t mixed = (uint64_t) ctx[0] * hp->ple_mult[0];
        for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * hp->ple_mult[j];
        for (int q = 0; q < hp->ple_heads_per_ngram; ++q) {
            const int h = (ng - 2) * hp->ple_heads_per_ngram + q;
            rows[h] = mixed % hp->ple_vocab[h] + hp->ple_offset[h];
        }
    }
    const uint64_t * rp = rows;
    void (^one)(size_t) = ^(size_t h) {
        dequant_row(m->ple_table.type, m->ple_table.data + rp[h] * m->ple_table.row_bytes, emb + h * hp->ple_head_dim, hp->ple_head_dim);
    };
    if (par) dispatch_apply((size_t) nh, DISPATCH_APPLY_AUTO, one);
    else for (int h = 0; h < nh; ++h) one((size_t) h);
}
static void ple_rows(gpu_ctx * g, int tok, const int * prev, float * emb) { ple_rows_x(g, tok, prev, emb, true); }

static int g_prev[MAX_NGRAM] = { -1, -1, -1, -1 };

// Inputs of a chunk of T tokens: each token's embedding (copied into all hc streams) at R, its engram rows at
// ple_emb, both offsets in floats into bact. Advances the n-gram window g_prev through the chunk, so chunks must
// be staged in order. Runs on the main thread or on g->stage_q (staging the next chunk while this one runs).
static void stage_chunk(gpu_ctx * g, const int * toks, uint32_t T, size_t R, size_t ple) {
    const model * m = g->m;
    const hparams * hp = &m->hp;
    const int n = hp->n_embd, hcd = hp->hc * n, PD = hp->ple_n_heads * hp->ple_head_dim;
    float * act = mtl_contents(g->bact);
    int (* hist)[MAX_NGRAM] = malloc(sizeof(int[MAX_NGRAM]) * T);
    for (uint32_t t = 0; t < T; ++t) {
        memcpy(hist[t], g_prev, sizeof(g_prev));
        for (int i = MAX_NGRAM - 1; i > 0; --i) g_prev[i] = g_prev[i - 1];
        g_prev[0] = toks[t];
    }
    dispatch_apply((size_t) T, DISPATCH_APPLY_AUTO, ^(size_t t) {
        float * Rp = act + R + t * hcd;
        dequant_row(m->tok_embd.type, m->tok_embd.data + (uint64_t) toks[t] * m->tok_embd.row_bytes, Rp, n);
        for (int s = 1; s < hp->hc; ++s) memcpy(Rp + s * n, Rp, n * sizeof(float));
        ple_rows_x(g, toks[t], hist[t], act + ple + t * PD, T > 1);
    });
    free(hist);
}

static bool stage_off(void) {
    static int v = -1;
    if (v < 0) v = getenv("Q4M_NO_STAGE") != NULL;
    return v;
}

static void mtp_catchup(gpu_ctx * g, const int * toks, uint32_t T, int pos0);
static void mtp_flush(gpu_ctx * g);

// catch-up input row 0: the trunk residual of the position before the next token (zeros at the start)
static void mtp_stage_prev(gpu_ctx * g) {
    if (!g->mtp_on) return;
    mtp_flush(g);
    float * dst = (float *) mtl_contents(g->bact) + g->b.mtp_hs;
    if (g->pos == 0) memset(dst, 0, mtl_size(g->h_trunk));
    else memcpy(dst, mtl_contents(g->h_trunk), mtl_size(g->h_trunk));
}

// copies n floats from a stage buffer into the snap slot of layer il, stage st (only when captures are on)
static void enc_snap(gpu_ctx * g, int il, int st, size_t src, uint32_t n) {
    const hparams * hp = &g->m->hp;
    const uint32_t nn = n;
    const mtl_arg ca[2] = { A(g, src), { g->snap, (size_t) (il * G_SNAP_STAGES + st) * hp->hc * hp->n_embd * 4 } };
    mtl_run(g->k_copy, ca, 2, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
}

// copies T rows of the hc mix into the tap slot of layer il (row 0 of the last pass first)
static void enc_tap(gpu_ctx * g, int il, mtl_arg src, uint32_t T) {
    const uint32_t nn = T * (uint32_t) g->m->hp.n_embd;
    const mtl_arg ca[2] = { src, { g->taps, (size_t) g->tap_of[il] * g->T_max * g->m->hp.n_embd * 4 } };
    mtl_run(g->k_copy, ca, 2, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
}

void gpu_forward(gpu_ctx * g, int tok, float * logits, capture_fn cap, void * cap_ud) {
    const model * m = g->m;
    const hparams * hp = &m->hp;
    const int n = hp->n_embd, hcd = hp->hc * n;
    float * act = mtl_contents(g->act);

    if (g->pos == 0) for (int i = 0; i < MAX_NGRAM; ++i) g_prev[i] = -1;
    mtp_stage_prev(g);
    dequant_row(m->tok_embd.type, m->tok_embd.data + (uint64_t) tok * m->tok_embd.row_bytes, act + g->a.R, n);
    for (int s = 1; s < hp->hc; ++s) memcpy(act + g->a.R + s * n, act + g->a.R, n * sizeof(float));
    ple_rows(g, tok, g_prev, act + g->a.ple_emb);

    const uint64_t ev0 = g->ev;
    g_skip = g->pos > 0 && getenv("Q4M_NOSTOP_TIMING") ? getenv("Q4M_SKIP") : NULL;
    g_no_overlap = getenv("Q4M_NO_OVERLAP") != NULL;
    const bool prof = g->pos > 0 && getenv("Q4M_PROF") && getenv("Q4M_NOSTOP_TIMING");
    mtl_prof_enable(prof);
    mtl_begin();
    for (int il = 0; il < hp->n_layer; ++il) {
        const glayer * L = &g->L[il];
        if (il > 0) {
            enc_experts(g, il - 1);
            PM('x');
            if (cap) { enc_snap(g, il - 1, 3, g->a.out, n); enc_snap(g, il - 1, 4, g->a.R, hcd); }
        }
        if (m->layers[il].ple) { enc_ple(g, il); PM('p'); }
        enc_hc_mix(g, &L->hc_attn_norm, &L->hc_attn_di, &L->hc_attn_up);
        PM('h');
        if (cap) enc_snap(g, il, 0, g->a.mixed, n);
        if (g->n_tap && g->tap_of[il] >= 0) enc_tap(g, il, A(g, g->a.mixed), 1);
        if (m->layers[il].recurrent) { enc_gdn(g, il); PM('g'); } else { enc_attn(g, il); PM('a'); }
        if (cap) enc_snap(g, il, 1, g->a.out, n);
        enc_hc_combine(g);
        PM('c');
        enc_hc_mix(g, &L->hc_ffn_norm, &L->hc_ffn_di, &L->hc_ffn_up);
        PM('h');
        if (cap) enc_snap(g, il, 2, g->a.mixed, n);
        mtl_group_begin();
        if (!skip('r')) {
            mv(g, &L->router, g->a.mixed, g->a.rlog);
            mv(g, &L->shg, g->a.mixed, g->a.shl);
        }
        mtl_group_end();
        PM('r');
        if (!prof) mtl_signal(ev0 + 2 * il + 1);
        if (!g_no_overlap) enc_shared(g, il);
        if (!prof) mtl_wait(ev0 + 2 * il + 2);
    }
    enc_experts(g, hp->n_layer - 1);
    PM('x');
    if (cap) { enc_snap(g, hp->n_layer - 1, 3, g->a.out, n); enc_snap(g, hp->n_layer - 1, 4, g->a.R, hcd); }
    {   // the hc-wide residual before the head mixer: the MTP head reads this
        const uint32_t nn = hcd;
        const mtl_arg ca[2] = { A(g, g->a.R), { g->h_trunk, 0 } };
        mtl_run(g->k_copy, ca, 2, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
    }
    enc_hc_mix(g, &g->hc_head_norm, &g->hc_head_down, &g->hc_head_up);
    mv(g, &g->output, g->a.mixed, g->a.logits);
    PM('o');
    mtl_commit();

    const double t0 = now_s();
    double t_cpu = 0;
    const bool do_prefetch = prefetch_on() && hp->n_layer > 1;
    float x_prev[n];
    // timing experiment only (wrong output): release every pause at once and reuse the last token's experts, so the
    // GPU runs the token without stopping. The difference to a normal token is what the pauses cost.
    const bool nostop = getenv("Q4M_NOSTOP_TIMING") != NULL && g->pos > 0;
    if (nostop) mtl_event_signal(ev0 + 2 * hp->n_layer);
    for (int il = 0; il < hp->n_layer && !nostop; ++il) {
        const double tw0 = now_s();
        mtl_event_wait(ev0 + 2 * il + 1);
        const double t1 = now_s();
        const uint64_t miss0 = g->st.misses;
        route(g, il);
        g->st.lay_wait[il] += (t1 - tw0) * 1e3;
        g->st.lay_route[il] += (now_s() - t1) * 1e3;
        g->st.lay_miss[il] += g->st.misses - miss0;
        if (do_prefetch) memcpy(x_prev, act + g->a.mixed, n * sizeof(float));
        t_cpu += now_s() - t1;
        mtl_event_signal(ev0 + 2 * il + 2);
        if (do_prefetch && il + 1 < hp->n_layer) {
            const double t2 = now_s();
            prefetch_async(g, il + 1, x_prev, 1);
            t_cpu += now_s() - t2;
        }
    }
    if (!nostop) g->st.lay_tok++;
    g->st.t_gpu_busy += mtl_end();
    g->st.t_gpu_wait += now_s() - t0 - t_cpu;
    g->ev = ev0 + 2 * hp->n_layer;

    memcpy(logits, act + g->a.logits, (size_t) hp->n_vocab * sizeof(float));
    if (cap) {
        const float * snap = mtl_contents(g->snap);
        for (int il = 0; il < hp->n_layer; ++il) {
            const float * s = snap + (size_t) il * G_SNAP_STAGES * hcd;
            cap(cap_ud, "hc_mixed_attn", il, s + 0 * hcd, n);
            cap(cap_ud, m->layers[il].recurrent ? "linear_attn_out" : "attn_output", il, s + 1 * hcd, n);
            cap(cap_ud, "hc_mixed", il, s + 2 * hcd, n);
            cap(cap_ud, "ffn_out", il, s + 3 * hcd, n);
            cap(cap_ud, "l_last", il, s + 4 * hcd, hcd);
        }
        cap(cap_ud, "result_output", -1, logits, hp->n_vocab);
    }

    for (int i = MAX_NGRAM - 1; i > 0; --i) g_prev[i] = g_prev[i - 1];
    g_prev[0] = tok;
    g->pos++;
    g->st.tokens++;
    if (g->mtp_on) mtp_catchup(g, &tok, 1, g->pos - 1);
}

// =============================================================================================
// Many tokens at once (prompt reading, and later checking draft tokens). Same weights, cache and state as
// gpu_forward; activations are [T][...] in their own buffer. Routed experts run grouped by expert, so one
// load of an expert serves every token that picked it.

typedef struct { uint64_t w_off; uint32_t p0, cnt; } mm_entry;
typedef struct { uint32_t ent_idx, t0; } mm_tile;
#define MTP_CHUNK 256

static bool batch_init(gpu_ctx * g, int T_max) {
    const hparams * hp = &g->m->hp;
    const size_t T = (size_t) T_max, n = hp->n_embd, hcd = (size_t) hp->hc * n, P = T * hp->n_expert_used;
    const size_t ff = hp->n_ff_exp, H = hp->n_head, D = hp->head_dim, Hkv = hp->n_head_kv;
    if (hp->n_ff_shexp != hp->n_ff_exp) { fprintf(stderr, "gpu: batch path needs equal expert sizes\n"); return false; }
    g->T_max = T_max;
    size_t o = 0;
#define B(f, cnt) do { g->b.f = o; o += ((size_t) (cnt) + 63) / 64 * 64; } while (0)
    B(R, T * hcd); B(xn, T * hcd); B(lo, T * (hp->hc_lr + hp->hc)); B(hgate, T * hcd); B(mixed, T * n); B(out, T * n);
    B(qkvz, T * (hp->conv_dim + hp->value_dim)); B(ba, T * 2 * hp->n_v_heads); B(conv, T * hp->conv_dim);
    B(bg, T * 2 * hp->n_v_heads); B(o, T * hp->value_dim); B(qg, T * 2 * H * D); B(kx, T * Hkv * D); B(vx, T * Hkv * D);
    B(qr, T * H * D); B(ao, T * H * D); B(rlog, T * hp->n_expert); B(shl, T);
    B(G, (P + T) * ff); B(U, (P + T) * ff); B(Hh, (P + T) * ff); B(dd, (P + T) * n); B(ew, P);
    B(ple_emb, T * hp->ple_n_heads * hp->ple_head_dim); B(pkey, T * hcd); B(pval, T * n); B(pq, T * hcd); B(pgate, T * hp->hc); B(pscale, T * hp->hc);
    // MTP: catch-up runs in sub-chunks of MTP_CHUNK tokens; mtp_hs holds the trunk residual one position back
    B(mtp_e, MTP_CHUNK * n); B(mtp_h, MTP_CHUNK * hcd); B(mtp_in, MTP_CHUNK * 2 * hcd); B(mtp_hs, T * hcd);
    B(R2, T * hcd); B(ple_emb2, T * hp->ple_n_heads * hp->ple_head_dim);
    B(logits, hp->n_vocab); B(vlogits, GPU_VERIFY_ROWS * hp->n_vocab);
    const size_t Dq = hp->idx_dim > 0 ? hp->idx_dim : 128, Hq = hp->idx_heads > 0 ? hp->idx_heads : 4;
    B(iqp, T * Hq * Dq); B(ikp, T * Dq); B(iq, ((T * Hq + 31) / 32 * 32) * Dq);
#undef B
    g->bact = mtl_alloc(o * 4);
    if (getenv("Q4M_DEBUG_MEM")) fprintf(stderr, "gpu: batch tile %d tokens, activations %.2f GB\n", T_max, o * 4 / 1e9);
    g->bi.pair = 0; g->bi.ids = P * 4; g->bi.iota = 2 * P * 4; g->bi.ent = (3 * P * 4 + 255) / 256 * 256;
    g->bi.tiles = g->bi.ent + 3 * hp->n_expert * sizeof(mm_entry);
    g->bint = mtl_alloc(g->bi.tiles + (P / 8 + hp->n_expert + 16) * sizeof(mm_tile));
    if (!g->bact || !g->bint) return false;
    uint32_t * iota = (uint32_t *) ((uint8_t *) mtl_contents(g->bint) + g->bi.iota);
    for (size_t i = 0; i < P; ++i) iota[i] = (uint32_t) i;

    g->bk_norm = mtl_kernel("rmsnorm_b");
    g->bk_hc_act = mtl_kernel("hc_act_b");
    g->bk_hc_collapse = mtl_kernel("hc_collapse_b");
    g->bk_hc_combine = mtl_kernel("hc_combine_b");
    g->bk_gdn_conv = mtl_kernel("gdn_conv_b");
    g->bk_gdn_step = mtl_kernel("gdn_step_b");
    g->bk_gdn_step_r = mtl_kernel("gdn_step_r");
    g->bk_mul_sigmoid = mtl_kernel("mul_sigmoid_b");
    g->bk_attn_prep = mtl_kernel("attn_prep_b");
    g->bk_attn = mtl_kernel("attn_b");
    g->bk_attn_m = mtl_kernel("attn_bm");
    g->bk_moe = mtl_kernel("moe_combine_b");
    g->bk_ple_gate = mtl_kernel("ple_gate_b");
    g->bk_ple_apply = mtl_kernel("ple_apply_b");
    g->bk_ple_scale = getenv("Q4M_OLD_PLE") ? -1 : mtl_kernel("ple_scale_b");   // the same in three passes
    g->bk_ple_conv = mtl_kernel("ple_conv_b");
    g->bk_ple_hist = mtl_kernel("ple_hist_b");
    g->staged = 0;
    g->stage = dispatch_group_create();
    g->stage_q = dispatch_queue_create("q4m.stage", DISPATCH_QUEUE_SERIAL);
    return g->bk_norm >= 0 && g->bk_attn >= 0 && g->bk_ple_apply >= 0 && g->bk_moe >= 0;
}

static inline mtl_arg BA(gpu_ctx * g, size_t off) { return (mtl_arg) { g->bact, off * 4 }; }

// Y[t] = W X[t]: rows of X are xs floats apart, rows of Y ys floats apart
static void mm(gpu_ctx * g, const gw * w, size_t x, uint32_t xs, size_t y, uint32_t ys, uint32_t T) {
    mtl_matmul(w->type, w->b, w->off, w->rb, w->ne0, w->ne1, g->bact, x * 4, xs, g->bact, y * 4, ys, T);
}

typedef struct { uint32_t n, groups, x_stride, y_stride, w_stride, has_w, l2, xt, yt; float eps; } bnorm_params;
typedef struct { uint32_t n, hc, n_lo, lo_stride, T; } bhc_params;

static void bnorm(gpu_ctx * g, mtl_arg x, mtl_arg w, mtl_arg y, uint32_t n, uint32_t groups, uint32_t xs, uint32_t ys,
                  uint32_t ws, bool has_w, bool l2, uint32_t xt, uint32_t yt, uint32_t T) {
    const bnorm_params p = { n, groups, xs, ys, ws, has_w, l2, xt, yt, g->m->hp.eps };
    const mtl_arg args[3] = { x, w, y };
    mtl_run2(g->bk_norm, args, 3, &p, sizeof(p), groups, T, n >= 256 ? 256 : 128);
}

// hc mixer for T tokens starting at token t0: R -> mixed
static void b_hc_mix(gpu_ctx * g, const gw * wn, const gw * wdi, const gw * wup, uint32_t t0, uint32_t T) {
    const hparams * hp = &g->m->hp;
    const uint32_t n = hp->n_embd, hcd = hp->hc * n, LO = hp->hc_lr + hp->hc;
    bnorm(g, BA(g, g->b.R + (size_t) t0 * hcd), W(wn), BA(g, g->b.xn), n, hp->hc, n, n, n, true, false, hcd, hcd, T);
    mm(g, wdi, g->b.xn, hcd, g->b.lo, LO, T);
    const bhc_params p = { n, hp->hc, hp->hc_lr, LO, T };
    const mtl_arg a1[1] = { BA(g, g->b.lo) };
    mtl_run2(g->bk_hc_act, a1, 1, &p, sizeof(p), groups_of(LO, 64), T, 64);
    mm(g, wup, g->b.lo, LO, g->b.hgate, hcd, T);
    const mtl_arg a2[3] = { BA(g, g->b.xn), BA(g, g->b.hgate), BA(g, g->b.mixed) };
    mtl_run(g->bk_hc_collapse, a2, 3, &p, sizeof(p), NULL, 0, groups_of(n * T, 256), 256);
    PM('h');
}

static void b_hc_combine(gpu_ctx * g, uint32_t T) {
    const hparams * hp = &g->m->hp;
    const uint32_t LO = hp->hc_lr + hp->hc;
    const bhc_params p = { hp->n_embd, hp->hc, hp->hc_lr, LO, T };
    const mtl_arg a[3] = { BA(g, g->b.R), BA(g, g->b.out), BA(g, g->b.lo) };
    mtl_run(g->bk_hc_combine, a, 3, &p, sizeof(p), NULL, 0, groups_of(hp->n_embd * hp->hc * T, 256), 256);
}

static void b_gdn(gpu_ctx * g, int il, uint32_t T) {
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const uint32_t S = hp->d_state, C = hp->conv_dim, n = hp->n_embd, Hv = hp->n_v_heads, vd = hp->value_dim;
    const uint32_t QZ = L->qkv_gate.ne1;
    const bool on_ane = g->ane_ready && T == (uint32_t) g->ane_T && g->ane[il];
    mtl_group_begin();
    if (!on_ane) mm(g, &L->qkv_gate, g->b.mixed, n, g->b.qkvz, QZ, T);
    mm(g, &L->beta_alpha, g->b.mixed, n, g->b.ba, 2 * Hv, T);
    mtl_group_end();
    PM('Q');
    if (on_ane) {   // the GPU stops here: the Neural Engine reads mixed and writes qkvz in shared memory
        g->st.t_gpu_busy += mtl_end();
        const double t0 = now_s();
        float * act = mtl_contents(g->bact);
        if (!ane_run(g->ane[il], act + g->b.mixed, act + g->b.qkvz, (int) T, (int) n, (int) QZ)) abort();
        g->st.t_ane += now_s() - t0;
        g->st.ane_calls++;
        if (getenv("Q4M_ANE_DEBUG")) fprintf(stderr, "ane: layer %d %.1f ms\n", il, 1e3 * (now_s() - t0));
        mtl_begin();
    }

    const uint32_t snap_rows = g->verify && g->rs_rows ? (T - 1 < (uint32_t) g->rs_rows ? T - 1 : (uint32_t) g->rs_rows) : 0;
    const size_t conv_off = (size_t) il * (hp->d_conv - 1) * C * 4, state_off = (size_t) il * Hv * S * S * 4;
    struct { uint32_t C, K, Hv, T, qkv_stride, ba_stride, snap_rows, snap_stride; } cp =
        { C, hp->d_conv, Hv, T, QZ, 2 * Hv, snap_rows, (uint32_t) (mtl_size(g->gdn_conv) / 4) };
    const mtl_arg ca[9] = {
        BA(g, g->b.qkvz), { g->gdn_conv, conv_off }, W(&L->conv1d), BA(g, g->b.conv),
        BA(g, g->b.ba), W(&L->dt), W(&L->ssm_a), BA(g, g->b.bg),
        snap_rows ? (mtl_arg) { g->rs_conv, conv_off } : (mtl_arg) { g->gdn_conv, conv_off },
    };
    mtl_run(g->bk_gdn_conv, ca, 9, &cp, sizeof(cp), NULL, 0, groups_of(C, 256), 256);
    bnorm(g, BA(g, g->b.conv), BA(g, g->b.conv), BA(g, g->b.conv), S, 2 * hp->n_k_heads, S, S, 0, false, true, C, C, T);

    struct { uint32_t S, Hk, Hv, T, C, key_dim, o_stride; float scale; uint32_t snap_rows, snap_stride; } sp =
        { S, hp->n_k_heads, Hv, T, C, hp->key_dim, vd, 1.0f / sqrtf((float) S), snap_rows, (uint32_t) (mtl_size(g->gdn_state) / 4) };
    const mtl_arg sa[5] = { BA(g, g->b.conv), BA(g, g->b.bg), { g->gdn_state, state_off }, BA(g, g->b.o),
                            snap_rows ? (mtl_arg) { g->rs_state, state_off } : (mtl_arg) { g->gdn_state, state_off } };
    if (S == 128 && g->bk_gdn_step_r >= 0 && !getenv("Q4M_OLD_GDN")) mtl_run(g->bk_gdn_step_r, sa, 5, &sp, sizeof(sp), NULL, 0, Hv * 4, 128);
    else mtl_run(g->bk_gdn_step, sa, 5, &sp, sizeof(sp), NULL, 0, Hv, S);
    PM('S');

    bnorm(g, BA(g, g->b.o), W(&L->ssm_norm), BA(g, g->b.o), S, Hv, S, S, 0, true, false, vd, vd, T);
    struct { uint32_t n, T, y_stride, z_stride; } mp = { vd, T, vd, QZ };
    const mtl_arg ma[2] = { BA(g, g->b.o), BA(g, g->b.qkvz + C) };
    mtl_run2(g->bk_mul_sigmoid, ma, 2, &mp, sizeof(mp), groups_of(vd, 256), T, 256);
    mm(g, &L->ssm_out, g->b.o, vd, g->b.out, n, T);
    PM('g');
}

static void b_attn(gpu_ctx * g, int il, uint32_t T) {
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const bool qsa = g->m->layers[il].qsa;
    const uint32_t n = hp->n_embd, H = hp->n_head, D = hp->head_dim, Hkv = hp->n_head_kv;
    mtl_group_begin();
    mm(g, &L->wq, g->b.mixed, n, g->b.qg, 2 * H * D, T);
    mm(g, &L->wk, g->b.mixed, n, g->b.kx, Hkv * D, T);
    mm(g, &L->wv, g->b.mixed, n, g->b.vx, Hkv * D, T);
    if (qsa) {
        mm(g, &L->idx_q, g->b.mixed, n, g->b.iqp, hp->idx_heads * hp->idx_dim, T);
        mm(g, &L->idx_k, g->b.mixed, n, g->b.ikp, hp->idx_dim, T);
    }
    mtl_group_end();
    PM('P');
    if (qsa) { enc_index(g, il, g->bact, g->b.iqp, g->b.ikp, g->b.iq, T); PM('I'); }
    enc_attn_core(g, il, g->bact, g->b.qg, g->b.kx, g->b.vx, g->b.qr, g->b.ao, T);
    PM('K');
    mm(g, &L->wo, g->b.ao, H * D, g->b.out, n, T);
    PM('a');
}

static void b_ple(gpu_ctx * g, int il, uint32_t T) {
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const uint32_t n = hp->n_embd, hcd = hp->hc * n, PD = hp->ple_n_heads * hp->ple_head_dim;
    mtl_group_begin();
    mm(g, &L->ple_key, g->b.ple_emb, PD, g->b.pkey, hcd, T);
    mm(g, &L->ple_value, g->b.ple_emb, PD, g->b.pval, n, T);
    bnorm(g, BA(g, g->b.R), W(&L->ple_nq), BA(g, g->b.pq), n, hp->hc, n, n, n, true, false, hcd, hcd, T);
    mtl_group_end();
    bnorm(g, BA(g, g->b.pkey), W(&L->ple_nk), BA(g, g->b.pkey), n, hp->hc, n, n, n, true, false, hcd, hcd, T);
    const bhc_params hp_ = { n, hp->hc, 0, 0, T };
    const mtl_arg ga[3] = { BA(g, g->b.pkey), BA(g, g->b.pq), BA(g, g->b.pgate) };
    mtl_run2(g->bk_ple_gate, ga, 3, &hp_, sizeof(hp_), hp->hc, T, 256);
    const uint32_t snap_rows = g->verify && g->rs_rows ? (T - 1 < (uint32_t) g->rs_rows ? T - 1 : (uint32_t) g->rs_rows) : 0;
    struct { uint32_t n, hc, K, NG, T; float eps; uint32_t snap_rows, snap_stride; } pp =
        { n, hp->hc, hp->ple_kernel, hp->ple_ngram, T, hp->eps, snap_rows, (uint32_t) (mtl_size(g->ple_hist) / 4) };
    const mtl_arg snap = snap_rows ? (mtl_arg) { g->rs_ple, 0 } : (mtl_arg) { g->ple_hist, 0 };
    PM('o');
    if (g->bk_ple_scale >= 0 && g->bk_ple_conv >= 0 && g->bk_ple_hist >= 0) {
        const mtl_arg val = BA(g, g->b.pval), gate = BA(g, g->b.pgate), scale = BA(g, g->b.pscale), hist = { g->ple_hist, 0 };
        const mtl_arg sa[3] = { val, gate, scale };
        mtl_run2(g->bk_ple_scale, sa, 3, &pp, sizeof(pp), hp->hc, T, 256);
        const mtl_arg ca[7] = { val, gate, scale, W(&L->ple_nc), W(&L->ple_conv), hist, BA(g, g->b.R) };
        mtl_run2(g->bk_ple_conv, ca, 7, &pp, sizeof(pp), groups_of(hcd, 256), T, 256);
        const mtl_arg ha[6] = { val, gate, scale, W(&L->ple_nc), hist, snap };
        mtl_run(g->bk_ple_hist, ha, 6, &pp, sizeof(pp), NULL, 0, groups_of(hcd, 256), 256);
    } else {
        const mtl_arg aa[7] = {
            BA(g, g->b.pval), BA(g, g->b.pgate), W(&L->ple_nc), W(&L->ple_conv), { g->ple_hist, 0 }, BA(g, g->b.R), snap,
        };
        mtl_run(g->bk_ple_apply, aa, 7, &pp, sizeof(pp), NULL, 0, hp->hc, 256);
    }
    PM('p');
}

// routing for T tokens: top-k per token, pairs grouped by expert, experts made resident, entries written.
// returns the number of experts used and the largest group
static int b_route(gpu_ctx * g, int il, uint32_t T, uint32_t * max_cnt) {
    const hparams * hp = &g->m->hp;
    const int NE = hp->n_expert, NU = hp->n_expert_used;
    float * act = mtl_contents(g->bact);
    uint8_t * ib = mtl_contents(g->bint);
    uint32_t * pair = (uint32_t *) (ib + g->bi.pair), * ids = (uint32_t *) (ib + g->bi.ids);
    mm_entry * ent = (mm_entry *) (ib + g->bi.ent);

    int * sel = malloc((size_t) T * NU * sizeof(int));
    int cnt[NE], start[NE], fill[NE];
    memset(cnt, 0, sizeof(cnt));
    for (uint32_t t = 0; t < T; ++t) {
        top_k(act + g->b.rlog + (size_t) t * NE, NE, NU, sel + t * NU, act + g->b.ew + (size_t) t * NU);
        for (int k = 0; k < NU; ++k) cnt[sel[t * NU + k]]++;
    }
    int used[NE], n_used = 0;
    *max_cnt = 0;
    for (int e = 0; e < NE; ++e) {
        if (cnt[e]) { used[n_used++] = e; if ((uint32_t) cnt[e] > *max_cnt) *max_cnt = cnt[e]; }
    }
    // partition into small experts (<= 8 tokens, routed to mvnid) and large (> 8, flat 32-token tiles for mmidt)
    int order[NE], n_small = 0;
    for (int i = 0; i < n_used; ++i) if (cnt[used[i]] <= 8) n_small++;
    int s_pos = 0, l_pos = n_small;
    for (int i = 0; i < n_used; ++i) {
        if (cnt[used[i]] <= 8) order[s_pos++] = i;
        else order[l_pos++] = i;
    }
    int p = 0, small_pairs = 0;
    for (int idx = 0; idx < n_used; ++idx) {
        const int e = used[order[idx]];
        start[e] = p; fill[e] = 0; p += cnt[e];
        if (idx < n_small) small_pairs += cnt[e];
    }
    for (uint32_t t = 0; t < T; ++t) {
        for (int k = 0; k < NU; ++k) {
            const int e = sel[t * NU + k], q = start[e] + fill[e]++;
            pair[t * NU + k] = q;
            ids[q] = t;
        }
    }
    free(sel);

    int slot[NE];
    g->tick++;
    ensure(g, il, used, n_used, slot, false);
    for (int i = 0; i < n_used; ++i) g->use_score[slot[i]] = cnt[used[i]];
    const glayer * L = &g->L[il];
    mm_tile * tiles = (mm_tile *) (ib + g->bi.tiles);
    int n_tiles = 0;
    for (int idx = 0; idx < n_used; ++idx) {
        const int i = order[idx], e = used[i];
        const uint64_t base = (uint64_t) slot[i] * g->slot_size;
        for (int part = 0; part < 3; ++part) {
            ent[part * NE + idx] = (mm_entry) { base + L->ex[part].slot_off, (uint32_t) start[e], (uint32_t) cnt[e] };
        }
        if (cnt[e] > 8) {
            for (uint32_t t0 = 0; t0 < (uint32_t) cnt[e]; t0 += 32) {
                tiles[n_tiles++] = (mm_tile) { (uint32_t) idx, t0 };
            }
        }
    }
    g->b_small = n_small;
    g->b_tiles = n_tiles;
    g->b_small_pairs = small_pairs;
    return n_used;
}

// encodes the experts of layer il for T tokens; the entries are written by b_route while the GPU waits
static void b_experts(gpu_ctx * g, int il, uint32_t T, int n_used, uint32_t max_cnt) {
    const hparams * hp = &g->m->hp;
    const glayer * L = &g->L[il];
    const uint32_t NE = hp->n_expert, NU = hp->n_expert_used, ff = hp->n_ff_exp, n = hp->n_embd, P = T * NU;
    const exp_part * eg = &L->ex[0], * eu = &L->ex[1], * ed = &L->ex[2];
    const size_t es = sizeof(mm_entry);

    const bool bucket = T > 8;
    bool fused_routed = false, fused_sh = false;
    mtl_group_begin();
    if (!bucket) {
        mtl_matmul_id(eg->type, g->slots, eg->rb, eg->ne0, eg->ne1, g->bint, g->bi.ent, n_used, max_cnt, g->bint, g->bi.ids,
                      g->bact, g->b.mixed * 4, n, g->bact, g->b.G * 4, ff);
        mtl_matmul_id(eu->type, g->slots, eu->rb, eu->ne0, eu->ne1, g->bint, g->bi.ent + NE * es, n_used, max_cnt, g->bint, g->bi.ids,
                      g->bact, g->b.mixed * 4, n, g->bact, g->b.U * 4, ff);
    } else {
        if (g->b_small > 0) {
            mtl_matmul_id(eg->type, g->slots, eg->rb, eg->ne0, eg->ne1, g->bint, g->bi.ent, (uint32_t) g->b_small, 8, g->bint, g->bi.ids,
                          g->bact, g->b.mixed * 4, n, g->bact, g->b.G * 4, ff);
            mtl_matmul_id(eu->type, g->slots, eu->rb, eu->ne0, eu->ne1, g->bint, g->bi.ent + NE * es, (uint32_t) g->b_small, 8, g->bint, g->bi.ids,
                          g->bact, g->b.mixed * 4, n, g->bact, g->b.U * 4, ff);
        }
        if (g->b_tiles > 0) {
            if (eg->type == eu->type && eg->ne0 == eu->ne0 && eg->ne1 == eu->ne1 && eg->rb == eu->rb &&
                mtl_matmul_id_tiles_gu(eg->type, g->slots, eg->rb, eg->ne0, eg->ne1, g->bint, g->bi.ent, NE, g->bint, g->bi.tiles,
                                       (uint32_t) g->b_tiles, g->bint, g->bi.ids, g->bact, g->b.mixed * 4, n, g->bact, g->b.Hh * 4, ff)) {
                fused_routed = true;
            } else {
                mtl_matmul_id_tiles(eg->type, g->slots, eg->rb, eg->ne0, eg->ne1, g->bint, g->bi.ent, g->bint, g->bi.tiles, (uint32_t) g->b_tiles,
                                    g->bint, g->bi.ids, g->bact, g->b.mixed * 4, n, g->bact, g->b.G * 4, ff);
                mtl_matmul_id_tiles(eu->type, g->slots, eu->rb, eu->ne0, eu->ne1, g->bint, g->bi.ent + NE * es, g->bint, g->bi.tiles, (uint32_t) g->b_tiles,
                                    g->bint, g->bi.ids, g->bact, g->b.mixed * 4, n, g->bact, g->b.U * 4, ff);
            }
        } else {
            fused_routed = true;
        }
    }
    if (bucket && L->gate_sh.type == L->up_sh.type && L->gate_sh.ne0 == L->up_sh.ne0 && L->gate_sh.ne1 == L->up_sh.ne1 &&
        L->gate_sh.rb == L->up_sh.rb &&
        mtl_matmul_gu(L->gate_sh.type, L->gate_sh.b, L->gate_sh.off, L->up_sh.b, L->up_sh.off, L->gate_sh.rb,
                      L->gate_sh.ne0, L->gate_sh.ne1, g->bact, g->b.mixed * 4, n, g->bact, (g->b.Hh + (size_t) P * ff) * 4, ff, T)) {
        fused_sh = true;
    } else {
        mm(g, &L->gate_sh, g->b.mixed, n, g->b.G + (size_t) P * ff, ff, T);
        mm(g, &L->up_sh, g->b.mixed, n, g->b.U + (size_t) P * ff, ff, T);
    }
    mtl_group_end();
    PM('E');

    if (fused_routed && fused_sh) {
        if (g->b_small_pairs > 0) {
            const uint32_t nn = (uint32_t) g->b_small_pairs * ff;
            const mtl_arg sa[3] = { BA(g, g->b.G), BA(g, g->b.U), BA(g, g->b.Hh) };
            mtl_run(g->k_swiglu, sa, 3, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
        }
    } else {
        const uint32_t nn = (P + T) * ff;
        const mtl_arg sa[3] = { BA(g, g->b.G), BA(g, g->b.U), BA(g, g->b.Hh) };
        mtl_run(g->k_swiglu, sa, 3, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
    }

    mtl_group_begin();
    if (!bucket) {
        mtl_matmul_id(ed->type, g->slots, ed->rb, ed->ne0, ed->ne1, g->bint, g->bi.ent + 2 * NE * es, n_used, max_cnt, g->bint, g->bi.iota,
                      g->bact, g->b.Hh * 4, ff, g->bact, g->b.dd * 4, n);
    } else {
        if (g->b_small > 0)
            mtl_matmul_id(ed->type, g->slots, ed->rb, ed->ne0, ed->ne1, g->bint, g->bi.ent + 2 * NE * es, (uint32_t) g->b_small, 8, g->bint, g->bi.iota,
                          g->bact, g->b.Hh * 4, ff, g->bact, g->b.dd * 4, n);
        if (g->b_tiles > 0)
            mtl_matmul_id_tiles(ed->type, g->slots, ed->rb, ed->ne0, ed->ne1, g->bint, g->bi.ent + 2 * NE * es, g->bint, g->bi.tiles, (uint32_t) g->b_tiles,
                                g->bint, g->bi.iota, g->bact, g->b.Hh * 4, ff, g->bact, g->b.dd * 4, n);
    }
    mm(g, &L->down_sh, g->b.Hh + (size_t) P * ff, ff, g->b.dd + (size_t) P * n, n, T);
    mtl_group_end();
    PM('D');

    struct { uint32_t n, n_used, T; } mp = { n, NU, T };
    const mtl_arg ma[6] = { BA(g, g->b.dd), BA(g, g->b.dd + (size_t) P * n), BA(g, g->b.ew), { g->bint, g->bi.pair },
                            BA(g, g->b.shl), BA(g, g->b.out) };
    mtl_run(g->bk_moe, ma, 6, &mp, sizeof(mp), NULL, 0, groups_of(n * T, 256), 256);
    b_hc_combine(g, T);
    PM('x');
}

#define GPU_EVBATCH_MAX 8
static void chunk_done(gpu_ctx * g, const int * toks, uint32_t T, float * logits);

// the end of a chunk: MTP catch-up input, then the head (every row when checking drafts, else the last)
static void enc_chunk_head(gpu_ctx * g, uint32_t T) {
    const hparams * hp = &g->m->hp;
    const int n = hp->n_embd, hcd = hp->hc * n;
    if (g->mtp_on && T > 1) {   // catch-up rows 1..T-1: the residual of the row before
        const uint32_t nn = (T - 1) * (uint32_t) hcd;
        const mtl_arg sa[2] = { BA(g, g->b.R), BA(g, g->b.mtp_hs + (size_t) hcd) };
        mtl_run(g->k_copy, sa, 2, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
    }
    if (g->verify) {
        // every row through the head, so a draft can be checked against each position
        b_hc_mix(g, &g->hc_head_norm, &g->hc_head_down, &g->hc_head_up, 0, T);
        mm(g, &g->output, g->b.mixed, n, g->b.vlogits, hp->n_vocab, T);
        const uint32_t nn = T * (uint32_t) hcd;
        const mtl_arg va[2] = { BA(g, g->b.R), { g->vh, 0 } };
        mtl_run(g->k_copy, va, 2, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
    } else {
        b_hc_mix(g, &g->hc_head_norm, &g->hc_head_down, &g->hc_head_up, T - 1, 1);
        mm(g, &g->output, g->b.mixed, n, g->b.logits, hp->n_vocab, 1);
    }
    const uint32_t nn1 = (uint32_t) hcd;
    const mtl_arg ha[2] = { BA(g, g->b.R + (size_t) (T - 1) * hcd), { g->h_trunk, 0 } };
    mtl_run(g->k_copy, ha, 2, &nn1, sizeof(nn1), NULL, 0, groups_of(nn1, 256), 256);
    PM('o');
}

static void enc_chunk_layer(gpu_ctx * g, int il, uint32_t T) {
    const model * m = g->m;
    const hparams * hp = &m->hp;
    const glayer * L = &g->L[il];
    const int n = hp->n_embd, NE = hp->n_expert;
    if (m->layers[il].ple) b_ple(g, il, T);
    b_hc_mix(g, &L->hc_attn_norm, &L->hc_attn_di, &L->hc_attn_up, 0, T);
    if (g->n_tap && g->tap_of[il] >= 0) enc_tap(g, il, BA(g, g->b.mixed), T);
    if (m->layers[il].recurrent) b_gdn(g, il, T); else b_attn(g, il, T);
    b_hc_combine(g, T);
    b_hc_mix(g, &L->hc_ffn_norm, &L->hc_ffn_di, &L->hc_ffn_up, 0, T);
    mtl_group_begin();
    mm(g, &L->router, g->b.mixed, n, g->b.rlog, NE, T);
    mm(g, &L->shg, g->b.mixed, n, g->b.shl, 1, T);
    mtl_group_end();
    PM('r');
}

static void forward_chunk_ev(gpu_ctx * g, const int * toks, uint32_t T, float * logits) {
    const hparams * hp = &g->m->hp;
    const int NE = hp->n_expert, NU = hp->n_expert_used;
    const uint32_t n_ent = T * (uint32_t) NU;   // the most experts T tokens can use
    const uint64_t ev0 = g->ev;
    dispatch_group_wait(g->pend, DISPATCH_TIME_FOREVER);   // expert loads a big chunk left running
    g->st.t_fill += g->pend_t;
    g->pend_t = 0;
    // Q4M_PROF with Q4M_NOSTOP_TIMING: no pauses, the last pass's routing reused (timing only, wrong output)
    const bool prof = g->pos > 0 && getenv("Q4M_PROF") && getenv("Q4M_NOSTOP_TIMING");
    mtl_prof_enable(prof);
    if (prof) {   // made-up routing for timing: every token its own 8 experts, from cache slots in turn
        uint8_t * ib = mtl_contents(g->bint);
        uint32_t * pair = (uint32_t *) (ib + g->bi.pair), * ids = (uint32_t *) (ib + g->bi.ids);
        mm_entry * en = (mm_entry *) (ib + g->bi.ent);
        const glayer * L0 = &g->L[0];
        for (uint32_t i = 0; i < n_ent; ++i) {
            pair[i] = i;
            ids[i] = i / (uint32_t) NU;
            const uint64_t base = (uint64_t) ((i * 37) % (uint32_t) g->n_slots) * g->slot_size;
            for (int part = 0; part < 3; ++part) en[part * NE + i] = (mm_entry) { base + L0->ex[part].slot_off, i, 1 };
        }
    }
    mtl_begin();
    for (int il = 0; il < hp->n_layer; ++il) {
        if (il > 0) b_experts(g, il - 1, T, (int) n_ent, T);
        enc_chunk_layer(g, il, T);
        if (!prof) mtl_signal_wait(ev0 + 2 * il + 1, ev0 + 2 * il + 2);
    }
    b_experts(g, hp->n_layer - 1, T, (int) n_ent, T);
    enc_chunk_head(g, T);
    mtl_commit();

    const double t0 = now_s();
    double t_cpu = 0;
    mm_entry * ent = (mm_entry *) ((uint8_t *) mtl_contents(g->bint) + g->bi.ent);
    const bool do_prefetch = prefetch_on();
    float * xs = do_prefetch ? malloc(sizeof(float) * T * hp->n_embd) : NULL;
    for (int il = 0; il < hp->n_layer && !prof; ++il) {
        mtl_event_wait(ev0 + 2 * il + 1);
        const double t1 = now_s();
        uint32_t max_cnt;
        const int n_used = b_route(g, il, T, &max_cnt);
        for (int part = 0; part < 3; ++part)
            for (uint32_t i = (uint32_t) n_used; i < n_ent; ++i) ent[part * NE + i] = (mm_entry) { 0, 0, 0 };
        if (xs) memcpy(xs, (float *) mtl_contents(g->bact) + g->b.mixed, sizeof(float) * T * hp->n_embd);
        t_cpu += now_s() - t1;
        mtl_event_signal(ev0 + 2 * il + 2);
        if (xs && il + 1 < hp->n_layer) {
            const double t2 = now_s();
            prefetch_async(g, il + 1, xs, (int) T);
            t_cpu += now_s() - t2;
        }
    }
    free(xs);
    g->st.t_gpu_busy += mtl_end();
    mtl_prof_enable(false);
    g->st.t_gpu_wait += now_s() - t0 - t_cpu;
    if (!prof) g->ev = ev0 + 2 * hp->n_layer;
    chunk_done(g, toks, T, logits);
}

// T <= T_max tokens; logits of the last token. next_toks/next_T: the chunk after this one, whose inputs are staged
// while this one runs on the GPU (NULL/0 for the last chunk)
static void forward_chunk(gpu_ctx * g, const int * toks, uint32_t T, float * logits,
                          const int * next_toks, uint32_t next_T) {
    const model * m = g->m;
    const hparams * hp = &m->hp;

    if (g->pos == 0) for (int i = 0; i < MAX_NGRAM; ++i) g_prev[i] = -1;
    const double ts0 = now_s();
    mtp_stage_prev(g);
    g->evict_mru = T >= 64;
    const bool guess = T >= 64 && T <= guess_max_t();   // layer 0 has no layer before it: b_route loads its experts
    const gpu_stats sg0 = g->st;
    if (T >= 64 && !guess && hp->n_layer > 0 && hp->n_expert <= 256) {
        pend_wait(g);
        int all[256];
        for (int e = 0; e < hp->n_expert; ++e) all[e] = e;
        g->pend_n = ensure_plan(g, 0, all, hp->n_expert, NULL, true, g->pend_e, g->pend_s);
        g->pend_il = 0;
        if (g->pend_n) {
            dispatch_group_async(g->pend, g->pend_q, ^{
                g->pend_t = load_experts_raw(g, g->pend_il, g->pend_e, g->pend_s, g->pend_n);
            });
        }
    }
    // each token's history first (it runs on), then embeddings and engram rows for all tokens in parallel
    if (g->staged) {
        // the chunk before this one already staged these inputs while it ran on the GPU: they are in the other slot
        size_t t = g->b.R; g->b.R = g->b.R2; g->b.R2 = t;
        t = g->b.ple_emb; g->b.ple_emb = g->b.ple_emb2; g->b.ple_emb2 = t;
        g->staged = 0;
    } else {
        stage_chunk(g, toks, T, g->b.R, g->b.ple_emb);
    }

    const double t_stage = now_s() - ts0;
    // A few tokens (checking drafts): the whole pass is queued in one command buffer, sized for the most experts
    // T tokens can use, and the GPU pauses at each router for the CPU's routing, as in gpu_forward.
    if (T <= GPU_EVBATCH_MAX && !getenv("Q4M_NO_EVBATCH")) {
        forward_chunk_ev(g, toks, T, logits);
        return;
    }

    // the next chunk's inputs are staged on another thread while this chunk runs on the GPU (0.27 ms a token on
    // the main thread otherwise, all of it GPU-idle)
    if (next_T >= 64 && !stage_off()) {
        const size_t R2 = g->b.R2, P2 = g->b.ple_emb2;
        dispatch_group_async(g->stage, g->stage_q, ^{
            stage_chunk(g, next_toks, next_T, R2, P2);
        });
        g->staged = 1;
    }

    // the experts of a layer are encoded after the CPU has routed it, so the command buffer is built
    // layer by layer: each segment ends at a router and the GPU waits for the CPU's go
    mtl_prof_enable(getenv("Q4M_PROF") != NULL);   // Q4M_PROF: GPU time by part (ppbench prints it)
    double t_pend = 0, t_route = 0, t_enc = 0, t_endw = 0, t_g0 = g->st.t_gpu_busy;
    const uint64_t ev0 = g->ev;
    int n_used = 0, sum_used = 0;
    uint32_t max_cnt = 0;
    const double t0 = now_s();
    double t_cpu = 0;
    for (int il = 0; il <= hp->n_layer; ++il) {
        const double te0 = now_s();
        mtl_begin();
        if (il > 0) b_experts(g, il - 1, T, n_used, max_cnt);
        if (il == hp->n_layer) {
            enc_chunk_head(g, T);
            g->st.t_gpu_busy += mtl_end();
            break;
        }
        enc_chunk_layer(g, il, T);
        t_enc += now_s() - te0;
        { const double tw = now_s(); g->st.t_gpu_busy += mtl_end(); t_endw += now_s() - tw; }        const double t1 = now_s();
        dispatch_group_wait(g->pend, DISPATCH_TIME_FOREVER);
        t_pend += now_s() - t1;
        g->st.t_fill += g->pend_t;
        g->pend_t = 0;
        const double t2 = now_s();
        n_used = b_route(g, il, T, &max_cnt);
        t_route += now_s() - t2;
        sum_used += n_used;
        // a big chunk uses most of a layer's experts: load all of the next layer's while the GPU works (a short one:
        // only the guessed ones)
        if (T >= 64 && il + 1 < hp->n_layer && hp->n_expert <= 256) {
            int all[256], n_all = hp->n_expert;
            if (guess) n_all = guess_experts(g, il + 1, (const float *) mtl_contents(g->bact) + g->b.mixed, T, all);
            else for (int e = 0; e < hp->n_expert; ++e) all[e] = e;
            g->pend_n = ensure_plan(g, il + 1, all, n_all, NULL, true, g->pend_e, g->pend_s);
            g->pend_il = il + 1;
            if (g->pend_n) {
                dispatch_group_async(g->pend, g->pend_q, ^{
                    g->pend_t = load_experts_raw(g, g->pend_il, g->pend_e, g->pend_s, g->pend_n);
                });
            }
        }
        if (getenv("Q4M_DEBUG_ROUTE") && il % 10 == 0) fprintf(stderr, "pos %d layer %d: %d experts, max %u tokens\n", g->pos, il, n_used, max_cnt);
        t_cpu += now_s() - t1;
    }
    g->st.t_gpu_wait += now_s() - t0 - t_cpu;
    g->evict_mru = false;
    mtl_prof_enable(false);
    dispatch_group_wait(g->stage, DISPATCH_TIME_FOREVER);   // the next chunk's inputs must be done before the swap
    if (getenv("Q4M_PPTIME"))
        fprintf(stderr, "chunk %u: %.0f of %d experts used a layer, %llu loaded ahead, %llu loaded late\n", T,
                (double) sum_used / hp->n_layer, hp->n_expert, (unsigned long long) (g->st.prefetch_loads - sg0.prefetch_loads),
                (unsigned long long) (g->st.misses - sg0.misses));
    if (getenv("Q4M_PPTIME"))
        fprintf(stderr, "chunk %u: wall %.2f s, inputs %.2f s, encode %.2f s, waiting for loads %.2f s, routing+loads %.2f s, in mtl_end %.2f s of which gpu %.2f s\n", T,
                now_s() - ts0, t_stage, t_enc, t_pend, t_route, t_endw, g->st.t_gpu_busy - t_g0);
    (void) ev0;
    chunk_done(g, toks, T, logits);
}

// after a chunk: logits, position, and the MTP layer's catch-up
static void chunk_done(gpu_ctx * g, const int * toks, uint32_t T, float * logits) {
    const hparams * hp = &g->m->hp;
    float * act = mtl_contents(g->bact);
    if (logits) memcpy(logits, act + g->b.logits, (size_t) hp->n_vocab * sizeof(float));
    g->pos += T;
    g->st.tokens += T;
    if (g->mtp_on) {
        if (g->verify && T <= GPU_VERIFY_ROWS) {   // put off: gpu_verify_keep may drop rows, the next draft step runs it
            g->mpend_n = (int) T;
            g->mpend_pos0 = g->pos - (int) T;
            for (uint32_t i = 0; i < T; ++i) g->mpend_toks[i] = toks[i];
        } else {
            mtp_catchup(g, toks, T, g->pos - (int) T);
        }
    }
}

typedef struct { int score; int slot; uint64_t lu; } reorder_ent;

static int cmp_use(const void * a, const void * b) {
    const reorder_ent * x = a, * y = b;
    if (x->score != y->score) return x->score < y->score ? -1 : 1;
    if (x->lu != y->lu) return x->lu < y->lu ? -1 : 1;
    return (x->slot > y->slot) - (x->slot < y->slot);
}

// After reading a prompt the cache is full of the last layers' experts in MRU order, which says nothing about
// what the next tokens need. Reorder the same slots: experts that more tokens of the last big chunk routed are
// kept longest, the rest in their old order. The tokens after the prompt then start from a useful LRU order.
static void cache_reorder(gpu_ctx * g) {
    if (getenv("Q4M_NO_LRU_RESET")) return;
    const int n = g->n_slots;
    reorder_ent * ord = malloc((size_t) n * sizeof(*ord));
    if (!ord) return;
    for (int i = 0; i < n; ++i) ord[i] = (reorder_ent) { g->use_score[i], i, g->last_use[i] };
    qsort(ord, (size_t) n, sizeof(*ord), cmp_use);
    for (int i = 0; i < n; ++i) g->last_use[ord[i].slot] = (uint64_t) i + 1;
    free(ord);
    g->tick = (uint64_t) n + 2;
}

void gpu_forward_batch(gpu_ctx * g, const int * toks, int n_tok, float * logits) {
    bool mru = false;
    for (int i = 0; i < n_tok; i += g->T_max) {
        const int T = n_tok - i < g->T_max ? n_tok - i : g->T_max;
        const int rest = n_tok - i - T;
        const int nT = rest < g->T_max ? rest : g->T_max;
        if (T >= 64) mru = true;
        forward_chunk(g, toks + i, (uint32_t) T, logits, rest > 0 ? toks + i + T : NULL, (uint32_t) nT);
    }
    if (mru) cache_reorder(g);
}

void gpu_reset(gpu_ctx * g) {
    g->mpend_n = 0;
    g->staged = 0;
    memset(mtl_contents(g->gdn_conv), 0, mtl_size(g->gdn_conv));
    memset(mtl_contents(g->gdn_state), 0, mtl_size(g->gdn_state));
    memset(mtl_contents(g->ple_hist), 0, mtl_size(g->ple_hist));
    memset(mtl_contents(g->idx_pool), 0, mtl_size(g->idx_pool));
    g->pos = 0;
}

int gpu_pos(const gpu_ctx * g) { return g->pos; }

// =============================================================================================
// MTP draft: one extra layer that turns (token, the trunk residual of the position before it) into a guess for the
// next token. Its residual carries over to the next guess, so every guess after the first costs one layer only.

bool gpu_has_mtp(const gpu_ctx * g) { return g->has_mtp != 0; }

// the chain starts from the trunk residual of the token that was just read
void gpu_mtp_start(gpu_ctx * g) { memcpy(mtl_contents(g->mtp_h), mtl_contents(g->h_trunk), mtl_size(g->h_trunk)); }

// The MTP layer over T <= MTP_CHUNK tokens at positions pos0.. : token t is paired with h row t (the trunk residual
// of the position before it, hc*n wide). Writes the layer's attention cells for those positions. With `head`, also
// the logits of the last row (b.logits) and its residual into mtp_h, for the next draft step.
static void mtp_run(gpu_ctx * g, const int * toks, uint32_t T, int pos0, mtl_arg h, bool head) {
    const model * m = g->m;
    const hparams * hp = &m->hp;
    const uint32_t n = hp->n_embd, hcd = hp->hc * n;
    const int il = hp->n_layer;
    const glayer * L = &g->L[il];
    float * act = mtl_contents(g->bact);
    const int pos_save = g->pos;
    g->pos = pos0;

    for (uint32_t t = 0; t < T; ++t)
        dequant_row(m->tok_embd.type, m->tok_embd.data + (uint64_t) toks[t] * m->tok_embd.row_bytes, act + g->b.R + (size_t) t * hcd, n);

    // [enorm(embedding) ; hnorm(h)] per hc stream -> eh_proj, the layer's residual
    mtl_begin();
    bnorm(g, BA(g, g->b.R), W(&g->mtp_enorm), BA(g, g->b.mtp_e), n, 1, n, n, 0, true, false, hcd, n, T);
    bnorm(g, h, W(&g->mtp_hnorm), BA(g, g->b.mtp_h), hcd, 1, hcd, hcd, 0, true, false, hcd, hcd, T);
    {
        const struct { uint32_t n, hc, T; } cp = { n, (uint32_t) hp->hc, T };
        const mtl_arg ca[3] = { BA(g, g->b.mtp_e), BA(g, g->b.mtp_h), BA(g, g->b.mtp_in) };
        mtl_run(g->k_mtp_cat, ca, 3, &cp, sizeof(cp), NULL, 0, groups_of(T * 2 * hcd, 256), 256);
    }
    mm(g, &g->mtp_eh_proj, g->b.mtp_in, 2 * n, g->b.R, n, T * hp->hc);
    b_hc_mix(g, &L->hc_attn_norm, &L->hc_attn_di, &L->hc_attn_up, 0, T);
    b_attn(g, il, T);
    b_hc_combine(g, T);
    b_hc_mix(g, &L->hc_ffn_norm, &L->hc_ffn_di, &L->hc_ffn_up, 0, T);
    mtl_group_begin();
    mm(g, &L->router, g->b.mixed, n, g->b.rlog, hp->n_expert, T);
    mm(g, &L->shg, g->b.mixed, n, g->b.shl, 1, T);
    mtl_group_end();
    g->st.t_gpu_busy += mtl_end();

    dispatch_group_wait(g->pend, DISPATCH_TIME_FOREVER);   // a background expert load must not race this layer's
    uint32_t max_cnt = 0;
    const int n_used = b_route(g, il, T, &max_cnt);

    mtl_begin();
    b_experts(g, il, T, n_used, max_cnt);
    if (head) {
        b_hc_mix(g, &g->mtp_head_norm, &g->mtp_head_down, &g->mtp_head_up, T - 1, 1);
        mm(g, &g->output, g->b.mixed, n, g->b.logits, hp->n_vocab, 1);
        const uint32_t nn = hcd;
        const mtl_arg ha[2] = { BA(g, g->b.R + (size_t) (T - 1) * hcd), { g->mtp_h, 0 } };
        mtl_run(g->k_copy, ha, 2, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
    }
    g->st.t_gpu_busy += mtl_end();
    g->pos = pos_save;
}

// catch-up after the trunk read toks[0, T) at positions pos0..: mtp_hs holds the h rows (row t = trunk residual of
// position pos0 + t - 1)
static void mtp_catchup(gpu_ctx * g, const int * toks, uint32_t T, int pos0) {
    const uint32_t hcd = g->m->hp.hc * g->m->hp.n_embd;
    const uint32_t C = (uint32_t) (g->T_max < MTP_CHUNK ? g->T_max : MTP_CHUNK);
    for (uint32_t t = 0; t < T; t += C) {
        const uint32_t c = T - t < C ? T - t : C;
        mtp_run(g, toks + t, c, pos0 + (int) t, BA(g, g->b.mtp_hs + (size_t) t * hcd), false);
    }
}

// runs a put-off catch-up now (before anything else uses the MTP layer's cells or b.mtp_hs)
static void mtp_flush(gpu_ctx * g) {
    if (g->mpend_n <= 0) return;
    const int n = g->mpend_n;
    g->mpend_n = 0;
    mtp_catchup(g, g->mpend_toks, (uint32_t) n, g->mpend_pos0);
}

bool gpu_set_keep_rows(gpu_ctx * g, int rows) {
    if (rows < 1) rows = 1;
    if (rows > GPU_VERIFY_ROWS - 1) rows = GPU_VERIFY_ROWS - 1;
    if (g->rs_rows == rows) return true;
    if (g->rs_rows) { mtl_free(g->rs_state); mtl_free(g->rs_conv); mtl_free(g->rs_ple); g->rs_rows = 0; }
    g->rs_state = mtl_alloc((size_t) rows * mtl_size(g->gdn_state));
    g->rs_conv = mtl_alloc((size_t) rows * mtl_size(g->gdn_conv));
    g->rs_ple = mtl_alloc((size_t) rows * mtl_size(g->ple_hist));
    if (!g->rs_state || !g->rs_conv || !g->rs_ple) {
        if (g->rs_state) mtl_free(g->rs_state);
        if (g->rs_conv) mtl_free(g->rs_conv);
        if (g->rs_ple) mtl_free(g->rs_ple);
        return false;
    }
    g->rs_rows = rows;
    if (getenv("Q4M_DEBUG_MEM"))
        fprintf(stderr, "gpu: draft checking keeps %d row states, %.0f MB\n", rows,
                rows * (mtl_size(g->gdn_state) + mtl_size(g->gdn_conv) + mtl_size(g->ple_hist)) / 1048576.0);
    return true;
}

void gpu_set_mtp(gpu_ctx * g, bool on) {
    g->mtp_on = on && g->has_mtp;
    if (g->mtp_on && !g->rs_rows) gpu_set_keep_rows(g, GPU_SPEC_MAX_DRAFT);
}

// reads token tok at kv_pos through the MTP layer, paired with the residual in mtp_h; leaves the logits in
// gpu_mtp_logits and the new residual in mtp_h
void gpu_mtp_step(gpu_ctx * g, int tok, int kv_pos) {
    if (g->mpend_n > 0 && g->mpend_pos0 + g->mpend_n == kv_pos && g->mpend_n < GPU_VERIFY_ROWS) {
        // the put-off catch-up and this step in one pass: this step's h row (the trunk residual of the last row
        // kept) goes after the catch-up rows
        const int n = g->mpend_n;
        const uint32_t hcd = g->m->hp.hc * g->m->hp.n_embd;
        int toks[GPU_VERIFY_ROWS + 1];
        for (int i = 0; i < n; ++i) toks[i] = g->mpend_toks[i];
        toks[n] = tok;
        memcpy((float *) mtl_contents(g->bact) + g->b.mtp_hs + (size_t) n * hcd, mtl_contents(g->mtp_h), (size_t) hcd * 4);
        g->mpend_n = 0;
        mtp_run(g, toks, (uint32_t) n + 1, g->mpend_pos0, BA(g, g->b.mtp_hs), true);
        return;
    }
    mtp_flush(g);
    mtp_run(g, &tok, 1, kv_pos, (mtl_arg) { g->mtp_h, 0 }, true);
}

const float * gpu_mtp_logits(gpu_ctx * g) { return (const float *) mtl_contents(g->bact) + g->b.logits; }

// n_tok tokens at the next positions, with the logits and the residual of every row (for checking draft tokens).
// With drafting on, the recurrent state after each row is kept too, for gpu_verify_keep.
void gpu_forward_verify(gpu_ctx * g, const int * toks, int n_tok, float * logits_rows, float * h_rows) {
    const hparams * hp = &g->m->hp;
    g->vpos0 = g->pos;
    g->vT = n_tok;
    for (int i = 0; i < n_tok && i < GPU_VERIFY_ROWS; ++i) g->vtoks[i] = toks[i];
    for (int i = 0; i < MAX_NGRAM; ++i) g->vprev[i] = g_prev[i];
    g->verify = 1;
    gpu_forward_batch(g, toks, n_tok, NULL);
    g->verify = 0;
    memcpy(logits_rows, (const float *) mtl_contents(g->bact) + g->b.vlogits, (size_t) n_tok * hp->n_vocab * sizeof(float));
    if (h_rows) memcpy(h_rows, mtl_contents(g->vh), (size_t) n_tok * hp->hc * hp->n_embd * sizeof(float));
}

// after gpu_forward_verify: keep its first k rows and drop the rest, as if only those k tokens had been read
bool gpu_verify_keep(gpu_ctx * g, int k) {
    if (k >= g->vT) return true;
    const int r = k - 1;
    if (k < 1 || !g->rs_rows) return false;
    if (r >= g->rs_rows) {
        // past the kept row states: back to the last one, then read the kept rows after it again (a copy draft that
        // was right for a while). The MTP layer's put-off catch-up of the rows before goes first.
        const int base = g->rs_rows, vT = g->vT;
        int toks[GPU_VERIFY_ROWS];
        for (int t = 0; t < vT && t < GPU_VERIFY_ROWS; ++t) toks[t] = g->vtoks[t];
        if (!gpu_verify_keep(g, base)) return false;
        mtp_flush(g);
        gpu_forward_batch(g, toks + base, k - base, NULL);
        g->vT = k;
        return true;
    }
    const hparams * hp = &g->m->hp;
    const uint32_t hcd = hp->hc * hp->n_embd;
    mtl_begin();
    const mtl_buf * src[3] = { g->rs_state, g->rs_conv, g->rs_ple };
    mtl_buf * dst[3] = { g->gdn_state, g->gdn_conv, g->ple_hist };
    for (int i = 0; i < 3; ++i) {
        const uint32_t nn = (uint32_t) (mtl_size(dst[i]) / 4);
        const mtl_arg a[2] = { { (mtl_buf *) src[i], (size_t) r * mtl_size(dst[i]) }, { dst[i], 0 } };
        mtl_run(g->k_copy, a, 2, &nn, sizeof(nn), NULL, 0, groups_of(nn, 256), 256);
    }
    const mtl_arg ha[2] = { { g->vh, (size_t) r * hcd * 4 }, { g->h_trunk, 0 } };
    mtl_run(g->k_copy, ha, 2, &hcd, sizeof(hcd), NULL, 0, groups_of(hcd, 256), 256);
    g->st.t_gpu_busy += mtl_end();
    for (int i = 0; i < MAX_NGRAM; ++i) g_prev[i] = g->vprev[i];
    for (int t = 0; t < k; ++t) {
        for (int i = MAX_NGRAM - 1; i > 0; --i) g_prev[i] = g_prev[i - 1];
        g_prev[0] = g->vtoks[t];
    }
    g->pos = g->vpos0 + k;
    g->vT = k;
    if (g->mpend_n > k) g->mpend_n = k;
    return true;
}

// ---- sequence snapshots, for prompt caching

struct gpu_state {
    int    pos;
    int    prev[MAX_NGRAM];
    void * conv, * state, * hist, * htrunk;
    size_t conv_n, state_n, hist_n, htrunk_n;
    // cell snapshots: attention cache and raw indexer keys of cells [from, pos), pooled keys of blocks [b0, b1)
    void * kv, * raw, * pool;
    size_t kv_row, raw_row, pool_row, n_kv_layers, n_raw_layers, from, b0, b1, bytes;
};

// what a full snapshot copies, from the buffer sizes (the attention layers include the MTP layer's)
static void full_layout(const gpu_ctx * g, gpu_state * s) {
    const hparams * hp = &g->m->hp;
    s->kv_row = kv_row_bytes(hp, g_kvq8);
    s->n_kv_layers = mtl_size(g->kv_k) / ((size_t) g->n_ctx * s->kv_row);
    const size_t Dq = hp->idx_dim > 0 ? hp->idx_dim : 128, blk = hp->idx_block > 0 ? hp->idx_block : 4;
    s->raw_row = idx_raw_row_bytes(hp, g_kvq8);
    s->n_raw_layers = mtl_size(g->idx_raw) / ((size_t) g->n_ctx * s->raw_row);
    s->pool_row = Dq * 4;
    s->b0 = s->from / blk;
    s->b1 = (size_t) s->pos / blk;
    if (s->b1 < s->b0) s->b1 = s->b0;
}

static void * copy_of(mtl_buf * b, size_t * n) {
    *n = mtl_size(b);
    void * p = malloc(*n);
    memcpy(p, mtl_contents(b), *n);
    return p;
}

gpu_state * gpu_state_save(gpu_ctx * g) {
    mtp_flush(g);   // the MTP layer's cells must be complete in a snapshot
    gpu_state * s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->pos = g->pos;
    for (int i = 0; i < MAX_NGRAM; ++i) s->prev[i] = g_prev[i];
    s->conv = copy_of(g->gdn_conv, &s->conv_n);
    s->state = copy_of(g->gdn_state, &s->state_n);
    s->hist = copy_of(g->ple_hist, &s->hist_n);
    s->htrunk = copy_of(g->h_trunk, &s->htrunk_n);
    return s;
}

void gpu_state_restore(gpu_ctx * g, const gpu_state * s) {
    g->mpend_n = 0;
    memcpy(mtl_contents(g->gdn_conv), s->conv, s->conv_n);
    memcpy(mtl_contents(g->gdn_state), s->state, s->state_n);
    memcpy(mtl_contents(g->ple_hist), s->hist, s->hist_n);
    memcpy(mtl_contents(g->h_trunk), s->htrunk, s->htrunk_n);
    for (int i = 0; i < MAX_NGRAM; ++i) g_prev[i] = s->prev[i];
    g->pos = s->pos;
    gpu_state_restore_cells(g, s);
}

void gpu_state_free(gpu_state * s) {
    if (!s) return;
    free(s->conv);
    free(s->state);
    free(s->hist);
    free(s->htrunk);
    free(s->kv);
    free(s->raw);
    free(s->pool);
    free(s);
}

int gpu_state_pos(const gpu_state * s) { return s ? s->pos : 0; }

// copies the attention cells [from, s->pos) out of the engine's buffers into s (which has none yet)
bool gpu_state_take_cells(gpu_ctx * g, gpu_state * s, int from) {
    if (!s || s->kv) return false;
    s->from = (size_t) (from < 0 ? 0 : from > s->pos ? s->pos : from);
    full_layout(g, s);
    const size_t F = s->from, C = (size_t) s->pos - F, NB = s->b1 - s->b0;
    s->kv = malloc(2 * s->n_kv_layers * C * s->kv_row + 1);
    s->raw = malloc(s->n_raw_layers * C * s->raw_row + 1);
    s->pool = malloc(s->n_raw_layers * NB * s->pool_row + 1);
    if (!s->kv || !s->raw || !s->pool) {
        free(s->kv); free(s->raw); free(s->pool);
        s->kv = s->raw = s->pool = NULL;
        return false;
    }
    const uint8_t * K = mtl_contents(g->kv_k), * V = mtl_contents(g->kv_v);
    uint8_t * o = s->kv;
    for (size_t l = 0; l < s->n_kv_layers; ++l) {
        memcpy(o, K + (l * g->n_ctx + F) * s->kv_row, C * s->kv_row); o += C * s->kv_row;
        memcpy(o, V + (l * g->n_ctx + F) * s->kv_row, C * s->kv_row); o += C * s->kv_row;
    }
    const uint8_t * R = mtl_contents(g->idx_raw), * Q = mtl_contents(g->idx_pool);
    for (size_t l = 0; l < s->n_raw_layers; ++l) {
        memcpy((uint8_t *) s->raw + l * C * s->raw_row, R + (l * g->n_ctx + F) * s->raw_row, C * s->raw_row);
        memcpy((uint8_t *) s->pool + l * NB * s->pool_row, Q + (l * g->nbs + s->b0) * s->pool_row, NB * s->pool_row);
    }
    s->bytes = s->conv_n + s->state_n + s->hist_n + s->htrunk_n + 2 * s->n_kv_layers * C * s->kv_row +
               s->n_raw_layers * (C * s->raw_row + NB * s->pool_row);
    return true;
}

gpu_state * gpu_state_save_cells(gpu_ctx * g, int from) {
    gpu_state * s = gpu_state_save(g);
    if (!s) return NULL;
    if (!gpu_state_take_cells(g, s, from)) { gpu_state_free(s); return NULL; }
    return s;
}

void gpu_state_restore_cells(gpu_ctx * g, const gpu_state * s) {
    if (!s || !s->kv) return;
    const size_t F = s->from, C = (size_t) s->pos - F, NB = s->b1 - s->b0;
    uint8_t * K = mtl_contents(g->kv_k), * V = mtl_contents(g->kv_v);
    const uint8_t * o = s->kv;
    for (size_t l = 0; l < s->n_kv_layers; ++l) {
        memcpy(K + (l * g->n_ctx + F) * s->kv_row, o, C * s->kv_row); o += C * s->kv_row;
        memcpy(V + (l * g->n_ctx + F) * s->kv_row, o, C * s->kv_row); o += C * s->kv_row;
    }
    uint8_t * R = mtl_contents(g->idx_raw), * Q = mtl_contents(g->idx_pool);
    for (size_t l = 0; l < s->n_raw_layers; ++l) {
        memcpy(R + (l * g->n_ctx + F) * s->raw_row, (const uint8_t *) s->raw + l * C * s->raw_row, C * s->raw_row);
        memcpy(Q + (l * g->nbs + s->b0) * s->pool_row, (const uint8_t *) s->pool + l * NB * s->pool_row, NB * s->pool_row);
    }
}

// file form of a cell snapshot: a header of sizes, then the blobs. Every size is checked against this engine's
// buffers on reading, so a snapshot from another model or build is refused rather than misread.
typedef struct {
    uint64_t pos, from, b0, b1, conv_n, state_n, hist_n, htrunk_n, kv_row, raw_row, pool_row, n_kv_layers, n_raw_layers;
    int32_t  prev[MAX_NGRAM];
} state_hdr;

static bool put(FILE * f, const void * p, size_t n) { return fwrite(p, 1, n, f) == n; }
static bool get(FILE * f, void * p, size_t n) { return fread(p, 1, n, f) == n; }

bool gpu_state_write(FILE * f, const gpu_state * s) {
    if (!s || !s->kv) return false;
    state_hdr h = { (uint64_t) s->pos, s->from, s->b0, s->b1, s->conv_n, s->state_n, s->hist_n, s->htrunk_n,
                    s->kv_row, s->raw_row, s->pool_row, s->n_kv_layers, s->n_raw_layers, { 0 } };
    for (int i = 0; i < MAX_NGRAM; ++i) h.prev[i] = s->prev[i];
    const size_t C = (size_t) s->pos - s->from, NB = s->b1 - s->b0;
    return put(f, &h, sizeof(h)) && put(f, s->conv, s->conv_n) && put(f, s->state, s->state_n) &&
           put(f, s->hist, s->hist_n) && put(f, s->htrunk, s->htrunk_n) &&
           put(f, s->kv, 2 * s->n_kv_layers * C * s->kv_row) && put(f, s->raw, s->n_raw_layers * C * s->raw_row) &&
           put(f, s->pool, s->n_raw_layers * NB * s->pool_row);
}

gpu_state * gpu_state_read(FILE * f, gpu_ctx * g) {
    state_hdr h;
    if (!get(f, &h, sizeof(h))) return NULL;
    gpu_state * s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->pos = (int) h.pos;
    s->from = h.from;
    full_layout(g, s);   // this engine's sizes, to compare with the file's
    const bool ok = h.pos <= (uint64_t) g->n_ctx && h.from <= h.pos && h.b0 == s->b0 && h.b1 == s->b1 &&
                    h.b1 <= (uint64_t) g->nbs && h.conv_n == mtl_size(g->gdn_conv) &&
                    h.state_n == mtl_size(g->gdn_state) && h.hist_n == mtl_size(g->ple_hist) &&
                    h.htrunk_n == mtl_size(g->h_trunk) && h.kv_row == s->kv_row && h.raw_row == s->raw_row &&
                    h.pool_row == s->pool_row && h.n_kv_layers == s->n_kv_layers && h.n_raw_layers == s->n_raw_layers;
    if (!ok) { free(s); return NULL; }
    for (int i = 0; i < MAX_NGRAM; ++i) s->prev[i] = h.prev[i];
    s->conv_n = h.conv_n; s->state_n = h.state_n; s->hist_n = h.hist_n; s->htrunk_n = h.htrunk_n;
    const size_t C = (size_t) s->pos - s->from, NB = s->b1 - s->b0;
    const size_t kv_n = 2 * s->n_kv_layers * C * s->kv_row, raw_n = s->n_raw_layers * C * s->raw_row,
                 pool_n = s->n_raw_layers * NB * s->pool_row;
    s->conv = malloc(s->conv_n + 1); s->state = malloc(s->state_n + 1); s->hist = malloc(s->hist_n + 1);
    s->htrunk = malloc(s->htrunk_n + 1); s->kv = malloc(kv_n + 1); s->raw = malloc(raw_n + 1); s->pool = malloc(pool_n + 1);
    if (!s->conv || !s->state || !s->hist || !s->htrunk || !s->kv || !s->raw || !s->pool ||
        !get(f, s->conv, s->conv_n) || !get(f, s->state, s->state_n) || !get(f, s->hist, s->hist_n) ||
        !get(f, s->htrunk, s->htrunk_n) || !get(f, s->kv, kv_n) || !get(f, s->raw, raw_n) || !get(f, s->pool, pool_n)) {
        gpu_state_free(s);
        return NULL;
    }
    s->bytes = s->conv_n + s->state_n + s->hist_n + s->htrunk_n + kv_n + raw_n + pool_n;
    return s;
}

size_t gpu_state_bytes(const gpu_state * s) {
    return !s ? 0 : s->bytes ? s->bytes : s->conv_n + s->state_n + s->hist_n + s->htrunk_n;
}

int gpu_top_prob(const float * lg, int n, float * p) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (lg[i] > lg[best]) best = i;
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += expf(lg[i] - lg[best]);
    *p = (float) (1.0 / sum);
    return best;
}

bool spec_wanted(void) { const char * e = getenv("Q4M_SPEC"); return !e || strcmp(e, "0") != 0; }

// ---- block-draft taps

bool gpu_set_taps(gpu_ctx * g, const int * layers, int n) {
    const hparams * hp = &g->m->hp;
    for (int i = 0; i < MAX_LAYERS; ++i) g->tap_of[i] = -1;
    if (g->taps) { mtl_free(g->taps); g->taps = NULL; }
    g->n_tap = 0;
    if (n <= 0) return true;
    for (int j = 0; j < n; ++j) {
        if (layers[j] < 0 || layers[j] >= hp->n_layer || g->tap_of[layers[j]] >= 0) return false;
        g->tap_of[layers[j]] = j;
    }
    g->taps = mtl_alloc((size_t) n * g->T_max * hp->n_embd * 4);
    if (!g->taps) { for (int i = 0; i < MAX_LAYERS; ++i) g->tap_of[i] = -1; return false; }
    g->n_tap = n;
    return true;
}

const float * gpu_taps(gpu_ctx * g, size_t * stride) {
    if (stride) *stride = (size_t) g->T_max * g->m->hp.n_embd;
    return g->taps ? mtl_contents(g->taps) : NULL;
}

void gpu_lm_rows(gpu_ctx * g, const float * h, int T, int nv, float * logits) {
    const hparams * hp = &g->m->hp;
    const int n = hp->n_embd;
    if (nv <= 0 || nv > hp->n_vocab) nv = hp->n_vocab;
    gw out = g->output;   // the first nv rows of the output matrix
    out.ne1 = (uint32_t) nv;
    if (T > GPU_VERIFY_ROWS || T > g->T_max) abort();
    static int prof = -1, calls;
    static double t_wall, t_gpu, t_out;
    if (prof < 0) prof = getenv("Q4M_DF_PROF") && getenv("Q4M_DF_PROF")[0] == '1';
    const double t0 = now_s();
    memcpy((float *) mtl_contents(g->bact) + g->b.mixed, h, (size_t) T * n * sizeof(float));
    mtl_begin();
    mm(g, &out, g->b.mixed, n, g->b.vlogits, (uint32_t) nv, (uint32_t) T);
    const double gt = mtl_end();
    g->st.t_gpu_busy += gt;
    const double t1 = now_s();
    memcpy(logits, (const float *) mtl_contents(g->bact) + g->b.vlogits, (size_t) T * nv * sizeof(float));
    if (prof) {   // Q4M_DF_PROF=1: where the vocabulary scores' time goes
        t_wall += now_s() - t0; t_gpu += gt; t_out += now_s() - t1;
        if (++calls % 16 == 0)
            fprintf(stderr, "vocabulary scores per call over %d: %.2f ms, of it GPU %.2f ms, copying out %.2f ms\n", calls,
                    1e3 * t_wall / calls, 1e3 * t_gpu / calls, 1e3 * t_out / calls);
    }
}

// the k largest logits of tokens [0, nv) for each of T rows, largest first (smaller id first on ties): vals and
// ids, k apart. On the CPU by default; Q4M_GPU_TOPK=1 on the GPU (topk_pass: the same candidates, but measured no
// faster on an M3 Pro, 2026-12-20: the scan of 65536 logits is cheap and the passes cost about what the copy saves);
// Q4M_TOPK_CHECK=1 does both and counts differences
#define TOPK_CH 1024
static void cpu_topk(const float * l, int nv, int k, float * cl, int * cand) {
    int nc = 0;
    for (int i = 0; i < nv; ++i) {   // insertion: k is small
        if (nc == k && l[i] <= cl[nc - 1]) continue;
        int j = nc < k ? nc++ : nc - 1;
        while (j > 0 && cl[j - 1] < l[i]) { cl[j] = cl[j - 1]; cand[j] = cand[j - 1]; --j; }
        cl[j] = l[i];
        cand[j] = i;
    }
}

void gpu_lm_topk(gpu_ctx * g, const float * h, int T, int nv, int k, float * vals, int * ids) {
    const hparams * hp = &g->m->hp;
    if (nv <= 0 || nv > hp->n_vocab) nv = hp->n_vocab;
    static int mode = -1;   // 0 GPU, 1 CPU, 2 both and compare
    static long checked, differ;
    if (mode < 0) mode = getenv("Q4M_TOPK_CHECK") ? 2 : getenv("Q4M_GPU_TOPK") ? 0 : 1;
    if (k < 1 || k > 64 || g->k_topk < 0) mode = 1;
    float * lg = NULL;
    if (mode >= 1) {
        lg = malloc((size_t) T * nv * sizeof(float));
        gpu_lm_rows(g, h, T, nv, lg);
        for (int t = 0; t < T; ++t) cpu_topk(lg + (size_t) t * nv, nv, k, vals + (size_t) t * k, ids + (size_t) t * k);
        if (mode == 1) { free(lg); return; }
    }
    const int max_chunks = (hp->n_vocab + TOPK_CH - 1) / TOPK_CH;
    if (!g->tk_v[0]) {
        for (int i = 0; i < 2; ++i) {
            g->tk_v[i] = mtl_alloc((size_t) GPU_VERIFY_ROWS * max_chunks * 64 * sizeof(float));
            g->tk_i[i] = mtl_alloc((size_t) GPU_VERIFY_ROWS * max_chunks * 64 * sizeof(int));
        }
    }
    const int n = hp->n_embd;
    if (T > GPU_VERIFY_ROWS || T > g->T_max) abort();
    gw out = g->output;
    out.ne1 = (uint32_t) nv;
    memcpy((float *) mtl_contents(g->bact) + g->b.mixed, h, (size_t) T * n * sizeof(float));
    mtl_begin();
    mm(g, &out, g->b.mixed, n, g->b.vlogits, (uint32_t) nv, (uint32_t) T);
    mtl_arg vin = { g->bact, g->b.vlogits * 4 }, iin = { g->tk_i[1], 0 };
    uint32_t cnt = (uint32_t) nv, stride = (uint32_t) nv, ids_in = 0;
    int dst = 0;
    for (;;) {
        const uint32_t chunks = (cnt + TOPK_CH - 1) / TOPK_CH;
        const struct { uint32_t n, k, in_stride, out_stride, ids_in; } p = { cnt, (uint32_t) k, stride, chunks * (uint32_t) k, ids_in };
        const mtl_arg a[4] = { vin, iin, { g->tk_v[dst], 0 }, { g->tk_i[dst], 0 } };
        mtl_run2(g->k_topk, a, 4, &p, sizeof(p), chunks, (uint32_t) T, 512);
        vin = (mtl_arg) { g->tk_v[dst], 0 };
        iin = (mtl_arg) { g->tk_i[dst], 0 };
        cnt = stride = chunks * (uint32_t) k;
        ids_in = 1;
        if (chunks == 1) break;
        dst ^= 1;
    }
    g->st.t_gpu_busy += mtl_end();
    float * gv = mode == 2 ? malloc((size_t) T * k * sizeof(float)) : vals;
    int * gi = mode == 2 ? malloc((size_t) T * k * sizeof(int)) : ids;
    memcpy(gv, mtl_contents(g->tk_v[dst]), (size_t) T * k * sizeof(float));
    memcpy(gi, mtl_contents(g->tk_i[dst]), (size_t) T * k * sizeof(int));
    if (mode == 2) {
        for (int i = 0; i < T * k; ++i) differ += gi[i] != ids[i] || gv[i] != vals[i];
        checked += T * k;
        fprintf(stderr, "topk check: %ld of %ld candidates differ between GPU and CPU\n", differ, checked);
        free(gv); free(gi); free(lg);
    }
}
