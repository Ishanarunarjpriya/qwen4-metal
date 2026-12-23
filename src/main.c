// q4m: a Qwen 4 (qwen4exp) inference engine for one Mac.
//   q4m info <shard-1.gguf>   device check, model metadata, memory plan
//   q4m kv   <shard-1.gguf>   every metadata key
//   q4m ref  <shard-1.gguf> <dir>   run dir/tokens.txt and compare intermediates with dir/*.bin from ref_dump
//   q4m gen  <shard-1.gguf> <n> <token ids...>   greedy generation from token ids
//   q4m gpucheck <shard-1.gguf> <dir>   GPU forward vs the CPU reference on dir/tokens.txt
//   q4m gpugen <shard-1.gguf> <n> <token ids...>   greedy generation on the GPU
//   q4m mvtest <shard-1.gguf>   GPU matrix-vector kernels: accuracy against the CPU reference, and bandwidth
//   q4m tokenize <shard-1.gguf> <file> [out]   token ids of a text file
//   q4m template <shard-1.gguf> <request.json>   the chat prompt a request renders to (for checking the template)
//   q4m serve <shard-1.gguf> [port] [n_ctx]   OpenAI-compatible HTTP server on 127.0.0.1

#include "gguf.h"
#include "metal.h"
#include "model.h"
#include "quant.h"
#include "gpu.h"
#include "tokenizer.h"
#include "chat.h"
#include "json.h"
#include "server.h"
#include "dflash.h"
#include "spec_budget.h"

#include <math.h>
#include <dispatch/dispatch.h>
#include <time.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CAT_EXPERTS, CAT_SHEXP, CAT_ATTN, CAT_LINEAR, CAT_HC, CAT_ENGRAM, CAT_PLE, CAT_EMBD, CAT_MTP, CAT_OTHER, CAT_COUNT };

static const char * CAT_NAMES[CAT_COUNT] = {
    "routed experts", "shared expert + router", "full attention + indexer", "linear attention (GDN)",
    "hyper-connections", "engram table", "engram gate/conv", "embeddings + output", "MTP block", "other",
};

static int categorize(const char * n, int n_layer) {
    int il = -1;
    if (sscanf(n, "blk.%d.", &il) == 1 && il >= n_layer) return CAT_MTP;
    if (strstr(n, "per_layer_token_embd")) return CAT_ENGRAM;
    if (strstr(n, "_exps")) return CAT_EXPERTS;
    if (strstr(n, "shexp") || strstr(n, "ffn_gate_inp")) return CAT_SHEXP;
    if (strstr(n, ".ple_")) return CAT_PLE;
    if (strstr(n, "hc_")) return CAT_HC;
    if (strstr(n, "ssm_") || strstr(n, "attn_qkv")) return CAT_LINEAR;
    if (strstr(n, "attn_") || strstr(n, "indexer")) return CAT_ATTN;
    if (strstr(n, "token_embd") || strncmp(n, "output", 6) == 0) return CAT_EMBD;
    return CAT_OTHER;
}

static void gb(double bytes, char * out) {
    sprintf(out, "%7.2f GB", bytes / 1e9);
}

static int cmd_kv(const gguf_model * m) {
    for (uint64_t i = 0; i < m->n_kv; ++i) {
        if (m->kv[i].name_len >= 10 && memcmp(m->kv[i].name, "tokenizer.", 10) == 0 && m->kv[i].type == GV_ARR) {
            printf("%-52.*s [%llu entries]\n", (int) m->kv[i].name_len, m->kv[i].name, (unsigned long long) m->kv[i].arr_n);
            continue;
        }
        gguf_print_kv(&m->kv[i]);
    }
    return 0;
}

static int cmd_info(const gguf_model * m) {
    mtl_info mi;
    if (!mtl_init(&mi)) return 1;
    printf("GPU: %s, unified=%d, simdgroup-matrix=%d, GPU working-set limit %.2f GB, selftest %s\n\n",
           mi.name, mi.unified_memory, mi.has_simdgroup_mm, mi.max_working_set / 1e9, mtl_selftest() ? "ok" : "FAILED");

    char arch[64] = "?";
    gguf_get_str(m, "general.architecture", arch, sizeof(arch));
    printf("architecture: %s, %d shard(s), %llu tensors\n", arch, m->n_shards, (unsigned long long) m->n_tensors);

    // the architecture keys, which define the forward pass
    size_t al = strlen(arch);
    for (uint64_t i = 0; i < m->n_kv; ++i) {
        if (m->kv[i].name_len > al && memcmp(m->kv[i].name, arch, al) == 0) gguf_print_kv(&m->kv[i]);
    }

    char key[128];
    uint32_t n_layer = 0;
    snprintf(key, sizeof(key), "%s.block_count", arch);
    gguf_get_u32(m, key, &n_layer);
    uint32_t n_nextn = 0;
    snprintf(key, sizeof(key), "%s.nextn_predict_layers", arch);
    gguf_get_u32(m, key, &n_nextn);
    int n_trunk = (int) n_layer - (int) n_nextn;

    double cat_bytes[CAT_COUNT] = {0};
    uint64_t type_bytes[GT_COUNT] = {0};
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        const gguf_tensor * t = &m->tensors[i];
        cat_bytes[categorize(t->name, n_trunk)] += (double) t->nbytes;
        if (t->type < GT_COUNT) type_bytes[t->type] += t->nbytes;
    }

    printf("\nmemory by part (trunk has %d layers, %u MTP):\n", n_trunk, n_nextn);
    double total = 0;
    char s[32];
    for (int c = 0; c < CAT_COUNT; ++c) {
        if (cat_bytes[c] == 0) continue;
        gb(cat_bytes[c], s);
        printf("  %-28s %s\n", CAT_NAMES[c], s);
        total += cat_bytes[c];
    }
    gb(total, s);
    printf("  %-28s %s\n", "total", s);

    printf("\nmemory by quant type:\n");
    for (int t = 0; t < GT_COUNT; ++t) {
        if (!type_bytes[t]) continue;
        gb((double) type_bytes[t], s);
        printf("  %-10s %s\n", gtype_name(t), s);
    }

    // one example tensor per kind in block 0 and the first full-attention block
    printf("\ntensors of blk.0 and blk.3:\n");
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        const gguf_tensor * t = &m->tensors[i];
        if (strncmp(t->name, "blk.0.", 6) && strncmp(t->name, "blk.3.", 6) && strncmp(t->name, "blk.", 4) == 0) continue;
        printf("  %-40s %-8s [%lld, %lld, %lld, %lld] %.1f MB\n", t->name, gtype_name(t->type),
               (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->nbytes / 1e6);
    }
    return 0;
}

// ---- capture of intermediate vectors, keyed by name-layer, rows appended per token

typedef struct { char key[96]; float * data; size_t n, cap; } cap_entry;
typedef struct { cap_entry * e; int n, cap; } cap_list;

static void cap_push(void * ud, const char * name, int il, const float * x, int n) {
    cap_list * cl = ud;
    char key[96];
    if (il >= 0) snprintf(key, sizeof(key), "%s-%d", name, il);
    else snprintf(key, sizeof(key), "%s", name);
    cap_entry * e = NULL;
    for (int i = 0; i < cl->n; ++i) if (strcmp(cl->e[i].key, key) == 0) { e = &cl->e[i]; break; }
    if (!e) {
        if (cl->n == cl->cap) { cl->cap = cl->cap ? cl->cap * 2 : 256; cl->e = realloc(cl->e, cl->cap * sizeof(cap_entry)); }
        e = &cl->e[cl->n++];
        memset(e, 0, sizeof(*e));
        snprintf(e->key, sizeof(e->key), "%s", key);
    }
    if (e->n + n > e->cap) { e->cap = (e->n + n) * 2; e->data = realloc(e->data, e->cap * sizeof(float)); }
    memcpy(e->data + e->n, x, n * sizeof(float));
    e->n += n;
}

static float * read_ref(const char * dir, const char * key, size_t * n) {
    char path[1200];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, key);
    FILE * f = fopen(path, "rb");
    if (!f) return NULL;
    int32_t ne[4];
    if (fread(ne, sizeof(ne), 1, f) != 1) { fclose(f); return NULL; }
    *n = (size_t) ne[0] * ne[1] * ne[2] * ne[3];
    float * d = malloc(*n * sizeof(float));
    if (fread(d, sizeof(float), *n, f) != *n) { free(d); fclose(f); return NULL; }
    fclose(f);
    return d;
}

static int cmd_ref(const char * path, const char * dir) {
    model m;
    if (!model_load(&m, path)) return 1;

    char tp[1200];
    snprintf(tp, sizeof(tp), "%s/tokens.txt", dir);
    FILE * f = fopen(tp, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", tp); return 1; }
    int toks[4096], n_tok = 0;
    while (n_tok < 4096 && fscanf(f, "%d", &toks[n_tok]) == 1) n_tok++;
    fclose(f);

    seq_state st;
    seq_init(&st, &m, 256);
    cap_list cl = {0};
    float * logits = malloc((size_t) m.hp.n_vocab * sizeof(float));
    for (int i = 0; i < n_tok; ++i) {
        const clock_t t0 = clock();
        forward(&m, &st, toks[i], logits, cap_push, &cl);
        char txt[64];
        model_token_text(&m, toks[i], txt, sizeof(txt));
        fprintf(stderr, "token %d '%s' done (%.1fs cpu)\n", toks[i], txt, (double) (clock() - t0) / CLOCKS_PER_SEC);
    }

    // Q4M_DUMP=<dir>: also write our vectors in the ref_dump format, as [n/T, T]
    const char * dump = getenv("Q4M_DUMP");
    for (int i = 0; dump && i < cl.n; ++i) {
        char p[1200];
        snprintf(p, sizeof(p), "%s/%s.bin", dump, cl.e[i].key);
        FILE * o = fopen(p, "wb");
        if (!o) continue;
        int32_t ne[4] = { (int32_t) (cl.e[i].n / n_tok), n_tok, 1, 1 };
        fwrite(ne, sizeof(ne), 1, o);
        fwrite(cl.e[i].data, sizeof(float), cl.e[i].n, o);
        fclose(o);
    }

    printf("%-28s %10s %12s  %s\n", "tensor", "rel.err", "max|diff|", "(vs llama.cpp)");
    int worst_bad = 0;
    for (int i = 0; i < cl.n; ++i) {
        size_t rn;
        float * ref = read_ref(dir, cl.e[i].key, &rn);
        if (!ref) continue;
        if (rn != cl.e[i].n) {
            printf("%-28s size mismatch: ours %zu, ref %zu\n", cl.e[i].key, cl.e[i].n, rn);
            free(ref);
            continue;
        }
        double num = 0, den = 0, mx = 0;
        for (size_t j = 0; j < rn; ++j) {
            const double d = (double) cl.e[i].data[j] - ref[j];
            num += d * d;
            den += (double) ref[j] * ref[j];
            if (fabs(d) > mx) mx = fabs(d);
        }
        const double rel = sqrt(num / (den > 0 ? den : 1));
        printf("%-28s %10.2e %12.4g %s\n", cl.e[i].key, rel, mx, rel > 0.05 ? "  <-- off" : "");
        if (rel > 0.05) worst_bad++;
        free(ref);
    }

    int best = 0;
    for (int i = 1; i < m.hp.n_vocab; ++i) if (logits[i] > logits[best]) best = i;
    char txt[64];
    model_token_text(&m, best, txt, sizeof(txt));
    printf("\nnext token: %d '%s' (logit %.4f); %d tensor(s) off by more than 5%%\n", best, txt, logits[best], worst_bad);

    free(logits);
    seq_free(&st);
    model_free(&m);
    return 0;
}

static int cmd_gen(const char * path, int n_gen, int n_tok, char ** ids) {
    model m;
    if (!model_load(&m, path)) return 1;
    seq_state st;
    seq_init(&st, &m, 4096);
    float * logits = malloc((size_t) m.hp.n_vocab * sizeof(float));
    char txt[256];
    int tok = 0;
    for (int i = 0; i < n_tok; ++i) {
        tok = atoi(ids[i]);
        forward(&m, &st, tok, logits, NULL, NULL);
        model_token_text(&m, tok, txt, sizeof(txt));
        printf("%s", txt);
        fflush(stdout);
    }
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < n_gen; ++i) {
        int best = 0;
        for (int j = 1; j < m.hp.n_vocab; ++j) if (logits[j] > logits[best]) best = j;
        if (best == m.hp.eos_token) break;
        model_token_text(&m, best, txt, sizeof(txt));
        printf("%s", txt);
        fflush(stdout);
        forward(&m, &st, best, logits, NULL, NULL);
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    const double sec = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    printf("\n\n%d tokens in %.1f s (%.2f tok/s)\n", n_gen, sec, n_gen / sec);
    free(logits);
    seq_free(&st);
    model_free(&m);
    return 0;
}

// For each weight type in the file: one real tensor through the GPU kernel, checked against the CPU dequantizer.
static int cmd_mvtest(const char * path) {
    gguf_model g;
    if (!gguf_open(&g, path)) return 1;
    mtl_info mi;
    if (!mtl_init(&mi)) return 1;

    int fails = 0;
    for (uint32_t t = 0; t < GT_COUNT; ++t) {
        // the largest tensor of this type (excluding the engram table, which is only gathered)
        const gguf_tensor * best = NULL;
        for (uint64_t i = 0; i < g.n_tensors; ++i) {
            const gguf_tensor * c = &g.tensors[i];
            if (c->type != t || c->ne[0] % 32 || c->n_dims < 2 || strstr(c->name, "per_layer_token_embd")) continue;
            if (!best || c->nbytes > best->nbytes) best = c;
        }
        if (!best) continue;
        if (!mtl_has_matvec(t)) { printf("%-8s no GPU kernel\n", gtype_name(t)); fails++; continue; }

        const uint32_t ne0 = (uint32_t) best->ne[0];
        const uint32_t rows = (uint32_t) (best->ne[1] * best->ne[2]);
        const uint64_t rb = gtype_row_bytes(t, ne0);

        mtl_buf * W = mtl_alloc(best->nbytes);
        mtl_buf * x = mtl_alloc(ne0 * sizeof(float));
        mtl_buf * y = mtl_alloc((size_t) rows * sizeof(float));
        memcpy(mtl_contents(W), best->data, best->nbytes);
        float * xv = mtl_contents(x);
        uint32_t seed = 12345;
        for (uint32_t i = 0; i < ne0; ++i) { seed = seed * 1664525u + 1013904223u; xv[i] = ((seed >> 8) / 16777216.0f - 0.5f); }

        mtl_begin();
        mtl_matvec(t, W, 0, rb, ne0, rows, x, 0, y, 0);
        mtl_end();

        // CPU reference on up to 2048 rows spread over the tensor
        const float * yv = mtl_contents(y);
        float row[16384];
        double num = 0, den = 0;
        const uint32_t step = rows > 2048 ? rows / 2048 : 1;
        for (uint32_t r = 0; r < rows; r += step) {
            dequant_row(t, best->data + (uint64_t) r * rb, row, ne0);
            double ref = 0;
            for (uint32_t i = 0; i < ne0; ++i) ref += (double) row[i] * xv[i];
            num += (yv[r] - ref) * (yv[r] - ref);
            den += ref * ref;
        }
        const double rel = sqrt(num / (den > 0 ? den : 1));

        // bandwidth: 20 back-to-back runs
        const int reps = 20;
        mtl_begin();
        for (int i = 0; i < reps; ++i) mtl_matvec(t, W, 0, rb, ne0, rows, x, 0, y, 0);
        const double sec = mtl_end() / reps;
        const double gbs = best->nbytes / sec / 1e9;

        printf("%-8s %-34s %8.1f MB  rel.err %.1e %s  %7.1f us  %6.1f GB/s\n", gtype_name(t), best->name,
               best->nbytes / 1e6, rel, rel < 1e-4 ? "ok  " : "FAIL", sec * 1e6, gbs);
        fails += rel >= 1e-4;
        mtl_free(W); mtl_free(x); mtl_free(y);
    }
    gguf_close(&g);
    printf(fails ? "\n%d kernel(s) failed\n" : "\nall kernels match the CPU reference\n", fails);
    return fails ? 1 : 0;
}

static double cache_gb_env(void) {
    const char * e = getenv("Q4M_CACHE_GB");
    return e ? atof(e) : -1.0;   // -1: fit the memory budget (Q4M_BUDGET_GB, default from the Mac's memory)
}

static int read_tokens(const char * dir, int * toks, int cap) {
    char tp[1200];
    snprintf(tp, sizeof(tp), "%s/tokens.txt", dir);
    FILE * f = fopen(tp, "r");
    if (!f) return -1;
    int n = 0;
    while (n < cap && fscanf(f, "%d", &toks[n]) == 1) n++;
    fclose(f);
    return n;
}

static int cmd_gpucheck(const char * path, const char * dir) {
    model m;
    if (!model_load(&m, path)) return 1;
    int toks[512];
    const int n_tok = read_tokens(dir, toks, 512);
    if (n_tok <= 0) { fprintf(stderr, "no tokens in %s\n", dir); return 1; }

    gpu_ctx * g = gpu_create(&m, 512, cache_gb_env());
    if (!g) return 1;
    seq_state st;
    seq_init(&st, &m, 512);
    cap_list cc = {0}, gc = {0};
    float * lc = malloc((size_t) m.hp.n_vocab * 4), * lg = malloc((size_t) m.hp.n_vocab * 4);

    int fails = 0;
    for (int i = 0; i < n_tok; ++i) {
        cc.n = 0; gc.n = 0;
        for (int j = 0; j < cc.cap; ++j) cc.e[j].n = 0;
        for (int j = 0; j < gc.cap; ++j) gc.e[j].n = 0;
        forward(&m, &st, toks[i], lc, cap_push, &cc);
        // Q4M_GPUCHECK_BATCH=1: the many-token path, one token per pass (no per-layer captures, logits only)
        if (getenv("Q4M_GPUCHECK_BATCH")) {
            gpu_forward_batch(g, &toks[i], 1, lg);
            double num = 0, den = 0;
            for (int j = 0; j < m.hp.n_vocab; ++j) { const double d = (double) lg[j] - lc[j]; num += d * d; den += (double) lc[j] * lc[j]; }
            printf("token %d: batch-path logits rel.err %.2e vs CPU\n", i, sqrt(num / den));
            continue;
        }
        gpu_forward(g, toks[i], lg, cap_push, &gc);

        double worst = 0;
        const char * worst_key = "";
        for (int a = 0; a < gc.n; ++a) {
            for (int b = 0; b < cc.n; ++b) {
                if (strcmp(gc.e[a].key, cc.e[b].key) || gc.e[a].n != cc.e[b].n) continue;
                double num = 0, den = 0;
                for (size_t j = 0; j < gc.e[a].n; ++j) {
                    const double d = (double) gc.e[a].data[j] - cc.e[b].data[j];
                    num += d * d;
                    den += (double) cc.e[b].data[j] * cc.e[b].data[j];
                }
                const double rel = sqrt(num / (den > 0 ? den : 1));
                if (getenv("Q4M_GPUCHECK_VERBOSE") && rel > 0.01) printf("    %-24s rel.err %.2e\n", gc.e[a].key, rel);
                if (rel > worst) { worst = rel; worst_key = gc.e[a].key; }
            }
        }
        int bc = 0, bg = 0;
        for (int j = 1; j < m.hp.n_vocab; ++j) { if (lc[j] > lc[bc]) bc = j; if (lg[j] > lg[bg]) bg = j; }
        char tc[64], tg[64];
        model_token_text(&m, bc, tc, sizeof(tc));
        model_token_text(&m, bg, tg, sizeof(tg));
        printf("token %d: worst rel.err %.1e (%s); next cpu '%s' gpu '%s' %s\n", i, worst, worst_key, tc, tg,
               worst < 1e-3 && bc == bg ? "ok" : "MISMATCH");
        fails += !(worst < 1e-3 && bc == bg);
    }
    gpu_stats gs = gpu_get_stats(g);
    printf("\nexpert cache: %llu hits, %llu misses\n%s\n", (unsigned long long) gs.hits, (unsigned long long) gs.misses,
           fails ? "GPU differs from the CPU reference" : "GPU matches the CPU reference");
    free(lc); free(lg);
    seq_free(&st);
    gpu_free(g);
    model_free(&m);
    return fails ? 1 : 0;
}

static int cmd_gpugen(const char * path, int n_gen, int n_tok, char ** ids) {
    model m;
    if (!model_load(&m, path)) return 1;
    gpu_ctx * g = gpu_create(&m, 4096, cache_gb_env());
    if (!g) return 1;
    float * logits = malloc((size_t) m.hp.n_vocab * sizeof(float));
    char txt[256];
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < n_tok; ++i) {
        const int tok = atoi(ids[i]);
        gpu_forward(g, tok, logits, NULL, NULL);
        model_token_text(&m, tok, txt, sizeof(txt));
        printf("%s", txt);
        fflush(stdout);
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    const double t_prompt = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    const gpu_stats s0 = gpu_get_stats(g);

    clock_gettime(CLOCK_MONOTONIC, &a);
    int n_done = 0;
    for (int i = 0; i < n_gen; ++i) {
        int best = 0;
        for (int j = 1; j < m.hp.n_vocab; ++j) if (logits[j] > logits[best]) best = j;
        if (best == m.hp.eos_token) break;
        model_token_text(&m, best, txt, sizeof(txt));
        printf("%s", txt);
        fflush(stdout);
        gpu_forward(g, best, logits, NULL, NULL);
        n_done++;
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    const double sec = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    const gpu_stats s1 = gpu_get_stats(g);
    const uint64_t h = s1.hits - s0.hits, mi = s1.misses - s0.misses;
    printf("\n\nprompt: %d tokens in %.2f s | generation: %d tokens in %.2f s = %.2f tok/s\n", n_tok, t_prompt, n_done, sec, n_done / sec);
    printf("generation: expert cache hit rate %.1f%% (%llu misses), %.0f ms/token waiting on the GPU, %.0f ms/token loading experts\n",
           100.0 * h / (h + mi ? h + mi : 1), (unsigned long long) mi,
           1e3 * (s1.t_gpu_wait - s0.t_gpu_wait) / (n_done ? n_done : 1), 1e3 * (s1.t_fill - s0.t_fill) / (n_done ? n_done : 1));
    printf("dispatches: %.0f per token\n", (double) (s1.dispatches - s0.dispatches) / (n_done ? n_done : 1));
    printf("prefetch: %llu experts loaded ahead, %llu of them used (%.0f%%)\n",
           (unsigned long long) (s1.prefetch_loads - s0.prefetch_loads), (unsigned long long) (s1.prefetch_useful - s0.prefetch_useful),
           100.0 * (s1.prefetch_useful - s0.prefetch_useful) / ((s1.prefetch_loads - s0.prefetch_loads) ? (double) (s1.prefetch_loads - s0.prefetch_loads) : 1.0));
    printf("memory: dense %.2f GB + expert cache %.2f GB (%d slots)\n", s1.dense_gb, s1.cache_gb, s1.n_slots);
    printf("per token: %.1f ms wall, %.1f ms GPU executing, %.1f ms CPU waiting on GPU, %.0f dispatches\n",
           1e3 * sec / (n_done ? n_done : 1), 1e3 * (s1.t_gpu_busy - s0.t_gpu_busy) / (n_done ? n_done : 1),
           1e3 * (s1.t_gpu_wait - s0.t_gpu_wait) / (n_done ? n_done : 1), (double) (s1.dispatches - s0.dispatches) / (n_done ? n_done : 1));
    if (getenv("Q4M_LAYER_LOG") && s1.lay_tok > s0.lay_tok) {
        const uint64_t nt = s1.lay_tok - s0.lay_tok;
        printf("per layer per token (over %llu tokens): wait ms, route ms, misses\n", (unsigned long long) nt);
        for (int il = 0; il < m.hp.n_layer; ++il)
            printf("  L%-3d %.3f %.3f %.2f\n", il, (s1.lay_wait[il] - s0.lay_wait[il]) / nt,
                   (s1.lay_route[il] - s0.lay_route[il]) / nt, (double) (s1.lay_miss[il] - s0.lay_miss[il]) / nt);
    }
    if (getenv("Q4M_PROF")) {
        extern const char gpu_prof_cats[];
        const double * pt = mtl_prof_times();
        double tot = 0;
        for (int c = 0; gpu_prof_cats[c]; ++c) tot += pt[c];
        printf("GPU time by part (ms per token, includes the first %d tokens):", n_tok);
        for (int c = 0; gpu_prof_cats[c]; ++c) printf(" %c %.2f", gpu_prof_cats[c], 1e3 * pt[c] / (n_done + n_tok - 1));
        printf(" | sum %.2f\n", 1e3 * tot / (n_done + n_tok - 1));
    }
    free(logits);
    gpu_free(g);
    model_free(&m);
    return 0;
}

// matrix-matrix kernels against the CPU dequantizer: dense (77 tokens) and grouped by expert
// synthetic check for a quant type that the model on disk does not use: random weights, then compare the
// GPU kernels against the CPU dequantizer. No GGUF is read; the path argument is ignored.
static int cmd_qcheck(const char * path) {
    (void) path;
    mtl_info mi;
    if (!mtl_init(&mi)) return 1;
    const struct { uint32_t t; const char * n; uint32_t ne0, rows, bpb, blk; } c[] = {
        { GT_IQ3_XXS, "iq3_xxs", 2048, 64, 98, 256 },
        { GT_IQ2_XXS, "iq2_xxs", 2048, 64, 66, 256 },
        { GT_IQ2_XS,  "iq2_xs",  2048, 64, 74, 256 },
        { GT_IQ2_S,   "iq2_s",   2048, 64, 82, 256 },
        { GT_IQ1_M,   "iq1_m",   2048, 64, 56, 256 },
    };
    int fails = 0;
    const uint32_t T = 77;
    for (size_t i = 0; i < sizeof(c) / sizeof(c[0]); ++i) {
        const uint64_t rb = (uint64_t) c[i].ne0 / c[i].blk * c[i].bpb, bytes = rb * c[i].rows;
        mtl_buf * W = mtl_alloc(bytes);
        uint8_t * wp = mtl_contents(W);
        uint32_t seed = 999;
        for (uint64_t k = 0; k < bytes; ++k) { seed = seed * 1664525u + 1013904223u; wp[k] = (uint8_t) (seed >> 16); }
        if (c[i].t == GT_IQ1_M) {
            // iq1_m keeps its super-scale in the high nibbles of scales[0..3] (bytes 48..55): set it to 0.125
            for (uint64_t off = 0; off + c[i].bpb <= bytes; off += c[i].bpb) { for (int k = 48; k < 56; ++k) wp[off + k] = 0; wp[off + 55] = 0x30; }
        } else {
            for (uint64_t off = 0; off + c[i].bpb <= bytes; off += c[i].bpb) { wp[off] = 0x00; wp[off + 1] = 0x30; }   // block scale = 0.125, so no inf/nan
        }
        mtl_buf * x = mtl_alloc((size_t) T * c[i].ne0 * 4), * y = mtl_alloc((size_t) T * c[i].rows * 4);
        float * xv = mtl_contents(x);
        seed = 4242;
        for (size_t k = 0; k < (size_t) T * c[i].ne0; ++k) { seed = seed * 1664525u + 1013904223u; xv[k] = (seed >> 8) / 16777216.0f - 0.5f; }
        static float row[1 << 14];
        for (int which = 0; which < 3; ++which) {
            const uint32_t nt = which == 0 ? 1 : which == 1 ? 8 : T;
            mtl_begin();
            if (nt == 1) mtl_matvec(c[i].t, W, 0, rb, c[i].ne0, c[i].rows, x, 0, y, 0);
            else mtl_matmul(c[i].t, W, 0, rb, c[i].ne0, c[i].rows, x, 0, c[i].ne0, y, 0, c[i].rows, nt);
            mtl_end();
            const float * yv = mtl_contents(y);
            double num = 0, den = 0;
            for (uint32_t r = 0; r < c[i].rows; r += 5) {
                dequant_row(c[i].t, wp + (uint64_t) r * rb, row, c[i].ne0);
                for (uint32_t tk = 0; tk < nt; ++tk) {
                    double ref = 0;
                    for (uint32_t k = 0; k < c[i].ne0; ++k) ref += (double) row[k] * xv[(size_t) tk * c[i].ne0 + k];
                    const double d = yv[(size_t) tk * c[i].rows + r] - ref;
                    num += d * d; den += ref * ref;
                }
            }
            const double rel = sqrt(num / (den > 0 ? den : 1));
            const int bad = !(rel < 1e-3);   // nan counts as a failure
            printf("%-8s %2u tok  rel.err %.1e %s\n", c[i].n, nt, rel, bad ? "FAIL" : "ok");
            fails += bad;
        }
        mtl_free(W); mtl_free(x); mtl_free(y);
    }
    printf(fails ? "\n%d check(s) failed\n" : "\nsynthetic quant check passed\n", fails);
    return fails ? 1 : 0;
}

// mvbench MODEL TENSOR: GPU time of one weight matrix times 1..8 token rows (few-token kernel) and 1 row (one-token kernel)
static int cmd_mvbench(const char * path, const char * name) {
    gguf_model g;
    if (!gguf_open(&g, path)) return 1;
    mtl_info mi;
    if (!mtl_init(&mi)) return 1;
    const gguf_tensor * w = gguf_find_tensor(&g, name);
    if (!w) { fprintf(stderr, "no tensor %s\n", name); return 1; }
    const uint32_t ne0 = (uint32_t) w->ne[0], ne1 = (uint32_t) w->ne[1];
    const uint64_t rb = gtype_row_bytes(w->type, ne0);
    mtl_buf * W = mtl_alloc(w->nbytes);
    memcpy(mtl_contents(W), w->data, w->nbytes);
    mtl_buf * x = mtl_alloc((size_t) 8 * ne0 * 4), * y = mtl_alloc((size_t) 8 * ne1 * 4);
    float * xv = mtl_contents(x);
    for (size_t i = 0; i < (size_t) 8 * ne0; ++i) xv[i] = (float) ((i * 2654435761u) % 1000) / 1000.0f - 0.5f;
    printf("%s: %s [%u x %u], %.1f MB\n", name, gtype_name(w->type), ne0, ne1, w->nbytes / 1e6);
    for (int T = 0; T <= 8; ++T) {   // T = 0: the one-token kernel
        double best = 1e9;
        for (int r = 0; r < 12; ++r) {
            mtl_begin();
            const bool ok = T == 0 ? mtl_matvec(w->type, W, 0, rb, ne0, ne1, x, 0, y, 0)
                                   : mtl_matmul(w->type, W, 0, rb, ne0, ne1, x, 0, ne0, y, 0, ne1, (uint32_t) T);
            const double t = mtl_end();
            if (!ok) { printf("  no kernel for T=%d\n", T); break; }
            if (r >= 2 && t < best) best = t;
        }
        if (best < 1e9) printf("  %s %d: %.2f ms, %.0f GB/s\n", T == 0 ? "one-token kernel, rows" : "few-token kernel, rows",
                               T == 0 ? 1 : T, 1e3 * best, w->nbytes / best / 1e9);
    }
    return 0;
}

static int cmd_mmtest(const char * path) {
    gguf_model g;
    if (!gguf_open(&g, path)) return 1;
    mtl_info mi;
    if (!mtl_init(&mi)) return 1;
    int fails = 0;
    // Q4M_MMTEST_T sets the token count (default 77); 8 or fewer tests the few-token kernels
    const uint32_t NT = getenv("Q4M_MMTEST_T") ? (uint32_t) atoi(getenv("Q4M_MMTEST_T")) : 77;
    if (NT < 3) { fprintf(stderr, "Q4M_MMTEST_T must be at least 3\n"); return 1; }
    // the kernels keep decoded weights of the block-quantized types as f16 (few-token kernels: registers; many-token
    // kernels: threadgroup tiles), which costs ~2e-4 relative error; f32, f16 and bf16 weights stay at ~1e-6
    const double tol = 1e-3;
    for (uint32_t t = 0; t < GT_COUNT; ++t) {
        const gguf_tensor * best = NULL;
        for (uint64_t i = 0; i < g.n_tensors; ++i) {
            const gguf_tensor * c = &g.tensors[i];
            if (c->type != t || c->ne[0] % 32 || c->n_dims < 2 || strstr(c->name, "per_layer_token_embd")) continue;
            if (!best || c->nbytes > best->nbytes) best = c;
        }
        if (!best) continue;
        const uint32_t ne0 = (uint32_t) best->ne[0];
        const uint32_t ne1 = (uint32_t) (best->ne[1] > 4096 ? 4096 : best->ne[1]);   // one matrix, at most 4096 rows
        const uint64_t rb = gtype_row_bytes(t, ne0);
        const bool experts = best->ne[2] > 1;

        mtl_buf * W = mtl_alloc(best->nbytes);
        memcpy(mtl_contents(W), best->data, best->nbytes);
        mtl_buf * x = mtl_alloc((size_t) NT * ne0 * 4);
        mtl_buf * y = mtl_alloc((size_t) NT * best->ne[1] * 4);
        float * xv = mtl_contents(x);
        uint32_t seed = 777;
        for (size_t i = 0; i < (size_t) NT * ne0; ++i) { seed = seed * 1664525u + 1013904223u; xv[i] = (seed >> 8) / 16777216.0f - 0.5f; }

        // dense
        mtl_begin();
        mtl_matmul(t, W, 0, rb, ne0, ne1, x, 0, ne0, y, 0, ne1, NT);
        double sec = mtl_end();
        const float * yv = mtl_contents(y);
        float row[16384];
        double num = 0, den = 0;
        for (uint32_t r = 0; r < ne1; r += 7) {
            dequant_row(t, best->data + (uint64_t) r * rb, row, ne0);
            for (uint32_t tk = 0; tk < NT; tk += NT > 16 ? 5 : 1) {
                double ref = 0;
                for (uint32_t i = 0; i < ne0; ++i) ref += (double) row[i] * xv[(size_t) tk * ne0 + i];
                const double d = yv[(size_t) tk * ne1 + r] - ref;
                num += d * d; den += ref * ref;
            }
        }
        double rel = sqrt(num / (den > 0 ? den : 1));
        // timing on a repeat
        mtl_begin();
        for (int i = 0; i < 10; ++i) mtl_matmul(t, W, 0, rb, ne0, ne1, x, 0, ne0, y, 0, ne1, NT);
        sec = mtl_end() / 10;
        printf("mm   %-8s %-32s %4u x %5u x %2u tok  rel.err %.1e %s  %6.1f us  %6.2f TFLOP/s\n", gtype_name(t), best->name,
               ne0, ne1, NT, rel, rel < tol ? "ok  " : "FAIL", sec * 1e6, 2.0 * ne0 * ne1 * NT / sec / 1e12);
        fails += rel >= tol;

        // grouped by expert: 3 experts share the 77 tokens unevenly, inputs gathered in a scrambled order
        if (experts) {
            const uint32_t eid[3] = { 5, 17, 200 }, cnt[3] = { NT / 2 + 1, 1, NT - NT / 2 - 2 };
            struct { uint64_t w_off; uint32_t p0, cnt; } ent[3];
            mtl_buf * eb = mtl_alloc(sizeof(ent));
            mtl_buf * ib = mtl_alloc(NT * 4);
            uint32_t * ids = mtl_contents(ib);
            uint32_t p0 = 0;
            for (int e = 0; e < 3; ++e) { ent[e].w_off = (uint64_t) eid[e] * best->ne[1] * rb; ent[e].p0 = p0; ent[e].cnt = cnt[e]; p0 += cnt[e]; }
            memcpy(mtl_contents(eb), ent, sizeof(ent));
            for (uint32_t i = 0; i < NT; ++i) ids[i] = (i * 31) % NT;
            const uint32_t rows = (uint32_t) best->ne[1];
            mtl_begin();
            mtl_matmul_id(t, W, rb, ne0, rows, eb, 0, 3, cnt[0] > cnt[2] ? cnt[0] : cnt[2], ib, 0, x, 0, ne0, y, 0, rows);
            mtl_end();
            num = den = 0;
            for (int e = 0; e < 3; ++e) {
                for (uint32_t r = 0; r < rows; r += 11) {
                    dequant_row(t, best->data + ent[e].w_off + (uint64_t) r * rb, row, ne0);
                    for (uint32_t i = 0; i < cnt[e]; i += NT > 16 ? 3 : 1) {
                        const uint32_t pp = ent[e].p0 + i;
                        double ref = 0;
                        for (uint32_t k = 0; k < ne0; ++k) ref += (double) row[k] * xv[(size_t) ids[pp] * ne0 + k];
                        const double d = yv[(size_t) pp * rows + r] - ref;
                        num += d * d; den += ref * ref;
                    }
                }
            }
            rel = sqrt(num / (den > 0 ? den : 1));
            printf("mmid %-8s %-32s 3 experts, %2u pairs        rel.err %.1e %s\n", gtype_name(t), best->name, NT, rel, rel < tol ? "ok" : "FAIL");
            fails += rel >= tol;
            // the fused gate/up product: expert 5 as gate, expert 17 as up, silu(gate) * up
            const size_t og = (size_t) 5 * rows * rb, ou = (size_t) 17 * rows * rb;
            mtl_begin();
            const bool fused = mtl_matmul_gu(t, W, og, W, ou, rb, ne0, rows, x, 0, ne0, y, 0, rows, NT);
            mtl_end();
            if (fused) {
                num = den = 0;
                float up[16384];
                for (uint32_t r = 0; r < rows; r += 11) {
                    dequant_row(t, best->data + og + (uint64_t) r * rb, row, ne0);
                    dequant_row(t, best->data + ou + (uint64_t) r * rb, up, ne0);
                    for (uint32_t tk = 0; tk < NT; tk += NT > 16 ? 5 : 1) {
                        double a = 0, b = 0;
                        for (uint32_t i = 0; i < ne0; ++i) { const double v = xv[(size_t) tk * ne0 + i]; a += row[i] * v; b += up[i] * v; }
                        const double ref = a / (1.0 + exp(-a)) * b, d = yv[(size_t) tk * rows + r] - ref;
                        num += d * d; den += ref * ref;
                    }
                }
                rel = sqrt(num / (den > 0 ? den : 1));
                mtl_begin();
                for (int i = 0; i < 40; ++i) mtl_matmul_gu(t, W, og, W, ou, rb, ne0, rows, x, 0, ne0, y, 0, rows, NT);
                sec = mtl_end() / 40;
                printf("gu   %-8s %-32s gate and up, %2u tok        rel.err %.1e %s  %6.1f us  %6.2f TFLOP/s\n", gtype_name(t), best->name,
                       NT, rel, rel < tol ? "ok  " : "FAIL", sec * 1e6, 4.0 * ne0 * rows * NT / sec / 1e12);
                fails += rel >= tol;
            }
            mtl_free(eb); mtl_free(ib);
        }
        mtl_free(W); mtl_free(x); mtl_free(y);
    }
    gguf_close(&g);
    printf(fails ? "\n%d check(s) failed\n" : "\nall matrix-matrix kernels match the CPU reference\n", fails);
    return fails ? 1 : 0;
}

static double rel_err(const float * a, const float * b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) { const double d = (double) a[i] - b[i]; num += d * d; den += (double) b[i] * b[i]; }
    return sqrt(num / (den > 0 ? den : 1));
}

static int argmax(const float * x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[b]) b = i;
    return b;
}

// many-token path against one token at a time: same logits after a 64-token prompt, and the state it leaves
// behind gives the same next step
static int cmd_batchcheck(const char * path, int n_tok, char ** ids) {
    model m;
    if (!model_load(&m, path)) return 1;
    gpu_ctx * g = gpu_create(&m, 4096, cache_gb_env());
    if (!g) return 1;
    const int NV = m.hp.n_vocab, N = 64;
    float * ref = malloc((size_t) NV * 4), * ref2 = malloc((size_t) NV * 4), * lg = malloc((size_t) NV * 4);
    int toks[N + 1];
    for (int i = 0; i < n_tok && i < N; ++i) toks[i] = atoi(ids[i]);
    for (int i = 0; i < N; ++i) {
        gpu_forward(g, toks[i], ref, NULL, NULL);
        if (i + 1 >= n_tok && i + 1 < N) toks[i + 1] = argmax(ref, NV);
    }
    toks[N] = argmax(ref, NV);
    gpu_forward(g, toks[N], ref2, NULL, NULL);

    int bad = 0;
    int splits[3][2] = { { 64, 0 }, { 40, 24 }, { 1, 63 } };
    if (getenv("Q4M_SPLIT")) { splits[2][0] = atoi(getenv("Q4M_SPLIT")); splits[2][1] = 64 - splits[2][0]; }   // the third case
    for (int c = 0; c < 3; ++c) {
        gpu_reset(g);
        gpu_forward_batch(g, toks, splits[c][0], lg);
        if (splits[c][1]) gpu_forward_batch(g, toks + splits[c][0], splits[c][1], lg);
        const double e1 = rel_err(lg, ref, NV);
        const int a1 = argmax(lg, NV);
        gpu_forward(g, toks[N], lg, NULL, NULL);
        const double e2 = rel_err(lg, ref2, NV);
        const int a2 = argmax(lg, NV);
        // the many-token kernels round decoded weights to f16 and the one-token kernels do not: ~5e-2 here (it was
        // ~1e-4 with f32 tiles). A real bug shows as a different next token or a far larger error.
        const bool ok = a1 == toks[N] && a2 == argmax(ref2, NV) && e1 < 0.1 && e2 < 0.1;
        printf("batch %2d + %2d: logits rel.err %.1e (next %s), then one step rel.err %.1e (next %s)  %s\n",
               splits[c][0], splits[c][1], e1, a1 == toks[N] ? "same" : "DIFFERENT", e2, a2 == argmax(ref2, NV) ? "same" : "DIFFERENT",
               ok ? "ok" : "FAIL");
        bad += !ok;
    }
    printf(bad ? "\nbatch path differs\n" : "\nbatch path matches one-token-at-a-time\n");
    return bad ? 1 : 0;
}

// prompt reading speed: n tokens (the given ids, repeated) in one call
static int cmd_ppbench(const char * path, int n, int n_tok, char ** ids) {
    model m;
    if (!model_load(&m, path)) return 1;
    // Q4M_PP_FILE=tokfile Q4M_PP_SKIP=P: read the first P tokens of the file untimed, then time the next n
    // (prompt reading deep in the context)
    const char * pf = getenv("Q4M_PP_FILE");
    const int skip = getenv("Q4M_PP_SKIP") ? atoi(getenv("Q4M_PP_SKIP")) : 0;
    int * all = NULL, n_all = 0;
    if (pf) {
        FILE * f = fopen(pf, "r");
        if (!f) { fprintf(stderr, "cannot read %s\n", pf); return 1; }
        all = malloc(sizeof(int) * (size_t) (skip + n));
        while (n_all < skip + n && fscanf(f, "%d", &all[n_all]) == 1) n_all++;
        fclose(f);
        if (n_all < skip + n) { fprintf(stderr, "%s has only %d tokens\n", pf, n_all); return 1; }
    }
    gpu_ctx * g = gpu_create(&m, skip + n + 64 > 4096 ? skip + n + 64 : 4096, cache_gb_env());
    if (!g) return 1;
    int * toks = malloc((size_t) n * sizeof(int));
    for (int i = 0; i < n; ++i) toks[i] = all ? all[skip + i] : atoi(ids[i % n_tok]);
    float * lg = malloc((size_t) m.hp.n_vocab * 4);
    if (all && skip > 0) {
        gpu_forward_batch(g, all, skip, lg);
        mtl_prof_reset();
    }
    struct timespec a, b;
    const gpu_stats s0 = gpu_get_stats(g);
    clock_gettime(CLOCK_MONOTONIC, &a);
    gpu_forward_batch(g, toks, n, lg);
    clock_gettime(CLOCK_MONOTONIC, &b);
    const gpu_stats s1 = gpu_get_stats(g);
    const double sec = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    printf("prompt: %d tokens in %.2f s = %.1f tok/s | GPU executing %.2f s, loading experts %.2f s, cache misses %llu\n",
           n, sec, n / sec, s1.t_gpu_busy - s0.t_gpu_busy, s1.t_fill - s0.t_fill, (unsigned long long) (s1.misses - s0.misses));
    if (s1.ane_calls > s0.ane_calls)
        printf("Neural Engine: %llu products, %.2f s (%.2f ms each)\n", (unsigned long long) (s1.ane_calls - s0.ane_calls),
               s1.t_ane - s0.t_ane, 1e3 * (s1.t_ane - s0.t_ane) / (double) (s1.ane_calls - s0.ane_calls));
    if (getenv("Q4M_PROF")) {
        extern const char gpu_prof_cats[];
        const double * pt = mtl_prof_times();
        printf("GPU time by part (ms per token):");
        for (int c = 0; gpu_prof_cats[c]; ++c) if (pt[c] > 0) printf(" %c %.2f", gpu_prof_cats[c], 1e3 * pt[c] / n);
        printf("\n");
    }
    return 0;
}

// MTP draft check: read a few tokens, then compare the trunk's next token with the first draft
// MTP drafts against the trunk: read the prompt (token file), then generate n_gen tokens greedily. Before each trunk
// step the MTP layer drafts 3 tokens ahead; the report is how often draft k matches the trunk, given drafts 1..k-1 did
static int cmd_mtptest(const char * path, const char * tokfile, int n_prompt, int n_gen) {
    model m;
    if (!model_load(&m, path)) return 1;
    FILE * f = fopen(tokfile, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", tokfile); return 1; }
    int * toks = malloc((size_t) (n_prompt + 1) * sizeof(int));
    int n = 0;
    while (n < n_prompt && fscanf(f, "%d", &toks[n]) == 1) n++;
    fclose(f);
    gpu_ctx * g = gpu_create(&m, n + n_gen + 64, cache_gb_env());
    if (!g) return 1;
    if (!gpu_has_mtp(g)) { fprintf(stderr, "this model has no MTP block\n"); return 1; }
    gpu_set_mtp(g, getenv("Q4M_NO_CATCHUP") == NULL);
    const int NV = m.hp.n_vocab;
    float * lg = malloc((size_t) NV * 4);
    gpu_forward_batch(g, toks, n, lg);

    enum { ND = 3 };
    int hit[ND] = { 0 }, tried[ND] = { 0 };
    int pend[ND], n_pend = 0;   // drafts still to be compared, for the next trunk tokens
    char txt[256];
    for (int k = 0; k < n_gen; ++k) {
        const int t = argmax(lg, NV);
        // compare the oldest pending draft with the token the trunk just chose
        if (n_pend > 0) {
            const int lvl = ND - n_pend;
            tried[lvl]++;
            if (pend[0] == t) { hit[lvl]++; memmove(pend, pend + 1, (size_t) (n_pend - 1) * sizeof(int)); n_pend--; }
            else n_pend = 0;
        }
        model_token_text(&m, t, txt, sizeof(txt));
        printf("%s", txt);
        fflush(stdout);
        // a fresh chain of drafts once the previous one is used up or broken
        if (n_pend == 0) {
            gpu_mtp_start(g);
            int c = t;
            for (int d = 0; d < ND; ++d) {
                gpu_mtp_step(g, c, gpu_pos(g) + d);
                c = argmax(gpu_mtp_logits(g), NV);
                pend[d] = c;
            }
            n_pend = ND;
        }
        gpu_forward(g, t, lg, NULL, NULL);
    }
    printf("\n");
    for (int d = 0; d < ND; ++d)
        printf("draft %d: %d of %d match (%.0f%%)\n", d + 1, hit[d], tried[d], tried[d] ? 100.0 * hit[d] / tried[d] : 0.0);
    free(lg);
    free(toks);
    gpu_free(g);
    model_free(&m);
    return 0;
}

// plain greedy decoding against draft-and-check (MTP drafts, one trunk pass checks them), same prompt and length:
// speed of both, and whether they chose the same tokens
static double wall_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

static int cmd_specbench(const char * path, const char * tokfile, int n_prompt, int n_gen, int n_draft) {
    model m;
    if (!model_load(&m, path)) return 1;
    FILE * f = fopen(tokfile, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", tokfile); return 1; }
    int * toks = malloc((size_t) (n_prompt + 1) * sizeof(int));
    int n = 0;
    while (n < n_prompt && fscanf(f, "%d", &toks[n]) == 1) n++;
    fclose(f);
    if (n_draft < 1) n_draft = 1;
    if (n_draft > GPU_SPEC_MAX_DRAFT) n_draft = GPU_SPEC_MAX_DRAFT;
    const float min_p = getenv("Q4M_DRAFT_P") ? (float) atof(getenv("Q4M_DRAFT_P")) : 0.0f;
    gpu_ctx * g = gpu_create(&m, n + n_gen + 64, cache_gb_env());
    if (!g || !gpu_has_mtp(g)) return 1;
    const int NV = m.hp.n_vocab, hcd = m.hp.hc * m.hp.n_embd;
    float * lg = malloc((size_t) NV * 4);
    float * rows = malloc((size_t) GPU_VERIFY_ROWS * NV * 4);
    float * rows_h = malloc((size_t) GPU_VERIFY_ROWS * hcd * 4);
    int * plain = malloc((size_t) (n_gen + 8) * sizeof(int));
    int * spec = malloc((size_t) (n_gen + 8) * sizeof(int));

    // plain: one token at a time (the MTP layer off, as the server runs without drafting)
    gpu_set_mtp(g, false);
    gpu_forward_batch(g, toks, n, lg);
    gpu_forward(g, argmax(lg, NV), lg, NULL, NULL);   // warm the expert cache the same way for both runs
    gpu_reset(g);
    gpu_forward_batch(g, toks, n, lg);
    const gpu_stats gp0 = gpu_get_stats(g);
    double t0 = wall_s();
    for (int k = 0; k < n_gen; ++k) {
        plain[k] = argmax(lg, NV);
        gpu_forward(g, plain[k], lg, NULL, NULL);
    }
    const double t_plain = wall_s() - t0;
    const gpu_stats gp1 = gpu_get_stats(g);

    // draft-and-check
    gpu_reset(g);
    gpu_set_mtp(g, true);
    gpu_forward_batch(g, toks, n, lg);
    int n_out = 0, rounds = 0, drafted = 0, accepted = 0;
    double t_draft = 0, t_check = 0, t_redo = 0;
    const gpu_stats gs0 = gpu_get_stats(g);
    t0 = wall_s();
    int t = argmax(lg, NV);
    spec[n_out++] = t;
    while (n_out < n_gen) {
        const double a0 = wall_s();
        int draft[GPU_VERIFY_ROWS], nd = 0;
        gpu_mtp_start(g);
        int c = t;
        while (nd < n_draft) {
            gpu_mtp_step(g, c, gpu_pos(g) + nd);
            float pr;
            c = gpu_top_prob(gpu_mtp_logits(g), NV, &pr);
            if (pr < min_p) break;   // not confident: check what we have
            draft[nd++] = c;
        }
        const double a1 = wall_s();
        int batch[GPU_VERIFY_ROWS];
        batch[0] = t;
        for (int i = 0; i < nd; ++i) batch[i + 1] = draft[i];
        gpu_forward_verify(g, batch, nd + 1, rows, NULL);
        const double a2 = wall_s();
        int acc = 0;
        while (acc < nd && argmax(rows + (size_t) acc * NV, NV) == draft[acc]) acc++;
        const int next = argmax(rows + (size_t) acc * NV, NV);
        gpu_verify_keep(g, acc + 1);   // keep t and the accepted drafts
        t_redo += wall_s() - a2;
        t_draft += a1 - a0;
        t_check += a2 - a1;
        rounds++;
        drafted += nd;
        accepted += acc;
        for (int i = 0; i < acc && n_out < n_gen; ++i) spec[n_out++] = draft[i];
        if (n_out < n_gen) spec[n_out++] = next;
        t = next;
    }
    const double t_spec = wall_s() - t0;
    const gpu_stats gs1 = gpu_get_stats(g);

    int same = 0;
    while (same < n_gen && plain[same] == spec[same]) same++;
    printf("plain : %d tokens in %.2f s = %.1f tok/s\n", n_gen, t_plain, n_gen / t_plain);
    printf("        per token: wall %.1f ms, gpu %.1f ms, loading experts %.1f ms, %.1f misses of %.0f (%.0f%% hits)\n",
           1e3 * t_plain / n_gen, 1e3 * (gp1.t_gpu_busy - gp0.t_gpu_busy) / n_gen, 1e3 * (gp1.t_fill - gp0.t_fill) / n_gen,
           (double) (gp1.misses - gp0.misses) / n_gen, (double) (gp1.misses - gp0.misses + gp1.hits - gp0.hits) / n_gen,
           100.0 * (gp1.hits - gp0.hits) / (double) (gp1.misses - gp0.misses + gp1.hits - gp0.hits));
    printf("        guess-ahead: %.1f loads a token, %.0f%% of them used; routing waited %.1f ms a token for them\n",
           (double) (gp1.prefetch_loads - gp0.prefetch_loads) / n_gen,
           100.0 * (gp1.prefetch_useful - gp0.prefetch_useful) / ((gp1.prefetch_loads - gp0.prefetch_loads) ? (double) (gp1.prefetch_loads - gp0.prefetch_loads) : 1.0),
           1e3 * (gp1.t_pf_wait - gp0.t_pf_wait) / n_gen);
    printf("spec  : %d tokens in %.2f s = %.1f tok/s (%d rounds, %.2f tokens per round, %d of %d drafts kept)\n",
           n_gen, t_spec, n_gen / t_spec, rounds, (double) n_gen / rounds, accepted, drafted);
    printf("        per round: drafting %.1f ms, check %.1f ms, rollback %.1f ms; gpu %.1f ms, loading experts %.1f ms (%llu misses)\n",
           1e3 * t_draft / rounds, 1e3 * t_check / rounds, 1e3 * t_redo / rounds,
           1e3 * (gs1.t_gpu_busy - gs0.t_gpu_busy) / rounds, 1e3 * (gs1.t_fill - gs0.t_fill) / rounds,
           (unsigned long long) (gs1.misses - gs0.misses));
    printf("        guess-ahead: %.1f loads a round, %.0f%% used, routing waited %.1f ms a round; %.1f misses a round\n",
           (double) (gs1.prefetch_loads - gs0.prefetch_loads) / rounds,
           100.0 * (gs1.prefetch_useful - gs0.prefetch_useful) / ((gs1.prefetch_loads - gs0.prefetch_loads) ? (double) (gs1.prefetch_loads - gs0.prefetch_loads) : 1.0),
           1e3 * (gs1.t_pf_wait - gs0.t_pf_wait) / rounds, (double) (gs1.misses - gs0.misses) / rounds);
    printf("same tokens: %s (first %d of %d)\n", same == n_gen ? "yes" : "no", same, n_gen);
    free(lg); free(rows); free(rows_h); free(plain); free(spec); free(toks);
    gpu_free(g);
    model_free(&m);
    return 0;
}

// time of the trunk for T = 1..8 tokens at a time (one-token path for T = 1 as well), split into GPU, expert loading
// and the rest
static int cmd_tbench(const char * path, const char * tokfile, int n_prompt, int reps) {
    model m;
    if (!model_load(&m, path)) return 1;
    FILE * f = fopen(tokfile, "r");
    if (!f) return 1;
    int * toks = malloc((size_t) (n_prompt + 64) * sizeof(int));
    int n = 0;
    while (n < n_prompt && fscanf(f, "%d", &toks[n]) == 1) n++;
    fclose(f);
    gpu_ctx * g = gpu_create(&m, n + 8 * reps * 9 + 64, cache_gb_env());
    if (!g) return 1;
    float * lg = malloc((size_t) m.hp.n_vocab * 4);
    gpu_forward_batch(g, toks, n, lg);
    int next = argmax(lg, m.hp.n_vocab);
    for (int T = 0; T <= 8; ++T) {
        const gpu_stats s0 = gpu_get_stats(g);
        const double t0 = wall_s();
        for (int r = 0; r < reps; ++r) {
            int b[8];
            for (int i = 0; i < (T ? T : 1); ++i) b[i] = next + i;   // the content does not matter for timing
            if (T == 0) gpu_forward(g, b[0], lg, NULL, NULL);
            else gpu_forward_batch(g, b, T, lg);
        }
        const double t = (wall_s() - t0) / reps;
        const gpu_stats s1 = gpu_get_stats(g);
        printf("%s T=%d: %.1f ms per pass (%.1f ms per token): gpu %.1f ms, loading %.1f ms\n", T ? "batch" : "one  ",
               T ? T : 1, 1e3 * t, 1e3 * t / (T ? T : 1), 1e3 * (s1.t_gpu_busy - s0.t_gpu_busy) / reps,
               1e3 * (s1.t_fill - s0.t_fill) / reps);
        if (getenv("Q4M_PROF")) {   // GPU time by part of this T (Q4M_NOSTOP_TIMING too)
            extern const char gpu_prof_cats[];
            static double prev[32];
            const double * pt = mtl_prof_times();
            printf("        by part (ms per pass):");
            for (int c = 0; gpu_prof_cats[c]; ++c) { if (pt[c] - prev[c] > 0.0) printf(" %c %.2f", gpu_prof_cats[c], 1e3 * (pt[c] - prev[c]) / reps); prev[c] = pt[c]; }
            printf("\n");
        }
    }
    return 0;
}

// DFlash2 block draft against plain decoding: same tokens?, how many drafts the trunk keeps per check, and time.
// The draft runs on the GPU; Q4M_DF_CPU=1 runs the CPU reference instead, Q4M_DF_CHECK=1 both (and compares them).
static void df_lm(void * ud, const float * h, int T, int nv, int k, float * vals, int * ids) {
    gpu_lm_topk((gpu_ctx *) ud, h, T, nv, k, vals, ids);
}

static int cmd_dftest(const char * path, const char * draft_path, const char * tokfile, int n_prompt, int n_gen) {
    model m;
    if (!model_load(&m, path)) return 1;
    dflash * d = dflash_load(draft_path, &m);
    if (!d) return 1;
    FILE * f = fopen(tokfile, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", tokfile); return 1; }
    int * toks = malloc((size_t) (n_prompt + 1) * sizeof(int));
    int n = 0;
    while (n < n_prompt && fscanf(f, "%d", &toks[n]) == 1) n++;
    fclose(f);
    const int B = dflash_block(d), NV = m.hp.n_vocab, ne = m.hp.n_embd, NT = dflash_n_taps(d);
    gpu_ctx * g = gpu_create(&m, n + n_gen + 2 * B + 64, cache_gb_env());
    if (!g || !gpu_set_taps(g, dflash_tap_layers(d), NT)) return 1;
    float * lg = malloc((size_t) NV * 4), * rows = malloc((size_t) GPU_VERIFY_ROWS * NV * 4);
    float * kept = malloc((size_t) NT * B * ne * 4);
    int * plain = malloc((size_t) (n_gen + B + 1) * sizeof(int)), * spec = malloc((size_t) (n_gen + B + 1) * sizeof(int));

    // plain, one token at a time
    gpu_set_mtp(g, false);
    gpu_forward_batch(g, toks, n, lg);
    double t0 = wall_s();
    for (int k = 0; k < n_gen; ++k) {
        plain[k] = argmax(lg, NV);
        if (k + 1 < n_gen) gpu_forward(g, plain[k], lg, NULL, NULL);
    }
    const double t_plain = wall_s() - t0;

    // block drafts: the prompt in chunks whose taps go into the draft's context as they are read
    gpu_reset(g);
    // as the server runs it: the MTP layer off, the kept-row states gpu_verify_keep needs (Q4M_DF_MTP=1: MTP on as before)
    if (getenv("Q4M_DF_MTP")) gpu_set_mtp(g, true);
    else gpu_set_keep_rows(g, server_keep_rows());
    dflash_reset(d);
    const int CH = 512;
    size_t stride;
    for (int i = 0; i < n; i += CH) {
        const int T = n - i < CH ? n - i : CH;
        gpu_forward_batch(g, toks + i, T, lg);
        if (i + T > n - 2048) dflash_ingest(d, gpu_taps(g, &stride), stride, T, i);
    }
    // Q4M_DF_ROWS: how many of the block's drafts each check covers; unset, the cost budget picks per check (at most
    // the whole block), from what rows have cost and how sure the draft is
    int nd = B - 1;
    const bool fixed = getenv("Q4M_DF_ROWS") != NULL;
    if (fixed) { nd = atoi(getenv("Q4M_DF_ROWS")); if (nd < 1) nd = 1; if (nd > B - 1) nd = B - 1; }
    spec_budget sb;
    spb_init(&sb);
    int ns = 0, steps = 0, kept_drafts = 0, rows_checked = 0;
    int hist[17] = { 0 };
    double t_draft = 0, t_check = 0, t_ingest = 0, t_keep = 0;
    spec[ns++] = argmax(lg, NV);
    dflash_lang_reset(d);
    dflash_lang_note(d, toks, n);
    int noted = 0;
    t0 = wall_s();
    while (ns < n_gen) {
        const int pos = gpu_pos(g);
        int blk[16];
        blk[0] = spec[ns - 1];
        double t1 = wall_s();
        float conf[16];
        const double tr0 = t1;
        dflash_lang_note(d, spec + noted, ns - noted);
        noted = ns;
        dflash_propose(d, blk[0], pos, blk + 1, conf, df_lm, g);
        t_draft += wall_s() - t1;
        const int nr = fixed ? nd : spb_rows(&sb, conf, nd);
        t1 = wall_s();
        gpu_forward_verify(g, blk, nr + 1, rows, NULL);
        const double tc = wall_s() - t1;
        int acc = 0;
        while (acc < nr && argmax(rows + (size_t) acc * NV, NV) == blk[acc + 1]) acc++;
        const int bonus = argmax(rows + (size_t) acc * NV, NV);
        // the kept rows' taps, before gpu_verify_keep (it may read rows again)
        const float * tp = gpu_taps(g, &stride);
        for (int j = 0; j < NT; ++j) memcpy(kept + (size_t) j * B * ne, tp + j * stride, (size_t) (acc + 1) * ne * 4);
        const double tk = wall_s();
        if (!gpu_verify_keep(g, acc + 1)) { fprintf(stderr, "verify_keep failed\n"); return 1; }
        t_keep += wall_s() - tk;
        t_check += wall_s() - t1;
        t1 = wall_s();
        dflash_ingest(d, kept, (size_t) B * ne, acc + 1, pos);
        t_ingest += wall_s() - t1;
        spb_check(&sb, nr + 1, 1e3 * tc, conf, nr, acc, acc + 1, 1e3 * (wall_s() - tr0));
        rows_checked += nr + 1;
        for (int i = 0; i < acc && ns < n_gen; ++i) spec[ns++] = blk[i + 1];
        if (ns < n_gen) spec[ns++] = bonus;
        steps++;
        kept_drafts += acc;
        hist[acc]++;
    }
    const double t_spec = wall_s() - t0;

    int same = 0;
    while (same < n_gen && plain[same] == spec[same]) same++;
    printf("plain: %d tokens in %.2f s (%.1f tok/s)\n", n_gen, t_plain, n_gen / t_plain);
    printf("block drafts: %d checks of %.2f rows on average (%s), %.2f drafts kept per check, %.2f tokens per check\n", steps,
           (double) rows_checked / steps, fixed ? "fixed" : "cost budget", (double) kept_drafts / steps, (double) n_gen / steps);
    if (!fixed) spb_print(&sb, "dftest");
    printf("  drafts kept per check:");
    for (int i = 0; i <= nd; ++i) printf(" %d:%d", i, hist[i]);
    printf("\n  per check: draft %.1f ms, trunk check %.0f ms (of it rollback %.0f ms), context %.0f ms; wall %.2f s\n",
           1e3 * t_draft / steps, 1e3 * t_check / steps, 1e3 * t_keep / steps, 1e3 * t_ingest / steps, t_spec);
    printf("  if drafting cost nothing: %.1f tok/s; as run: %.1f tok/s\n", n_gen / t_check, n_gen / t_spec);
    if (same == n_gen) printf("same tokens as plain decoding: yes\n");
    else printf("same tokens as plain decoding: NO, first difference at token %d (plain %d, drafts %d)\n", same, plain[same], spec[same]);
    char buf[256];
    printf("text: ");
    for (int i = 0; i < n_gen; ++i) { const int l = model_token_text(&m, spec[i], buf, sizeof(buf) - 1); buf[l] = 0; printf("%s", buf); }
    printf("\n");
    return 0;
}

// long prompt against llama.cpp (ref dir from build/long_ref): all but the last token in one batch, then the last
// token through the one-token path, so both paths run with the sparse attention active
static int cmd_longcheck(const char * path, const char * dir) {
    model m;
    if (!model_load(&m, path)) return 1;
    char fn[1024];
    snprintf(fn, sizeof(fn), "%s/tokens.txt", dir);
    FILE * f = fopen(fn, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", fn); return 1; }
    int cap = 1 << 17, n = 0;
    int * toks = malloc(cap * sizeof(int));
    while (n < cap && fscanf(f, "%d", &toks[n]) == 1) n++;
    fclose(f);
    const int NV = m.hp.n_vocab;
    float * ref = malloc((size_t) NV * 4), * lg = malloc((size_t) NV * 4);
    snprintf(fn, sizeof(fn), "%s/logits.bin", dir);
    f = fopen(fn, "rb");
    if (!f || fread(ref, 4, NV, f) != (size_t) NV) { fprintf(stderr, "cannot read %s\n", fn); return 1; }
    fclose(f);

    const char * ce = getenv("Q4M_CTX");
    gpu_ctx * g = gpu_create(&m, ce ? atoi(ce) : n + 64, cache_gb_env());
    if (!g) return 1;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    const gpu_stats s0 = gpu_get_stats(g);
    gpu_forward_batch(g, toks, n - 1, lg);
    clock_gettime(CLOCK_MONOTONIC, &b);
    const gpu_stats s1 = gpu_get_stats(g);
    fprintf(stderr, "GPU executing %.2f s, waiting %.2f s, loading experts %.2f s, misses %llu\n", s1.t_gpu_busy - s0.t_gpu_busy,
            s1.t_gpu_wait - s0.t_gpu_wait, s1.t_fill - s0.t_fill, (unsigned long long) (s1.misses - s0.misses));
    gpu_forward(g, toks[n - 1], lg, NULL, NULL);
    const double sec = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;

    // top 10 overlap
    int top_r[10], top_o[10];
    for (int k = 0; k < 10; ++k) {
        int br = -1, bo = -1;
        for (int i = 0; i < NV; ++i) {
            bool ur = false, uo = false;
            for (int j = 0; j < k; ++j) { ur |= top_r[j] == i; uo |= top_o[j] == i; }
            if (!ur && (br < 0 || ref[i] > ref[br])) br = i;
            if (!uo && (bo < 0 || lg[i] > lg[bo])) bo = i;
        }
        top_r[k] = br; top_o[k] = bo;
    }
    int overlap = 0;
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 10; ++j) overlap += top_r[i] == top_o[j];
    char t1[128], t2[128];
    model_token_text(&m, top_r[0], t1, sizeof(t1));
    model_token_text(&m, top_o[0], t2, sizeof(t2));
    printf("%d tokens (read in %.1f s = %.0f tok/s): logits rel.err %.3f vs llama.cpp, next llama.cpp '%s' engine '%s', top-10 overlap %d/10\n",
           n, sec, (n - 1) / sec, rel_err(lg, ref, NV), t1, t2, overlap);
    return top_r[0] == top_o[0] ? 0 : 1;
}

// reads the first n tokens of a token file as a prompt, then generates n_gen tokens: speed at long context
static int cmd_longgen(const char * path, const char * file, int n, int n_gen) {
    model m;
    if (!model_load(&m, path)) return 1;
    FILE * f = fopen(file, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", file); return 1; }
    int * toks = malloc((size_t) n * sizeof(int)), k = 0;
    while (k < n && fscanf(f, "%d", &toks[k]) == 1) k++;
    fclose(f);
    n = k;
    gpu_ctx * g = gpu_create(&m, n + n_gen + 64, cache_gb_env());
    if (!g) return 1;
    const int NV = m.hp.n_vocab;
    float * lg = malloc((size_t) NV * 4);
    struct timespec a, b;
    gpu_stats s0 = gpu_get_stats(g);
    clock_gettime(CLOCK_MONOTONIC, &a);
    gpu_forward_batch(g, toks, n, lg);
    clock_gettime(CLOCK_MONOTONIC, &b);
    gpu_stats s1 = gpu_get_stats(g);
    double sec = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    printf("prompt: %d tokens in %.1f s = %.0f tok/s (GPU %.1f s, expert loads %.1f s)\n", n, sec, n / sec,
           s1.t_gpu_busy - s0.t_gpu_busy, s1.t_fill - s0.t_fill);
    char txt[256];
    const gpu_stats s2 = gpu_get_stats(g);
    gpu_stats sp = s2;
    struct timespec tp;
    clock_gettime(CLOCK_MONOTONIC, &a);
    struct timespec tprev = a;
    for (int i = 0; i < n_gen; ++i) {
        const int best = argmax(lg, NV);
        model_token_text(&m, best, txt, sizeof(txt));
        printf("%s", txt);
        fflush(stdout);
        gpu_forward(g, best, lg, NULL, NULL);
        if (getenv("Q4M_LG_TOK")) {
            const gpu_stats sn = gpu_get_stats(g);
            clock_gettime(CLOCK_MONOTONIC, &tp);
            const double ms = ((tp.tv_sec - tprev.tv_sec) + (tp.tv_nsec - tprev.tv_nsec) / 1e9) * 1e3;
            tprev = tp;
            fprintf(stderr, "tok %d: %llu misses, %.1f ms\n", i, (unsigned long long) (sn.misses - sp.misses), ms);
            sp = sn;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    sec = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    const gpu_stats s3 = gpu_get_stats(g);
    printf("\ngeneration at %d tokens of context: %d tokens in %.1f s = %.1f tok/s (%llu misses, %.1f per token, %.1f ms/token wall)\n",
           n, n_gen, sec, n_gen / sec, (unsigned long long) (s3.misses - s2.misses),
           (double) (s3.misses - s2.misses) / (n_gen ? n_gen : 1), 1e3 * sec / (n_gen ? n_gen : 1));
    return 0;
}

// tokenizes a file (whole, special tokens parsed as llama.cpp's llama_tokenize(..., parse_special = true)) and
// writes one id per line
static int cmd_tokenize(const char * path, const char * file, const char * out_path) {
    model m;
    if (!model_load(&m, path)) return 1;
    tokenizer * t = tok_create(&m);
    if (!t) return 1;
    FILE * f = fopen(file, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", file); return 1; }
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * text = malloc(len + 1);
    if (fread(text, 1, len, f) != (size_t) len) return 1;
    fclose(f);
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    int cap = (int) len + 16;
    int * ids = malloc(cap * sizeof(int));
    const int n = tok_encode(t, text, len, true, ids, cap);
    clock_gettime(CLOCK_MONOTONIC, &b);
    FILE * o = out_path ? fopen(out_path, "w") : stdout;
    for (int i = 0; i < n; ++i) fprintf(o, "%d\n", ids[i]);
    if (out_path) fclose(o);
    fprintf(stderr, "%d tokens from %ld bytes in %.1f ms\n", n, len, ((b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9) * 1e3);
    return 0;
}

// renders one OpenAI-style request with the chat template and prints the prompt text; the token count goes to
// stderr, stdout stays exactly the text (to compare with llama.cpp's own template output)
static int cmd_template(const char * path, const char * file) {
    model m;
    if (!model_load(&m, path)) return 1;
    tokenizer * t = tok_create(&m);
    if (!t) return 1;
    FILE * f = fopen(file, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", file); return 1; }
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * text = malloc((size_t) len + 1);
    if (fread(text, 1, (size_t) len, f) != (size_t) len) return 1;
    fclose(f);

    js_value * req = js_parse(text, (size_t) len);
    if (!req || req->type != JS_OBJ) { fprintf(stderr, "%s is not a JSON object\n", file); return 1; }
    size_t plen = 0;
    char * prompt = chat_render(js_get(req, "messages"), js_get(req, "tools"), chat_effort(req),
                                js_bool(js_get(req, "add_generation_prompt"), true), &plen);
    fwrite(prompt, 1, plen, stdout);
    int * ids = malloc((plen + 64) * sizeof(int));
    const int n = tok_encode(t, prompt, plen, true, ids, (int) plen + 64);
    fprintf(stderr, "\n[prompt: %zu bytes, %d tokens]\n", plen, n);
    free(ids);
    free(prompt);
    js_free(req);
    tok_free(t);
    model_free(&m);
    return 0;
}

// what a dispatch costs on its own: n tiny copies in one command buffer, ordered (barrier before each) or not
static int cmd_dispbench(int n) {
    if (!mtl_init(NULL)) return 1;
    const int k = mtl_kernel("copy_f32");
    mtl_buf * b = mtl_alloc(1 << 20);
    {   // how fast the GPU can read memory at all
        const size_t big = (size_t) 512 << 20;
        mtl_buf * x = mtl_alloc(big);
        memset(mtl_contents(x), 1, big);
        const int kr = mtl_kernel("bw_read");
        const uint32_t n4 = (uint32_t) (big / 16);
        for (int threads = 8192; threads <= 262144; threads *= 4)
            for (int rep = 0; rep < 3; ++rep) {
                mtl_begin();
                const mtl_arg a[2] = { { x, 0 }, { b, 0 } };
                mtl_run(kr, a, 2, &n4, sizeof(n4), NULL, 0, threads / 256, 256);
                const double t = mtl_end();
                if (rep == 2) printf("read 512 MB with %d threads: %.1f GB/s\n", threads, big / t / 1e9);
            }
        mtl_free(x);
    }
    {   // each matrix-vector product shape of a token, alone, on random weights
        const struct { uint32_t t; const char * name; uint32_t ne0, ne1, bpb, blk; } sh[] = {
            { GT_Q8_0, "hc down q8_0", 8192, 260, 34, 32 },   { GT_Q8_0, "hc up q8_0", 256, 8192, 34, 32 },
            { GT_Q6_K, "qkv q6_K", 2048, 12288, 210, 256 },   { GT_Q8_0, "ssm_out q8_0", 4096, 2048, 34, 32 },
            { GT_Q8_0, "attn q q8_0", 2048, 8192, 34, 32 },   { GT_F32, "router f32", 2048, 256, 4, 1 },
            { GT_IQ3_XXS, "exp gate/up iq3_xxs x16", 2048, 8192, 98, 256 }, { GT_IQ3_S, "exp down iq3_s x8", 512, 16384, 110, 256 },
            { GT_Q8_0, "shared q8_0", 2048, 512, 34, 32 },    { GT_Q6_K, "output q6_K", 2048, 248320, 210, 256 },
        };
        mtl_buf * x = mtl_alloc(1 << 20), * y = mtl_alloc(4 << 20);
        memset(mtl_contents(x), 0, 1 << 20);
        for (size_t i = 0; i < sizeof(sh) / sizeof(sh[0]); ++i) {
            const uint64_t rb = (uint64_t) sh[i].ne0 / sh[i].blk * sh[i].bpb, bytes = rb * sh[i].ne1;
            const int reps = bytes > (100 << 20) ? 4 : 64;
            mtl_buf * w = mtl_alloc(bytes * (reps > 4 ? 8 : 1));   // 8 copies so the reads do not hit the cache
            uint8_t * wp = mtl_contents(w);
            for (uint64_t k = 0; k < mtl_size(w); ++k) wp[k] = (uint8_t) (k * 2654435761u >> 13) & 0x3f;
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) {
                mtl_begin();
                for (int k = 0; k < reps; ++k)
                    mtl_matvec(sh[i].t, w, (size_t) (k % (reps > 4 ? 8 : 1)) * bytes, rb, sh[i].ne0, sh[i].ne1, x, 0, y, 0);
                const double t = mtl_end() / reps;
                if (t < best) best = t;
            }
            printf("%-26s %6.1f MB  %7.1f us  %6.1f GB/s\n", sh[i].name, bytes / 1e6, best * 1e6, bytes / best / 1e9);
            mtl_free(w);
        }
        mtl_free(x); mtl_free(y);
    }
    {   // the same kind of products for T = 1..8 tokens (the few-token kernels used to check drafts)
        const struct { uint32_t t; const char * name; uint32_t ne0, ne1, bpb, blk; } sh[] = {
            { GT_IQ4_NL, "qkv iq4_nl", 2048, 12288, 18, 32 }, { GT_Q8_0, "hc down q8_0", 8192, 260, 34, 32 },
            { GT_IQ3_XXS, "exp-like iq3_xxs", 2048, 8192, 98, 256 }, { GT_IQ3_S, "exp-like iq3_s", 512, 16384, 110, 256 },
        };
        mtl_buf * x = mtl_alloc(8 << 20), * y = mtl_alloc(8 << 20);
        memset(mtl_contents(x), 0, 8 << 20);
        for (size_t i = 0; i < sizeof(sh) / sizeof(sh[0]); ++i) {
            const uint64_t rb = (uint64_t) sh[i].ne0 / sh[i].blk * sh[i].bpb, bytes = rb * sh[i].ne1;
            mtl_buf * w = mtl_alloc(bytes * 8);
            uint8_t * wp = mtl_contents(w);
            for (uint64_t k = 0; k < mtl_size(w); ++k) wp[k] = (uint8_t) (k * 2654435761u >> 13) & 0x3f;
            printf("%-18s", sh[i].name);
            for (uint32_t T = 1; T <= 8; T *= 2) {
                double best = 1e9;
                for (int rep = 0; rep < 3; ++rep) {
                    mtl_begin();
                    for (int k = 0; k < 32; ++k)
                        mtl_matmul(sh[i].t, w, (size_t) (k % 8) * bytes, rb, sh[i].ne0, sh[i].ne1, x, 0, sh[i].ne0, y, 0, sh[i].ne1, T);
                    const double t = mtl_end() / 32;
                    if (t < best) best = t;
                }
                printf("  T=%u %6.1f us", T, best * 1e6);
            }
            printf("\n");
            mtl_free(w);
        }
        mtl_free(x); mtl_free(y);
    }
    const uint32_t nn = 2048;
    for (int ordered = 1; ordered >= 0; --ordered) {
        for (int rep = 0; rep < 4; ++rep) {
            const double t0 = wall_s();
            mtl_begin();
            if (!ordered) mtl_group_begin();
            for (int i = 0; i < n; ++i) {
                const mtl_arg a[2] = { { b, (size_t) (i % 2) * 8192 * 4 }, { b, (size_t) ((i + 1) % 2) * 8192 * 4 } };
                mtl_run(k, a, 2, &nn, sizeof(nn), NULL, 0, nn / 256, 256);
            }
            if (!ordered) mtl_group_end();
            const double gpu = mtl_end();
            printf("%s: %d dispatches, GPU %.2f ms (%.1f us each), wall %.2f ms\n", ordered ? "ordered" : "unordered", n,
                   gpu * 1e3, gpu * 1e6 / n, (wall_s() - t0) * 1e3);
        }
    }
    return 0;
}

// quality of the GPU path on a text: runs tokfile's first n tokens one at a time, writes every position's
// log-probabilities (f16) to out, and if base (an earlier out) is given compares with it: perplexity of the text,
// how often the top token agrees, and the mean KL divergence base -> this
static int cmd_qcmp(const char * path, const char * tokfile, int n, const char * out, const char * base) {
    model m;
    if (!model_load(&m, path)) return 1;
    FILE * tf = fopen(tokfile, "r");
    if (!tf) { fprintf(stderr, "cannot read %s\n", tokfile); return 1; }
    int * toks = malloc(sizeof(int) * (size_t) n), nt = 0;
    while (nt < n && fscanf(tf, "%d", &toks[nt]) == 1) nt++;
    fclose(tf);
    gpu_ctx * g = gpu_create(&m, 4096, cache_gb_env());
    if (!g) return 1;
    const int V = m.hp.n_vocab;
    float * lg = malloc(sizeof(float) * V), * lb = malloc(sizeof(float) * V);
    uint16_t * h = malloc(2 * (size_t) V);
    FILE * fo = fopen(out, "wb"), * fb = base ? fopen(base, "rb") : NULL;
    if (!fo || (base && !fb)) { fprintf(stderr, "cannot open the logit files\n"); return 1; }
    double nll = 0, nll_b = 0, kl = 0, kl_max = 0;
    int agree = 0, cnt = 0;
    // Q4M_QCMP_PREFILL=P: the first P tokens are read as a prompt (the many-token path), then the rest one at a
    // time, scoring only positions from P on: how well prompt reading carries the context
    const int P = getenv("Q4M_QCMP_PREFILL") ? atoi(getenv("Q4M_QCMP_PREFILL")) : 0;
    int i0 = 0;
    if (P > 0 && P < nt) { gpu_forward_batch(g, toks, P, lg); i0 = P - 1; }
    for (int i = i0; i < nt; ++i) {
        if (!(P > 0 && i == P - 1)) gpu_forward(g, toks[i], lg, NULL, NULL);
        if (i + 1 == nt) break;
        float mx = -INFINITY;
        for (int v = 0; v < V; ++v) mx = fmaxf(mx, lg[v]);
        double se = 0;
        for (int v = 0; v < V; ++v) se += exp(lg[v] - mx);
        const float lse = mx + (float) log(se);
        for (int v = 0; v < V; ++v) { lg[v] -= lse; h[v] = f32_to_fp16(lg[v]); }
        fwrite(h, 2, V, fo);
        nll -= lg[toks[i + 1]];
        if (fb && fread(h, 2, V, fb) == (size_t) V) {
            int a = 0, b = 0;
            double k = 0;
            for (int v = 0; v < V; ++v) {
                lb[v] = fp16_to_f32(h[v]);
                if (lg[v] > lg[a]) a = v;
                if (lb[v] > lb[b]) b = v;
                if (lb[v] > -30) k += exp(lb[v]) * (lb[v] - lg[v]);
            }
            agree += a == b;
            kl += k;
            if (k > kl_max) kl_max = k;
            nll_b -= lb[toks[i + 1]];
        }
        cnt++;
    }
    printf("%d positions: perplexity %.3f", cnt, exp(nll / cnt));
    if (fb) printf(" (base %.3f) | top token same as base %.1f%% | KL from base mean %.4f, max %.3f", exp(nll_b / cnt),
                   100.0 * agree / cnt, kl / cnt, kl_max);
    printf("\n");
    fclose(fo);
    if (fb) fclose(fb);
    gpu_free(g);
    model_free(&m);
    return 0;
}

// what a pause costs: n round trips GPU -> CPU -> GPU, with shared events and with flags in shared memory
static int cmd_pingbench(int n) {
    if (!mtl_init(NULL)) return 1;
    setvbuf(stdout, NULL, _IONBF, 0);
    const int kc = mtl_kernel("copy_f32"), ks = mtl_kernel("flag_set"), kw = mtl_kernel("flag_wait"), kr = mtl_kernel("flag_read");
    mtl_buf * b = mtl_alloc(1 << 20), * fl = mtl_alloc(4096), * data = mtl_alloc(4096), * out = mtl_alloc(4 * 4096);
    const uint32_t nn = 2048;
    for (int rep = 0; rep < 3; ++rep) {   // events
        const uint64_t ev0 = mtl_event_value();
        mtl_begin();
        for (int i = 0; i < n; ++i) {
            const mtl_arg a[2] = { { b, 0 }, { b, 8192 * 4 } };
            mtl_run(kc, a, 2, &nn, sizeof(nn), NULL, 0, nn / 256, 256);
            mtl_signal_wait(ev0 + 2 * i + 1, ev0 + 2 * i + 2);
        }
        mtl_commit();
        const double t0 = wall_s();
        for (int i = 0; i < n; ++i) { mtl_event_wait(ev0 + 2 * i + 1); mtl_event_signal(ev0 + 2 * i + 2); }
        mtl_end();
        printf("events: %.1f us per round trip\n", (wall_s() - t0) * 1e6 / n);
    }
    for (int rep = 0; rep < 3; ++rep) {   // flags: f[0] GPU -> CPU, f[16] CPU -> GPU
        volatile uint32_t * f = mtl_contents(fl), * d = mtl_contents(data);
        f[0] = 0; f[16] = 0;
        uint32_t * o = mtl_contents(out);
        mtl_begin();
        for (int i = 0; i < n; ++i) {
            const mtl_arg a[2] = { { b, 0 }, { b, 8192 * 4 } };
            mtl_run(kc, a, 2, &nn, sizeof(nn), NULL, 0, nn / 256, 256);
            const uint32_t v1 = 2 * i + 1, v2 = 2 * i + 2, ii = (uint32_t) i;
            const mtl_arg fa[1] = { { fl, 0 } }, fb[1] = { { fl, 64 } }, ra[2] = { { data, 0 }, { out, 0 } };
            mtl_run(kr, ra, 2, &ii, sizeof(ii), NULL, 0, 1, 32);   // read the data once before, so it is cached
            mtl_run(ks, fa, 1, &v1, sizeof(v1), NULL, 0, 1, 1);
            mtl_run(kw, fb, 1, &v2, sizeof(v2), NULL, 0, 1, 1);
            mtl_run(kr, ra, 2, &ii, sizeof(ii), NULL, 0, 1, 32);   // and after the CPU changed it
        }
        mtl_commit();
        const double t0 = wall_s();
        for (int i = 0; i < n; ++i) {
            const double dl = wall_s() + 2.0;
            while (__atomic_load_n(&f[0], __ATOMIC_ACQUIRE) < (uint32_t) (2 * i + 1))
                if (wall_s() > dl) { printf("flags: the CPU never saw the GPU's flag (round %d)\n", i); return 1; }
            for (int k = 0; k < 1024; ++k) d[k] = (uint32_t) (i + 1);
            __atomic_store_n(&f[16], (uint32_t) (2 * i + 2), __ATOMIC_RELEASE);
        }
        mtl_end();
        int stale = 0;
        for (int i = 0; i < n; ++i) stale += o[i] != (uint32_t) (1024 * (i + 1));
        printf("flags: %.1f us per round trip, %d of %d reads saw old data\n", (wall_s() - t0) * 1e6 / n, stale, n);
    }
    return 0;
}

// Writes each recurrent layer's qkv+gate weights as f16 rows (dir/blk.<il>.f16, rows x n_embd) for
// tools/ane_build.py, which turns them into Neural Engine models
static int cmd_aneexport(const char * path, const char * dir) {
    model m;
    if (!model_load(&m, path)) return 1;
    for (int il = 0; il < m.hp.n_layer; ++il) {
        if (!m.layers[il].recurrent) continue;
        const wmat * w = &m.layers[il].qkv_gate;
        char fn[1024];
        snprintf(fn, sizeof fn, "%s/blk.%d.f16", dir, il);
        FILE * f = fopen(fn, "wb");
        if (!f) { fprintf(stderr, "cannot write %s\n", fn); return 1; }
        uint16_t * h = malloc(2 * (size_t) w->ne0 * w->ne1);
        dispatch_apply((size_t) w->ne1, DISPATCH_APPLY_AUTO, ^(size_t r) {
            float row[8192];
            dequant_row(w->type, w->data + r * w->row_bytes, row, w->ne0);
            for (int64_t k = 0; k < w->ne0; ++k) h[r * w->ne0 + k] = f32_to_fp16(row[k]);
        });
        fwrite(h, 2, (size_t) w->ne0 * w->ne1, f);
        fclose(f);
        free(h);
        printf("blk.%d: %lld x %lld\n", il, (long long) w->ne1, (long long) w->ne0);
    }
    return 0;
}

// the default memory budget for this Mac and for other memory sizes
static int cmd_budget(void) {
    printf("this Mac: %.1f GB of memory -> budget %.1f GB\n", gpu_ram_gb(), gpu_ram_budget_gb());
    printf("available now: %.1f GB\n", gpu_mem_available_gb());
    const double sizes[] = { 8, 16, 18, 24, 32, 36, 48, 64, 96, 128 };
    for (int i = 0; i < (int) (sizeof(sizes) / sizeof(sizes[0])); ++i) {
        char v[32];
        snprintf(v, sizeof v, "%.3f", sizes[i] * 1.073741824);   // marketed GB are GiB
        setenv("Q4M_RAM_GB", v, 1);
        const double b = gpu_ram_budget_gb(), ws = 0.83 * gpu_ram_gb() - 1.0;
        printf("%4.0f GB Mac: budget %5.1f GB%s\n", sizes[i], b < ws ? b : ws, sizes[i] < 15 ? "  (too small for this model)" : "");
    }
    unsetenv("Q4M_RAM_GB");
    return 0;
}

#define SERVE_MIN_GB 7.5

static int cmd_serve(const char * path, int port, int n_ctx) {
    model m;
    if (!model_load(&m, path)) return 1;
    tokenizer * t = tok_create(&m);
    // dense weights except the hc mixers stored as iq4_nl, router as f16: ~0.74 GB less read per token, ~20% faster,
    // perplexity within 1% (HANDOFF.md). Q4M_DENSE=off keeps the file's weights.
    setenv("Q4M_DENSE", "OAS6br", 0);
    // the prompt cache comes out of the memory budget: the expert cache shrinks by the same amount
    if (!getenv("Q4M_BUDGET_GB") && !getenv("Q4M_CACHE_GB")) {
        const char * pe = getenv("Q4M_PROMPT_CACHE_MB");
        char v[32];
        // drafting keeps copies of the recurrent state (~0.083 GB each; three for the MTP layer) for checking drafts;
        // block drafts also hold the draft's weights and context (~0.27 GB)
        const double spec_gb = !spec_wanted() ? 0.0 : server_dflash_path() ? 0.083 * server_keep_rows() + 0.27 : 0.25;
        const double extra = (pe ? atof(pe) : 768.0) / 1024.0 + spec_gb;
        double b = gpu_ram_budget_gb();
        // what is free right now: never plan to push other apps into swap. Below SERVE_MIN_GB the expert cache is too
        // small to be useful: start with that much anyway, and gpu_lock_start leaves unlocked what does not fit.
        const double avail = gpu_mem_available_gb(), fit = avail - GPU_MEM_RESERVE_GB;
        if (!getenv("Q4M_RAM_GB") && avail > 0 && fit < b) b = fit > SERVE_MIN_GB ? fit : SERVE_MIN_GB;
        fprintf(stderr, "q4m: %.1f GB of memory available, using up to %.1f GB%s\n", avail, b,
                fit < SERVE_MIN_GB ? " (low memory: close some apps for full speed)" : "");
        snprintf(v, sizeof(v), "%.2f", b - extra);
        setenv("Q4M_BUDGET_GB", v, 1);
    }
    if (!t) return 1;
    gpu_ctx * g = gpu_create(&m, n_ctx, cache_gb_env());
    if (!g) return 1;
    gpu_lock_start(g);
    const int rc = server_run(&m, t, g, n_ctx, port);
    gpu_free(g);
    tok_free(t);
    model_free(&m);
    return rc;
}

int main(int argc, char ** argv) {
    if (argc == 2 && strcmp(argv[1], "budget") == 0) return cmd_budget();
    if (argc < 3) {
        fprintf(stderr, "usage: %s info|kv|mvtest|mmtest|ref|gen|gpugen|gpucheck|batchcheck|ppbench|longcheck|longgen|tokenize|"
                        "template|serve <model-00001-of-N.gguf> ...  |  %s budget\n", argv[0], argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "gpucheck") == 0 && argc >= 4) return cmd_gpucheck(argv[2], argv[3]);
    if (strcmp(argv[1], "gpugen") == 0 && argc >= 5) return cmd_gpugen(argv[2], atoi(argv[3]), argc - 4, argv + 4);
    if (strcmp(argv[1], "batchcheck") == 0 && argc >= 4) return cmd_batchcheck(argv[2], argc - 3, argv + 3);
    if (strcmp(argv[1], "ppbench") == 0 && argc >= 5) return cmd_ppbench(argv[2], atoi(argv[3]), argc - 4, argv + 4);
    if (strcmp(argv[1], "tbench") == 0 && argc >= 6) return cmd_tbench(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
    if (strcmp(argv[1], "specbench") == 0 && argc >= 6)
        return cmd_specbench(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), argc >= 7 ? atoi(argv[6]) : 3);
    if (strcmp(argv[1], "dftest") == 0 && argc >= 7)
        return cmd_dftest(argv[2], argv[3], argv[4], atoi(argv[5]), atoi(argv[6]));
    if (strcmp(argv[1], "mtptest") == 0 && argc >= 6) return cmd_mtptest(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
    if (strcmp(argv[1], "longcheck") == 0 && argc >= 4) return cmd_longcheck(argv[2], argv[3]);
    if (strcmp(argv[1], "longgen") == 0 && argc >= 6) return cmd_longgen(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
    if (strcmp(argv[1], "tokenize") == 0 && argc >= 4) return cmd_tokenize(argv[2], argv[3], argc >= 5 ? argv[4] : NULL);
    if (strcmp(argv[1], "template") == 0 && argc >= 4) return cmd_template(argv[2], argv[3]);
    if (strcmp(argv[1], "serve") == 0)
        return cmd_serve(argv[2], argc >= 4 ? atoi(argv[3]) : 8080, argc >= 5 ? atoi(argv[4]) : 16384);
    if (strcmp(argv[1], "qcmp") == 0 && argc >= 6) return cmd_qcmp(argv[2], argv[3], atoi(argv[4]), argv[5], argc >= 7 ? argv[6] : NULL);
    if (strcmp(argv[1], "aneexport") == 0 && argc >= 4) return cmd_aneexport(argv[2], argv[3]);
    if (strcmp(argv[1], "pingbench") == 0) return cmd_pingbench(argc >= 3 ? atoi(argv[2]) : 400);
    if (strcmp(argv[1], "dispbench") == 0) return cmd_dispbench(argc >= 3 ? atoi(argv[2]) : 1100);
    if (strcmp(argv[1], "mmtest") == 0) return cmd_mmtest(argv[2]);
    if (strcmp(argv[1], "mvbench") == 0 && argc >= 4) return cmd_mvbench(argv[2], argv[3]);
    if (strcmp(argv[1], "qcheck") == 0) return cmd_qcheck(argc > 2 ? argv[2] : NULL);
    if (strcmp(argv[1], "mvtest") == 0) return cmd_mvtest(argv[2]);
    if (strcmp(argv[1], "ref") == 0 && argc >= 4) return cmd_ref(argv[2], argv[3]);
    if (strcmp(argv[1], "gen") == 0 && argc >= 5) return cmd_gen(argv[2], atoi(argv[3]), argc - 4, argv + 4);
    gguf_model m;
    if (!gguf_open(&m, argv[2])) return 1;

    int rc = 2;
    if (strcmp(argv[1], "info") == 0) rc = cmd_info(&m);
    else if (strcmp(argv[1], "kv") == 0) rc = cmd_kv(&m);
    else fprintf(stderr, "unknown command %s\n", argv[1]);

    gguf_close(&m);
    return rc;
}
