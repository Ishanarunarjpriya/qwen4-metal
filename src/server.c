// An OpenAI-compatible HTTP server: /v1/chat/completions (SSE streaming, reasoning, tool calls),
// /v1/models, /health and /apply-template (the rendered prompt). One request at a time; the engine is
// single-sequence. Connection: close on every response, so no keep-alive state.
#include "server.h"

#include "chat.h"
#include "json.h"
#include "spec_budget.h"
#include "dflash.h"
#include "web_src.h"   // web/index.html, made by the Makefile

#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <launch.h>
#include <poll.h>

#define MODEL_NAME "Qwen4-35B-A3B"


// prompt cache: snapshots of earlier sequences, so a request whose prompt starts with one of them reads only the
// rest. Entries are made at the end of the first system message (the tools list, shared by every chat of a client),
// at the end of each prompt and at the end of each reply. An entry that extends another (its parent) keeps only the
// attention cells after the parent's end, plus the recurrent state (~45 MB); restoring walks the chain from the root.
// Only entries that no other entry extends are evicted, least recently used first, once the total passes
// Q4M_PROMPT_CACHE_MB (default 768).
// Live entries (2026-12-12): an entry made from the sequence the engine holds keeps only the recurrent state; its
// attention cells stay in the engine's own buffers. They are copied out (pc_materialize) only when the engine is about
// to write over them, i.e. when another chat is restored or the prompt diverges, and dropped if they do not fit then.
// So the chat being continued, however long, costs ~84 MB per entry (the recurrent state) instead of all its cells;
// a live entry in the middle of a chain can be dropped, what extended it then extends its parent. Q4M_LIVE_CACHE=0: off.
#define N_PCACHE 32
typedef struct {
    gpu_state * state;
    int         parent;        // index of the entry this one extends, or -1
    int *       toks;
    int         n;
    float *     logits;
    size_t      bytes;
    uint64_t    used;
    bool        live;          // cells not copied: they are cells [parent end, n) of the engine's buffers
} seq_cache;

typedef struct {
    const model * m;
    tokenizer *   t;
    gpu_ctx *     g;
    int           n_ctx;
    int           id_eos, id_im_end;
    float *       logits;
    unsigned long long rng;
    seq_cache     pc[N_PCACHE];
    uint64_t      pc_tick;
    size_t        pc_cap;
    char          pc_dir[1024];   // saved tools-list points on disk; empty = off
    uint64_t      model_fp;       // which model file the saved points belong to
    bool          spec;           // draft-and-check on (the MTP layer's cells are part of the saved points)
    bool          live_ok;        // live entries on (Q4M_LIVE_CACHE)
    int *         live_toks;      // tokens whose attention cells the engine's buffers hold, [0, live_n)
    int           live_n, live_cap;
    // block drafts (DFlash2, in place of the MTP layer): the draft, the tokens its context was read from
    // ([0, df_n); cells past that are forgotten when the next request starts), its cost budget, kept rows' taps
    dflash *      df;
    int *         df_toks;
    int           df_n, df_cap, df_rows;   // df_rows > 0: a fixed number of drafts per check (Q4M_DF_ROWS)
    int           df_noted;   // seq[0, df_noted) told to the draft's vocabulary choice (dflash_lang_note)
    spec_budget   dsb;
    float *       df_kept;
} srv;

// the trunk's output projection for the draft's hidden rows
static void df_lm(void * ud, const float * h, int T, int nv, int k, float * vals, int * ids) {
    gpu_lm_topk((gpu_ctx *) ud, h, T, nv, k, vals, ids);
}

// reads seq[a, b) into the engine (at positions a..); with block drafts on, the rows in the draft's window before b
// also go into its context, a chunk at a time (the taps hold one chunk)
static void prefill(srv * s, const int * seq, int a, int b, float * logits) {
    if (!s->df) { gpu_forward_batch(s->g, seq + a, b - a, logits); return; }
    const int w0 = b - DFLASH_CTX;
    if (w0 > a) { gpu_forward_batch(s->g, seq + a, w0 - a, logits); a = w0; }
    size_t stride;
    gpu_taps(s->g, &stride);
    const int ch = (int) (stride / (size_t) s->m->hp.n_embd);
    while (a < b) {
        const int T = b - a < ch ? b - a : ch;
        gpu_forward_batch(s->g, seq + a, T, logits);
        dflash_ingest(s->df, gpu_taps(s->g, &stride), stride, T, a);
        a += T;
    }
}

// ---- sockets

static void send_all(int fd, const char * p, size_t n) {
    while (n) {
        const ssize_t w = send(fd, p, n, 0);
        if (w <= 0) return;
        p += w;
        n -= (size_t) w;
    }
}

static const char * find_mem(const char * hay, size_t n, const char * needle, size_t mn) {
    if (mn == 0 || n < mn) return NULL;
    for (size_t i = 0; i + mn <= n; ++i) if (memcmp(hay + i, needle, mn) == 0) return hay + i;
    return NULL;
}

static const char * find_ci(const char * hay, size_t n, const char * needle) {
    const size_t mn = strlen(needle);
    if (n < mn) return NULL;
    for (size_t i = 0; i + mn <= n; ++i) {
        size_t k = 0;
        while (k < mn) {
            char a = hay[i + k], b = needle[k];
            if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
            if (a != b) break;
            k++;
        }
        if (k == mn) return hay + i;
    }
    return NULL;
}

typedef struct {
    char   method[8];
    char   path[512];
    char * body;
    size_t body_len;
} http_req;

static void req_free(http_req * r) {
    free(r->body);
    r->body = NULL;
    r->body_len = 0;
}

static bool parse_head(http_req * r, const char * head, size_t n) {
    const char * sp = find_mem(head, n, " ", 1);
    if (!sp) return false;
    size_t ml = (size_t) (sp - head);
    if (ml == 0 || ml >= sizeof(r->method)) return false;
    memcpy(r->method, head, ml);
    r->method[ml] = 0;
    const char * p = sp + 1;
    const char * ps = find_mem(p, n - (size_t) (p - head), " ", 1);
    if (!ps) return false;
    size_t pl = (size_t) (ps - p);
    if (pl >= sizeof(r->path)) return false;
    memcpy(r->path, p, pl);
    r->path[pl] = 0;
    char * q = strchr(r->path, '?');
    if (q) *q = 0;
    return true;
}

// reads one request; returns false on a closed or broken connection
static bool read_request(int fd, http_req * r) {
    memset(r, 0, sizeof(*r));
    sbuf in;
    sb_init(&in);
    char tmp[16384];
    size_t hdr_end = 0;
    long clen = -1;
    bool chunked = false;

    for (;;) {
        const ssize_t k = recv(fd, tmp, sizeof(tmp), 0);
        if (k <= 0) { free(in.p); return false; }
        sb_add(&in, tmp, (size_t) k);

        if (!hdr_end) {
            const char * e = find_mem(in.p, in.n, "\r\n\r\n", 4);
            if (e) {
                hdr_end = (size_t) (e - in.p) + 4;
                if (!parse_head(r, in.p, hdr_end)) { free(in.p); return false; }
                const char * cl = find_ci(in.p, hdr_end, "\r\ncontent-length:");
                if (cl) clen = strtol(cl + 17, NULL, 10);
                if (find_ci(in.p, hdr_end, "\r\ntransfer-encoding:") && find_ci(in.p, hdr_end, "chunked")) chunked = true;
            }
        }
        if (!hdr_end) continue;

        const char * body = in.p + hdr_end;
        const size_t have = in.n - hdr_end;
        if (chunked) {
            if (!find_mem(body, have, "0\r\n\r\n", 5)) continue;
            sbuf out;
            sb_init(&out);
            const char * p = body, * end = body + have;
            for (;;) {
                const char * eol = find_mem(p, (size_t) (end - p), "\r\n", 2);
                if (!eol) break;
                const long sz = strtol(p, NULL, 16);
                if (sz <= 0) break;
                p = eol + 2;
                if (p + sz > end) break;
                sb_add(&out, p, (size_t) sz);
                p += sz + 2;
            }
            r->body = sb_take(&out, &r->body_len);
            free(in.p);
            return true;
        }
        if (clen < 0) clen = 0;
        if (have < (size_t) clen) continue;
        r->body = malloc((size_t) clen + 1);
        memcpy(r->body, body, (size_t) clen);
        r->body[clen] = 0;
        r->body_len = (size_t) clen;
        free(in.p);
        return true;
    }
}

static void send_error(int fd, int code, const char * msg) {
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "{\"error\": {\"message\": ");
    sb_js_str(&b, msg, strlen(msg));
    sb_addf(&b, ", \"type\": \"invalid_request_error\", \"code\": %d}}", code);
    char head[256];
    snprintf(head, sizeof(head),
             "HTTP/1.1 %d Error\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
             code, b.n);
    send_all(fd, head, strlen(head));
    send_all(fd, b.p, b.n);
    free(b.p);
}

static void send_json(int fd, const char * body) {
    char head[256];
    snprintf(head, sizeof(head),
             "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
             strlen(body));
    send_all(fd, head, strlen(head));
    send_all(fd, body, strlen(body));
}

static void send_page(int fd, const char * body, size_t n) {
    char head[256];
    snprintf(head, sizeof(head),
             "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", n);
    send_all(fd, head, strlen(head));
    send_all(fd, body, n);
}

static void send_sse_head(int fd) {
    static const char * h =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        "Connection: close\r\nX-Accel-Buffering: no\r\n\r\n";
    send_all(fd, h, strlen(h));
}

// ---- sampling

typedef struct { double temp, top_p; int top_k; } sampling;

static int argmax(const float * x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[b]) b = i;
    return b;
}

static unsigned long long rng_next(srv * s) {
    s->rng ^= s->rng >> 12;
    s->rng ^= s->rng << 25;
    s->rng ^= s->rng >> 27;
    return s->rng * 2685821657736338717ULL;
}

// top-k, top-p sampling; temperature 0 is greedy
static int pick_lg(srv * s, const sampling * sp, const float * x) {
    const int n = s->m->hp.n_vocab;
    if (sp->temp <= 0.0) return argmax(x, n);

    const float mx = x[argmax(x, n)];
    int idx[256];
    float val[256];
    // top_k <= 0: keep the 256 best, which is every candidate top_p can ever keep
    const int k = sp->top_k > 0 && sp->top_k < 256 ? sp->top_k : 256;
    int m = 0;
    {
        for (int i = 0; i < n; ++i) {
            const float e = expf((x[i] - mx) / (float) sp->temp);
            if (m < k) {
                int c = m++;
                idx[c] = i; val[c] = e;
                while (c > 0) {   // sift up the min-heap
                    const int p = (c - 1) / 2;
                    if (val[p] <= val[c]) break;
                    const int ti = idx[p]; idx[p] = idx[c]; idx[c] = ti;
                    const float tv = val[p]; val[p] = val[c]; val[c] = tv;
                    c = p;
                }
            } else if (e > val[0]) {
                idx[0] = i; val[0] = e;
                for (int c2 = 0;;) {   // sift down
                    const int l = 2 * c2 + 1, r = l + 1;
                    int sm = c2;
                    if (l < m && val[l] < val[sm]) sm = l;
                    if (r < m && val[r] < val[sm]) sm = r;
                    if (sm == c2) break;
                    const int ti = idx[sm]; idx[sm] = idx[c2]; idx[c2] = ti;
                    const float tv = val[sm]; val[sm] = val[c2]; val[c2] = tv;
                    c2 = sm;
                }
            }
        }
    }

    // descending order of the candidates
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            if (val[j] > val[i]) { const float tv = val[i]; val[i] = val[j]; val[j] = tv; const int ti = idx[i]; idx[i] = idx[j]; idx[j] = ti; }
        }
    }
    double sum = 0;
    for (int i = 0; i < m; ++i) sum += val[i];
    int take = m;
    if (sp->top_p > 0.0 && sp->top_p < 1.0) {
        double acc = 0;
        for (int i = 0; i < m; ++i) {
            acc += val[i] / sum;
            if (acc >= sp->top_p) { take = i + 1; break; }
        }
    }
    double total = 0;
    for (int i = 0; i < take; ++i) total += val[i];
    double u = (double) (rng_next(s) >> 11) / 9007199254740992.0 * total;
    for (int i = 0; i < take; ++i) {
        u -= val[i];
        if (u <= 0.0) return idx[i];
    }
    return idx[take > 0 ? take - 1 : 0];
}

static int pick(srv * s, const sampling * sp) { return pick_lg(s, sp, s->logits); }

// ---- the reply pipeline: model text -> reasoning, content, tool calls -> SSE or one JSON body

typedef struct {
    srv *        s;
    int          fd;
    bool         stream;
    bool         in_reason;
    bool         tool_mode;
    bool         stop_hit;
    sbuf         pending, toolbuf, content, reasoning;
    const char * stops[16];
    int          n_stops;
    size_t       max_stop;
    char         id[40];
    long         created;
    bool         usage_in_stream;
} reply;

static void reply_emit(reply * r, bool reasoning, const char * t, size_t n) {
    if (!n) return;
    if (!r->stream) {
        sb_add(reasoning ? &r->reasoning : &r->content, t, n);
        return;
    }
    sbuf d;
    sb_init(&d);
    sb_puts(&d, reasoning ? "{\"reasoning_content\": " : "{\"content\": ");
    sb_js_str(&d, t, n);
    sb_puts(&d, "}");
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "data: {\"id\":\"");
    sb_puts(&b, r->id);
    sb_addf(&b, "\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"" MODEL_NAME "\"", r->created);
    sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":");
    sb_add(&b, d.p, d.n);
    sb_puts(&b, ",\"finish_reason\":null}]}\n\n");
    send_all(r->fd, b.p, b.n);
    free(b.p);
    free(d.p);
}

static void reply_consume(sbuf * b, size_t n) {
    if (n >= b->n) { sb_reset(b); return; }
    memmove(b->p, b->p + n, b->n - n);
    b->n -= n;
    b->p[b->n] = 0;
}

// a cut that does not split a UTF-8 character (a character can span two tokens)
static size_t utf8_cut(const char * p, size_t n) {
    while (n > 0 && ((unsigned char) p[n] & 0xc0) == 0x80) n--;
    return n;
}

static void reply_process(reply * r) {
    static const char * THINK_END = "</think>";
    static const char * TOOL_START = "<tool_call>";
    for (;;) {
        char * p = r->pending.p;
        const size_t n = r->pending.n;
        if (n == 0) return;
        if (r->tool_mode) { sb_add(&r->toolbuf, p, n); sb_reset(&r->pending); return; }
        if (r->in_reason) {
            const char * m = find_mem(p, n, THINK_END, strlen(THINK_END));
            if (m) {
                const size_t k = (size_t) (m - p);
                reply_emit(r, true, p, k);
                reply_consume(&r->pending, k + strlen(THINK_END));
                r->in_reason = false;
                continue;
            }
            const size_t hold = strlen(THINK_END) - 1;
            if (n > hold) {
                const size_t k = utf8_cut(p, n - hold);
                reply_emit(r, true, p, k);
                reply_consume(&r->pending, k);
            }
            return;
        }
        const char * tc = find_mem(p, n, TOOL_START, strlen(TOOL_START));
        if (tc) {
            const size_t k = (size_t) (tc - p);
            reply_emit(r, false, p, k);
            reply_consume(&r->pending, k);   // the marker itself stays, and opens the tool text
            r->tool_mode = true;
            continue;
        }
        size_t cut = n;
        for (int i = 0; i < r->n_stops; ++i) {
            const char * st = find_mem(p, n, r->stops[i], strlen(r->stops[i]));
            if (st && (size_t) (st - p) < cut) cut = (size_t) (st - p);
        }
        if (cut < n) {
            reply_emit(r, false, p, cut);
            r->stop_hit = true;
            sb_reset(&r->pending);
            return;
        }
        size_t hold = r->max_stop > 16 ? r->max_stop - 1 : 16;
        if (n > hold) {
            const size_t k = utf8_cut(p, n - hold);
            reply_emit(r, false, p, k);
            reply_consume(&r->pending, k);
        }
        return;
    }
}

static void reply_text(reply * r, const char * t, size_t n) {
    sb_add(&r->pending, t, n);
    reply_process(r);
}

static void reply_rest(reply * r) {
    if (r->pending.n) {
        if (r->tool_mode) sb_add(&r->toolbuf, r->pending.p, r->pending.n);
        else reply_emit(r, r->in_reason, r->pending.p, r->pending.n);
        sb_reset(&r->pending);
    }
}

static void add_calls(sbuf * b, const chat_call * calls, int n, srv * s, bool stream) {
    sb_puts(b, "[");
    for (int i = 0; i < n; ++i) {
        if (i) sb_puts(b, ", ");
        const unsigned long long id = rng_next(s);
        if (stream) sb_addf(b, "{\"index\": %d, \"id\": \"call_%08llx\", \"type\": \"function\", \"function\": {\"name\": ", i, id & 0xffffffffULL);
        else sb_addf(b, "{\"id\": \"call_%08llx\", \"type\": \"function\", \"function\": {\"name\": ", id & 0xffffffffULL);
        sb_js_str(b, calls[i].name, strlen(calls[i].name));
        sb_puts(b, ", \"arguments\": ");
        sb_js_str(b, calls[i].arguments, strlen(calls[i].arguments));
        sb_puts(b, "}}");
    }
    sb_puts(b, "]");
}

static void trim_buf(sbuf * b) {
    size_t start = 0;
    while (start < b->n) {
        const char c = b->p[start];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') start++;
        else break;
    }
    size_t end = b->n;
    while (end > start) {
        const char c = b->p[end - 1];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') end--;
        else break;
    }
    if (start) memmove(b->p, b->p + start, end - start);
    b->n = end - start;
    if (b->p) b->p[b->n] = 0;
}

// ---- one chat completion

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + (double) t.tv_nsec / 1e9;
}

static void add_usage(sbuf * b, int prompt_tokens, int completion_tokens) {
    sb_addf(b, "{\"prompt_tokens\": %d, \"completion_tokens\": %d, \"total_tokens\": %d}",
            prompt_tokens, completion_tokens, prompt_tokens + completion_tokens);
}

static void pc_drop(seq_cache * c) {
    gpu_state_free(c->state);
    free(c->toks);
    free(c->logits);
    memset(c, 0, sizeof(*c));
    c->parent = -1;
}

// the longest entry that toks[0, n) starts with (all of the entry's tokens), or -1. With `touch`, every entry the
// sequence starts with counts as used, so a shared head (the tools list) stays while chats built on it are hit.
static int pc_longest(srv * s, const int * toks, int n, bool touch) {
    int best = -1;
    const uint64_t tick = touch ? ++s->pc_tick : 0;
    for (int i = 0; i < N_PCACHE; ++i) {
        seq_cache * c = &s->pc[i];
        if (!c->state || c->n > n) continue;
        if (memcmp(c->toks, toks, (size_t) c->n * sizeof(int)) != 0) continue;
        if (touch) c->used = tick;
        if (best < 0 || c->n > s->pc[best].n) best = i;
    }
    return best;
}

// writes the text of toks[a, b) to stderr on one line, newlines and control bytes escaped
static void log_toks(const srv * s, const int * toks, int a, int b) {
    char txt[256];
    for (int i = a; i < b; ++i) {
        const int len = model_token_text(s->m, toks[i], txt, (int) sizeof(txt));
        for (int j = 0; j < len; ++j) {
            const unsigned char c = (unsigned char) txt[j];
            if (c == '\n') fputs("\\n", stderr);
            else if (c == '\t') fputs("\\t", stderr);
            else if (c < 0x20) fprintf(stderr, "\\x%02x", c);
            else fputc(c, stderr);
        }
    }
}

// where the prompt stops matching what the cache last saw: the longest common prefix with any entry or with the
// engine's live tokens. Logged only when that source goes on past the match, so tokens the prompt shared with it
// (up to the match) could not all be reused. Q4M_PC_MISMATCH=0 turns it off.
static void pc_log_mismatch(const srv * s, const int * toks, int n) {
    static int on = -1;
    if (on < 0) { const char * e = getenv("Q4M_PC_MISMATCH"); on = !(e && e[0] == '0'); }
    if (!on) return;
    int best = 0, src = -2, src_n = 0, hit = 0;   // src: entry index, -1 the live tokens
    const int * src_toks = NULL;
    for (int i = -1; i < N_PCACHE; ++i) {
        const int * t = i < 0 ? s->live_toks : s->pc[i].toks;
        const int tn = i < 0 ? s->live_n : (s->pc[i].state ? s->pc[i].n : 0);
        if (!t || !tn) continue;
        const int lim = tn < n ? tn : n;
        int l = 0;
        while (l < lim && t[l] == toks[l]) l++;
        if (i >= 0 && l == tn && tn > hit) hit = tn;
        if (l > best || (l == best && tn > src_n)) { best = l; src = i; src_n = tn; src_toks = t; }
    }
    if (src < -1 || best >= src_n || best >= n) return;   // nothing cached, or the prompt simply extends it
    fprintf(stderr, "q4m: cache mismatch: prompt matches %s (%d tokens) for %d tokens, cache reuses %d; %d tokens reread\n",
            src < 0 ? "the last reply" : "a saved entry", src_n, best, hit, n - hit);
    const int a = best > 12 ? best - 12 : 0;
    fputs("q4m:   before: \"", stderr); log_toks(s, toks, a, best); fputs("\"\n", stderr);
    fputs("q4m:   prompt: \"", stderr); log_toks(s, toks, best, best + 24 < n ? best + 24 : n); fputs("\"\n", stderr);
    fputs("q4m:   cached: \"", stderr); log_toks(s, src_toks, best, best + 24 < src_n ? best + 24 : src_n); fputs("\"\n", stderr);
}

static void live_set(srv * s, const int * toks, int n);
static void pc_materialize(srv * s, int p);

// puts the engine at the end of entry i: the cells of every ancestor, root first, then the entry's own state
static void pc_restore(srv * s, int i) {
    int common = 0;
    const int lim = s->live_n < s->pc[i].n ? s->live_n : s->pc[i].n;
    while (common < lim && s->live_toks[common] == s->pc[i].toks[common]) common++;
    pc_materialize(s, common);   // i itself, if live, ends at or before common (live entries are prefixes of live_toks)
    int chain[N_PCACHE], n = 0;
    for (int j = s->pc[i].parent; j >= 0 && n < N_PCACHE; j = s->pc[j].parent) chain[n++] = j;
    while (n) gpu_state_restore_cells(s->g, s->pc[chain[--n]].state);   // live ones have no cells to copy
    gpu_state_restore(s->g, s->pc[i].state);
    live_set(s, s->pc[i].toks, s->pc[i].n);
}

// an entry the cache may drop: nothing extends it, or it is live and so is everything that extends it (they hold no
// cells of their own, so they can extend its parent instead)
static bool pc_evictable(const srv * s, int i) {
    for (int j = 0; j < N_PCACHE; ++j)
        if (s->pc[j].state && s->pc[j].parent == i && !(s->pc[i].live && s->pc[j].live)) return false;
    return true;
}

static void pc_evict(srv * s, int i) {
    for (int j = 0; j < N_PCACHE; ++j) if (s->pc[j].state && s->pc[j].parent == i) s->pc[j].parent = s->pc[i].parent;
    pc_drop(&s->pc[i]);
}

static void live_set(srv * s, const int * toks, int n) {
    if (n > s->live_cap) {
        s->live_cap = n + 4096;
        s->live_toks = realloc(s->live_toks, (size_t) s->live_cap * sizeof(int));
    }
    if (toks != s->live_toks) memmove(s->live_toks, toks, (size_t) n * sizeof(int));
    s->live_n = n;
}

static void pc_drop_tree(srv * s, int i) {
    for (int j = 0; j < N_PCACHE; ++j) if (s->pc[j].state && s->pc[j].parent == i) pc_drop_tree(s, j);
    pc_drop(&s->pc[i]);
}

static bool pc_is_ancestor(const srv * s, int a, int i) {
    for (int j = s->pc[i].parent; j >= 0; j = s->pc[j].parent) if (j == a) return true;
    return false;
}

// the engine is about to write cells from position p on: live entries that reach past p get their cells copied out
// (shortest first, so a parent is done before its children), or are dropped with what extends them when the cache
// cannot make room. Entries that end at or before p stay live: their cells are not touched.
static void pc_materialize(srv * s, int p) {
    if (p < 0) p = 0;
    for (;;) {
        int i = -1;
        for (int j = 0; j < N_PCACHE; ++j)
            if (s->pc[j].state && s->pc[j].live && s->pc[j].n > p && (i < 0 || s->pc[j].n < s->pc[i].n)) i = j;
        if (i < 0) break;
        seq_cache * c = &s->pc[i];
        const int from = c->parent >= 0 ? s->pc[c->parent].n : 0;
        if (!gpu_state_take_cells(s->g, c->state, from)) { pc_drop_tree(s, i); continue; }
        c->live = false;
        c->bytes = gpu_state_bytes(c->state) + (size_t) c->n * sizeof(int);
        // make room: least recently used entry that nothing extends, other than this one and its ancestors
        bool kept = true;
        for (;;) {
            size_t total = 0;
            int lru = -1;
            for (int j = 0; j < N_PCACHE; ++j) {
                if (!s->pc[j].state) continue;
                total += s->pc[j].bytes;
                if (j == i || pc_is_ancestor(s, j, i) || !pc_evictable(s, j)) continue;
                if (lru < 0 || s->pc[j].used < s->pc[lru].used) lru = j;
            }
            if (total <= s->pc_cap) break;
            if (lru < 0) { kept = false; break; }
            pc_evict(s, lru);
        }
        if (!kept) pc_drop_tree(s, i);
    }
}

// puts a snapshot in a free slot (the caller made room); its index, or -1
static int pc_insert(srv * s, gpu_state * st, int parent, const int * toks, int n, const float * logits, size_t bytes) {
    for (int i = 0; i < N_PCACHE; ++i) {
        seq_cache * c = &s->pc[i];
        if (c->state) continue;
        c->state = st;
        c->parent = parent;
        c->toks = malloc((size_t) n * sizeof(int));
        memcpy(c->toks, toks, (size_t) n * sizeof(int));
        c->n = n;
        c->logits = malloc((size_t) s->m->hp.n_vocab * sizeof(float));
        memcpy(c->logits, logits, (size_t) s->m->hp.n_vocab * sizeof(float));
        c->bytes = bytes;
        c->used = ++s->pc_tick;
        return i;
    }
    return -1;
}

// snapshots the current sequence (toks[0, n), logits after the last) unless an entry already holds it; returns the
// entry's index, or -1 when it could not be kept
static int pc_add(srv * s, const int * toks, int n, const float * logits) {
    if (n <= 0) return -1;
    for (int i = 0; i < N_PCACHE; ++i) {
        seq_cache * c = &s->pc[i];
        if (c->state && c->n == n && memcmp(c->toks, toks, (size_t) n * sizeof(int)) == 0) { c->used = ++s->pc_tick; return i; }
    }
    const int parent = pc_longest(s, toks, n, true);
    const bool live = s->live_ok && gpu_pos(s->g) == n && s->live_n >= n &&
                      memcmp(s->live_toks, toks, (size_t) n * sizeof(int)) == 0;
    gpu_state * st = live ? gpu_state_save(s->g) : gpu_state_save_cells(s->g, parent >= 0 ? s->pc[parent].n : 0);
    if (!st) return -1;
    const size_t bytes = gpu_state_bytes(st) + (size_t) n * sizeof(int);
    // make room: least recently used entry that nothing extends (never the new entry's parent)
    for (;;) {
        size_t total = 0;
        int n_used = 0, lru = -1;
        for (int i = 0; i < N_PCACHE; ++i) {
            if (!s->pc[i].state) continue;
            total += s->pc[i].bytes;
            n_used++;
            if (i == parent || !pc_evictable(s, i)) continue;
            if (lru < 0 || s->pc[i].used < s->pc[lru].used) lru = i;
        }
        if (total + bytes <= s->pc_cap && n_used < N_PCACHE) break;
        if (lru < 0) { gpu_state_free(st); return -1; }
        pc_evict(s, lru);
    }
    const int i = pc_insert(s, st, parent, toks, n, logits, bytes);
    if (i < 0) gpu_state_free(st);
    else s->pc[i].live = live;
    return i;
}

// ---- saved points on disk: the tools-list point of each client, so the first chat after a restart does not read
// it again. File: magic, version, model fingerprint, token count, tokens, logits, then the snapshot (gpu_state_write).
// Name: <model fingerprint>-<token hash>.q4mp in Q4M_PROMPT_DIR (default ~/.cache/q4m/prompts, "off" turns it off).

#define PC_MAGIC 0x504d3471u   // "q4MP"
#define PC_VERSION 1u
#define PC_FILES_KEPT 6

static uint64_t fnv64(uint64_t h, const void * p, size_t n) {
    const uint8_t * b = p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static uint64_t model_fingerprint(const model * m) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < m->file.n_shards; ++i) h = fnv64(h, &m->file.shards[i].size, sizeof(size_t));
    h = fnv64(h, &m->file.n_tensors, sizeof(m->file.n_tensors));
    h = fnv64(h, &m->hp, sizeof(m->hp));
    const char * dense = getenv("Q4M_DENSE");   // saved states differ with the weights stored smaller
    if (dense && strcmp(dense, "off")) h = fnv64(h, dense, strlen(dense));
    // states saved before sparse attention was back on in serve (2026-12-12) are not reused
    const uint32_t state_format = 2;
    h = fnv64(h, &state_format, sizeof(state_format));
    if (getenv("Q4M_DENSE_ATTN")) h = fnv64(h, "dense-attn", 10);
    return h;
}

static void pc_path(const srv * s, const int * toks, int n, char * out, size_t cap) {
    snprintf(out, cap, "%s/%016llx-%016llx.q4mp", s->pc_dir, (unsigned long long) s->model_fp,
             (unsigned long long) fnv64(1469598103934665603ull, toks, (size_t) n * sizeof(int)));
}

static bool has_suffix(const char * a, const char * suf) {
    const size_t na = strlen(a), ns = strlen(suf);
    return na >= ns && strcmp(a + na - ns, suf) == 0;
}

// keeps the PC_FILES_KEPT most recent saved points of any model, deletes older ones (only our own *.q4mp files)
static void pc_prune(const srv * s) {
    DIR * d = opendir(s->pc_dir);
    if (!d) return;
    for (;;) {
        rewinddir(d);
        int n = 0;
        time_t oldest = 0;
        char victim[1200] = "";
        struct dirent * e;
        while ((e = readdir(d))) {
            if (!has_suffix(e->d_name, ".q4mp")) continue;
            char fn[1200];
            snprintf(fn, sizeof(fn), "%s/%s", s->pc_dir, e->d_name);
            struct stat st;
            if (stat(fn, &st) != 0) continue;
            n++;
            if (!victim[0] || st.st_mtime < oldest) { oldest = st.st_mtime; snprintf(victim, sizeof(victim), "%s", fn); }
        }
        if (n <= PC_FILES_KEPT || !victim[0]) break;
        unlink(victim);
    }
    closedir(d);
}

static void pc_save_file(srv * s, int i) {
    const seq_cache * c = &s->pc[i];
    if (!s->pc_dir[0] || i < 0 || c->parent >= 0) return;   // only points that stand alone
    char fn[1200], tmp[1300];
    pc_path(s, c->toks, c->n, fn, sizeof(fn));
    if (access(fn, F_OK) == 0) { utimes(fn, NULL); return; }
    gpu_state * own = NULL;   // a live entry's cells, copied just for the file
    if (c->live) {
        if (gpu_pos(s->g) != c->n || !(own = gpu_state_save_cells(s->g, 0))) return;
    }
    const gpu_state * wst = own ? own : c->state;
    snprintf(tmp, sizeof(tmp), "%s.tmp%d", fn, (int) getpid());
    FILE * f = fopen(tmp, "wb");
    if (!f) { gpu_state_free(own); return; }
    const uint32_t head[3] = { PC_MAGIC, PC_VERSION, (uint32_t) c->n };
    const bool ok = fwrite(head, sizeof(head), 1, f) == 1 && fwrite(&s->model_fp, 8, 1, f) == 1 &&
                    fwrite(c->toks, sizeof(int), (size_t) c->n, f) == (size_t) c->n &&
                    fwrite(c->logits, sizeof(float), (size_t) s->m->hp.n_vocab, f) == (size_t) s->m->hp.n_vocab &&
                    gpu_state_write(f, wst);
    gpu_state_free(own);
    if (fclose(f) != 0 || !ok) { unlink(tmp); return; }
    if (rename(tmp, fn) != 0) { unlink(tmp); return; }
    fprintf(stderr, "q4m: saved the first %d prompt tokens to %s\n", c->n, fn);
    pc_prune(s);
}

static bool pc_load_file(srv * s, const char * fn) {
    FILE * f = fopen(fn, "rb");
    if (!f) return false;
    uint32_t head[3];
    uint64_t fp = 0;
    bool ok = fread(head, sizeof(head), 1, f) == 1 && head[0] == PC_MAGIC && head[1] == PC_VERSION &&
              head[2] > 0 && (int) head[2] <= s->n_ctx && fread(&fp, 8, 1, f) == 1 && fp == s->model_fp;
    const int n = ok ? (int) head[2] : 0;
    const int NV = s->m->hp.n_vocab;
    int * toks = ok ? malloc((size_t) n * sizeof(int)) : NULL;
    float * logits = ok ? malloc((size_t) NV * sizeof(float)) : NULL;
    ok = ok && toks && logits && fread(toks, sizeof(int), (size_t) n, f) == (size_t) n &&
         fread(logits, sizeof(float), (size_t) NV, f) == (size_t) NV;
    gpu_state * st = ok ? gpu_state_read(f, s->g) : NULL;
    fclose(f);
    ok = st && gpu_state_pos(st) == n;
    size_t total = 0;
    for (int i = 0; ok && i < N_PCACHE; ++i) if (s->pc[i].state) total += s->pc[i].bytes;
    const size_t bytes = ok ? gpu_state_bytes(st) + (size_t) n * sizeof(int) : 0;
    // loaded points take at most half of the cache, so chats still have room
    ok = ok && total + bytes <= s->pc_cap / 2 && pc_insert(s, st, -1, toks, n, logits, bytes) >= 0;
    if (ok) fprintf(stderr, "q4m: loaded %d saved prompt tokens from %s\n", n, fn);
    else gpu_state_free(st);
    free(toks);
    free(logits);
    return ok;
}

// loads this model's saved points, most recent first
static void pc_load_dir(srv * s) {
    DIR * d = opendir(s->pc_dir);
    if (!d) return;
    char prefix[32];
    snprintf(prefix, sizeof(prefix), "%016llx-", (unsigned long long) s->model_fp);
    char names[64][1200];
    time_t mt[64];
    int n = 0;
    struct dirent * e;
    while ((e = readdir(d)) && n < 64) {
        if (strncmp(e->d_name, prefix, strlen(prefix)) != 0 || !has_suffix(e->d_name, ".q4mp")) continue;
        snprintf(names[n], sizeof(names[n]), "%s/%s", s->pc_dir, e->d_name);
        struct stat st;
        mt[n] = stat(names[n], &st) == 0 ? st.st_mtime : 0;
        n++;
    }
    closedir(d);
    for (int k = 0; k < n; ++k) {
        int best = -1;
        for (int i = 0; i < n; ++i) if (names[i][0] && (best < 0 || mt[i] > mt[best])) best = i;
        if (best < 0) break;
        pc_load_file(s, names[best]);
        names[best][0] = 0;
    }
}

static void pc_init_dir(srv * s) {
    const char * env = getenv("Q4M_PROMPT_DIR");
    if (env && strcmp(env, "off") == 0) return;
    if (env && env[0]) snprintf(s->pc_dir, sizeof(s->pc_dir), "%s", env);
    else {
        const char * home = getenv("HOME");
        if (!home) return;
        char base[1024];
        snprintf(base, sizeof(base), "%s/.cache", home);
        mkdir(base, 0755);
        snprintf(base, sizeof(base), "%s/.cache/q4m", home);
        mkdir(base, 0755);
        snprintf(s->pc_dir, sizeof(s->pc_dir), "%s/.cache/q4m/prompts", home);
    }
    if (mkdir(s->pc_dir, 0755) != 0 && errno != EEXIST) { s->pc_dir[0] = 0; return; }
    pc_load_dir(s);
}

// copy drafting: when the last ng tokens (the ng-1 read last and tok, chosen next) appeared earlier in the sequence,
// what followed them there is a likely continuation (code being edited, a file or tool output quoted back). Takes the
// occurrence with the longest match (up to 32 tokens back), the most recent on a tie; writes up to cap tokens that
// followed it and returns how many.
static int lookup_draft(const int * seq, int n_seq, int tok, int ng, int cap, int * out) {
    if (n_seq < ng || cap <= 0) return 0;
    int best = -1, best_len = 0;
    for (int j = n_seq - 2; j >= ng - 1; --j) {   // j: where tok matched; seq[j + 1] must exist
        if (seq[j] != tok) continue;
        int len = 1;
        while (len < 32 && j - len >= 0 && seq[j - len] == seq[n_seq - len]) len++;
        if (len >= ng && len > best_len) { best = j; best_len = len; }
    }
    if (best < 0) return 0;
    int n = 0;
    for (int i = best + 1; i < n_seq && n < cap; ++i) out[n++] = seq[i];
    return n;
}

static void handle_chat(srv * s, int fd, const js_value * req) {
    const js_value * messages = js_get(req, "messages");
    if (!messages || messages->type != JS_ARR) { send_error(fd, 400, "messages must be an array"); return; }
    const js_value * tools = js_get(req, "tools");
    if (tools && tools->type != JS_ARR) tools = NULL;

    const char * effort = chat_effort(req);
    {   // what the client asked for, to see why a prompt missed the cache (the level is on the first line)
        const js_value * kw = js_get(req, "chat_template_kwargs");
        const char * re = js_string(js_get(req, "reasoning_effort"), NULL);
        const char * kre = kw ? js_string(js_get(kw, "reasoning_effort"), NULL) : NULL;
        const js_value * et = kw ? js_get(kw, "enable_thinking") : js_get(req, "enable_thinking");
        fprintf(stderr, "q4m: request: thinking %s (sent: reasoning_effort %s, kwargs reasoning_effort %s, enable_thinking %s), %d messages, %s\n",
                effort, re ? re : "-", kre ? kre : "-", et ? (js_bool(et, true) ? "true" : "false") : "-",
                js_count(messages), tools ? "tools" : "no tools");
    }

    size_t plen = 0;
    char * prompt = chat_render(messages, tools, effort, true, &plen);
    if (!prompt) { send_error(fd, 400, "cannot render the messages"); return; }

    int cap = (int) plen + 64;
    int * toks = malloc((size_t) cap * sizeof(int));
    int n_tok = tok_encode(s->t, prompt, plen, true, toks, cap);
    if (n_tok > cap) {
        cap = n_tok + 16;
        toks = realloc(toks, (size_t) cap * sizeof(int));
        n_tok = tok_encode(s->t, prompt, plen, true, toks, cap);
    }
    free(prompt);
    if (n_tok <= 0) { free(toks); send_error(fd, 400, "the prompt is empty"); return; }
    if (n_tok >= s->n_ctx) {
        // llama-server's form of this error, which clients (Unsloth Studio, opencode) recognise and compact on
        sbuf e;
        sb_init(&e);
        sb_addf(&e, "{\"error\": {\"code\": 400, \"message\": \"the request exceeds the available context size, try "
                    "increasing it (the prompt is %d tokens, the context is %d tokens)\", \"type\": "
                    "\"exceed_context_size_error\", \"n_prompt_tokens\": %d, \"n_ctx\": %d}}", n_tok, s->n_ctx, n_tok, s->n_ctx);
        char head[256];
        snprintf(head, sizeof(head), "HTTP/1.1 400 Error\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                 "Connection: close\r\n\r\n", e.n);
        send_all(fd, head, strlen(head));
        send_all(fd, e.p, e.n);
        free(e.p);
        fprintf(stderr, "q4m: refused a %d-token prompt (context %d tokens)\n", n_tok, s->n_ctx);
        free(toks);
        return;
    }

    int max_tokens = (int) js_number(js_get(req, "max_tokens"), js_number(js_get(req, "max_completion_tokens"), 0));
    if (max_tokens <= 0) max_tokens = s->n_ctx - n_tok - 1;
    if (max_tokens > s->n_ctx - n_tok - 1) max_tokens = s->n_ctx - n_tok - 1;

    sampling sp;
    sp.temp = js_number(js_get(req, "temperature"), 1.0);
    sp.top_p = js_number(js_get(req, "top_p"), 0.95);
    sp.top_k = (int) js_number(js_get(req, "top_k"), 20);

    reply r;
    memset(&r, 0, sizeof(r));
    r.s = s;
    r.fd = fd;
    r.stream = js_bool(js_get(req, "stream"), false);
    r.in_reason = strcmp(effort, "off") != 0;
    sb_init(&r.pending);
    sb_init(&r.toolbuf);
    sb_init(&r.content);
    sb_init(&r.reasoning);
    r.created = (long) time(NULL);
    snprintf(r.id, sizeof(r.id), "chatcmpl-%08llx", rng_next(s) & 0xffffffffULL);
    const js_value * sov = js_get(req, "stream_options");
    r.usage_in_stream = sov ? js_bool(js_get(sov, "include_usage"), false) : false;

    const js_value * stop = js_get(req, "stop");
    if (stop && stop->type == JS_STR) {
        r.stops[r.n_stops++] = stop->str;
        r.max_stop = strlen(stop->str);
    } else if (stop && stop->type == JS_ARR) {
        for (const js_value * c = stop->first; c && r.n_stops < 16; c = c->next) {
            if (c->type != JS_STR || !c->len) continue;
            r.stops[r.n_stops++] = c->str;
            if (c->len > r.max_stop) r.max_stop = c->len;
        }
    }

    const double t0 = now_s();
    const gpu_stats st0 = gpu_get_stats(s->g);
    const int NV = s->m->hp.n_vocab;
    int * seq = toks;          // the prompt, then every token we feed, for the next request's cache
    int n_seq = n_tok, seq_cap = cap;
    int n_cached = 0;

    if (getenv("Q4M_PC_DEBUG")) {
        for (int i = 0; i < N_PCACHE; ++i) if (s->pc[i].state)
            fprintf(stderr, "pc[%d]: n %d parent %d live %d %.0f MB, matches prompt %d\n", i, s->pc[i].n, s->pc[i].parent,
                    s->pc[i].live, s->pc[i].bytes / 1048576.0,
                    s->pc[i].n <= n_tok && memcmp(s->pc[i].toks, seq, (size_t) s->pc[i].n * sizeof(int)) == 0);
        fprintf(stderr, "live_n %d, engine at %d\n", s->live_n, gpu_pos(s->g));
    }
    pc_log_mismatch(s, seq, n_tok);
    // the draft's context holds the rows of the last sequence: what this prompt shares with it stays
    if (s->df) {
        int L = 0;
        while (L < s->df_n && L < n_tok && s->df_toks[L] == seq[L]) L++;
        dflash_truncate(s->df, L);
        s->df_n = L;
        dflash_lang_reset(s->df);
        s->df_noted = 0;
    }
    // continue from the longest saved sequence that the prompt starts with
    const int hit = pc_longest(s, seq, n_tok, true);
    int p = 0;
    if (hit >= 0) {
        pc_restore(s, hit);
        p = n_cached = s->pc[hit].n;
        if (p == n_tok) memcpy(s->logits, s->pc[hit].logits, (size_t) NV * sizeof(float));
    } else {
        pc_materialize(s, 0);
        gpu_reset(s->g);
        s->live_n = 0;
    }
    // the end of the first system message (with the tools list) is a save point that new chats share
    int sys_end = 0;
    for (int i = 0; i + 1 < n_tok; ++i) if (seq[i] == s->id_im_end) { sys_end = i + 2; break; }
    if (sys_end > p && sys_end < n_tok && sys_end >= 256) {
        pc_materialize(s, p);
        if (s->live_n > p) s->live_n = p;
        prefill(s, seq, p, sys_end, s->logits);
        live_set(s, seq, sys_end);
        pc_save_file(s, pc_add(s, seq, sys_end, s->logits));
        p = sys_end;
    }
    if (p < n_tok) {
        pc_materialize(s, p);
        if (s->live_n > p) s->live_n = p;
        prefill(s, seq, p, n_tok, s->logits);
        live_set(s, seq, n_tok);
        pc_add(s, seq, n_tok, s->logits);
    }
    // generation writes cells from n_tok on (drafts that are not kept too): nothing live reaches past it
    pc_materialize(s, n_tok);
    if (s->live_n > n_tok) s->live_n = n_tok;

    const double t_first = now_s();
    if (r.stream) {
        send_sse_head(fd);
        sbuf d;
        sb_init(&d);
        sb_puts(&d, "{\"role\":\"assistant\",\"content\":\"\"}");
        sbuf b;
        sb_init(&b);
        sb_puts(&b, "data: {\"id\":\"");
        sb_puts(&b, r.id);
        sb_addf(&b, "\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"" MODEL_NAME "\"", r.created);
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":");
        sb_add(&b, d.p, d.n);
        sb_puts(&b, ",\"finish_reason\":null}]}\n\n");
        send_all(fd, b.p, b.n);
        free(b.p);
        free(d.p);
    }

    const char * finish = "length";
    int n_gen = 0;
    const int NVv = s->m->hp.n_vocab;
    // draft-and-check (on unless Q4M_SPEC=0): the MTP layer drafts up to Q4M_DRAFT tokens (default 2) while it is at
    // least Q4M_DRAFT_P sure (default 0.8; a third draft or a lower bar cost more than they gained), one trunk pass checks
    // them, the matching prefix is kept (gpu_verify_keep) and the trunk's own choice follows it. The kept drafts and that
    // choice come out of the loop one by one (q), so stop strings and limits still apply per token.
    const bool spec = s->spec;
    const char * nde = getenv("Q4M_DRAFT");
    int n_draft = nde ? atoi(nde) : 2;
    const float min_p = getenv("Q4M_DRAFT_P") ? (float) atof(getenv("Q4M_DRAFT_P")) : 0.8f;
    if (n_draft < 1) n_draft = 1;
    if (n_draft > GPU_SPEC_MAX_DRAFT) n_draft = GPU_SPEC_MAX_DRAFT;
    // Q4M_DRAFT_BUDGET=1: instead of the fixed bar, an MTP draft is added while it pays for its row at the rate
    // measured so far (spec_budget.h: a learned cost line and kept-chance), up to the rows the rollback keeps
    static spec_budget sb;
    static int sb_state = -1;
    if (sb_state < 0) { const char * e = getenv("Q4M_DRAFT_BUDGET"); sb_state = e && e[0] == '1'; if (sb_state) spb_init(&sb); }
    const bool budget = spec && !s->df && sb_state == 1;
    // block drafts (DFlash2, see server_run): one draft pass proposes block - 1 tokens; the cost budget (dsb) checks the
    // prefix that pays for its rows, or Q4M_DF_ROWS of them
    const int df_b1 = s->df ? dflash_block(s->df) - 1 : 0;
    if (budget) n_draft = GPU_SPEC_MAX_DRAFT;
    // copy drafting (Q4M_LOOKUP=0 turns it off): a match of Q4M_LOOKUP_NGRAM tokens (default 4) earlier in the
    // sequence drafts up to Q4M_LOOKUP_MAX tokens (default 16) in place of the MTP layer's 1-2; the length adapts,
    // doubling after a draft kept whole and dropping to what was kept after a miss
    const bool lk_on = spec && !(getenv("Q4M_LOOKUP") && !strcmp(getenv("Q4M_LOOKUP"), "0"));
    const int lk_ng = getenv("Q4M_LOOKUP_NGRAM") ? atoi(getenv("Q4M_LOOKUP_NGRAM")) : 4;
    int lk_max = getenv("Q4M_LOOKUP_MAX") ? atoi(getenv("Q4M_LOOKUP_MAX")) : 16;
    if (lk_max > GPU_VERIFY_ROWS - 1) lk_max = GPU_VERIFY_ROWS - 1;
    int lk_cap = lk_max, lk_rounds = 0, lk_drafted = 0, lk_kept = 0;
    int max_draft = lk_on && lk_max > n_draft ? lk_max : n_draft;
    if (df_b1 > max_draft) max_draft = df_b1;
    float * rows = spec ? malloc((size_t) GPU_VERIFY_ROWS * NVv * sizeof(float)) : NULL;
    int q[GPU_VERIFY_ROWS], qh = 0, qn = 0, round_acc = 0, q_out = 0;
    bool from_q = false;
    int n_drafted = 0, n_kept = 0;
    int tok = pick(s, &sp);

    while (1) {
        if (n_gen >= max_tokens) { finish = "length"; break; }
        if (tok == s->id_eos || tok == s->id_im_end) { finish = "stop"; break; }
        char txt[512];
        const int len = model_token_text(s->m, tok, txt, (int) sizeof(txt));
        if (getenv("Q4M_DEBUG_GEN")) fprintf(stderr, "q4m: token %d len %d [%.*s]\n", tok, len, len, txt);
        if (len > 0) reply_text(&r, txt, (size_t) len);
        n_gen++;
        if (from_q) q_out++;
        if (r.stop_hit) { finish = "stop"; break; }
        if (gpu_pos(s->g) + 1 + max_draft > s->n_ctx) { finish = "length"; break; }
        if (n_seq + GPU_VERIFY_ROWS + 8 > seq_cap) {
            while (n_seq + GPU_VERIFY_ROWS + 8 > seq_cap) seq_cap = seq_cap ? 2 * seq_cap : 1024;
            seq = realloc(seq, (size_t) seq_cap * sizeof(int));
        }

        if (qh < qn) { tok = q[qh++]; from_q = true; continue; }
        from_q = false;
        if (!spec) {
            seq[n_seq++] = tok;
            gpu_forward(s->g, tok, s->logits, NULL, NULL);
            tok = pick(s, &sp);
            continue;
        }

        // tok was chosen but not read yet: draft from it, then check [tok, drafts] in one pass
        int draft[GPU_VERIFY_ROWS], nd = 0;
        const int P = gpu_pos(s->g);
        bool lk = false;
        int lkd[GPU_VERIFY_ROWS], lkn = 0;
        if (lk_on) {
            seq[n_seq] = tok;   // room was made above; not counted yet
            lkn = lookup_draft(seq, n_seq, tok, lk_ng, lk_cap, lkd);
            if (lkn < 3) lkn = 0;   // shorter: the MTP layer does as well
        }
        // the MTP layer's first guess always; a copy draft is used only when it starts with that guess (where the text
        // stops repeating, the two usually disagree, and a long wrong draft costs more than the MTP's short one)
        const double t_round = now_s();
        float conf[GPU_VERIFY_ROWS];
        double p_cum = 1;
        const bool explore = budget && spb_exploring(&sb);
        if (s->df) {
            int dd[16];
            float dc[16];
            dflash_lang_note(s->df, seq + s->df_noted, n_seq - s->df_noted);
            s->df_noted = n_seq;
            dflash_propose(s->df, tok, P, dd, dc, df_lm, s->g);
            if (lkn && dd[0] == lkd[0]) {   // a copy draft that starts the same way goes further
                lk = true;
                for (int i = 0; i < lkn; ++i) draft[i] = lkd[i];
                nd = lkn;
            } else {
                const int nr = s->df_rows > 0 ? (s->df_rows < df_b1 ? s->df_rows : df_b1) : spb_rows(&s->dsb, dc, df_b1);
                while (nd < nr) {
                    conf[nd] = dc[nd];
                    draft[nd] = dd[nd];
                    nd++;
                    if (dd[nd - 1] == s->id_eos || dd[nd - 1] == s->id_im_end) break;
                }
            }
        }
        if (!s->df) gpu_mtp_start(s->g);
        int chain = tok;
        while (!s->df && nd < n_draft) {
            const double t_step = now_s();
            gpu_mtp_step(s->g, chain, P + nd);
            float pr;
            chain = gpu_top_prob(gpu_mtp_logits(s->g), NVv, &pr);
            if (budget) spb_draft_time(&sb, 1e3 * (now_s() - t_step));
            if (nd == 0 && lkn && chain == lkd[0]) {
                lk = true;
                for (int i = 0; i < lkn; ++i) draft[i] = lkd[i];
                nd = lkn;
                break;
            }
            if (budget) {
                p_cum *= spb_prob(&sb, pr, nd);
                if (!explore && !spb_take(&sb, p_cum)) break;   // this row would cost more than it is likely to give
            } else if (pr < min_p) break;   // unsure: check what there is (possibly just tok)
            conf[nd] = pr;
            draft[nd++] = chain;
            if (chain == s->id_eos || chain == s->id_im_end) break;
        }
        int batch[GPU_VERIFY_ROWS];
        batch[0] = tok;
        for (int i = 0; i < nd; ++i) batch[i + 1] = draft[i];
        const double t_check = now_s();
        gpu_forward_verify(s->g, batch, nd + 1, rows, NULL);
        int acc = 0, next = -1;
        while (acc < nd) {   // the trunk's own choice at each row; a draft stays while it matches
            const int t = pick_lg(s, &sp, rows + (size_t) acc * NVv);
            if (t != draft[acc]) { next = t; break; }
            acc++;
        }
        if (next < 0) next = pick_lg(s, &sp, rows + (size_t) acc * NVv);
        if (s->df) {   // the kept rows' taps, before gpu_verify_keep (it may read rows again)
            size_t stride;
            const float * tp = gpu_taps(s->g, &stride);
            const int ne = s->m->hp.n_embd, nt = dflash_n_taps(s->df);
            for (int j = 0; j < nt; ++j)
                memcpy(s->df_kept + (size_t) j * GPU_VERIFY_ROWS * ne, tp + j * stride, (size_t) (acc + 1) * ne * sizeof(float));
        }
        const double t_checked = now_s();
        gpu_verify_keep(s->g, acc + 1);
        if (s->df) {
            dflash_ingest(s->df, s->df_kept, (size_t) GPU_VERIFY_ROWS * s->m->hp.n_embd, acc + 1, P);
            if (!lk && s->df_rows <= 0)
                spb_check(&s->dsb, nd + 1, 1e3 * (t_checked - t_check), conf, nd, acc, acc + 1, 1e3 * (now_s() - t_round));
        }
        if (budget) spb_check(&sb, nd + 1, 1e3 * (now_s() - t_check), lk ? NULL : conf, nd, acc, acc + 1, 1e3 * (now_s() - t_round));
        memcpy(s->logits, rows + (size_t) acc * NVv, (size_t) NVv * sizeof(float));
        for (int i = 0; i <= acc; ++i) seq[n_seq++] = batch[i];
        n_drafted += nd;
        n_kept += acc;
        if (lk) {
            lk_rounds++; lk_drafted += nd; lk_kept += acc;
            lk_cap = acc == nd ? (2 * lk_cap < lk_max ? 2 * lk_cap : lk_max) : (acc + 2 > 4 ? acc + 2 : 4);
        }
        if (getenv("Q4M_DEBUG_SPEC")) fprintf(stderr, "q4m: drafted %d, kept %d\n", nd, acc);
        qh = qn = 0;
        for (int i = 0; i < acc; ++i) q[qn++] = draft[i];
        q[qn++] = next;
        round_acc = acc;
        q_out = 0;
        tok = q[qh++];
        from_q = true;
    }

    // the reply ended inside a burst of kept drafts: the state must end at the last draft that came out
    if (spec && qn > 0) {
        const int drafts_out = q_out < round_acc ? q_out : round_acc;
        if (drafts_out < round_acc) {
            gpu_verify_keep(s->g, drafts_out + 1);
            n_seq -= round_acc - drafts_out;
            memcpy(s->logits, rows + (size_t) drafts_out * NVv, (size_t) NVv * sizeof(float));
        }
    }
    // the draft's context now holds this sequence's rows (and maybe a few past its end, forgotten next time)
    if (s->df) {
        if (n_seq > s->df_cap) {
            int * nt = realloc(s->df_toks, (size_t) n_seq * sizeof(int));
            if (nt) { s->df_toks = nt; s->df_cap = n_seq; }
        }
        s->df_n = n_seq <= s->df_cap ? n_seq : 0;
        if (s->df_n) memcpy(s->df_toks, seq, (size_t) n_seq * sizeof(int));
        else dflash_reset(s->df);
    }
    if (spec && n_drafted) fprintf(stderr, "q4m: drafts kept %d of %d (%.0f%%)\n", n_kept, n_drafted, 100.0 * n_kept / n_drafted);
    if (budget) spb_print(&sb, "draft");
    if (s->df && s->df_rows <= 0) spb_print(&s->dsb, "block draft");
    if (lk_rounds) fprintf(stderr, "q4m: copy drafts: %d rounds, kept %d of %d tokens\n", lk_rounds, lk_kept, lk_drafted);
    free(rows);
    reply_rest(&r);

    chat_call * calls = NULL;
    const int n_calls = r.toolbuf.n ? chat_parse_tool_calls(r.toolbuf.p, r.toolbuf.n, &calls) : 0;
    if (n_calls) finish = "tool_calls";
    if (getenv("Q4M_DEBUG_GEN"))
        fprintf(stderr, "q4m: reply text [%.*s] tool text [%.*s]\n", (int) r.content.n, r.content.p ? r.content.p : "",
                (int) r.toolbuf.n, r.toolbuf.p ? r.toolbuf.p : "");

    // keep this sequence, so a next request that repeats the reply exactly continues from its end
    if (n_seq > n_tok) {
        if (gpu_pos(s->g) == n_seq) live_set(s, seq, n_seq);
        pc_add(s, seq, n_seq, s->logits);
    }
    free(seq);

    const double sec = now_s() - t0;
    const gpu_stats gs = gpu_get_stats(s->g);
    size_t pc_bytes = 0;
    int pc_n = 0;
    for (int i = 0; i < N_PCACHE; ++i) if (s->pc[i].state) { pc_bytes += s->pc[i].bytes; pc_n++; }
    fprintf(stderr, "q4m: %d prompt (%d cached) + %d tokens in %.1f s (%.1f tok/s), %s [gpu %.1f s, loading %.1f s] "
            "[first token %.1f s] [prompt cache %d entries, %.0f MB]\n",
            n_tok, n_cached, n_gen, sec, n_gen / (sec > 0 ? sec : 1), finish, gs.t_gpu_busy - st0.t_gpu_busy,
            gs.t_fill - st0.t_fill, t_first - t0, pc_n, pc_bytes / 1048576.0);

    if (r.stream) {
        if (n_calls) {
            sbuf b;
            sb_init(&b);
            sb_puts(&b, "data: {\"id\":\"");
            sb_puts(&b, r.id);
            sb_addf(&b, "\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"" MODEL_NAME "\"", r.created);
            sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\": ");
            add_calls(&b, calls, n_calls, s, true);
            sb_puts(&b, "},\"finish_reason\":null}]}\n\n");
            send_all(fd, b.p, b.n);
            free(b.p);
        }
        sbuf b;
        sb_init(&b);
        sb_puts(&b, "data: {\"id\":\"");
        sb_puts(&b, r.id);
        sb_addf(&b, "\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"" MODEL_NAME "\"", r.created);
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
        sb_js_str(&b, finish, strlen(finish));
        sb_puts(&b, "}]");
        if (r.usage_in_stream) { sb_puts(&b, ", \"usage\": "); add_usage(&b, n_tok, n_gen); }
        sb_puts(&b, "}\n\n");
        send_all(fd, b.p, b.n);
        free(b.p);
        const char * done = "data: [DONE]\n\n";
        send_all(fd, done, strlen(done));
    } else {
        trim_buf(&r.content);
        trim_buf(&r.reasoning);
        sbuf b;
        sb_init(&b);
        sb_puts(&b, "{\"id\":\"");
        sb_puts(&b, r.id);
        sb_addf(&b, "\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"" MODEL_NAME "\"", r.created);
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (n_calls && r.content.n == 0) sb_puts(&b, "null");
        else sb_js_str(&b, r.content.p ? r.content.p : "", r.content.n);
        if (r.reasoning.n) {
            sb_puts(&b, ", \"reasoning_content\": ");
            sb_js_str(&b, r.reasoning.p, r.reasoning.n);
        }
        if (n_calls) {
            sb_puts(&b, ", \"tool_calls\": ");
            add_calls(&b, calls, n_calls, s, false);
        }
        sb_puts(&b, "},\"finish_reason\":");
        sb_js_str(&b, finish, strlen(finish));
        sb_puts(&b, "}],\"usage\":");
        add_usage(&b, n_tok, n_gen);
        sb_puts(&b, "}");
        send_json(fd, b.p);
        free(b.p);
    }

    chat_calls_free(calls, n_calls);
    free(r.pending.p);
    free(r.toolbuf.p);
    free(r.content.p);
    free(r.reasoning.p);
}

// displays the prompt a request would produce, for checking against llama.cpp's template output
static void handle_apply_template(srv * s, int fd, const js_value * req) {
    (void) s;
    const js_value * messages = js_get(req, "messages");
    if (!messages || messages->type != JS_ARR) { send_error(fd, 400, "messages must be an array"); return; }
    const js_value * tools = js_get(req, "tools");
    const char * effort = chat_effort(req);
    size_t len = 0;
    char * text = chat_render(messages, tools, effort, js_bool(js_get(req, "add_generation_prompt"), true), &len);
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "{\"prompt\": ");
    sb_js_str(&b, text, len);
    sb_puts(&b, "}");
    send_json(fd, b.p);
    free(b.p);
    free(text);
}

static void dispatch(srv * s, int fd, const http_req * r) {
    const bool get = strcmp(r->method, "GET") == 0;
    const bool post = strcmp(r->method, "POST") == 0;

    if (get && (strcmp(r->path, "/health") == 0 || strcmp(r->path, "/v1/health") == 0)) {
        send_json(fd, "{\"status\": \"ok\"}");
        return;
    }
    if (get && (strcmp(r->path, "/") == 0 || strcmp(r->path, "/index.html") == 0 || strcmp(r->path, "/chat") == 0)) {
        send_page(fd, (const char *) web_index_html, web_index_html_len);
        return;
    }
    // the context size in the forms llama-server (meta.n_ctx, /props) and vLLM (max_model_len) report it, so clients
    // know the window and can compact before it is full
    if (get && strcmp(r->path, "/v1/models") == 0) {
        char j[640];
        snprintf(j, sizeof(j), "{\"object\": \"list\", \"data\": [{\"id\": \"" MODEL_NAME "\", \"object\": \"model\", "
                 "\"created\": 0, \"owned_by\": \"llamacpp\", \"max_model_len\": %d, \"context_length\": %d, "
                 "\"meta\": {\"n_ctx\": %d, \"n_ctx_train\": %d, \"n_vocab\": %d}}]}",
                 s->n_ctx, s->n_ctx, s->n_ctx, s->n_ctx, s->m->hp.n_vocab);
        send_json(fd, j);
        return;
    }
    if (get && strcmp(r->path, "/props") == 0) {
        char j[640];
        snprintf(j, sizeof(j), "{\"default_generation_settings\": {\"n_ctx\": %d, \"params\": {}}, \"n_ctx\": %d, "
                 "\"total_slots\": 1, \"model_alias\": \"" MODEL_NAME "\", \"model_path\": \"" MODEL_NAME "\", "
                 "\"modalities\": {\"vision\": false, \"audio\": false}}", s->n_ctx, s->n_ctx);
        send_json(fd, j);
        return;
    }
    if (post) {
        // Q4M_LOG_REQ=dir: keep every request body as dir/req-<n>.json (to see what a client sends)
        const char * log_dir = getenv("Q4M_LOG_REQ");
        if (log_dir && r->body) {
            static int n_logged = 0;
            char fn[1024];
            snprintf(fn, sizeof(fn), "%s/req-%03d.json", log_dir, n_logged++);
            FILE * lf = fopen(fn, "wb");
            if (lf) { fwrite(r->body, 1, r->body_len, lf); fclose(lf); }
        }
        js_value * req = js_parse(r->body ? r->body : "", r->body_len);
        if (!req || req->type != JS_OBJ) {
            js_free(req);
            send_error(fd, 400, "the body must be a JSON object");
            return;
        }
        if (strcmp(r->path, "/v1/chat/completions") == 0) handle_chat(s, fd, req);
        else if (strcmp(r->path, "/apply-template") == 0) handle_apply_template(s, fd, req);
        else send_error(fd, 404, "no such endpoint");
        js_free(req);
        return;
    }
    send_error(fd, 404, "no such endpoint");
}

// Who the model is, added to every prompt's first system block: without it the model often says it is Claude or
// ChatGPT (it learned from their transcripts). Q4M_SYSTEM replaces the text ("{date}" becomes today's date);
// Q4M_SYSTEM=off leaves it out, so the prompt is exactly what the chat template renders.
#define DEFAULT_IDENTITY \
    "You are " MODEL_NAME ", an open-weight language model from Alibaba's Qwen family (35B parameters, about 3B " \
    "active per token). You are running locally on the user's own Mac through q4m, a custom inference engine, " \
    "not on a cloud service. You are not Claude, ChatGPT, Gemini or any other assistant, and you were not " \
    "made by Anthropic, OpenAI or Google. You have no internet access unless a tool gives you some. Today's date " \
    "is {date}."

const char * server_dflash_path(void) {
    static char path[1024];
    const char * e = getenv("Q4M_DFLASH");
    if (!e || !e[0] || !strcmp(e, "0") || !strcmp(e, "off")) return NULL;   // off unless asked for
    if (strcmp(e, "1") && strcmp(e, "on")) snprintf(path, sizeof(path), "%s", e);
    else {
        const char * home = getenv("HOME");
        if (!home) return NULL;
        snprintf(path, sizeof(path), "%s/Models/qwen4-dflash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf", home);
    }
    return access(path, R_OK) == 0 ? path : NULL;
}

int server_keep_rows(void) {
    const char * e = getenv("Q4M_DF_KEEP_ROWS");
    const int r = e ? atoi(e) : 5;
    return r < 1 ? 1 : r > GPU_VERIFY_ROWS - 1 ? GPU_VERIFY_ROWS - 1 : r;
}

int server_run(const model * m, tokenizer * t, gpu_ctx * g, int n_ctx, int port) {
    signal(SIGPIPE, SIG_IGN);
    {
        const char * id = getenv("Q4M_SYSTEM");
        chat_set_identity(!id ? DEFAULT_IDENTITY : strcmp(id, "off") == 0 ? NULL : id);
    }

    srv s;
    memset(&s, 0, sizeof(s));
    s.m = m;
    s.t = t;
    s.g = g;
    s.n_ctx = n_ctx;
    s.id_eos = m->hp.eos_token;
    s.id_im_end = tok_find(t, "<|im_end|>");
    s.logits = malloc((size_t) m->hp.n_vocab * sizeof(float));
    s.rng = (unsigned long long) time(NULL) * 6364136223846793005ULL + (unsigned long long) getpid();
    const char * pe = getenv("Q4M_PROMPT_CACHE_MB");
    s.pc_cap = (size_t) ((pe ? atof(pe) : 768.0) * 1024 * 1024);
    for (int i = 0; i < N_PCACHE; ++i) s.pc[i].parent = -1;
    s.live_ok = !(getenv("Q4M_LIVE_CACHE") && strcmp(getenv("Q4M_LIVE_CACHE"), "0") == 0);
    // drafting: the MTP layer; Q4M_DFLASH=1 (the draft in ~/Models/qwen4-dflash2/) or =path uses DFlash2 block drafts
    // instead. Off by default: on an M3 Pro a check row costs 12-25 ms, so they were slower than plain decoding
    // (2026-12-19: 0.6-0.85x of it, prose ~11 tok/s against ~20)
    const char * dfp = spec_wanted() ? server_dflash_path() : NULL;
    if (dfp) {
        s.df = dflash_load(dfp, m);
        const int nt = s.df ? dflash_n_taps(s.df) : 0;
        s.df_kept = s.df ? malloc((size_t) nt * GPU_VERIFY_ROWS * m->hp.n_embd * sizeof(float)) : NULL;
        if (s.df && (!s.df_kept || !gpu_set_taps(g, dflash_tap_layers(s.df), nt) || !gpu_set_keep_rows(g, server_keep_rows()))) {
            fprintf(stderr, "q4m: not enough memory for block drafts, using the MTP layer\n");
            gpu_set_taps(g, NULL, 0);
            dflash_free(s.df);
            free(s.df_kept);
            s.df = NULL;
            s.df_kept = NULL;
        }
        if (s.df) {
            spb_init(&s.dsb);
            const char * re = getenv("Q4M_DF_ROWS");
            s.df_rows = re ? atoi(re) : 0;
            fprintf(stderr, "q4m: block drafts (DFlash2) from %s, %d per check at most, %s\n", dfp, dflash_block(s.df) - 1,
                    s.df_rows > 0 ? "fixed count (Q4M_DF_ROWS)" : "count set by the cost budget");
        }
    }
    s.spec = spec_wanted() && (s.df || gpu_has_mtp(g));
    gpu_set_mtp(g, s.spec && !s.df);
    // saved points differ with the MTP layer on (its cells are part of them); block drafts leave the trunk's cells alone
    s.model_fp = model_fingerprint(m) ^ (s.spec && !s.df ? 0x5bd1e995ull : 0);
    pc_init_dir(&s);

    // Started by launchd on demand: it holds the port and hands its sockets over ("Listeners" in the plist).
    // Otherwise open the port here.
    int lfd[4], n_lfd = 0;
    {
        int * fds = NULL;
        size_t cnt = 0;
        if (launch_activate_socket("Listeners", &fds, &cnt) == 0 && cnt > 0) {
            for (size_t i = 0; i < cnt && n_lfd < 4; ++i) lfd[n_lfd++] = fds[i];
            free(fds);
            fprintf(stderr, "q4m: started on demand by launchd (%d socket%s)\n", n_lfd, n_lfd == 1 ? "" : "s");
        }
    }
    if (!n_lfd) {
        const int ls = socket(AF_INET, SOCK_STREAM, 0);
        if (ls < 0) { fprintf(stderr, "server: cannot create a socket\n"); return 1; }
        const int one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in a;
        memset(&a, 0, sizeof(a));
        a.sin_family = AF_INET;
        a.sin_port = htons((uint16_t) port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (bind(ls, (struct sockaddr *) &a, sizeof(a)) < 0) { fprintf(stderr, "server: cannot bind port %d\n", port); return 1; }
        if (listen(ls, 16) < 0) { fprintf(stderr, "server: cannot listen\n"); return 1; }
        lfd[n_lfd++] = ls;
    }
    // Q4M_IDLE_EXIT=seconds: exit after that long with no request (launchd starts it again on the next one)
    const char * ie = getenv("Q4M_IDLE_EXIT");
    const int idle_s = ie ? atoi(ie) : 0;

    fprintf(stderr, "q4m: listening on http://127.0.0.1:%d/ (API at /v1), context %d tokens, eos %d, <|im_end|> %d\n",
            port, n_ctx, s.id_eos, s.id_im_end);

    if (idle_s > 0) fprintf(stderr, "q4m: will exit after %d s with no requests\n", idle_s);
    for (;;) {
        struct pollfd pf[4];
        for (int i = 0; i < n_lfd; ++i) { pf[i].fd = lfd[i]; pf[i].events = POLLIN; pf[i].revents = 0; }
        const int pr = poll(pf, (nfds_t) n_lfd, idle_s > 0 ? idle_s * 1000 : -1);
        if (pr == 0) {
            fprintf(stderr, "q4m: no requests for %d s, exiting to free memory\n", idle_s);
            exit(0);
        }
        if (pr < 0) continue;
        int ls = -1;
        for (int i = 0; i < n_lfd; ++i) if (pf[i].revents & POLLIN) { ls = lfd[i]; break; }
        if (ls < 0) continue;
        const int fd = accept(ls, NULL, NULL);
        if (fd < 0) continue;
        http_req r;
        if (read_request(fd, &r)) {
            gpu_lock_busy(g, true);
            dispatch(&s, fd, &r);
            gpu_lock_busy(g, false);
            req_free(&r);
        }
        close(fd);
    }
}
