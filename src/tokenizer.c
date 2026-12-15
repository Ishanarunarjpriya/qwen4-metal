#include "tokenizer.h"
#include "unicode_flags.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- string -> int hash map (open addressing), keys point into the model's mapping or into owned storage

typedef struct {
    const uint8_t ** key;
    uint32_t *       klen;
    int32_t *        val;
    uint64_t         mask;
} strmap;

static uint64_t hash_bytes(const uint8_t * s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= s[i]; h *= 1099511628211ull; }
    return h;
}

static void map_init(strmap * m, size_t n) {
    uint64_t cap = 1;
    while (cap < 2 * n) cap <<= 1;
    m->key = calloc(cap, sizeof(*m->key));
    m->klen = calloc(cap, sizeof(*m->klen));
    m->val = malloc(cap * sizeof(*m->val));
    m->mask = cap - 1;
}

static void map_free(strmap * m) { free(m->key); free(m->klen); free(m->val); }

// keeps the first value for a key
static void map_put(strmap * m, const uint8_t * k, uint32_t n, int32_t v) {
    for (uint64_t i = hash_bytes(k, n) & m->mask;; i = (i + 1) & m->mask) {
        if (!m->key[i]) { m->key[i] = k; m->klen[i] = n; m->val[i] = v; return; }
        if (m->klen[i] == n && memcmp(m->key[i], k, n) == 0) return;
    }
}

static int32_t map_get(const strmap * m, const uint8_t * k, size_t n) {
    for (uint64_t i = hash_bytes(k, n) & m->mask;; i = (i + 1) & m->mask) {
        if (!m->key[i]) return -1;
        if (m->klen[i] == n && memcmp(m->key[i], k, n) == 0) return m->val[i];
    }
}

struct tokenizer {
    const model * m;
    int n_vocab;
    strmap vocab;          // byte-encoded token text -> id
    strmap ranks;          // "left right" -> merge rank
    int * special;         // control / user-defined / unknown tokens, longest first
    int n_special;
    uint16_t * flags;      // unicode category flags per code point
    char byte_enc[256][4]; // GPT-2 byte -> printable code point, as UTF-8
    uint8_t byte_enc_len[256];
};

// ---- unicode

static uint32_t utf8_encode(uint32_t cp, char * out) {
    if (cp < 0x80) { out[0] = (char) cp; return 1; }
    if (cp < 0x800) { out[0] = (char) (0xC0 | (cp >> 6)); out[1] = (char) (0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        out[0] = (char) (0xE0 | (cp >> 12)); out[1] = (char) (0x80 | ((cp >> 6) & 0x3F)); out[2] = (char) (0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char) (0xF0 | (cp >> 18)); out[1] = (char) (0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char) (0x80 | ((cp >> 6) & 0x3F)); out[3] = (char) (0x80 | (cp & 0x3F));
    return 4;
}

// as llama.cpp's unicode_cpts_from_utf8: an invalid sequence costs one byte and becomes U+FFFD
static size_t utf8_decode_all(const uint8_t * s, size_t n, uint32_t * out) {
    size_t o = 0, k = 0;
    while (o < n) {
        const uint8_t c = s[o];
        uint32_t cp = 0xFFFD;
        size_t len = 1;
        bool ok = false;
        if (!(c & 0x80)) { cp = c; ok = true; }
        else if (!(c & 0x40)) {}
        else if (!(c & 0x20)) {
            if (o + 1 < n && (s[o + 1] & 0xC0) == 0x80) {
                cp = ((uint32_t) (c & 0x1F) << 6) | (s[o + 1] & 0x3F);
                ok = cp >= 0x80; len = 2;
            }
        } else if (!(c & 0x10)) {
            if (o + 2 < n && (s[o + 1] & 0xC0) == 0x80 && (s[o + 2] & 0xC0) == 0x80) {
                cp = ((uint32_t) (c & 0x0F) << 12) | ((uint32_t) (s[o + 1] & 0x3F) << 6) | (s[o + 2] & 0x3F);
                ok = cp >= 0x800; len = 3;
            }
        } else if (!(c & 0x08)) {
            if (o + 3 < n && (s[o + 1] & 0xC0) == 0x80 && (s[o + 2] & 0xC0) == 0x80 && (s[o + 3] & 0xC0) == 0x80) {
                cp = ((uint32_t) (c & 0x07) << 18) | ((uint32_t) (s[o + 1] & 0x3F) << 12) | ((uint32_t) (s[o + 2] & 0x3F) << 6) | (s[o + 3] & 0x3F);
                ok = cp >= 0x10000 && cp <= 0x10FFFF; len = 4;
            }
        }
        if (!ok) { cp = 0xFFFD; len = 1; }
        out[k++] = cp;
        o += len;
    }
    return k;
}

static inline uint16_t cpflags(const tokenizer * t, uint32_t cp) {
    return cp < UNICODE_MAX_CP ? t->flags[cp] : UF_UNDEFINED;
}

// ---- tokenizer

tokenizer * tok_create(const model * m) {
    tokenizer * t = calloc(1, sizeof(*t));
    t->m = m;
    const gguf_kv * tk = gguf_find_kv(&m->file, "tokenizer.ggml.tokens");
    if (!tk) return NULL;
    t->n_vocab = (int) tk->arr_n;
    map_init(&t->vocab, t->n_vocab);
    for (int i = 0; i < t->n_vocab; ++i) map_put(&t->vocab, m->tok_str[i], m->tok_len[i], i);

    const gguf_kv * mk = gguf_find_kv(&m->file, "tokenizer.ggml.merges");
    if (!mk || mk->type != GV_ARR || mk->arr_type != GV_STR) { fprintf(stderr, "tokenizer: no merges\n"); return NULL; }
    map_init(&t->ranks, mk->arr_n);
    const uint8_t * p = mk->data;
    for (uint64_t i = 0; i < mk->arr_n; ++i) {
        uint64_t n;
        memcpy(&n, p, 8);
        map_put(&t->ranks, p + 8, (uint32_t) n, (int32_t) i);
        p += 8 + n;
    }

    // special tokens: control (3), user-defined (4), unknown (2), longest text first (stable on ties)
    const gguf_kv * tt = gguf_find_kv(&m->file, "tokenizer.ggml.token_type");
    t->special = malloc(t->n_vocab * sizeof(int));
    if (tt && tt->type == GV_ARR && tt->arr_type == GV_I32) {
        const int32_t * ty = (const int32_t *) tt->data;
        for (int i = 0; i < t->n_vocab; ++i) {
            int32_t v;
            memcpy(&v, ty + i, 4);
            if (v == 2 || v == 3 || v == 4) t->special[t->n_special++] = i;
        }
    }
    // insertion sort by length, descending; std::sort in llama.cpp is not stable, but equal-length specials
    // cannot both match at one position, so the order among them does not change the result
    for (int i = 1; i < t->n_special; ++i) {
        const int v = t->special[i];
        int j = i - 1;
        while (j >= 0 && m->tok_len[t->special[j]] < m->tok_len[v]) { t->special[j + 1] = t->special[j]; --j; }
        t->special[j + 1] = v;
    }

    t->flags = calloc(UNICODE_MAX_CP, sizeof(uint16_t));
    const int nr = (int) (sizeof(unicode_range_start) / sizeof(unicode_range_start[0]));
    for (int i = 0; i + 1 < nr; ++i) {
        for (uint32_t cp = unicode_range_start[i]; cp < unicode_range_start[i + 1]; ++cp) t->flags[cp] = unicode_range_flags[i];
    }
    for (size_t i = 0; i < sizeof(unicode_whitespace) / sizeof(unicode_whitespace[0]); ++i) t->flags[unicode_whitespace[i]] |= UF_WHITESPACE;

    // GPT-2 bytes_to_unicode
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        const bool keep = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        const uint32_t cp = keep ? (uint32_t) b : 256u + (uint32_t) n++;
        t->byte_enc_len[b] = (uint8_t) utf8_encode(cp, t->byte_enc[b]);
    }
    return t;
}

void tok_free(tokenizer * t) {
    if (!t) return;
    map_free(&t->vocab);
    map_free(&t->ranks);
    free(t->special);
    free(t->flags);
    free(t);
}

int tok_find(const tokenizer * t, const char * s) {
    return map_get(&t->vocab, (const uint8_t *) s, strlen(s));
}

typedef struct { int * out; int cap, n; } tok_out;

static void emit(tok_out * o, int id) {
    if (o->n < o->cap) o->out[o->n] = id;
    o->n++;
}

// ---- BPE on one byte-encoded word

typedef struct { int prev, next; uint32_t off, n; } sym;
typedef struct { int rank, left, right; uint32_t size; } bigram;

typedef struct { bigram * a; int n, cap; } heap;

static bool bg_less(const bigram * x, const bigram * y) {   // x pops before y
    return x->rank < y->rank || (x->rank == y->rank && x->left < y->left);
}

static void heap_push(heap * h, bigram b) {
    if (h->n == h->cap) { h->cap = h->cap ? 2 * h->cap : 64; h->a = realloc(h->a, h->cap * sizeof(bigram)); }
    int i = h->n++;
    while (i > 0) {
        const int p = (i - 1) / 2;
        if (!bg_less(&b, &h->a[p])) break;
        h->a[i] = h->a[p];
        i = p;
    }
    h->a[i] = b;
}

static bigram heap_pop(heap * h) {
    const bigram top = h->a[0], last = h->a[--h->n];
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= h->n) break;
        if (c + 1 < h->n && bg_less(&h->a[c + 1], &h->a[c])) c++;
        if (!bg_less(&h->a[c], &last)) break;
        h->a[i] = h->a[c];
        i = c;
    }
    if (h->n > 0) h->a[i] = last;
    return top;
}

typedef struct { sym * s; int n, cap; heap h; char * buf; size_t buf_cap; } bpe_work;

static void add_bigram(const tokenizer * t, bpe_work * w, const char * word, int left, int right) {
    if (left < 0 || right < 0) return;
    const sym * a = &w->s[left], * b = &w->s[right];
    const size_t need = a->n + 1 + b->n;
    if (need > w->buf_cap) { w->buf_cap = need * 2; w->buf = realloc(w->buf, w->buf_cap); }
    memcpy(w->buf, word + a->off, a->n);
    w->buf[a->n] = ' ';
    memcpy(w->buf + a->n + 1, word + b->off, b->n);
    const int rank = map_get(&t->ranks, (const uint8_t *) w->buf, need);
    if (rank < 0) return;
    heap_push(&w->h, (bigram) { rank, left, right, a->n + b->n });
}

static void bpe_word(const tokenizer * t, bpe_work * w, const char * word, size_t len, tok_out * o) {
    const int whole = map_get(&t->vocab, (const uint8_t *) word, len);   // the qwen4 vocabulary ignores merges
    if (whole >= 0) { emit(o, whole); return; }

    w->n = 0;
    w->h.n = 0;
    for (size_t off = 0; off < len;) {
        const uint8_t c = (uint8_t) word[off];
        size_t cl = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (cl > len - off) cl = len - off;
        if (w->n == w->cap) { w->cap = w->cap ? 2 * w->cap : 64; w->s = realloc(w->s, w->cap * sizeof(sym)); }
        w->s[w->n] = (sym) { w->n - 1, off + cl == len ? -1 : w->n + 1, (uint32_t) off, (uint32_t) cl };
        w->n++;
        off += cl;
    }
    for (int i = 1; i < w->n; ++i) add_bigram(t, w, word, i - 1, i);
    while (w->h.n > 0) {
        const bigram b = heap_pop(&w->h);
        sym * l = &w->s[b.left], * r = &w->s[b.right];
        if (l->n == 0 || r->n == 0 || l->n + r->n != b.size) continue;
        l->n += r->n;
        r->n = 0;
        l->next = r->next;
        if (r->next >= 0) w->s[r->next].prev = b.left;
        add_bigram(t, w, word, l->prev, b.left);
        add_bigram(t, w, word, b.left, l->next);
    }
    for (int i = 0; i < w->n; ++i) {
        const sym * s = &w->s[i];
        if (s->n == 0) continue;
        const int id = map_get(&t->vocab, (const uint8_t *) word + s->off, s->n);
        if (id >= 0) { emit(o, id); continue; }
        for (uint32_t j = 0; j < s->n; ++j) {   // single bytes of the encoded text, as llama.cpp
            const int bid = map_get(&t->vocab, (const uint8_t *) word + s->off + j, 1);
            if (bid >= 0) emit(o, bid);
        }
    }
}

// ---- pre-tokenizer: llama.cpp unicode_regex_split_custom_qwen35, then byte encoding of each word

static void encode_text(const tokenizer * t, const uint8_t * text, size_t len, tok_out * o, bpe_work * w) {
    if (len == 0) return;
    uint32_t * cp = malloc(len * sizeof(uint32_t));
    const size_t n = utf8_decode_all(text, len, cp);
    char * word = malloc(n * 8 + 8);

    #define CPT(i)  ((i) < n ? cp[i] : 0xFFFFFFFFu)
    #define FLG(i)  ((i) < n ? cpflags(t, cp[i]) : (uint16_t) 0)
    #define IS(f, m) (((f) & (m)) != 0)

    size_t prev = 0;
    #define ADD(end) do { if ((end) > prev) { size_t wl = 0;                                         \
        for (size_t q = prev; q < (end); ++q) { char u[4]; const uint32_t ul = utf8_encode(cp[q], u);  \
            for (uint32_t z = 0; z < ul; ++z) { const uint8_t by = (uint8_t) u[z];                     \
                memcpy(word + wl, t->byte_enc[by], t->byte_enc_len[by]); wl += t->byte_enc_len[by]; } } \
        bpe_word(t, w, word, wl, o); } prev = (end); } while (0)

    for (size_t pos = 0; pos < n;) {
        const uint32_t c = CPT(pos);
        const uint16_t f = FLG(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c == '\'' && pos + 1 < n) {
            uint32_t c1 = CPT(pos + 1);
            if (c1 >= 'A' && c1 <= 'Z') c1 += 32;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { ADD(pos + 2); pos += 2; continue; }
            if (pos + 2 < n) {
                uint32_t c2 = CPT(pos + 2);
                if (c2 >= 'A' && c2 <= 'Z') c2 += 32;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) { ADD(pos + 3); pos += 3; continue; }
            }
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(c == '\r' || c == '\n' || IS(f, UF_NUMBER))) {
            if (IS(f, UF_LETTER | UF_ACCENT) || IS(FLG(pos + 1), UF_LETTER | UF_ACCENT)) {
                pos++;
                while (IS(FLG(pos), UF_LETTER | UF_ACCENT)) pos++;
                ADD(pos);
                continue;
            }
        }
        // \p{N}
        if (IS(f, UF_NUMBER)) { pos++; ADD(pos); continue; }
        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        uint16_t f2 = c == ' ' ? FLG(pos + 1) : f;
        if (!IS(f2, UF_WHITESPACE | UF_LETTER | UF_ACCENT | UF_NUMBER) && f) {
            pos += c == ' ';
            while (!IS(f2, UF_WHITESPACE | UF_LETTER | UF_ACCENT | UF_NUMBER) && f2) { ++pos; f2 = FLG(pos); }
            uint32_t c2 = CPT(pos);
            while (c2 == '\r' || c2 == '\n') { ++pos; c2 = CPT(pos); }
            ADD(pos);
            continue;
        }
        size_t nws = 0, last_nl = 0;
        while (IS(FLG(pos + nws), UF_WHITESPACE)) {
            const uint32_t c2 = CPT(pos + nws);
            if (c2 == '\r' || c2 == '\n') last_nl = pos + nws + 1;
            nws++;
        }
        // \s*[\r\n]+
        if (last_nl > 0) { pos = last_nl; ADD(pos); continue; }
        // \s+(?!\S)
        if (nws > 1 && CPT(pos + nws) != 0xFFFFFFFFu) { pos += nws - 1; ADD(pos); continue; }
        // \s+
        if (nws > 0) { pos += nws; ADD(pos); continue; }
        // no match
        ++pos;
        ADD(pos);
    }
    #undef ADD
    #undef CPT
    #undef FLG
    #undef IS
    free(word);
    free(cp);
}

// special tokens cut the text into fragments, longest token first; then each text fragment is encoded
typedef struct { size_t off, len; int id; } frag;   // id >= 0: a special token

int tok_encode(const tokenizer * t, const char * text, size_t len, bool parse_special, int * out, int cap) {
    const model * m = t->m;
    tok_out o = { out, cap, 0 };
    int nf = 1, fcap = 64;
    frag * fr = malloc(fcap * sizeof(frag));
    fr[0] = (frag) { 0, len, -1 };

    const gguf_kv * tt = gguf_find_kv(&m->file, "tokenizer.ggml.token_type");
    const int32_t * ty = tt ? (const int32_t *) tt->data : NULL;
    for (int si = 0; si < t->n_special && len > 0; ++si) {
        const int id = t->special[si];
        int32_t type = 0;
        if (ty) memcpy(&type, ty + id, 4);
        if (!parse_special && (type == 3 || type == 2)) continue;   // user-defined tokens are always cut out
        const uint8_t * st = m->tok_str[id];
        const size_t sl = m->tok_len[id];
        if (sl == 0) continue;
        for (int i = 0; i < nf; ++i) {
            if (fr[i].id >= 0 || fr[i].len < sl) continue;
            const char * base = text + fr[i].off;
            const char * hit = memmem(base, fr[i].len, st, sl);
            if (!hit) continue;
            // split into [before][token][after]; the after part is searched again on the next turn of this loop
            const size_t before = (size_t) (hit - base), after = fr[i].len - before - sl;
            if (nf + 2 > fcap) { fcap *= 2; fr = realloc(fr, fcap * sizeof(frag)); }
            const frag orig = fr[i];
            frag parts[3];
            int np = 0;
            if (before) parts[np++] = (frag) { orig.off, before, -1 };
            parts[np++] = (frag) { orig.off + before, sl, id };
            if (after) parts[np++] = (frag) { orig.off + before + sl, after, -1 };
            memmove(fr + i + np, fr + i + 1, (nf - i - 1) * sizeof(frag));
            memcpy(fr + i, parts, np * sizeof(frag));
            nf += np - 1;
            i += (before ? 1 : 0);   // continue at the token; the loop's ++i moves to the after part
        }
    }

    bpe_work w = {0};
    for (int i = 0; i < nf; ++i) {
        if (fr[i].id >= 0) emit(&o, fr[i].id);
        else encode_text(t, (const uint8_t *) text + fr[i].off, fr[i].len, &o, &w);
    }
    free(w.s); free(w.h.a); free(w.buf);
    free(fr);
    return o.n;
}
