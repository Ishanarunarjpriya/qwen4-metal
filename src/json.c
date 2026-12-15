#include "json.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- string buffer

void sb_init(sbuf * b) { b->p = NULL; b->n = b->cap = 0; }

void sb_reset(sbuf * b) { b->n = 0; }

static void sb_need(sbuf * b, size_t extra) {
    if (b->n + extra + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + extra + 1) cap *= 2;
    b->p = realloc(b->p, cap);
    b->cap = cap;
}

void sb_add(sbuf * b, const char * s, size_t n) {
    sb_need(b, n);
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

void sb_puts(sbuf * b, const char * s) { sb_add(b, s, strlen(s)); }

void sb_addf(sbuf * b, const char * fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t) n < sizeof(tmp)) { sb_add(b, tmp, (size_t) n); return; }
    char * big = malloc((size_t) n + 1);
    if (!big) return;
    va_start(ap, fmt);
    vsnprintf(big, (size_t) n + 1, fmt, ap);
    va_end(ap);
    sb_add(b, big, (size_t) n);
    free(big);
}

char * sb_take(sbuf * b, size_t * len) {
    if (len) *len = b->n;
    char * p = b->p;
    if (!p) { p = malloc(1); if (p) p[0] = 0; }
    b->p = NULL;
    b->n = b->cap = 0;
    return p;
}

// ---- reader

typedef struct { const char * s; size_t n, i; } jparser;

static void skip_ws(jparser * p) {
    while (p->i < p->n) {
        const char c = p->s[p->i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->i++;
        else break;
    }
}

static js_value * jnew(js_type t) {
    js_value * v = calloc(1, sizeof(*v));
    if (v) v->type = t;
    return v;
}

void js_free(js_value * v) {
    while (v) {
        js_value * next = v->next;
        js_free(v->first);
        free(v->str);
        free(v->key);
        free(v);
        v = next;
    }
}

static int hex4(const char * s) {
    int v = 0;
    for (int i = 0; i < 4; ++i) {
        const char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    return v;
}

static void utf8_put(sbuf * b, unsigned cp) {
    char o[4];
    if (cp < 0x80) { o[0] = (char) cp; sb_add(b, o, 1); }
    else if (cp < 0x800) { o[0] = (char) (0xc0 | (cp >> 6)); o[1] = (char) (0x80 | (cp & 0x3f)); sb_add(b, o, 2); }
    else if (cp < 0x10000) {
        o[0] = (char) (0xe0 | (cp >> 12)); o[1] = (char) (0x80 | ((cp >> 6) & 0x3f)); o[2] = (char) (0x80 | (cp & 0x3f));
        sb_add(b, o, 3);
    } else {
        o[0] = (char) (0xf0 | (cp >> 18)); o[1] = (char) (0x80 | ((cp >> 12) & 0x3f));
        o[2] = (char) (0x80 | ((cp >> 6) & 0x3f)); o[3] = (char) (0x80 | (cp & 0x3f));
        sb_add(b, o, 4);
    }
}

// parses a quoted string; on success the bytes are in *out (malloc'ed) and the quote is consumed
static bool parse_string(jparser * p, char ** out, size_t * out_len) {
    if (p->i >= p->n || p->s[p->i] != '"') return false;
    p->i++;
    sbuf b;
    sb_init(&b);
    while (p->i < p->n) {
        const char c = p->s[p->i++];
        if (c == '"') {
            *out = sb_take(&b, out_len);
            return true;
        }
        if (c != '\\') { sb_add(&b, &c, 1); continue; }
        if (p->i >= p->n) break;
        const char e = p->s[p->i++];
        switch (e) {
            case '"': sb_add(&b, "\"", 1); break;
            case '\\': sb_add(&b, "\\", 1); break;
            case '/': sb_add(&b, "/", 1); break;
            case 'b': sb_add(&b, "\b", 1); break;
            case 'f': sb_add(&b, "\f", 1); break;
            case 'n': sb_add(&b, "\n", 1); break;
            case 'r': sb_add(&b, "\r", 1); break;
            case 't': sb_add(&b, "\t", 1); break;
            case 'u': {
                if (p->i + 4 > p->n) { free(b.p); return false; }
                int cp = hex4(p->s + p->i);
                if (cp < 0) { free(b.p); return false; }
                p->i += 4;
                if (cp >= 0xd800 && cp < 0xdc00 && p->i + 6 <= p->n && p->s[p->i] == '\\' && p->s[p->i + 1] == 'u') {
                    const int lo = hex4(p->s + p->i + 2);
                    if (lo >= 0xdc00 && lo < 0xe000) {
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                        p->i += 6;
                    }
                }
                utf8_put(&b, (unsigned) cp);
                break;
            }
            default: free(b.p); return false;
        }
    }
    free(b.p);
    return false;
}

static js_value * parse_value(jparser * p, int depth);

static js_value * parse_array(jparser * p, int depth) {
    js_value * arr = jnew(JS_ARR);
    js_value ** tail = &arr->first;
    p->i++;   // [
    skip_ws(p);
    if (p->i < p->n && p->s[p->i] == ']') { p->i++; return arr; }
    for (;;) {
        js_value * v = parse_value(p, depth + 1);
        if (!v) { js_free(arr); return NULL; }
        *tail = v;
        tail = &v->next;
        skip_ws(p);
        if (p->i >= p->n) { js_free(arr); return NULL; }
        if (p->s[p->i] == ',') { p->i++; skip_ws(p); continue; }
        if (p->s[p->i] == ']') { p->i++; return arr; }
        js_free(arr);
        return NULL;
    }
}

static js_value * parse_object(jparser * p, int depth) {
    js_value * obj = jnew(JS_OBJ);
    js_value ** tail = &obj->first;
    p->i++;   // {
    skip_ws(p);
    if (p->i < p->n && p->s[p->i] == '}') { p->i++; return obj; }
    for (;;) {
        char * key = NULL;
        size_t key_len = 0;
        if (!parse_string(p, &key, &key_len)) { js_free(obj); return NULL; }
        skip_ws(p);
        if (p->i >= p->n || p->s[p->i] != ':') { free(key); js_free(obj); return NULL; }
        p->i++;
        skip_ws(p);
        js_value * v = parse_value(p, depth + 1);
        if (!v) { free(key); js_free(obj); return NULL; }
        v->key = key;
        v->key_len = key_len;
        *tail = v;
        tail = &v->next;
        skip_ws(p);
        if (p->i >= p->n) { js_free(obj); return NULL; }
        if (p->s[p->i] == ',') { p->i++; skip_ws(p); continue; }
        if (p->s[p->i] == '}') { p->i++; return obj; }
        js_free(obj);
        return NULL;
    }
}

static js_value * parse_value(jparser * p, int depth) {
    if (depth > 128) return NULL;
    skip_ws(p);
    if (p->i >= p->n) return NULL;
    const char c = p->s[p->i];
    if (c == '{') return parse_object(p, depth);
    if (c == '[') return parse_array(p, depth);
    if (c == '"') {
        js_value * v = jnew(JS_STR);
        if (!parse_string(p, &v->str, &v->len)) { js_free(v); return NULL; }
        return v;
    }
    if (p->n - p->i >= 4 && memcmp(p->s + p->i, "true", 4) == 0) { js_value * v = jnew(JS_BOOL); v->b = true; p->i += 4; return v; }
    if (p->n - p->i >= 5 && memcmp(p->s + p->i, "false", 5) == 0) { js_value * v = jnew(JS_BOOL); p->i += 5; return v; }
    if (p->n - p->i >= 4 && memcmp(p->s + p->i, "null", 4) == 0) { p->i += 4; return jnew(JS_NULL); }
    if (c == '-' || (c >= '0' && c <= '9')) {
        const size_t start = p->i;
        bool real = false;
        while (p->i < p->n) {
            const char d = p->s[p->i];
            if (d == '.' || d == 'e' || d == 'E') real = true;
            if ((d >= '0' && d <= '9') || d == '-' || d == '+' || d == '.' || d == 'e' || d == 'E') p->i++;
            else break;
        }
        js_value * v = jnew(JS_NUM);
        v->len = p->i - start;
        char * text = malloc(v->len + 1);
        memcpy(text, p->s + start, v->len);
        text[v->len] = 0;
        v->is_int = !real;
        if (real) {
            v->f = strtod(text, NULL);
        } else {
            // integers wrap like int64, which is what llama.cpp's json parser does
            size_t k = 0;
            bool neg = v->len && text[0] == '-';
            if (neg) k = 1;
            uint64_t a = 0;
            for (; k < v->len; ++k) {
                if (text[k] < '0' || text[k] > '9') break;
                a = a * 10 + (uint64_t) (text[k] - '0');
            }
            v->i = neg ? (int64_t) (0 - a) : (int64_t) a;
        }
        free(text);
        return v;
    }
    return NULL;
}

js_value * js_parse(const char * text, size_t len) {
    jparser p = { text, len, 0 };
    js_value * v = parse_value(&p, 0);
    return v;
}

const js_value * js_get(const js_value * v, const char * key) {
    if (!v || v->type != JS_OBJ) return NULL;
    const size_t n = strlen(key);
    for (const js_value * c = v->first; c; c = c->next) {
        if (c->key_len == n && memcmp(c->key, key, n) == 0) return c;
    }
    return NULL;
}

const js_value * js_at(const js_value * v, int i) {
    if (!v || (v->type != JS_ARR && v->type != JS_OBJ)) return NULL;
    const js_value * c = v->first;
    while (c && i-- > 0) c = c->next;
    return c;
}

int js_count(const js_value * v) {
    if (!v || (v->type != JS_ARR && v->type != JS_OBJ)) return 0;
    int n = 0;
    for (const js_value * c = v->first; c; c = c->next) n++;
    return n;
}

const char * js_string(const js_value * v, const char * def) {
    return v && v->type == JS_STR ? v->str : def;
}

double js_number(const js_value * v, double def) {
    if (!v) return def;
    if (v->type == JS_NUM) return v->is_int ? (double) v->i : v->f;
    if (v->type == JS_BOOL) return v->b ? 1.0 : 0.0;
    return def;
}

bool js_bool(const js_value * v, bool def) {
    if (!v) return def;
    if (v->type == JS_BOOL) return v->b;
    if (v->type == JS_NUM) return v->is_int ? v->i != 0 : v->f != 0.0;
    return def;
}

// ---- writer

void sb_js_str(sbuf * b, const char * s, size_t n) {
    sb_add(b, "\"", 1);
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = (unsigned char) s[i];
        switch (c) {
            case '"': sb_add(b, "\\\"", 2); break;
            case '\\': sb_add(b, "\\\\", 2); break;
            case '\n': sb_add(b, "\\n", 2); break;
            case '\t': sb_add(b, "\\t", 2); break;
            case '\r': sb_add(b, "\\r", 2); break;
            case '\b': sb_add(b, "\\b", 2); break;
            case '\f': sb_add(b, "\\f", 2); break;
            default:
                if (c < 0x20) sb_addf(b, "\\u%04x", c);
                else sb_add(b, (const char *) &s[i], 1);
        }
    }
    sb_add(b, "\"", 1);
}

// a real in the form Python's repr gives it: the shortest text that reads back to the same double,
// plain for 1e-4 <= |x| < 1e16 and with an exponent outside that
static void format_real(double v, char * out, size_t cap) {
    if (isnan(v)) { snprintf(out, cap, "NaN"); return; }
    if (isinf(v)) { snprintf(out, cap, v < 0 ? "-Infinity" : "Infinity"); return; }
    if (v == 0.0) { snprintf(out, cap, signbit(v) ? "-0.0" : "0.0"); return; }

    char sci[64];
    for (int p = 1; p <= 17; ++p) {
        snprintf(sci, sizeof(sci), "%.*e", p - 1, v);
        if (strtod(sci, NULL) == v) break;
    }
    const char * s = sci;
    const bool neg = *s == '-';
    if (neg) s++;
    char digs[32];
    int nd = 0;
    const char * q = s;
    for (; *q && *q != 'e'; ++q) if (*q >= '0' && *q <= '9') digs[nd++] = *q;
    while (nd > 1 && digs[nd - 1] == '0') nd--;
    const int exp10 = *q == 'e' ? atoi(q + 1) : 0;   // value = 0.digs * 10^(exp10+1)
    sbuf t;
    sb_init(&t);
    if (neg) sb_add(&t, "-", 1);
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= nd - 1) {
            sb_add(&t, digs, (size_t) nd);
            for (int i = nd - 1; i < exp10; ++i) sb_add(&t, "0", 1);
            sb_puts(&t, ".0");
        } else if (exp10 >= 0) {
            sb_add(&t, digs, (size_t) exp10 + 1);
            sb_add(&t, ".", 1);
            sb_add(&t, digs + exp10 + 1, (size_t) (nd - exp10 - 1));
        } else {
            sb_puts(&t, "0.");
            for (int i = 0; i < -exp10 - 1; ++i) sb_add(&t, "0", 1);
            sb_add(&t, digs, (size_t) nd);
        }
    } else {
        sb_add(&t, digs, 1);
        if (nd > 1) { sb_add(&t, ".", 1); sb_add(&t, digs + 1, (size_t) (nd - 1)); }
        sb_addf(&t, "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
    }
    snprintf(out, cap, "%s", t.p);
    free(t.p);
}

static void dump_value(const js_value * v, sbuf * b) {
    switch (v->type) {
        case JS_NULL: sb_puts(b, "null"); break;
        case JS_BOOL: sb_puts(b, v->b ? "true" : "false"); break;
        case JS_NUM:
            if (v->is_int) sb_addf(b, "%lld", (long long) v->i);
            else { char t[64]; format_real(v->f, t, sizeof(t)); sb_puts(b, t); }
            break;
        case JS_STR: sb_js_str(b, v->str, v->len); break;
        case JS_ARR: {
            sb_add(b, "[", 1);
            for (const js_value * c = v->first; c; c = c->next) {
                dump_value(c, b);
                if (c->next) sb_puts(b, ", ");
            }
            sb_add(b, "]", 1);
            break;
        }
        case JS_OBJ: {
            sb_add(b, "{", 1);
            for (const js_value * c = v->first; c; c = c->next) {
                sb_js_str(b, c->key ? c->key : "", c->key_len);
                sb_puts(b, ": ");
                dump_value(c, b);
                if (c->next) sb_puts(b, ", ");
            }
            sb_add(b, "}", 1);
            break;
        }
    }
}

char * js_dump(const js_value * v, size_t * len) {
    sbuf b;
    sb_init(&b);
    dump_value(v, &b);
    return sb_take(&b, len);
}
