#include "gguf.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const char * name; int64_t blck; uint64_t size; } gtype_info;

static const gtype_info GTYPES[GT_COUNT] = {
    [GT_F32] = {"f32", 1, 4},          [GT_F16] = {"f16", 1, 2},          [GT_BF16] = {"bf16", 1, 2},
    [GT_Q4_0] = {"q4_0", 32, 18},      [GT_Q4_1] = {"q4_1", 32, 20},      [GT_Q5_0] = {"q5_0", 32, 22},
    [GT_Q5_1] = {"q5_1", 32, 24},      [GT_Q8_0] = {"q8_0", 32, 34},      [GT_Q8_1] = {"q8_1", 32, 36},
    [GT_Q2_K] = {"q2_K", 256, 84},     [GT_Q3_K] = {"q3_K", 256, 110},    [GT_Q4_K] = {"q4_K", 256, 144},
    [GT_Q5_K] = {"q5_K", 256, 176},    [GT_Q6_K] = {"q6_K", 256, 210},    [GT_Q8_K] = {"q8_K", 256, 292},
    [GT_IQ2_XXS] = {"iq2_xxs", 256, 66}, [GT_IQ2_XS] = {"iq2_xs", 256, 74}, [GT_IQ3_XXS] = {"iq3_xxs", 256, 98},
    [GT_IQ1_S] = {"iq1_s", 256, 50},   [GT_IQ4_NL] = {"iq4_nl", 32, 18},  [GT_IQ3_S] = {"iq3_s", 256, 110},
    [GT_IQ2_S] = {"iq2_s", 256, 82},   [GT_IQ4_XS] = {"iq4_xs", 256, 136}, [GT_IQ1_M] = {"iq1_m", 256, 56},
    [GT_I8] = {"i8", 1, 1},            [GT_I16] = {"i16", 1, 2},          [GT_I32] = {"i32", 1, 4},
    [GT_I64] = {"i64", 1, 8},          [GT_F64] = {"f64", 1, 8},          [GT_TQ1_0] = {"tq1_0", 256, 54},
    [GT_TQ2_0] = {"tq2_0", 256, 66},   [GT_MXFP4] = {"mxfp4", 32, 17},    [GT_NVFP4] = {"nvfp4", 64, 36},
    [GT_Q1_0] = {"q1_0", 128, 18},     [GT_Q2_0] = {"q2_0", 64, 18},      [GT_F8_E4M3] = {"f8_e4m3", 1, 1},
};

const char * gtype_name(uint32_t t) {
    return t < GT_COUNT && GTYPES[t].name ? GTYPES[t].name : "?";
}

int64_t gtype_block(uint32_t t) {
    return t < GT_COUNT ? GTYPES[t].blck : 0;
}

uint64_t gtype_row_bytes(uint32_t t, int64_t n) {
    if (t >= GT_COUNT || GTYPES[t].blck == 0) {
        return 0;
    }
    return (uint64_t) (n / GTYPES[t].blck) * GTYPES[t].size;
}

// bounds-checked cursor over one mapping
typedef struct { const uint8_t * p; const uint8_t * end; bool ok; } cursor;

static const uint8_t * take(cursor * c, size_t n) {
    if (!c->ok || (size_t) (c->end - c->p) < n) {
        c->ok = false;
        return NULL;
    }
    const uint8_t * r = c->p;
    c->p += n;
    return r;
}

static uint32_t rd_u32(cursor * c) { uint32_t v = 0; const uint8_t * p = take(c, 4); if (p) memcpy(&v, p, 4); return v; }
static uint64_t rd_u64(cursor * c) { uint64_t v = 0; const uint8_t * p = take(c, 8); if (p) memcpy(&v, p, 8); return v; }

static size_t vtype_size(uint32_t t) {
    switch (t) {
        case GV_U8: case GV_I8: case GV_BOOL: return 1;
        case GV_U16: case GV_I16: return 2;
        case GV_U32: case GV_I32: case GV_F32: return 4;
        case GV_U64: case GV_I64: case GV_F64: return 8;
        default: return 0;
    }
}

static void skip_value(cursor * c, uint32_t t) {
    if (t == GV_STR) {
        uint64_t n = rd_u64(c);
        take(c, n);
        return;
    }
    size_t s = vtype_size(t);
    if (s == 0) {
        c->ok = false;
        return;
    }
    take(c, s);
}

static bool map_file(gguf_shard * s, const char * path) {
    snprintf(s->path, sizeof(s->path), "%s", path);
    s->fd = open(path, O_RDONLY);
    if (s->fd < 0) {
        fprintf(stderr, "gguf: cannot open %s\n", path);
        return false;
    }
    struct stat st;
    if (fstat(s->fd, &st) != 0) {
        close(s->fd);
        return false;
    }
    s->size = (size_t) st.st_size;
    s->base = mmap(NULL, s->size, PROT_READ, MAP_SHARED, s->fd, 0);
    if (s->base == MAP_FAILED) {
        fprintf(stderr, "gguf: mmap failed for %s\n", path);
        close(s->fd);
        return false;
    }
    return true;
}

// parses one shard; kv is kept only for shard 0
static bool parse_shard(gguf_model * m, int si) {
    gguf_shard * s = &m->shards[si];
    cursor c = { s->base, s->base + s->size, true };

    const uint8_t * magic = take(&c, 4);
    if (!magic || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "gguf: %s is not a GGUF file\n", s->path);
        return false;
    }
    uint32_t version = rd_u32(&c);
    if (version < 2) {
        fprintf(stderr, "gguf: version %u is too old\n", version);
        return false;
    }
    uint64_t n_tensors = rd_u64(&c);
    uint64_t n_kv      = rd_u64(&c);

    gguf_kv * kv = calloc(n_kv ? n_kv : 1, sizeof(gguf_kv));
    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv && c.ok; ++i) {
        gguf_kv * e = &kv[i];
        e->name_len = rd_u64(&c);
        e->name = (const char *) take(&c, e->name_len);
        e->type = rd_u32(&c);
        if (e->type == GV_ARR) {
            e->arr_type = rd_u32(&c);
            e->arr_n    = rd_u64(&c);
            e->data     = c.p;
            for (uint64_t j = 0; j < e->arr_n && c.ok; ++j) {
                skip_value(&c, e->arr_type);
            }
        } else {
            e->data = c.p;
            skip_value(&c, e->type);
        }
        if (c.ok && e->type == GV_U32 && e->name_len == 17 && memcmp(e->name, "general.alignment", 17) == 0) {
            memcpy(&alignment, e->data, 4);
            alignment &= 0xffffffffu;
        }
    }
    if (!c.ok) {
        fprintf(stderr, "gguf: truncated metadata in %s\n", s->path);
        free(kv);
        return false;
    }

    uint64_t base_t = m->n_tensors;
    m->tensors = realloc(m->tensors, (base_t + n_tensors) * sizeof(gguf_tensor));
    uint64_t * offs = calloc(n_tensors ? n_tensors : 1, sizeof(uint64_t));

    for (uint64_t i = 0; i < n_tensors && c.ok; ++i) {
        gguf_tensor * t = &m->tensors[base_t + i];
        memset(t, 0, sizeof(*t));
        uint64_t nl = rd_u64(&c);
        const char * nm = (const char *) take(&c, nl);
        if (!nm) break;
        snprintf(t->name, sizeof(t->name), "%.*s", (int) nl, nm);
        t->n_dims = rd_u32(&c);
        if (t->n_dims > 4) { c.ok = false; break; }
        for (int d = 0; d < 4; ++d) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->n_dims; ++d) t->ne[d] = (int64_t) rd_u64(&c);
        t->type  = rd_u32(&c);
        offs[i]  = rd_u64(&c);
        t->shard = si;
        int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
        t->nbytes = gtype_row_bytes(t->type, t->ne[0]) * (uint64_t) rows;
    }
    if (!c.ok) {
        fprintf(stderr, "gguf: truncated tensor table in %s\n", s->path);
        free(kv); free(offs);
        return false;
    }

    uint64_t hdr = (uint64_t) (c.p - s->base);
    uint64_t data_start = (hdr + alignment - 1) / alignment * alignment;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        gguf_tensor * t = &m->tensors[base_t + i];
        uint64_t off = data_start + offs[i];
        if (t->nbytes == 0 || off + t->nbytes > s->size) {
            fprintf(stderr, "gguf: tensor %s (type %s) is out of bounds or of unknown size\n", t->name, gtype_name(t->type));
            free(kv); free(offs);
            return false;
        }
        t->data = s->base + off;
    }
    free(offs);
    m->n_tensors = base_t + n_tensors;

    if (si == 0) {
        m->kv = kv;
        m->n_kv = n_kv;
    } else {
        free(kv);
    }
    return true;
}

bool gguf_open(gguf_model * m, const char * path) {
    memset(m, 0, sizeof(*m));
    if (!map_file(&m->shards[0], path)) return false;
    m->n_shards = 1;
    if (!parse_shard(m, 0)) return false;

    uint32_t split_count = 1;
    gguf_get_u32(m, "split.count", &split_count);
    if (split_count > 16) {
        fprintf(stderr, "gguf: too many shards (%u)\n", split_count);
        return false;
    }

    // shard names follow <prefix>-00001-of-0000N.gguf
    if (split_count > 1) {
        const char * tag = strstr(path, "-00001-of-");
        if (!tag) {
            fprintf(stderr, "gguf: open shard 1 of the split (got %s)\n", path);
            return false;
        }
        for (uint32_t i = 2; i <= split_count; ++i) {
            char p[1024];
            snprintf(p, sizeof(p), "%s", path);
            char num[8];
            snprintf(num, sizeof(num), "%05u", i);
            memcpy(p + (tag - path) + 1, num, 5);
            if (!map_file(&m->shards[m->n_shards], p)) return false;
            m->n_shards++;
            if (!parse_shard(m, m->n_shards - 1)) return false;
        }
    }
    return true;
}

void gguf_close(gguf_model * m) {
    for (int i = 0; i < m->n_shards; ++i) {
        munmap(m->shards[i].base, m->shards[i].size);
        close(m->shards[i].fd);
    }
    free(m->kv);
    free(m->tensors);
    memset(m, 0, sizeof(*m));
}

const gguf_kv * gguf_find_kv(const gguf_model * m, const char * key) {
    size_t n = strlen(key);
    for (uint64_t i = 0; i < m->n_kv; ++i) {
        if (m->kv[i].name_len == n && memcmp(m->kv[i].name, key, n) == 0) return &m->kv[i];
    }
    return NULL;
}

const gguf_tensor * gguf_find_tensor(const gguf_model * m, const char * name) {
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    }
    return NULL;
}

static bool read_int(uint32_t t, const uint8_t * p, uint64_t * out) {
    switch (t) {
        case GV_U8:  *out = *p; return true;
        case GV_I8:  *out = (uint64_t) (int64_t) *(const int8_t *) p; return true;
        case GV_BOOL:*out = *p; return true;
        case GV_U16: { uint16_t v; memcpy(&v, p, 2); *out = v; return true; }
        case GV_I16: { int16_t v;  memcpy(&v, p, 2); *out = (uint64_t) (int64_t) v; return true; }
        case GV_U32: { uint32_t v; memcpy(&v, p, 4); *out = v; return true; }
        case GV_I32: { int32_t v;  memcpy(&v, p, 4); *out = (uint64_t) (int64_t) v; return true; }
        case GV_U64: case GV_I64: memcpy(out, p, 8); return true;
        default: return false;
    }
}

bool gguf_get_u32(const gguf_model * m, const char * key, uint32_t * out) {
    const gguf_kv * kv = gguf_find_kv(m, key);
    uint64_t v;
    if (!kv || kv->type == GV_ARR || !read_int(kv->type, kv->data, &v)) return false;
    *out = (uint32_t) v;
    return true;
}

bool gguf_get_f32(const gguf_model * m, const char * key, float * out) {
    const gguf_kv * kv = gguf_find_kv(m, key);
    if (!kv) return false;
    if (kv->type == GV_F32) { memcpy(out, kv->data, 4); return true; }
    if (kv->type == GV_F64) { double d; memcpy(&d, kv->data, 8); *out = (float) d; return true; }
    return false;
}

bool gguf_get_str(const gguf_model * m, const char * key, char * out, size_t cap) {
    const gguf_kv * kv = gguf_find_kv(m, key);
    if (!kv || kv->type != GV_STR || cap == 0) return false;
    uint64_t n; memcpy(&n, kv->data, 8);
    snprintf(out, cap, "%.*s", (int) n, (const char *) kv->data + 8);
    return true;
}

int64_t gguf_get_arr_u64(const gguf_model * m, const char * key, uint64_t * out, size_t cap) {
    const gguf_kv * kv = gguf_find_kv(m, key);
    if (!kv) return -1;
    if (kv->type != GV_ARR) {
        uint64_t v;
        if (!read_int(kv->type, kv->data, &v)) return -1;
        if (cap > 0) out[0] = v;
        return 1;
    }
    size_t s = vtype_size(kv->arr_type);
    if (s == 0) return -1;
    for (uint64_t i = 0; i < kv->arr_n && i < cap; ++i) {
        if (!read_int(kv->arr_type, kv->data + i * s, &out[i])) return -1;
    }
    return (int64_t) kv->arr_n;
}

static void print_scalar(uint32_t t, const uint8_t * p) {
    uint64_t v;
    if (t == GV_F32) { float f; memcpy(&f, p, 4); printf("%g", f); }
    else if (t == GV_F64) { double d; memcpy(&d, p, 8); printf("%g", d); }
    else if (t == GV_STR) {
        uint64_t n; memcpy(&n, p, 8);
        printf("\"%.*s%s\"", (int) (n > 60 ? 60 : n), (const char *) p + 8, n > 60 ? "..." : "");
    }
    else if (t == GV_I8 || t == GV_I16 || t == GV_I32 || t == GV_I64) { read_int(t, p, &v); printf("%lld", (long long) v); }
    else if (read_int(t, p, &v)) printf("%llu", (unsigned long long) v);
    else printf("?");
}

void gguf_print_kv(const gguf_kv * kv) {
    printf("%-52.*s ", (int) kv->name_len, kv->name);
    if (kv->type != GV_ARR) {
        print_scalar(kv->type, kv->data);
        printf("\n");
        return;
    }
    printf("[%llu] ", (unsigned long long) kv->arr_n);
    if (kv->arr_type == GV_STR) {
        const uint8_t * p = kv->data;
        for (uint64_t i = 0; i < kv->arr_n && i < 4; ++i) {
            print_scalar(GV_STR, p);
            uint64_t n; memcpy(&n, p, 8);
            p += 8 + n;
            printf(" ");
        }
    } else {
        size_t s = vtype_size(kv->arr_type);
        for (uint64_t i = 0; i < kv->arr_n && i < 8 && s; ++i) {
            print_scalar(kv->arr_type, kv->data + i * s);
            printf(" ");
        }
    }
    if (kv->arr_n > 8) printf("...");
    printf("\n");
}
