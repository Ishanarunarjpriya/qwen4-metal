// GGUF reader: maps every shard of a split model read-only and indexes its metadata and tensors.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

enum gguf_vtype {
    GV_U8 = 0, GV_I8 = 1, GV_U16 = 2, GV_I16 = 3, GV_U32 = 4, GV_I32 = 5,
    GV_F32 = 6, GV_BOOL = 7, GV_STR = 8, GV_ARR = 9, GV_U64 = 10, GV_I64 = 11, GV_F64 = 12,
};

// ggml tensor type ids, as stored in the file
enum gtype {
    GT_F32 = 0, GT_F16 = 1, GT_Q4_0 = 2, GT_Q4_1 = 3, GT_Q5_0 = 6, GT_Q5_1 = 7, GT_Q8_0 = 8, GT_Q8_1 = 9,
    GT_Q2_K = 10, GT_Q3_K = 11, GT_Q4_K = 12, GT_Q5_K = 13, GT_Q6_K = 14, GT_Q8_K = 15,
    GT_IQ2_XXS = 16, GT_IQ2_XS = 17, GT_IQ3_XXS = 18, GT_IQ1_S = 19, GT_IQ4_NL = 20, GT_IQ3_S = 21,
    GT_IQ2_S = 22, GT_IQ4_XS = 23, GT_I8 = 24, GT_I16 = 25, GT_I32 = 26, GT_I64 = 27, GT_F64 = 28,
    GT_IQ1_M = 29, GT_BF16 = 30, GT_TQ1_0 = 34, GT_TQ2_0 = 35, GT_MXFP4 = 39, GT_NVFP4 = 40,
    GT_Q1_0 = 41, GT_Q2_0 = 42, GT_F8_E4M3 = 43, GT_COUNT = 44,
};

typedef struct {
    const char * name;      // points into the mapping, not NUL terminated
    uint64_t     name_len;
    uint32_t     type;      // enum gguf_vtype
    uint32_t     arr_type;  // element type when type == GV_ARR
    uint64_t     arr_n;
    const uint8_t * data;   // value bytes (for GV_ARR: first element)
} gguf_kv;

typedef struct {
    char         name[96];
    uint32_t     n_dims;
    int64_t      ne[4];     // ne[0] is the innermost (contiguous) dimension
    uint32_t     type;      // enum gtype
    uint64_t     nbytes;
    int          shard;
    const uint8_t * data;   // inside the shard's mapping
} gguf_tensor;

typedef struct {
    int       fd;
    uint8_t * base;
    size_t    size;
    char      path[1024];
} gguf_shard;

typedef struct {
    gguf_shard    shards[16];
    int           n_shards;
    gguf_kv *     kv;       // metadata of shard 0 (the split keeps it there)
    uint64_t      n_kv;
    gguf_tensor * tensors;  // all shards
    uint64_t      n_tensors;
} gguf_model;

const char * gtype_name(uint32_t t);
// bytes for n elements of type t; 0 for unknown types
uint64_t     gtype_row_bytes(uint32_t t, int64_t n);
int64_t      gtype_block(uint32_t t);

// opens path and, if it is shard 1 of N, the other N-1 shards next to it
bool gguf_open(gguf_model * m, const char * path);
void gguf_close(gguf_model * m);

const gguf_kv *     gguf_find_kv(const gguf_model * m, const char * key);
const gguf_tensor * gguf_find_tensor(const gguf_model * m, const char * name);

// typed getters; return false when the key is missing or has another type
bool gguf_get_u32(const gguf_model * m, const char * key, uint32_t * out);
bool gguf_get_f32(const gguf_model * m, const char * key, float * out);
bool gguf_get_str(const gguf_model * m, const char * key, char * out, size_t cap);
// copies up to cap integer array entries (any int width) as uint64; returns the array length or -1
int64_t gguf_get_arr_u64(const gguf_model * m, const char * key, uint64_t * out, size_t cap);

// prints one value in a short form
void gguf_print_kv(const gguf_kv * kv);
