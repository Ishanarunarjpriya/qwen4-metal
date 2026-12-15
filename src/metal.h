// Thin C interface over Metal; the Objective-C side lives in metal.m.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    char     name[128];
    uint64_t max_working_set;   // bytes the GPU may keep resident (recommendedMaxWorkingSetSize)
    uint64_t max_buffer;        // largest single buffer
    bool     unified_memory;
    bool     has_simdgroup_mm;  // Apple7+ simdgroup matrix ops
} mtl_info;

typedef struct mtl_buf mtl_buf;

// creates the device and compiles the kernels; false on failure
bool mtl_init(mtl_info * info);

// compiles a tiny kernel and checks a result to prove the toolchain works end to end
bool mtl_selftest(void);

mtl_buf * mtl_alloc(size_t size);                 // shared CPU/GPU memory
mtl_buf * mtl_wrap(void * ptr, size_t size);      // page-aligned host memory, no copy
void      mtl_free(mtl_buf * b);
void *    mtl_contents(mtl_buf * b);
size_t    mtl_size(mtl_buf * b);

// work is recorded between mtl_begin and mtl_end; mtl_end waits for the GPU and returns its time in seconds
void   mtl_begin(void);
double mtl_end(void);

// y[r] = W[r] . x for r < ne1; W holds rows of ne0 values of ggml type wtype, row_bytes apart, starting at w_off
// returns false if the type has no kernel
bool mtl_matvec(uint32_t wtype, mtl_buf * W, size_t w_off, uint64_t row_bytes, uint32_t ne0, uint32_t ne1,
                mtl_buf * x, size_t x_off, mtl_buf * y, size_t y_off);
bool mtl_has_matvec(uint32_t wtype);

// generic kernel launch: buffers at indices [0, n_args), then up to two constant blocks at n_args and n_args + 1
typedef struct { mtl_buf * b; size_t off; } mtl_arg;

int  mtl_kernel(const char * name);    // pipeline handle, or -1
void mtl_run(int kernel, const mtl_arg * args, int n_args, const void * c0, size_t c0_size, const void * c1, size_t c1_size,
             uint32_t n_groups, uint32_t group_size);
// batched products over cache slots: entry i (a struct { u64 w_off; u32 x_off, y_off; }, offsets of W in bytes and
// of x and y in floats from the start of their buffers) gives one matrix of ne1 rows
bool mtl_matvec_id(uint32_t wtype, mtl_buf * W, uint64_t row_bytes, uint32_t ne0, uint32_t ne1,
                   mtl_buf * ent, size_t ent_off, uint32_t n_ent, mtl_buf * x, mtl_buf * y);

// dispatches between group_begin and group_end may run at the same time; all others are ordered
void mtl_group_begin(void);
void mtl_group_end(void);

// inside one command buffer: signal the shared event with signal_value, then wait until it reaches wait_value.
// the CPU meanwhile waits with mtl_event_wait and answers with mtl_event_signal.
void     mtl_signal_wait(uint64_t signal_value, uint64_t wait_value);
void     mtl_signal(uint64_t value);   // mtl_signal_wait in two halves: work recorded between them does not wait
void     mtl_wait(uint64_t value);
void     mtl_commit(void);
void     mtl_event_wait(uint64_t value);
void     mtl_event_signal(uint64_t value);
uint64_t mtl_event_value(void);

// kernels launched so far
uint64_t mtl_dispatch_count(void);

// Y[t][r] = W[r] . X[t] for t < n_tok; rows of X and Y are x_stride and y_stride floats apart
bool mtl_matmul(uint32_t wtype, mtl_buf * W, size_t w_off, uint64_t row_bytes, uint32_t ne0, uint32_t ne1,
                mtl_buf * x, size_t x_off, uint32_t x_stride, mtl_buf * y, size_t y_off, uint32_t y_stride, uint32_t n_tok);

// grouped by expert: entry i is struct { u64 w_off; u32 p0, cnt; }: output rows p in [p0, p0 + cnt) of Y take
// input row ids[p] of X through the matrix at w_off bytes into W; max_cnt bounds every cnt
bool mtl_matmul_id(uint32_t wtype, mtl_buf * W, uint64_t row_bytes, uint32_t ne0, uint32_t ne1,
                   mtl_buf * ent, size_t ent_off, uint32_t n_ent, uint32_t max_cnt, mtl_buf * ids, size_t ids_off,
                   mtl_buf * x, size_t x_off, uint32_t x_stride, mtl_buf * y, size_t y_off, uint32_t y_stride);
bool mtl_matmul_id_tiles(uint32_t wtype, mtl_buf * W, uint64_t row_bytes, uint32_t ne0, uint32_t ne1,
                         mtl_buf * ent, size_t ent_off, mtl_buf * tiles, size_t tiles_off, uint32_t n_tiles,
                         mtl_buf * ids, size_t ids_off, mtl_buf * x, size_t x_off, uint32_t x_stride,
                         mtl_buf * y, size_t y_off, uint32_t y_stride);
bool mtl_matmul_gu(uint32_t wtype, mtl_buf * Wg, size_t wg_off, mtl_buf * Wu, size_t wu_off, uint64_t row_bytes,
                   uint32_t ne0, uint32_t ne1, mtl_buf * x, size_t x_off, uint32_t x_stride,
                   mtl_buf * y, size_t y_off, uint32_t y_stride, uint32_t n_tok);
bool mtl_matmul_id_tiles_gu(uint32_t wtype, mtl_buf * W, uint64_t row_bytes, uint32_t ne0, uint32_t ne1,
                            mtl_buf * ent, size_t ent_off, uint32_t ent_stride, mtl_buf * tiles, size_t tiles_off,
                            uint32_t n_tiles, mtl_buf * ids, size_t ids_off, mtl_buf * x, size_t x_off,
                            uint32_t x_stride, mtl_buf * y, size_t y_off, uint32_t y_stride);

// as mtl_run with a 2D grid of n_groups x n_rows threadgroups
void mtl_run2(int kernel, const mtl_arg * args, int n_args, const void * c0, size_t c0_size,
              uint32_t n_groups, uint32_t n_rows, uint32_t group_size);
void mtl_run3(int kernel, const mtl_arg * args, int n_args, const void * c0, size_t c0_size,
              uint32_t nx, uint32_t ny, uint32_t nz, uint32_t group_size);

// profiling: with it on, mtl_prof_mark(cat) books the GPU time of the work recorded since the last mark to cat (< 32)
void mtl_prof_enable(bool on);
void mtl_prof_mark(int cat);
const double * mtl_prof_times(void);
void           mtl_prof_reset(void);
