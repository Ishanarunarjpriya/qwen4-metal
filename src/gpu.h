// GPU forward pass: dense weights in one GPU buffer, routed experts in a fixed-size slot cache filled from the
// mapped file, all per-token math in Metal kernels. The CPU only routes (top-k on 256 logits), fills cache misses,
// hashes the engram rows and reads the logits.
#pragma once
#include <stdio.h>

#include "model.h"

typedef struct gpu_ctx gpu_ctx;

typedef struct {
    uint64_t tokens, hits, misses;
    double   t_gpu_wait;   // seconds the CPU waited for the GPU
    double   t_fill;       // seconds spent copying experts into the cache
    double   t_gpu_busy;   // seconds the GPU spent executing (from its own timestamps)
    double   t_ane;        // seconds in Neural Engine products (prompt reading, Q4M_ANE)
    uint64_t ane_calls;
    uint64_t dispatches;
    uint64_t prefetch_loads, prefetch_useful;
    double   t_pf_wait;    // seconds routing waited for background guess-ahead loads to finish
    double   cache_gb, dense_gb;
    int      n_slots;
    // per-layer decode pauses (one-token passes; printed by gpugen under Q4M_LAYER_LOG=1)
    uint64_t lay_miss[48];
    double   lay_wait[48], lay_route[48];   // ms: CPU waiting on the layer's event, and routing (+miss loads) after it
    uint64_t lay_tok;                      // one-token passes these were timed over
} gpu_stats;

// Default memory budget in GB (dense weights + context + expert cache), from the Mac's memory: all but ~8.05 GB
// (macOS, other apps and the page cache the engram table is read through), at most 60% of it. 18 GB Mac: 11.3 GB.
// Q4M_RAM_GB pretends the Mac has that much (for testing); Q4M_BUDGET_GB sets the budget itself.
double    gpu_ram_budget_gb(void);
double    gpu_ram_gb(void);
// GB that can be had now without pushing any app's memory into the compressor or swap: free, purgeable and
// file-backed pages
double    gpu_mem_available_gb(void);

// cache_gb: bytes for routed experts; n_ctx: max tokens (attention cache)
gpu_ctx * gpu_create(const model * m, int n_ctx, double cache_gb);
void      gpu_free(gpu_ctx * g);

// The server keeps the dense weights and the expert cache wired (mlock), so macOS cannot swap them out between
// requests. Done on a background queue, a piece at a time, and only while GPU_MEM_RESERVE_GB stay available. Let go
// again when macOS reports critical memory pressure, or a warning while no request runs; the next request retries.
#define GPU_MEM_RESERVE_GB 1.0
void      gpu_lock_start(gpu_ctx * g);
void      gpu_lock_busy(gpu_ctx * g, bool busy);   // around each request

// one token at the next position; writes n_vocab logits; cap (optional) sees l_last after every layer
void      gpu_forward(gpu_ctx * g, int tok, float * logits, capture_fn cap, void * cap_ud);
gpu_stats gpu_get_stats(const gpu_ctx * g);

// n_tok tokens at the next positions, read together (in chunks); writes the last token's logits
void      gpu_forward_batch(gpu_ctx * g, const int * toks, int n_tok, float * logits);

// the same for up to 8 tokens, also writing the logits and the hc-wide residual of every row: this is how draft
// tokens are checked, one row per draft
#define GPU_VERIFY_ROWS 24     // long enough for copy drafts (server: drafts looked up earlier in the sequence)
#define GPU_SPEC_MAX_DRAFT 3   // drafts per check whose recurrent state is kept; gpu_verify_keep re-reads past that
void      gpu_forward_verify(gpu_ctx * g, const int * toks, int n_tok, float * logits_rows, float * h_rows);
// keep the first k rows of the last check: the state goes back to just after row k - 1. Up to GPU_SPEC_MAX_DRAFT rows
// (or all of them) without reading anything again; more by going back to row GPU_SPEC_MAX_DRAFT - 1 and reading the
// rest of the kept rows again in one pass. Needs drafting on (gpu_set_mtp).
bool      gpu_verify_keep(gpu_ctx * g, int k);
// how many rows' recurrent state each check keeps (gpu_set_mtp makes GPU_SPEC_MAX_DRAFT); each costs ~one GDN state.
// Block drafts keep more without the MTP layer. False if the memory is not there (the old rows are gone then too).
bool      gpu_set_keep_rows(gpu_ctx * g, int rows);

// MTP draft: gpu_mtp_start seeds the chain with the trunk residual of the token just read; each gpu_mtp_step reads
// one token at kv_pos and leaves its logits in gpu_mtp_logits and the residual for the next step
bool        gpu_has_mtp(const gpu_ctx * g);
// on: every token the trunk reads also goes through the MTP layer (fills its attention cache, as llama.cpp's
// catch-up does), which drafting needs; off (the default) keeps plain decoding at full speed
void        gpu_set_mtp(gpu_ctx * g, bool on);
void        gpu_mtp_start(gpu_ctx * g);
void        gpu_mtp_step(gpu_ctx * g, int tok, int kv_pos);
const float * gpu_mtp_logits(gpu_ctx * g);
// back to an empty sequence (the expert cache stays)
void      gpu_reset(gpu_ctx * g);
int       gpu_pos(const gpu_ctx * g);

// The part of the sequence state that cannot be recomputed by feeding tokens again: the GDN recurrent state and
// conv history, the engram conv history, the engram n-gram window and the position. The attention cache is not
// copied: cells at or after the saved position are overwritten by the next tokens, and a sparse-attention block
// that ends after the saved position is pooled again from its raw keys.
typedef struct gpu_state gpu_state;
gpu_state * gpu_state_save(gpu_ctx * g);
void        gpu_state_restore(gpu_ctx * g, const gpu_state * s);   // sets the position back to the saved one
void        gpu_state_free(gpu_state * s);
int         gpu_state_pos(const gpu_state * s);
// a snapshot that also copies the attention cache and indexer keys of cells [from, pos): restoring it (after the
// cells before `from` were restored from another snapshot) is correct even after other sequences used those cells
gpu_state * gpu_state_save_cells(gpu_ctx * g, int from);
// adds the attention cells [from, end) of the engine's buffers to a snapshot made by gpu_state_save (none before)
bool        gpu_state_take_cells(gpu_ctx * g, gpu_state * s, int from);
void        gpu_state_restore_cells(gpu_ctx * g, const gpu_state * s);   // only its cells
// a cell snapshot to and from a file; reading refuses (NULL) a snapshot whose sizes do not fit this engine
bool        gpu_state_write(FILE * f, const gpu_state * s);
gpu_state * gpu_state_read(FILE * f, gpu_ctx * g);
size_t      gpu_state_bytes(const gpu_state * s);

// Block drafts (DFlash2) read the attention-side hc mix of a few trunk layers. With taps set, every pass copies those
// rows into a buffer: tap j of row r of the last pass is at gpu_taps(...)[j * stride + r * n_embd]. The rows are those
// of the last chunk the pass read (gpu_forward_batch reads long prompts in chunks of up to T_max tokens).
bool          gpu_set_taps(gpu_ctx * g, const int * layers, int n);   // n = 0 turns them off
const float * gpu_taps(gpu_ctx * g, size_t * stride);
// the trunk's output projection on T <= GPU_VERIFY_ROWS rows of n_embd (a draft's hidden rows): logits [T][n_vocab]
void          gpu_lm_rows(gpu_ctx * g, const float * h, int T, int nv, float * logits);
// the k (<= 64) largest of those logits per row, largest first: vals and ids, k apart
void          gpu_lm_topk(gpu_ctx * g, const float * h, int T, int nv, int k, float * vals, int * ids);   // logits of tokens [0, nv), rows nv apart

// the top token of n logits and its probability
int gpu_top_prob(const float * lg, int n, float * p);
// drafting in the server: on unless Q4M_SPEC=0
bool spec_wanted(void);
