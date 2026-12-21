// DFlash2 block draft (RadixArk/Qwen4-35B-A3B-Dflash2, GGUF arch "dflash"): five small attention layers that propose
// the next block_size - 1 tokens at once from the trunk's hc mix at a few layers. Runs in Metal kernels once the
// engine has set Metal up; Q4M_DF_CPU=1 runs the CPU reference instead, Q4M_DF_CHECK=1 both, comparing them.
//
// The math follows z-lab's dflash (model_mlx.py) and llama.cpp's dflash2.cpp; the tap point (the attention-side hc
// mix of the layers the GGUF names, "hc_mixed") follows incoai/splash. No code is copied from either.
#pragma once

#include "model.h"

#define DFLASH_MAX_TAPS 8
#define DFLASH_CTX 2048   // trunk rows before the anchor that the draft reads (its sliding window)

typedef struct dflash dflash;

// the target's output projection on T rows of n_embd: logits [T][n_vocab]
// the k largest logits of tokens [0, nv) for each of T hidden rows, largest first (smaller id first on ties)
typedef void (*dflash_lm_fn)(void * ud, const float * h, int T, int nv, int k, float * vals, int * ids);

// NULL if the file is not a DFlash2 draft that fits this target
dflash * dflash_load(const char * path, const model * target);
void     dflash_free(dflash * d);

int          dflash_block(const dflash * d);                    // tokens per check: the anchor plus block - 1 drafts
int          dflash_n_taps(const dflash * d);
const int *  dflash_tap_layers(const dflash * d);              // trunk layers whose attention-side hc mix it reads

// forget the context (a new sequence)
void dflash_reset(dflash * d);
// forget the context from position pos on (the sequence changed there); what came before stays
void dflash_truncate(dflash * d, int pos);
// adds n trunk rows at positions pos0.. to the draft's context; tap j of row r is at taps[j * tap_stride + r * n_embd]
void dflash_ingest(dflash * d, const float * taps, size_t tap_stride, int n, int pos0);
// the drafts that follow anchor (at position pos, not yet read by the trunk): writes block - 1 tokens, returns that;
// conf (optional) gets each draft's confidence: its share of the softmax over the selector's candidates
int  dflash_propose(dflash * d, int anchor, int pos, int * out, float * conf, dflash_lm_fn lm, void * ud);
// the request's tokens so far, which decide whether drafts come from the low token IDs (see dflash.c)
void dflash_lang_reset(dflash * d);
void dflash_lang_note(dflash * d, const int * toks, int n);
int  dflash_vocab(const dflash * d);   // tokens [0, n) the next drafts come from
