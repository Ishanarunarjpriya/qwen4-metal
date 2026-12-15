// Qwen 4 (qwen4exp) model: hyperparameters, weight views into the mapped GGUF, and per-sequence state.
#pragma once

#include "gguf.h"

#include <stdbool.h>
#include <stdint.h>

#define MAX_LAYERS  48
#define MAX_PLE_H   16
#define MAX_NGRAM   4

// a weight matrix: ne1 rows of ne0 values, optionally ne2 stacked matrices (experts)
typedef struct {
    const uint8_t * data;
    uint32_t type;
    int64_t  ne0, ne1, ne2;
    uint64_t row_bytes;
} wmat;

typedef struct {
    bool recurrent;     // gated delta net layer, else gated full attention
    bool ple;

    // hyper-connection mixers before the token mixer and before the FFN
    const float * hc_attn_norm;  // [hc * n_embd]
    wmat hc_attn_down_inject;    // [hc*n_embd -> hc_lr + hc]
    wmat hc_attn_up;             // [hc_lr -> hc*n_embd]
    const float * hc_ffn_norm;
    wmat hc_ffn_down_inject;
    wmat hc_ffn_up;

    // gated delta net
    wmat qkv_gate;               // [n_embd -> conv_dim + value_dim]
    wmat beta_alpha;             // [n_embd -> 2 * n_v_heads]
    const float * conv1d;        // [conv_dim][d_conv]
    const float * dt_bias;       // [n_v_heads]
    const float * ssm_a;         // [n_v_heads], already -exp(A_log)
    const float * ssm_norm;      // [head_v_dim]
    wmat ssm_out;                // [value_dim -> n_embd]

    // gated full attention
    wmat wq, wk, wv, wo;
    const float * q_norm, * k_norm;  // [head_dim]
    // sparse attention indexer: scores blocks of idx_block cells, the token attends to the best idx_top_k cells
    wmat idx_q, idx_k;                  // [n_embd -> idx_heads*idx_dim], [n_embd -> idx_dim]
    const float * idx_qn, * idx_kn;     // [idx_dim]
    bool qsa;

    // engram (PLE)
    wmat ple_key;                // [n_embd -> hc*n_embd]
    wmat ple_value;              // [n_embd -> n_embd]
    const float * ple_norm_key, * ple_norm_query, * ple_norm_conv;  // [hc*n_embd]
    wmat ple_conv1d;             // f16 [hc*n_embd][kernel]

    // MoE
    const float * router;        // [n_expert][n_embd]
    wmat gate_exps, up_exps, down_exps;
    const float * shexp_gate;    // [n_embd]
    wmat gate_shexp, up_shexp, down_shexp;
} layer_w;

typedef struct {
    int n_vocab, n_embd, n_layer, n_layer_all;   // n_layer: trunk, n_layer_all: trunk + MTP block(s)
    int hc, hc_lr;
    int n_head, n_head_kv, head_dim, rope_dim;
    float rope_base, eps;
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    int d_conv, d_state, n_k_heads, n_v_heads;    // GDN
    int conv_dim, key_dim, value_dim;
    int ple_layer, ple_ngram, ple_heads_per_ngram, ple_n_heads, ple_kernel, ple_head_dim;
    int ple_eos;
    uint64_t ple_mult[MAX_NGRAM];
    uint64_t ple_offset[MAX_PLE_H], ple_vocab[MAX_PLE_H];
    int eos_token;
    int idx_heads, idx_dim, idx_top_k, idx_block;   // 0 idx_block: no sparse attention
} hparams;

typedef struct {
    gguf_model   file;
    hparams      hp;
    wmat         tok_embd, output, ple_table;
    const float * hc_head_norm;
    wmat         hc_head_down, hc_head_up;
    layer_w      layers[MAX_LAYERS];   // layers[n_layer] holds the MTP block when n_layer_all > n_layer

    // MTP head (speculative decoding): [enorm(token) ; hnorm(trunk residual)] -> eh_proj -> one layer -> hc_head
    wmat         mtp_eh_proj;         // [2*n_embd -> n_embd] per hyper-connection stream
    const float * mtp_enorm;          // [n_embd]
    const float * mtp_hnorm;          // [hc * n_embd]
    const float * mtp_head_norm;      // [hc * n_embd]
    wmat         mtp_head_down, mtp_head_up;

    // vocabulary strings, for printing tokens
    const uint8_t ** tok_str;
    uint32_t *       tok_len;
} model;

bool model_load(model * m, const char * path);
void model_free(model * m);

// writes the text of a token (GPT-2 byte-level mapping undone) into out; returns the byte count
int model_token_text(const model * m, int tok, char * out, int cap);

// per-sequence state carried between tokens
typedef struct {
    int pos, n_ctx;
    float * kv_k, * kv_v;        // [n_attn_layers][n_ctx][n_head_kv*head_dim]
    float * gdn_conv;            // [n_layer][d_conv-1][conv_dim]
    float * gdn_state;           // [n_layer][n_v_heads][d_state*d_state], M[j*S+i] = S[i][j]
    float * ple_hist;            // [(kernel-1)*ngram][hc*n_embd]
    int     prev_tok[MAX_NGRAM]; // newest first, -1 when missing
} seq_state;

bool seq_init(seq_state * s, const model * m, int n_ctx);
void seq_free(seq_state * s);

// optional observer of intermediate vectors, for checking against a reference
typedef void (*capture_fn)(void * ud, const char * name, int il, const float * x, int n);

// runs one token at position s->pos and writes n_vocab logits; advances s->pos
void forward(const model * m, seq_state * s, int tok, float * logits, capture_fn cap, void * cap_ud);
