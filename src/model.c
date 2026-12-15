#include "model.h"
#include "quant.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char * g_arch = "qwen4exp";

static bool fail(const char * what) {
    fprintf(stderr, "model: %s\n", what);
    return false;
}

static bool get_u32(const model * m, const char * key, int * out) {
    char k[128];
    snprintf(k, sizeof(k), "%s.%s", g_arch, key);
    uint32_t v;
    if (!gguf_get_u32(&m->file, k, &v)) {
        fprintf(stderr, "model: missing key %s\n", k);
        return false;
    }
    *out = (int) v;
    return true;
}

static const gguf_tensor * find(const model * m, const char * name, bool required) {
    const gguf_tensor * t = gguf_find_tensor(&m->file, name);
    if (!t && required) fprintf(stderr, "model: missing tensor %s\n", name);
    return t;
}

static bool get_w(const model * m, wmat * w, const char * name) {
    const gguf_tensor * t = find(m, name, true);
    if (!t) return false;
    if (!quant_supported(t->type)) {
        fprintf(stderr, "model: %s has unsupported type %s\n", name, gtype_name(t->type));
        return false;
    }
    w->data = t->data;
    w->type = t->type;
    w->ne0 = t->ne[0];
    w->ne1 = t->ne[1];
    w->ne2 = t->ne[2];
    w->row_bytes = gtype_row_bytes(t->type, t->ne[0]);
    return true;
}

static bool get_f32(const model * m, const float ** out, const char * name, int64_t n) {
    const gguf_tensor * t = find(m, name, true);
    if (!t) return false;
    if (t->type != GT_F32 || t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] != n) {
        fprintf(stderr, "model: %s must be f32 with %lld values\n", name, (long long) n);
        return false;
    }
    *out = (const float *) t->data;
    return true;
}

#define BLK(fmt) (snprintf(nm, sizeof(nm), "blk.%d." fmt, il), nm)

static bool load_layer(model * m, int il) {
    const hparams * hp = &m->hp;
    layer_w * L = &m->layers[il];
    char nm[128];
    const int hcd = hp->hc * hp->n_embd;

    bool ok = true;
    ok &= get_f32(m, &L->hc_attn_norm, BLK("hc_attn_norm.weight"), hcd);
    ok &= get_w(m, &L->hc_attn_down_inject, BLK("hc_attn_down_inject.weight"));
    ok &= get_w(m, &L->hc_attn_up, BLK("hc_attn_up.weight"));
    ok &= get_f32(m, &L->hc_ffn_norm, BLK("hc_ffn_norm.weight"), hcd);
    ok &= get_w(m, &L->hc_ffn_down_inject, BLK("hc_ffn_down_inject.weight"));
    ok &= get_w(m, &L->hc_ffn_up, BLK("hc_ffn_up.weight"));

    if (L->recurrent) {
        ok &= get_w(m, &L->qkv_gate, BLK("attn_qkv_gate.weight"));
        ok &= get_w(m, &L->beta_alpha, BLK("ssm_beta_alpha.weight"));
        ok &= get_f32(m, &L->conv1d, BLK("ssm_conv1d.weight"), (int64_t) hp->conv_dim * hp->d_conv);
        ok &= get_f32(m, &L->dt_bias, BLK("ssm_dt.bias"), hp->n_v_heads);
        ok &= get_f32(m, &L->ssm_a, BLK("ssm_a"), hp->n_v_heads);
        ok &= get_f32(m, &L->ssm_norm, BLK("ssm_norm.weight"), hp->d_state);
        ok &= get_w(m, &L->ssm_out, BLK("ssm_out.weight"));
    } else {
        ok &= get_w(m, &L->wq, BLK("attn_q.weight"));
        ok &= get_w(m, &L->wk, BLK("attn_k.weight"));
        ok &= get_w(m, &L->wv, BLK("attn_v.weight"));
        ok &= get_w(m, &L->wo, BLK("attn_output.weight"));
        ok &= get_f32(m, &L->q_norm, BLK("attn_q_norm.weight"), hp->head_dim);
        ok &= get_f32(m, &L->k_norm, BLK("attn_k_norm.weight"), hp->head_dim);
        if (hp->idx_block > 0 && gguf_find_tensor(&m->file, BLK("indexer.q_proj.weight"))) {
            L->qsa = true;
            ok &= get_w(m, &L->idx_q, BLK("indexer.q_proj.weight"));
            ok &= get_w(m, &L->idx_k, BLK("indexer.k_proj.weight"));
            ok &= get_f32(m, &L->idx_qn, BLK("indexer.q_norm.weight"), hp->idx_dim);
            ok &= get_f32(m, &L->idx_kn, BLK("indexer.k_norm.weight"), hp->idx_dim);
        }
    }

    if (L->ple) {
        ok &= get_w(m, &L->ple_key, BLK("ple_key.weight"));
        ok &= get_w(m, &L->ple_value, BLK("ple_value.weight"));
        ok &= get_f32(m, &L->ple_norm_key, BLK("ple_norm_key.weight"), hcd);
        ok &= get_f32(m, &L->ple_norm_query, BLK("ple_norm_query.weight"), hcd);
        ok &= get_f32(m, &L->ple_norm_conv, BLK("ple_norm_conv.weight"), hcd);
        ok &= get_w(m, &L->ple_conv1d, BLK("ple_conv1d.weight"));
    }

    ok &= get_f32(m, &L->router, BLK("ffn_gate_inp.weight"), (int64_t) hp->n_expert * hp->n_embd);
    ok &= get_w(m, &L->gate_exps, BLK("ffn_gate_exps.weight"));
    ok &= get_w(m, &L->up_exps, BLK("ffn_up_exps.weight"));
    ok &= get_w(m, &L->down_exps, BLK("ffn_down_exps.weight"));
    ok &= get_f32(m, &L->shexp_gate, BLK("ffn_gate_inp_shexp.weight"), hp->n_embd);
    ok &= get_w(m, &L->gate_shexp, BLK("ffn_gate_shexp.weight"));
    ok &= get_w(m, &L->up_shexp, BLK("ffn_up_shexp.weight"));
    ok &= get_w(m, &L->down_shexp, BLK("ffn_down_shexp.weight"));
    return ok;
}

bool model_load(model * m, const char * path) {
    memset(m, 0, sizeof(*m));
    if (!gguf_open(&m->file, path)) return false;

    char arch[64] = "";
    gguf_get_str(&m->file, "general.architecture", arch, sizeof(arch));
    if (strcmp(arch, g_arch) != 0) return fail("only the qwen4exp architecture is supported");

    hparams * hp = &m->hp;
    int block_count, nextn = 0, n_ff_exp = 0, n_ff_sh = 0, ssm_inner, ple_eos = 0;
    bool ok = true;
    ok &= get_u32(m, "block_count", &block_count);
    get_u32(m, "nextn_predict_layers", &nextn);
    ok &= get_u32(m, "embedding_length", &hp->n_embd);
    ok &= get_u32(m, "attention.head_count", &hp->n_head);
    ok &= get_u32(m, "attention.head_count_kv", &hp->n_head_kv);
    ok &= get_u32(m, "attention.key_length", &hp->head_dim);
    ok &= get_u32(m, "rope.dimension_count", &hp->rope_dim);
    ok &= get_u32(m, "expert_count", &hp->n_expert);
    ok &= get_u32(m, "expert_used_count", &hp->n_expert_used);
    ok &= get_u32(m, "expert_feed_forward_length", &n_ff_exp);
    ok &= get_u32(m, "expert_shared_feed_forward_length", &n_ff_sh);
    ok &= get_u32(m, "ssm.conv_kernel", &hp->d_conv);
    ok &= get_u32(m, "ssm.state_size", &hp->d_state);
    ok &= get_u32(m, "ssm.group_count", &hp->n_k_heads);
    ok &= get_u32(m, "ssm.time_step_rank", &hp->n_v_heads);
    ok &= get_u32(m, "ssm.inner_size", &ssm_inner);
    ok &= get_u32(m, "hyper_connection.count", &hp->hc);
    ok &= get_u32(m, "hyper_connection.low_rank", &hp->hc_lr);
    ok &= get_u32(m, "ple.ngram_size", &hp->ple_ngram);
    ok &= get_u32(m, "ple.heads_per_ngram", &hp->ple_heads_per_ngram);
    ok &= get_u32(m, "ple.conv_kernel", &hp->ple_kernel);
    ok &= get_u32(m, "ple.eos_token_id", &ple_eos);
    ok &= get_u32(m, "embedding_length_per_layer_input", &hp->ple_head_dim);
    if (!ok) return false;

    char k[128];
    snprintf(k, sizeof(k), "%s.rope.freq_base", g_arch);
    if (!gguf_get_f32(&m->file, k, &hp->rope_base)) return fail("missing rope.freq_base");
    snprintf(k, sizeof(k), "%s.attention.layer_norm_rms_epsilon", g_arch);
    if (!gguf_get_f32(&m->file, k, &hp->eps)) return fail("missing rms epsilon");

    hp->n_layer = block_count - nextn;
    hp->n_layer_all = block_count;
    hp->n_ff_exp = n_ff_exp;
    hp->n_ff_shexp = n_ff_sh;
    hp->ple_eos = ple_eos;
    hp->key_dim = hp->d_state * hp->n_k_heads;
    hp->value_dim = hp->d_state * hp->n_v_heads;
    hp->conv_dim = 2 * hp->key_dim + hp->value_dim;
    hp->ple_n_heads = (hp->ple_ngram - 1) * hp->ple_heads_per_ngram;
    if (hp->n_layer > MAX_LAYERS || hp->ple_n_heads > MAX_PLE_H || hp->ple_ngram > MAX_NGRAM) return fail("model too large for the fixed limits");
    if (hp->value_dim != ssm_inner) return fail("ssm inner size does not match heads");

    uint64_t arr[MAX_LAYERS + 8];
    snprintf(k, sizeof(k), "%s.attention.recurrent_layers", g_arch);
    if (gguf_get_arr_u64(&m->file, k, arr, MAX_LAYERS + 8) < hp->n_layer) return fail("missing recurrent_layers");
    for (int il = 0; il < hp->n_layer; ++il) m->layers[il].recurrent = arr[il] != 0;

    // sparse attention: one block size (compress ratio) shared by the attention layers
    hp->idx_block = 0;
    if (get_u32(m, "attention.indexer.head_count", &hp->idx_heads) && get_u32(m, "attention.indexer.key_length", &hp->idx_dim) &&
        get_u32(m, "attention.indexer.top_k", &hp->idx_top_k)) {
        snprintf(k, sizeof(k), "%s.attention.compress_ratios", g_arch);
        const uint64_t na = gguf_get_arr_u64(&m->file, k, arr, MAX_LAYERS + 8);
        for (uint64_t i = 0; i < na && i < (uint64_t) hp->n_layer; ++i) if (arr[i] > 0) hp->idx_block = (int) arr[i];
    }

    snprintf(k, sizeof(k), "%s.ple.layers", g_arch);
    if (gguf_get_arr_u64(&m->file, k, arr, 4) != 1) return fail("exactly one PLE layer is supported");
    hp->ple_layer = (int) arr[0];
    m->layers[hp->ple_layer].ple = true;

    snprintf(k, sizeof(k), "%s.ple.layer_multipliers", g_arch);
    if (gguf_get_arr_u64(&m->file, k, hp->ple_mult, MAX_NGRAM) < hp->ple_ngram) return fail("missing ple multipliers");
    snprintf(k, sizeof(k), "%s.ple.head_offsets", g_arch);
    if (gguf_get_arr_u64(&m->file, k, hp->ple_offset, MAX_PLE_H) < hp->ple_n_heads) return fail("missing ple offsets");
    snprintf(k, sizeof(k), "%s.ple.head_vocab_sizes", g_arch);
    if (gguf_get_arr_u64(&m->file, k, hp->ple_vocab, MAX_PLE_H) < hp->ple_n_heads) return fail("missing ple vocab sizes");

    uint32_t eos = 0;
    gguf_get_u32(&m->file, "tokenizer.ggml.eos_token_id", &eos);
    hp->eos_token = (int) eos;

    ok &= get_w(m, &m->tok_embd, "token_embd.weight");
    ok &= get_w(m, &m->output, "output.weight");
    ok &= get_w(m, &m->ple_table, "per_layer_token_embd.weight");
    ok &= get_f32(m, &m->hc_head_norm, "output_hc_norm.weight", (int64_t) hp->hc * hp->n_embd);
    ok &= get_w(m, &m->hc_head_down, "output_hc_down.weight");
    ok &= get_w(m, &m->hc_head_up, "output_hc_up.weight");
    if (!ok) return false;
    hp->n_vocab = (int) m->output.ne1;

    for (int il = 0; il < hp->n_layer; ++il) {
        if (!load_layer(m, il)) return false;
    }

    // the MTP block: one more full-attention layer and its head; it drafts the tokens a speculative decode checks
    if (hp->n_layer_all > hp->n_layer) {
        if (hp->n_layer_all > hp->n_layer + 1) return fail("only one MTP block is supported");
        const int im = hp->n_layer;
        if (!load_layer(m, im)) return false;
        char nm[128];
        snprintf(nm, sizeof(nm), "blk.%d.nextn.eh_proj.weight", im);
        ok &= get_w(m, &m->mtp_eh_proj, nm);
        snprintf(nm, sizeof(nm), "blk.%d.nextn.enorm.weight", im);
        ok &= get_f32(m, &m->mtp_enorm, nm, hp->n_embd);
        snprintf(nm, sizeof(nm), "blk.%d.nextn.hnorm.weight", im);
        ok &= get_f32(m, &m->mtp_hnorm, nm, (int64_t) hp->hc * hp->n_embd);
        snprintf(nm, sizeof(nm), "blk.%d.nextn.hc_head_norm.weight", im);
        ok &= get_f32(m, &m->mtp_head_norm, nm, (int64_t) hp->hc * hp->n_embd);
        snprintf(nm, sizeof(nm), "blk.%d.nextn.hc_head_down.weight", im);
        ok &= get_w(m, &m->mtp_head_down, nm);
        snprintf(nm, sizeof(nm), "blk.%d.nextn.hc_head_up.weight", im);
        ok &= get_w(m, &m->mtp_head_up, nm);
        if (!ok) return fail("the MTP block is incomplete");
    }

    // vocabulary
    const gguf_kv * tk = gguf_find_kv(&m->file, "tokenizer.ggml.tokens");
    if (!tk || tk->type != GV_ARR || tk->arr_type != GV_STR) return fail("missing tokenizer.ggml.tokens");
    m->tok_str = malloc(tk->arr_n * sizeof(*m->tok_str));
    m->tok_len = malloc(tk->arr_n * sizeof(*m->tok_len));
    const uint8_t * p = tk->data;
    for (uint64_t i = 0; i < tk->arr_n; ++i) {
        uint64_t n;
        memcpy(&n, p, 8);
        m->tok_str[i] = p + 8;
        m->tok_len[i] = (uint32_t) n;
        p += 8 + n;
    }
    return true;
}

void model_free(model * m) {
    free(m->tok_str);
    free(m->tok_len);
    gguf_close(&m->file);
}

// GPT-2 maps each byte to a printable code point; this undoes it
static int unicode_to_byte(uint32_t cp) {
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) return (int) cp;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) continue;
        if (cp == (uint32_t) (256 + n)) return b;
        ++n;
    }
    return -1;
}

int model_token_text(const model * m, int tok, char * out, int cap) {
    if (tok < 0 || tok >= m->hp.n_vocab) return 0;
    const uint8_t * s = m->tok_str[tok];
    const uint32_t len = m->tok_len[tok];
    int o = 0;
    for (uint32_t i = 0; i < len && o < cap - 1;) {
        uint32_t cp;
        int nb;
        if (s[i] < 0x80) { cp = s[i]; nb = 1; }
        else if ((s[i] & 0xE0) == 0xC0) { cp = s[i] & 0x1F; nb = 2; }
        else if ((s[i] & 0xF0) == 0xE0) { cp = s[i] & 0x0F; nb = 3; }
        else { cp = s[i] & 0x07; nb = 4; }
        for (int j = 1; j < nb && i + j < len; ++j) cp = (cp << 6) | (s[i + j] & 0x3F);
        const int b = unicode_to_byte(cp);
        if (b >= 0) {
            out[o++] = (char) b;
        } else {
            // special tokens are stored as plain text
            for (int j = 0; j < nb && o < cap - 1; ++j) out[o++] = (char) s[i + j];
        }
        i += nb;
    }
    out[o] = 0;
    return o;
}

bool seq_init(seq_state * s, const model * m, int n_ctx) {
    const hparams * hp = &m->hp;
    memset(s, 0, sizeof(*s));
    s->n_ctx = n_ctx;
    int n_attn = 0;
    for (int il = 0; il < hp->n_layer; ++il) n_attn += !m->layers[il].recurrent;
    const size_t kv = (size_t) n_attn * n_ctx * hp->n_head_kv * hp->head_dim;
    s->kv_k = calloc(kv, sizeof(float));
    s->kv_v = calloc(kv, sizeof(float));
    s->gdn_conv = calloc((size_t) hp->n_layer * (hp->d_conv - 1) * hp->conv_dim, sizeof(float));
    s->gdn_state = calloc((size_t) hp->n_layer * hp->n_v_heads * hp->d_state * hp->d_state, sizeof(float));
    s->ple_hist = calloc((size_t) (hp->ple_kernel - 1) * hp->ple_ngram * hp->hc * hp->n_embd, sizeof(float));
    for (int i = 0; i < MAX_NGRAM; ++i) s->prev_tok[i] = -1;
    return s->kv_k && s->kv_v && s->gdn_conv && s->gdn_state && s->ple_hist;
}

void seq_free(seq_state * s) {
    free(s->kv_k);
    free(s->kv_v);
    free(s->gdn_conv);
    free(s->gdn_state);
    free(s->ple_hist);
}
