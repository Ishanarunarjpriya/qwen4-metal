// Runs a prompt through llama.cpp on the CPU and writes intermediate tensors, so the engine can be checked step by step.
//   ref_dump <model-00001-of-N.gguf> <out-dir> <prompt>
// Writes <out-dir>/tokens.txt and one <name>.bin per tensor: int32 ne[4], then the f32 (or i32) values.
// Kept: every contiguous f32/i32 tensor of layers 0, 1, 3 and 40, every l_last-N, and the tensors with no layer.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string g_dir;

static int layer_of(const char * name) {
    const char * dash = strrchr(name, '-');
    if (!dash || !dash[1]) return -1;
    char * end;
    long v = strtol(dash + 1, &end, 10);
    return *end == 0 ? (int) v : -1;
}

static bool wanted(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return false;
    if (!ggml_is_contiguous(t)) return false;
    if (strncmp(t->name, "l_last-", 7) == 0) return true;
    const int il = layer_of(t->name);
    return il == -1 || il == 0 || il == 1 || il == 3 || il == 40;
}

static bool cb_eval(ggml_tensor * t, bool ask, void *) {
    if (ask) return wanted(t);
    if (!wanted(t)) return true;

    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());

    std::string fn = t->name;
    for (char & c : fn) if (c == '/' || c == ' ' || c == '(' || c == ')') c = '_';
    FILE * f = fopen((g_dir + "/" + fn + ".bin").c_str(), "wb");
    if (!f) return true;
    int32_t ne[4] = { (int32_t) t->ne[0], (int32_t) t->ne[1], (int32_t) t->ne[2], (int32_t) t->ne[3] };
    fwrite(ne, sizeof(ne), 1, f);
    fwrite(buf.data(), 1, buf.size(), f);
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.gguf> <out-dir> <prompt>\n", argv[0]);
        return 2;
    }
    g_dir = argv[2];
    const std::string prompt = argv[3];

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);
    std::vector<llama_token> toks(n);
    llama_tokenize(vocab, prompt.c_str(), prompt.size(), toks.data(), n, true, true);

    FILE * tf = fopen((g_dir + "/tokens.txt").c_str(), "w");
    for (llama_token t : toks) fprintf(tf, "%d\n", t);
    fclose(tf);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = n;
    cp.n_ubatch = n;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, i, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }

    // greedy next token after the prompt, as a quick end-to-end check
    const float * logits = llama_get_logits_ith(ctx, n - 1);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    int best = 0;
    for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
    char piece[64] = {0};
    llama_token_to_piece(vocab, best, piece, sizeof(piece) - 1, 0, true);
    printf("%d tokens, next token %d '%s' (logit %.4f)\n", n, best, piece, logits[best]);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
