// llama.cpp reference for long prompts: tokenizes a text file, keeps the first n tokens, runs them on the CPU in
// batches and writes tokens.txt and logits.bin (the last token's logits) to the output directory.
#include "llama.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s <model.gguf> <text-file> <n-tokens> <out-dir>\n", argv[0]); return 2; }
    std::ifstream in(argv[2]);
    std::stringstream ss; ss << in.rdbuf();
    const std::string text = ss.str();
    const int n_want = atoi(argv[3]);
    const std::string dir = argv[4];

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_all = -llama_tokenize(vocab, text.c_str(), text.size(), NULL, 0, true, true);
    std::vector<llama_token> toks(n_all);
    llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), n_all, true, true);
    const int n = n_want < n_all ? n_want : n_all;
    toks.resize(n);

    FILE * tf = fopen((dir + "/tokens.txt").c_str(), "w");
    for (llama_token t : toks) fprintf(tf, "%d\n", t);
    fclose(tf);
    if (argc > 5) { printf("%d tokens written\n", n); return 0; }   // tokenize only

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 64;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 10;
    cp.n_threads_batch = 10;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    for (int i0 = 0; i0 < n; i0 += 512) {
        const int i1 = i0 + 512 < n ? i0 + 512 : n;
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        for (int i = i0; i < i1; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
            const llama_pos pos = i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, i - i0, i == n - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        llama_batch_ext_free(batch);
        fprintf(stderr, "%d / %d\n", i1, n);
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    FILE * lf = fopen((dir + "/logits.bin").c_str(), "wb");
    fwrite(logits, sizeof(float), n_vocab, lf);
    fclose(lf);
    int best = 0;
    for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
    char piece[64] = {0};
    llama_token_to_piece(vocab, best, piece, sizeof(piece) - 1, 0, true);
    printf("%d tokens, next token %d '%s' (logit %.4f)\n", n, best, piece, logits[best]);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
