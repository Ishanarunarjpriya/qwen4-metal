// An OpenAI-compatible HTTP server for one Qwen4 model: /v1/chat/completions (with SSE streaming and tool
// calls), /v1/models, /health and /apply-template (the rendered prompt, for checking against llama.cpp).
#pragma once

#include "gpu.h"
#include "model.h"
#include "tokenizer.h"

// the DFlash2 draft the server will use (Q4M_DFLASH=1 or a path; off by default), NULL for none; and the row states it keeps per check
const char * server_dflash_path(void);
int          server_keep_rows(void);

// serves until the process is stopped; n_ctx is the context length of the gpu_ctx
int server_run(const model * m, tokenizer * t, gpu_ctx * g, int n_ctx, int port);
