# Qwen 4 35B-A3B (`qwen4exp`): what the engine must compute

Reference: llama.cpp `src/models/qwen4exp.cpp` (commit 882b189). Sizes come from the GGUF metadata (`./q4m info`).

## Per-token data flow

```
tok -> token_embd -> residual R = hc copies of the embedding   [n_embd, hc]
for each of 40 trunk layers:
    if PLE layer:   R = PLE(R)                                    (engram, one layer)
    mix, inj = HC_MIX(R, hc_attn_*)                               [n_embd]
    out = (layer is linear) ? GDN(mix) : GATED_ATTN(mix)
    R  += out * 2*sigmoid(inj)  (per stream)
    mix, inj = HC_MIX(R, hc_ffn_*)
    out = MOE(mix) + sigmoid(w_sh . mix) * SHARED_FFN(mix)
    R  += out * 2*sigmoid(inj)
h = HC_MIX(R, hc_head_*)  (this is the output norm)
logits = output . h
```

## Blocks

- HC_MIX(x): grouped RMSNorm per stream times gamma `[n_embd, hc]` (already 1+w), flatten to `hc*n_embd`;
  `lo = silu(down . xn / hc)`, `inject = inject_w . xn / hc` (down and inject may be one merged matrix);
  `gate = up . lo`; `mixed = mean over streams of xn * sigmoid(gate)`.
- GATED_ATTN (every 4th layer): `wq` gives `[q | gate]` interleaved per head; per-head RMSNorm on q and k;
  IMRoPE (sections from `rope.dimension_sections`); GQA softmax attention; `out = wo . (attn * sigmoid(gate))`.
  QSA sparse selection only matters once the context exceeds `indexer_top_k` tokens. Below that it is plain attention,
  so the indexer can be skipped for short chats.
- GDN (gated delta net, 3 of 4 layers): `qkvz` projection, causal conv1d (kernel `ssm_d_conv`) + silu on qkv,
  L2-norm q and k, `beta = sigmoid(b)`, `g = softplus(a + dt_bias) * ssm_a`, delta-rule state update per value head,
  output RMSNorm times `sigmoid(z)` (Qwen 4 uses sigmoid here, Qwen 3.5 used silu), then `ssm_out`.
- MOE: softmax router over `n_expert`, top `n_expert_used`, SwiGLU experts, plus one gated shared expert.
- PLE / engram: per token, hash the last n tokens (n = 2..ngram_size) with xor of `tok * multiplier`, pick rows
  `hash % vocab[h] + offset[h]` from `per_layer_token_embd` (the 11.5 GB table, only these rows are read).
  `key = ple_key . emb`, `value = ple_value . emb`; gate per stream = sigmoid(signed sqrt(<norm(key), norm(R)> / sqrt(n_embd)));
  then a dilated depthwise causal conv (dilation = ngram_size) over the normed gated value, silu, and
  `R += gated + conv`. EOS resets the n-gram window.

## State kept between tokens

- KV cache for the 10 full-attention layers.
- GDN: conv history (`ssm_d_conv - 1` columns) + the recurrent state matrix, per linear layer.
- PLE: conv history of `(kernel - 1) * ngram_size` steps, plus the last `ngram_size - 1` tokens.

## Chat template (`src/chat.c`)

The template lives in the GGUF (`tokenizer.chat_template`, 11 KB of Jinja). `chat_render(messages, tools, effort,
add_gen_prompt)` produces the same text llama.cpp does:

- a fixed header: `<|im_start|>system\nReasoning effort is set to {effort}.`, then the tools block if any, then `<|im_end|>\n`.
  Effort is `high` by default, `low` / `xhigh` from `reasoning_effort`, or `off` when `enable_thinking` is false
  (then the generation prompt closes the thinking block at once).
- the tools block: `# Tools`, one `{"type": "function", "function": ...}` per tool (Jinja `tojson`: `", "` and
  `": "` separators, `ensure_ascii` off), then the `<tool_call>` format description.
- one block per message: system/user as given, assistant as `<|im_start|>assistant\n` + `` + trimmed reasoning +
  `` + trimmed content + tool calls, tool as `<|im_start|>tool\n` + content + `\n`. A run of tool results is
  reordered to the order of the matching `tool_call_id`s (the template does that too) when all ids resolve.
- if the last message is an assistant message, the generation prompt is left out and the trailing `<|im_end|>`
  is dropped, so the model continues that message (this is what llama.cpp does too).

llama.cpp's `common/jinja` runs the template itself. `tests/chat/*.ref.txt` holds its output for 14 requests
(tools, unicode, number formatting, tool-call arguments, thinking off, effort, tool results out of order);
`tests/tplcheck.sh` compares our text with those byte for byte.

Numbers are re-printed the way llama.cpp and Python do it: integers as integers (wrapping int64), reals in their
shortest round-trip form (`1.5`, `1000.0`, `1.5e-07`) — `src/json.c`.

## Server (`src/server.c`)

Single-threaded HTTP/1.1 on 127.0.0.1, one request at a time (the engine is one sequence):

- `POST /v1/chat/completions`: render, `tok_encode(..., parse_special = true)`, `gpu_forward_batch` for the prompt,
  then `gpu_forward` per token with top-k/top-p sampling. Streams SSE (`content` deltas, `reasoning_content`
  deltas before ``, one `tool_calls` delta at the end) or answers in one JSON body. Stops on the eos token
  (`<|im_end|>`), a stop string, or `max_tokens`.
- `GET /v1/models`, `GET /health`, `POST /apply-template` (the rendered prompt, for the template check).
- `src/chat.c` parses `<tool_call><function=name><parameter=k>v</parameter>...` back into OpenAI tool calls;
  values that are JSON objects, arrays, numbers, `true` or `null` stay JSON, the rest become strings.
- `GET /` serves the chat page (`web/index.html`, embedded in the binary by the Makefile).

## Prompt cache (`src/server.c` + `gpu_state` in `src/gpu.c`)

After a request the server keeps one `seq_cache`: the tokens it fed (prompt + reply), the logits after the last of
them, and a `gpu_state` snapshot. A snapshot holds only the state that cannot be recomputed by feeding tokens
again: the GDN recurrent state and conv history, the engram conv history, the engram n-gram window and the
position (~45 MB). The attention cache is not copied: cells at or after the saved position are overwritten by the
next tokens, and a sparse-attention block that ends after it is pooled again from its raw keys, so a rollback
inside a block is safe.

The next request reuses the snapshot only when its prompt starts with the whole saved sequence. Then the GPU
continues from that point instead of reading the prefix again (log line: `54 prompt (38 cached) + 11 tokens`).
Any other change of the old messages resets the sequence and reads the whole prompt.

## Plan

1. Done: reference CPU forward pass (`src/forward.c`), within rounding noise of llama.cpp at every layer
   (`q4m ref`), 1.4 tok/s.
2. Done: Metal matvec kernels for every type in the file (`src/kernels.metal`, `q4m mvtest`), 75-130 GB/s.
3. Done: the whole token on the GPU in one command buffer. Remaining kernels: grouped RMSNorm, HC mix/combine,
   GDN conv + delta step, RoPE + attention, router softmax/top-8 (expert ids stay on the GPU), SwiGLU, PLE.
   The CPU only hashes the engram rows (16 x 72 bytes) and samples the next token.
4. Memory: never bind the 14 GB expert tensors to the GPU (Metal would make them all resident, which is how
   llama.cpp runs out of memory). Dense weights (~3 GB) live in GPU buffers; experts go through a fixed-size slot
   cache (1.4 MB per expert) filled from the SSD with pread, with the router's choice known one layer ahead.
