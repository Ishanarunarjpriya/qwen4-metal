// Text -> token ids for Qwen4 (GPT-2 style byte-level BPE, "qwen4" pre-tokenizer), matching llama.cpp:
// special tokens are cut out first (longest first), the rest is split into words by the Qwen3.5 rules,
// each word is byte-encoded and looked up whole, else merged by BPE rank.
#pragma once

#include "model.h"
#include <stdbool.h>
#include <stddef.h>

typedef struct tokenizer tokenizer;

tokenizer * tok_create(const model * m);
void        tok_free(tokenizer * t);

// encodes len bytes of text; parse_special: recognize control tokens such as <|im_start|> in the text.
// writes at most cap ids and returns the total count (call again with a bigger buffer if it exceeds cap)
int tok_encode(const tokenizer * t, const char * text, size_t len, bool parse_special, int * out, int cap);

// id of the token whose text is exactly s (raw, as stored in the vocabulary), or -1
int tok_find(const tokenizer * t, const char * s);
