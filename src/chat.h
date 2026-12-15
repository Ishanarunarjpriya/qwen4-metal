// The Qwen4 chat template, ported from the Jinja template in the GGUF (`tokenizer.chat_template`):
// a fixed system header, one <|im_start|> block per message, and the assistant generation prompt.
#pragma once

#include "json.h"

#include <stdbool.h>
#include <stddef.h>

// Renders an OpenAI-style request into prompt text.
//   messages    JSON array of {role, content, reasoning_content?, tool_calls?, tool_call_id?}
//   tools       JSON array of tool specs, or NULL
//   effort      reasoning effort: "high" (default), "low", "xhigh" or "off" (no thinking block)
//   gen_prompt  add the assistant generation prompt at the end
// Returns malloc'ed text, NUL terminated; *len gets its length. NULL on a bad message role.
// Text added to the first system block (after the reasoning-effort line), or NULL for none (the default, and what
// the chat template itself renders). "{date}" in it becomes today's date when rendering. The server sets this.
void   chat_set_identity(const char * text);
char * chat_render(const js_value * messages, const js_value * tools, const char * effort, bool gen_prompt, size_t * len);

// The reasoning effort of a request: reasoning_effort (top level or in chat_template_kwargs), with
// enable_thinking = false meaning "off". Default "high". Points into the request.
const char * chat_effort(const js_value * req);

// ---- the reply side of the template

typedef struct {
    char * name;
    char * arguments;   // JSON object text: {"key": value, ...}
} chat_call;

// Parses <tool_call><function=name><parameter=k>v</parameter></function></tool_call> blocks out of text.
// Returns the number of calls (0 if none); *out gets a malloc'ed array (free with chat_calls_free).
int  chat_parse_tool_calls(const char * text, size_t len, chat_call ** out);
void chat_calls_free(chat_call * calls, int n);
