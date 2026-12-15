// The Qwen4 chat template in C. The source of truth is the Jinja template in the GGUF
// (tokenizer.chat_template); this file renders the same text for system, user, assistant and tool
// messages, for the tools block and for the assistant generation prompt.
#include "chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char * TOOLS_HEAD =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
static const char * TOOLS_TAIL =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
    "</parameter>\n</function>\n</tool_call>";

static bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// Jinja's trim filter: strip ASCII whitespace at both ends
static void trim_span(const char ** s, size_t * n) {
    while (*n && is_space(**s)) { (*s)++; (*n)--; }
    while (*n && is_space((*s)[*n - 1])) (*n)--;
}

static void add_trimmed(sbuf * b, const char * s, size_t n) {
    trim_span(&s, &n);
    sb_add(b, s, n);
}

// a message content: a string, or an array of parts (text parts are joined, media become markers)
static void add_content(sbuf * b, const js_value * content) {
    if (!content) return;
    if (content->type == JS_STR) { sb_add(b, content->str, content->len); return; }
    if (content->type != JS_ARR) return;
    for (const js_value * item = content->first; item; item = item->next) {
        if (item->type == JS_STR) { sb_add(b, item->str, item->len); continue; }
        const char * type = js_string(js_get(item, "type"), "");
        if (strcmp(type, "text") == 0) {
            const js_value * t = js_get(item, "text");
            if (t && t->type == JS_STR) sb_add(b, t->str, t->len);
        } else if (strcmp(type, "image") == 0 || strcmp(type, "image_url") == 0) {
            sb_puts(b, "<|vision_start|><|image_pad|><|vision_end|>");
        } else if (strcmp(type, "video") == 0 || strcmp(type, "video_url") == 0) {
            sb_puts(b, "<|vision_start|><|video_pad|><|vision_end|>");
        } else if (strcmp(type, "audio") == 0 || strcmp(type, "audio_url") == 0) {
            sb_puts(b, "<|audio_start|><|audio_pad|><|audio_end|>");
        }
    }
}

// one tool spec: {"type": "function", "function": {...}}, as the template's tojson makes it
static void add_tool(sbuf * b, const js_value * tool) {
    const js_value * fn = js_get(tool, "function");
    const char * type = js_string(js_get(tool, "type"), "");
    if (strcmp(type, "function") == 0 && fn) {
        char * s;
        size_t n;
        s = js_dump(tool, &n);
        sb_add(b, s, n);
        free(s);
        return;
    }
    sb_puts(b, "{\"type\": \"function\", \"function\": ");
    const js_value * body = fn ? fn : tool;
    char * s;
    size_t n;
    s = js_dump(body, &n);
    sb_add(b, s, n);
    free(s);
    sb_puts(b, "}");
}

static void add_tools(sbuf * b, const js_value * tools) {
    sb_puts(b, TOOLS_HEAD);
    for (const js_value * t = tools ? tools->first : NULL; t; t = t->next) {
        add_tool(b, t);
        sb_puts(b, "\n");
    }
    sb_puts(b, TOOLS_TAIL);
}

// a parameter value: written as it is when it is a string, else as JSON (the template's tojson branch)
static void add_arg_value(sbuf * b, const char * s, size_t n) {
    trim_span(&s, &n);
    js_value * v = js_parse(s, n);
    if (v) {
        char * d;
        size_t dn;
        d = js_dump(v, &dn);
        sb_add(b, d, dn);
        free(d);
        js_free(v);
        return;
    }
    sb_js_str(b, s, n);
}

static void add_tool_calls(sbuf * b, const js_value * calls) {
    for (const js_value * c = calls ? calls->first : NULL; c; c = c->next) {
        const js_value * fn = js_get(c, "function");
        const js_value * src = fn ? fn : c;
        const char * name = js_string(js_get(src, "name"), "");
        const js_value * args = js_get(src, "arguments");

        char * args_text = NULL;
        size_t args_len = 0;
        if (args && args->type == JS_STR) args_text = args->str, args_len = args->len;
        else if (args && (args->type == JS_OBJ || args->type == JS_ARR)) args_text = js_dump(args, &args_len);

        js_value * obj = args_text && args_len ? js_parse(args_text, args_len) : NULL;
        if (obj && obj->type != JS_OBJ) { js_free(obj); obj = NULL; }

        sb_puts(b, "<tool_call>\n<function=");
        sb_puts(b, name);
        sb_puts(b, ">\n");
        for (const js_value * p = obj ? obj->first : NULL; p; p = p->next) {
            sb_puts(b, "<parameter=");
            if (p->key) sb_add(b, p->key, p->key_len);
            sb_puts(b, ">\n");
            if (p->type == JS_STR) sb_add(b, p->str, p->len);
            else {
                char * d;
                size_t dn;
                d = js_dump(p, &dn);
                sb_add(b, d, dn);
                free(d);
            }
            sb_puts(b, "\n</parameter>\n");
        }
        sb_puts(b, "</function>\n</tool_call>");
        js_free(obj);
        if (args && args->type != JS_STR) free(args_text);
    }
}

// The template reorders a run of tool results that follows an assistant message: the results are put in the
// order of the matching tool_call ids. Runs with an unresolved id keep their order.
static void add_messages(sbuf * b, const js_value * messages, bool * last_is_assistant) {
    const int n = js_count(messages);
    int * order = calloc((size_t) (n ? n : 1), sizeof(int));
    int no = 0;
    int i = 0;
    while (i < n) {
        const js_value * msg = js_at(messages, i);
        const char * role = js_string(js_get(msg, "role"), "");
        if (strcmp(role, "tool") != 0) { order[no++] = i++; continue; }

        int end = i;
        while (end < n && strcmp(js_string(js_get(js_at(messages, end), "role"), ""), "tool") == 0) end++;

        // ids of the calls in the nearest assistant message before this run
        const js_value * call_ids = NULL;
        for (int k = i - 1; k >= 0; --k) {
            const js_value * prev = js_at(messages, k);
            if (strcmp(js_string(js_get(prev, "role"), ""), "assistant") == 0) { call_ids = js_get(prev, "tool_calls"); break; }
        }
        int * pos = calloc((size_t) (end - i), sizeof(int));
        bool resolved = true;
        for (int k = i; k < end; ++k) {
            const char * cid = js_string(js_get(js_at(messages, k), "tool_call_id"), NULL);
            pos[k - i] = -1;
            if (!cid || !call_ids) { resolved = false; continue; }
            int at = 0;
            for (const js_value * c = call_ids->first; c; c = c->next, ++at) {
                const char * id = js_string(js_get(c, "id"), NULL);
                if (id && strcmp(id, cid) == 0) { pos[k - i] = at; break; }
            }
            if (pos[k - i] < 0) resolved = false;
        }
        if (!resolved) {
            for (int k = i; k < end; ++k) order[no++] = k;
        } else {
            for (int k = 0; k < end - i; ++k) {   // stable sort by position, the runs are short
                int best = -1;
                for (int j = 0; j < end - i; ++j) {
                    if (pos[j] < 0) continue;
                    if (best < 0 || pos[j] < pos[best]) best = j;
                }
                if (best < 0) break;
                order[no++] = i + best;
                pos[best] = -1;
            }
        }
        free(pos);
        i = end;
    }

    *last_is_assistant = false;
    for (int k = 0; k < no; ++k) {
        const js_value * msg = js_at(messages, order[k]);
        if (k == no - 1) *last_is_assistant = strcmp(js_string(js_get(msg, "role"), ""), "assistant") == 0;
        const char * role = js_string(js_get(msg, "role"), "");
        if (strcmp(role, "developer") == 0) role = "system";
        if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0) {
            sb_puts(b, "<|im_start|>");
            sb_puts(b, role);
            sb_puts(b, "\n");
            add_content(b, js_get(msg, "content"));
            sb_puts(b, "<|im_end|>\n");
        } else if (strcmp(role, "assistant") == 0) {
            const js_value * reasoning = js_get(msg, "reasoning_content");
            if (!reasoning || reasoning->type != JS_STR) reasoning = js_get(msg, "reasoning");
            sb_puts(b, "<|im_start|>assistant\n");
            sb_puts(b, "<think>");
            if (reasoning && reasoning->type == JS_STR) add_trimmed(b, reasoning->str, reasoning->len);
            sb_puts(b, "</think>");
            {
                sbuf c;
                sb_init(&c);
                add_content(&c, js_get(msg, "content"));
                add_trimmed(b, c.p ? c.p : "", c.n);
                free(c.p);
            }
            add_tool_calls(b, js_get(msg, "tool_calls"));
            sb_puts(b, "<|im_end|>\n");
        } else if (strcmp(role, "tool") == 0) {
            sb_puts(b, "<|im_start|>tool\n");
            add_content(b, js_get(msg, "content"));
            sb_puts(b, "\n<|im_end|>\n");
        }
    }
    free(order);
}

static char * g_identity;

void chat_set_identity(const char * text) {
    free(g_identity);
    g_identity = text && *text ? strdup(text) : NULL;
}

// g_identity with every "{date}" replaced by today's date (local time), e.g. "Saturday, 12 December 2026"
static void add_identity(sbuf * b) {
    char date[64];
    const time_t now = time(NULL);
    struct tm lt;
    localtime_r(&now, &lt);
    strftime(date, sizeof(date), "%A, %d %B %Y", &lt);
    const char * p = g_identity;
    for (const char * q; (q = strstr(p, "{date}")); p = q + 6) {
        sb_add(b, p, (size_t) (q - p));
        sb_puts(b, date);
    }
    sb_puts(b, p);
}

char * chat_render(const js_value * messages, const js_value * tools, const char * effort, bool gen_prompt, size_t * len) {
    if (!effort) effort = "high";
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "<|im_start|>system\nReasoning effort is set to ");
    sb_puts(&b, effort);
    sb_puts(&b, ".");
    if (g_identity) {
        sb_puts(&b, "\n\n");
        add_identity(&b);
    }
    if (tools && tools->type == JS_ARR && tools->first) {
        sb_puts(&b, "\n\n");
        add_tools(&b, tools);
    }
    sb_puts(&b, "<|im_end|>\n");
    bool last_assistant = false;
    if (messages) add_messages(&b, messages, &last_assistant);
    if (gen_prompt && !last_assistant) {
        sb_puts(&b, "<|im_start|>assistant\n");
        sb_puts(&b, "<think>");
        if (strcmp(effort, "off") == 0) sb_puts(&b, "</think>");
    } else if (last_assistant) {
        // the request ends with an assistant message: the model continues it, so the message stays open.
        // llama.cpp drops everything after that message's text, which is <|im_end|> and the newline.
        while (b.n && b.p[b.n - 1] == '\n') b.n--;
        static const char * END = "<|im_end|>";
        const size_t el = strlen(END);
        if (b.n >= el && memcmp(b.p + b.n - el, END, el) == 0) b.n -= el;
        b.p[b.n] = 0;
    }
    return sb_take(&b, len);
}

const char * chat_effort(const js_value * req) {
    const char * e = js_string(js_get(req, "reasoning_effort"), NULL);
    const js_value * kw = js_get(req, "chat_template_kwargs");
    if (!e && kw) e = js_string(js_get(kw, "reasoning_effort"), NULL);
    const js_value * et = kw ? js_get(kw, "enable_thinking") : NULL;
    if (!et) et = js_get(req, "enable_thinking");
    if (et && !js_bool(et, true)) return "off";
    if (!e) return "high";
    // other clients' names (Unsloth Studio, OpenAI): Qwen4 knows off / low / high / xhigh
    if (!strcmp(e, "none")) return "off";
    if (!strcmp(e, "minimal")) return "low";
    if (!strcmp(e, "max")) return "xhigh";
    if (strcmp(e, "high") && strcmp(e, "low") && strcmp(e, "xhigh") && strcmp(e, "off")) return "high";
    return e;
}

// ---- reply side

static const char * find_sub(const char * s, size_t n, const char * pat) {
    const size_t m = strlen(pat);
    if (m == 0 || n < m) return NULL;
    for (size_t i = 0; i + m <= n; ++i) if (memcmp(s + i, pat, m) == 0) return s + i;
    return NULL;
}

// skips spaces and one newline
static const char * skip_ws(const char * s, const char * end) {
    while (s < end && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) s++;
    return s;
}

void chat_calls_free(chat_call * calls, int n) {
    for (int i = 0; i < n; ++i) { free(calls[i].name); free(calls[i].arguments); }
    free(calls);
}

int chat_parse_tool_calls(const char * text, size_t len, chat_call ** out) {
    *out = NULL;
    const char * end = text + len;
    chat_call * calls = NULL;
    int n = 0, cap = 0;

    const char * p = text;
    while ((p = find_sub(p, (size_t) (end - p), "<tool_call>"))) {
        const char * body = p + 11;
        const char * close = find_sub(body, (size_t) (end - body), "</tool_call>");
        if (!close) break;
        const char * q = skip_ws(body, close);
        if (close - q < 10 || memcmp(q, "<function=", 10) != 0) { p = close + 12; continue; }
        q += 10;
        const char * name_end = q;
        while (name_end < close && *name_end != '>') name_end++;
        if (name_end >= close) { p = close + 12; continue; }
        const char * fstart = name_end + 1;
        const char * fend = find_sub(fstart, (size_t) (close - fstart), "</function>");
        if (!fend) fend = close;

        if (n == cap) {
            cap = cap ? cap * 2 : 4;
            calls = realloc(calls, (size_t) cap * sizeof(chat_call));
        }
        chat_call * c = &calls[n++];
        c->name = malloc((size_t) (name_end - q) + 1);
        memcpy(c->name, q, (size_t) (name_end - q));
        c->name[name_end - q] = 0;
        sbuf args;
        sb_init(&args);
        sb_puts(&args, "{");
        bool first = true;
        const char * r = fstart;
        while (r < fend) {
            r = skip_ws(r, fend);
            if (fend - r < 11 || memcmp(r, "<parameter=", 11) != 0) break;
            const char * k = r + 11;
            const char * key_end = k;
            while (key_end < fend && *key_end != '>') key_end++;
            if (key_end >= fend) break;
            const char * vstart = skip_ws(key_end + 1, fend);
            const char * vend = find_sub(vstart, (size_t) (fend - vstart), "</parameter>");
            if (!vend) vend = fend;
            const char * v = vstart;
            size_t vn = (size_t) (vend - vstart);
            while (vn && (v[vn - 1] == '\n' || v[vn - 1] == '\r' || v[vn - 1] == ' ' || v[vn - 1] == '\t')) vn--;
            if (!first) sb_puts(&args, ", ");
            first = false;
            sb_js_str(&args, k, (size_t) (key_end - k));
            sb_puts(&args, ": ");
            add_arg_value(&args, v, vn);
            r = vend + 12;
        }
        sb_puts(&args, "}");
        c->arguments = sb_take(&args, NULL);
        p = close + 12;
    }
    if (!n) { free(calls); calls = NULL; }
    *out = calls;
    return n;
}
