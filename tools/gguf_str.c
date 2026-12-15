// prints one metadata string from a GGUF file, verbatim (no escaping, no truncation)
//   build/gguf_str <model-00001-of-N.gguf> tokenizer.chat_template
#include "../src/gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> <key>\n", argv[0]);
        return 2;
    }
    gguf_model g;
    if (!gguf_open(&g, argv[1])) return 1;
    const gguf_kv * kv = gguf_find_kv(&g, argv[2]);
    if (!kv) { fprintf(stderr, "no key %s\n", argv[2]); return 1; }
    if (kv->type != GV_STR) { fprintf(stderr, "%s is not a string\n", argv[2]); return 1; }
    uint64_t n;
    memcpy(&n, kv->data, 8);
    fwrite(kv->data + 8, 1, n, stdout);
    fputc('\n', stdout);
    gguf_close(&g);
    return 0;
}
