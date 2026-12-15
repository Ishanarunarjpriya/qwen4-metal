// Checks our dequantizers bit for bit against ggml's on random blocks.
// Two inputs per type: raw random bytes, and real values quantized by ggml.

#include "../src/gguf.h"
#include "../src/quant.h"

#include "ggml.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t) rng;
}

static bool same(float a, float b) {
    if (isnan(a) || isnan(b)) return isnan(a) && isnan(b);
    return a == b;
}

static int compare(uint32_t t, const uint8_t * buf, int64_t n, float * ours, float * ref, const char * what) {
    if (!dequant_row(t, buf, ours, n)) {
        printf("  %-8s %s: dequant_row refused\n", gtype_name(t), what);
        return 1;
    }
    ggml_to_float_t to_float = ggml_get_type_traits((enum ggml_type) t)->to_float;
    if (to_float) {
        to_float(buf, ref, n);
    } else if (t == GT_F32) {
        memcpy(ref, buf, n * sizeof(float));
    } else {
        printf("  %-8s ggml has no to_float\n", gtype_name(t));
        return 1;
    }
    int64_t bad = 0, first = -1;
    for (int64_t i = 0; i < n; ++i) {
        if (!same(ours[i], ref[i])) { if (first < 0) first = i; ++bad; }
    }
    if (bad) {
        printf("  %-8s %s: %lld of %lld differ, first at %lld: ours %g, ggml %g\n", gtype_name(t), what,
               (long long) bad, (long long) n, (long long) first, ours[first], ref[first]);
        return 1;
    }
    return 0;
}

int main(void) {
    const uint32_t types[] = { GT_F32, GT_F16, GT_BF16, GT_Q8_0, GT_Q4_K, GT_Q5_K, GT_Q6_K,
                               GT_IQ3_XXS, GT_IQ3_S, GT_IQ4_NL, GT_IQ4_XS };
    const int64_t n = 256 * 64;
    const int64_t rows = 4;

    ggml_quantize_init(GGML_TYPE_IQ3_XXS);
    ggml_quantize_init(GGML_TYPE_IQ3_S);

    float * src  = malloc(n * rows * sizeof(float));
    float * ours = malloc(n * rows * sizeof(float));
    float * ref  = malloc(n * rows * sizeof(float));
    uint8_t * buf = malloc(n * rows * 4);

    int fails = 0;
    for (size_t k = 0; k < sizeof(types) / sizeof(types[0]); ++k) {
        const uint32_t t = types[k];
        const uint64_t bytes = gtype_row_bytes(t, n);
        if (bytes != ggml_row_size((enum ggml_type) t, n)) {
            printf("  %-8s row size mismatch: ours %llu, ggml %zu\n", gtype_name(t), (unsigned long long) bytes,
                   ggml_row_size((enum ggml_type) t, n));
            ++fails;
            continue;
        }

        for (uint64_t i = 0; i < bytes; ++i) buf[i] = (uint8_t) rnd();
        int f = compare(t, buf, n, ours, ref, "random bytes");

        // gaussian-ish values with a few outliers, like real weights
        for (int64_t i = 0; i < n * rows; ++i) {
            float u = 0;
            for (int j = 0; j < 4; ++j) u += (rnd() / 4294967296.0f) - 0.5f;
            src[i] = u * 0.05f * ((rnd() % 97 == 0) ? 8.0f : 1.0f);
        }
        ggml_quantize_chunk((enum ggml_type) t, src, buf, 0, rows, n, NULL);
        f |= compare(t, buf, n * rows, ours, ref, "quantized");

        printf("%-8s %s\n", gtype_name(t), f ? "FAIL" : "ok (bit-exact)");
        fails += f;
    }

    free(src); free(ours); free(ref); free(buf);
    printf(fails ? "\n%d type(s) failed\n" : "\nall types match ggml\n", fails);
    return fails ? 1 : 0;
}
