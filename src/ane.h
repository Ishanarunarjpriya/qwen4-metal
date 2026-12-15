// Matrix products on the Neural Engine through Core ML: one compiled model per weight matrix (made by
// tools/ane_build.py), y[T][N] = x[T][K] W^T for a fixed T, reading and writing the caller's f32 memory.
#pragma once
#include <stdbool.h>

typedef struct ane_model ane_model;

ane_model * ane_load(const char * path);   // a .mlmodelc directory; NULL if it cannot be loaded
bool        ane_run(ane_model * a, const float * x, float * y, int T, int K, int N);
void        ane_free(ane_model * a);
