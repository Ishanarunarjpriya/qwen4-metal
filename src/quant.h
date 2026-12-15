// Reference (scalar CPU) dequantization of ggml block formats to f32.
// These define the ground truth the Metal kernels are tested against.
#pragma once

#include <stdbool.h>
#include <stdint.h>

// true if this engine can decode type t
bool quant_supported(uint32_t t);

// decodes n values (a multiple of the type's block size) from src into dst; returns false for unsupported types
bool dequant_row(uint32_t t, const void * src, float * dst, int64_t n);

float fp16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t h);

uint16_t f32_to_fp16(float x);
// n values (a multiple of 32) to n / 32 blocks of iq4_nl (18 bytes each)
void quant_iq4_nl_row(const float * x, uint8_t * out, int64_t n);
