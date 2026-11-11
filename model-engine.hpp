//
// Created by angryduck001 on 29.10.2026.
//

#ifndef SINFERENCE_MODEL_ENGINE_HPP
#define SINFERENCE_MODEL_ENGINE_HPP

#include "model-config.hpp"
#include <cmath>
#include <experimental/simd>
#include <ranges>
#include <algorithm>

using vector_view = std::mdspan<float, std::dextents<size_t, 1>>;
using matrix_view = std::mdspan<float, std::dextents<size_t, 2>>;
using tensor3d_view = std::mdspan<float, std::dextents<size_t, 3>>;

namespace simd_exp = std::experimental;
constexpr size_t simd_size = simd_exp::native_simd<float>::size();

static void rms_norm(vector_view o, vector_view x, vector_view weight, int size);
void safe_softmax(vector_view x, size_t size);
static void matmul(vector_view xout, vector_view x, const matrix_view &weight, int n, int d);
static void residual_connection(vector_view x, vector_view xb, int n);
static void swi_glu(vector_view hb, vector_view hb2, int d);
void eval_init(std::vector<float>* eval_buffer_, matrix_view& fcr, matrix_view& fci, int head_size, int n, int max_seq_len);
void rope(vector_view q, vector_view k, vector_view fcr, vector_view fci, int head_size, int n_heads, int n_kv_heads);
void multi_head_attention(matrix_view att, matrix_view key_cache, matrix_view value_cache, vector_view q, vector_view xb, int head_size, int n_heads, int kv_dim, int kv_mul, int max_seq_len, int pos);
void forward(const Config* p, const MatrixTransformerWeights* w, RunState* s, int head_size, int kv_dim, int kv_mul, int token, int pos);

#endif //SINFERENCE_MODEL_ENGINE_HPP
