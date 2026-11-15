//
// Created by angryduck001 on 29.10.2026.
//

#ifndef SINFERENCE_MODEL_CONFIG_H
#define SINFERENCE_MODEL_CONFIG_H

#include <ostream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <cstring>
#include <iostream>

#include "model-quantization.hpp"

struct Config {
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
};

template <typename T = float>
struct MatrixTransformerWeights {
    using matrix_view_t = typename TensorTrait<T>::matrix_view_t; // QuantizedMatrix or matrix_view
    using tensor3d_view_t = typename TensorTrait<T>::tensor3d_view_t; // QuantizedTensor3D or tensor3d_view

    // token embedding table
    matrix_view token_embedding_table; // (vocab_size, dim)
    matrix_view_t q_tokens; // (vocab_size, dim) only for quantization!
    std::vector<float> token_embedding_table_buffer_; // only for quantization!

    // weights for rmsnorm
    matrix_view rms_att_weight; // (layer, dim) rmsnorm weights
    matrix_view rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    tensor3d_view_t wq; // (layer, dim, n_heads * head_size)
    tensor3d_view_t wk; // (layer, dim, n_kv_heads * head_size)
    tensor3d_view_t wv; // (layer, dim, n_kv_heads * head_size)
    tensor3d_view_t wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    tensor3d_view_t w1; // (layer, hidden_dim, dim) gate
    tensor3d_view_t w2; // (layer, dim, hidden_dim) down
    tensor3d_view_t w3; // (layer, hidden_dim, dim) up
    // final rmsnorm
    vector_view rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    matrix_view_t wcls; // (vocab_size, dim)
};


struct RunState {
    std::vector<float> buffer_; // the main buffer for much statements
    std::vector<float> matrix_buffer_; // the main buffer for matrix statements
    std::vector<float> eval_buffer_; // evaluate fcr fci freq buffer

    // current wave of activations
    vector_view x; // activation at current time stamp (dim,)
    vector_view xb; // same, but inside a residual branch (dim,)
    vector_view xb2; // an additional buffer just for convenience (dim,)
    vector_view hb; // buffer for hidden dimension in the ffn (hidden_dim,) gate
    vector_view hb2; // buffer for hidden dimension in the ffn (hidden_dim,) up
    vector_view q; // query (dim,)
    vector_view k; // key (dim,)
    vector_view v; // value (dim,)

    matrix_view att; // buffer for scores/attention values (n_heads, seq_len)

    vector_view logits; // output logits

    // kv cache
    tensor3d_view key_cache;   // (layer, seq_len, dim)
    tensor3d_view value_cache; // (layer, seq_len, dim)

    // eval metrics
    matrix_view fcr; // (seq_len, dim) cos x
    matrix_view fci; // (seq_len, dim) sin y
};

template <typename T>
void read_config(const char *binary_filename, Config *config, int *fd, int *version, ssize_t *file_size, int* GS, char **data, MatrixTransformerWeights<T> *weights); // now maybe v0 v1 v2

template <typename T>
void memory_map_weights(MatrixTransformerWeights<T> *w, Config* p, int* version, int GS, float* ptr, int shared_weights);

void mun_map_weights(char *data, const ssize_t *file_size, const int* fd);
void fill_run_state(RunState* s, Config* p);

#endif //SINFERENCE_MODEL_CONFIG_H
