//
// Created by angryduck001 on 29.10.2026.
//

#include "model-engine.hpp"

static void rms_norm(vector_view o, vector_view x, vector_view weight, const float size) {
    float ss = 0.0f;

    constexpr size_t simd_size = simd_exp::native_simd<float>::size();
    simd_exp::native_simd<float> ss_acc(0.0f); // ss simd accumulator

    size_t j = 0;

    for (; j + simd_size <= size; j += simd_size) {
        simd_exp::native_simd<float> vec;
        vec.copy_from(x.data_handle() + j, simd_exp::element_aligned);

        ss_acc += vec * vec;
    }

    ss += simd_exp::reduce(ss_acc, std::plus<>());

    for (; j < size; ++j) {
        ss += x[j] * x[j];
    }

    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / std::sqrtf(ss);

    const simd_exp::native_simd<float> ss_vec(ss);

    j = 0;

    for (; j + simd_size <= size; j += simd_size) {
        simd_exp::native_simd<float> vec_x;
        vec_x.copy_from(x.data_handle() + j, simd_exp::element_aligned);

        simd_exp::native_simd<float> vec_weight;
        vec_weight.copy_from(weight.data_handle() + j, simd_exp::element_aligned);

        simd_exp::native_simd<float> vec_o = (vec_x * ss_vec) * vec_weight;

        vec_o.copy_to(o.data_handle() + j, simd_exp::element_aligned);
    }

    for (; j < size; ++j) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void forward(Config* p, MatrixTransformerWeights* w, RunState* s, int token, int pos) {
    s->x = vector_view(std::submdspan(w->token_embedding_table, pos, std::full_extent).data_handle(), p->dim);

    for (unsigned long long l = 0; l < p->n_layers; l++) {
        rms_norm(s->xb, s->x, vector_view(std::submdspan(w->rms_att_weight, l, std::full_extent).data_handle(), p->dim), static_cast<float>(p->dim));
    }
}