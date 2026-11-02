//
// Created by angryduck001 on 29.10.2026.
//

#include "model-engine.hpp"

static void rms_norm(vector_view o, vector_view x, vector_view weight, const float size) {
    simd_exp::native_simd<float> ss_acc(0.0f); // ss simd accumulator

    const float *x_base_pointer = x.data_handle();
    const float *weight_base_pointer = weight.data_handle();

    size_t j = 0;

    for (; j + simd_size <= size; j += simd_size) {
        simd_exp::native_simd<float> vec;
        vec.copy_from(x_base_pointer + j, simd_exp::element_aligned);

        ss_acc = simd_exp::fma(vec, vec, ss_acc);
    }

    float ss = simd_exp::reduce(ss_acc, std::plus<>());

    for (; j < size; ++j) {
        ss += x_base_pointer[j] * x_base_pointer[j];
    }

    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / std::sqrtf(ss);

    const simd_exp::native_simd<float> ss_vec(ss);

    j = 0;

    for (; j + simd_size <= size; j += simd_size) {
        simd_exp::native_simd<float> vec_x;
        vec_x.copy_from(x_base_pointer + j, simd_exp::element_aligned);

        simd_exp::native_simd<float> vec_weight;
        vec_weight.copy_from(weight_base_pointer + j, simd_exp::element_aligned);

        simd_exp::native_simd<float> vec_o = (vec_x * ss_vec) * vec_weight;

        vec_o.copy_to(o.data_handle() + j, simd_exp::element_aligned);
    }

    for (; j < size; ++j) {
        o[j] = weight_base_pointer[j] * (ss * x_base_pointer[j]);
    }
}

void matmul(vector_view xout, vector_view x, matrix_view weight, int n, int d) {
    const float *x_pointer = x.data_handle();
    const float *weight_base_pointer = weight.data_handle();

#pragma omp parallel for
    for (int i = 0; i < d; i++) {
        simd_exp::native_simd<float> val_acc(0.0f);

        const float *weight_pointer = weight_base_pointer + (i * n);

        int j = 0;

        for (; j + simd_size <= n; j += simd_size) {
            simd_exp::native_simd<float> vec_x;
            vec_x.copy_from(x_pointer + j, simd_exp::element_aligned);

            simd_exp::native_simd<float> vec_weight;
            vec_weight.copy_from(weight_pointer + j, simd_exp::element_aligned);

            val_acc = simd_exp::fma(vec_x, vec_weight, val_acc);
        }

        float val = simd_exp::reduce(val_acc, std::plus<>());

        for (; j < n; ++j) {
            val += weight_pointer[j] * x_pointer[j];
        }

        xout[i] = val;
    }
}

void eval_init(std::vector<float> *eval_buffer_, matrix_view fcr, matrix_view fci, int head_size,
               int n, int max_seq_len) {
    const size_t total_eval = n * 2 * max_seq_len;
    const size_t total_freq = head_size / 2;

    const float base_log = std::log(10000.0f); // change it in future

    *eval_buffer_ = std::vector<float>(total_eval);

    float* pbe = eval_buffer_->data();

    fcr = matrix_view(pbe, max_seq_len, n);
    pbe += max_seq_len * n;

    fci = matrix_view(pbe, max_seq_len, n);

    auto freq_buffer = std::vector<float>(total_freq);
    const float *freq_buffer_ptr = freq_buffer.data();

    float *fcr_ptr_base = fcr.data_handle();
    float *fci_ptr_base = fci.data_handle();

#pragma omp simd
    for (int i = 0; i < head_size; i += 2) {
        freq_buffer[i / 2] = std::exp(-(static_cast<float>(i) / static_cast<float>(head_size)) * base_log);
    }

#pragma omp parallel for
    for (int i = 0; i < max_seq_len; i++) {
        float *fcr_row_ptr = fcr_ptr_base + (i * n);
        float *fci_row_ptr = fci_ptr_base + (i * n);

        int j = 0;

        for (; j + simd_size <= n; j += simd_size) {
            simd_exp::native_simd<float> val_vec;

            for (size_t x = 0; x < simd_exp::native_simd<float>::size(); ++x) {
                const int abs_j = (j + static_cast<int>(x)) % head_size;
                val_vec[x] = freq_buffer_ptr[abs_j / 2] * static_cast<float>(i);
            }

            simd_exp::native_simd<float> fcr_vec;
            simd_exp::native_simd<float> fci_vec;

            for (size_t x = 0; x < simd_exp::native_simd<float>::size(); ++x) { // compiler is optimize this. i use it because clangd bad work with cos/sin.
                fcr_vec[x] = std::cos(val_vec[x]);
                fci_vec[x] = std::sin(val_vec[x]);
            }

            fcr_vec.copy_to(fcr_row_ptr + j, simd_exp::element_aligned);
            fci_vec.copy_to(fci_row_ptr + j, simd_exp::element_aligned);
        }

        for (; j < n; ++j) {
            const int abs_j = j % head_size;
            const float val = freq_buffer[abs_j / 2] * static_cast<float>(i);

            fcr_row_ptr[j] = std::cos(val);
            fci_row_ptr[j] = std::sin(val);
        }
    }
}

void rope(vector_view q, vector_view k, int head_size, int n, int d, int pos) {

}

void forward(Config *p, MatrixTransformerWeights *w, RunState *s, int token, int pos) {
    const int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    const int kv_mul = p->n_heads / p->n_kv_heads;
    const int head_size = p->dim / p->n_heads;

    eval_init(&s->eval_buffer_, s->fcr, s->fci, head_size, p->dim, p->seq_len);

    s->x = std::submdspan(w->token_embedding_table, token, std::full_extent);

    for (unsigned long long l = 0; l < p->n_layers; l++) {
        rms_norm(s->xb, s->x, std::submdspan(w->rms_att_weight, l, std::full_extent), static_cast<float>(p->dim));

        s->k = std::submdspan(s->key_cache, l, pos, std::full_extent);
        s->v = std::submdspan(s->value_cache, l, pos, std::full_extent);

        matmul(s->q, s->xb, std::submdspan(w->wq, l, std::full_extent, std::full_extent), p->dim, kv_dim);
        matmul(s->k, s->xb, std::submdspan(w->wk, l, std::full_extent, std::full_extent), p->dim, kv_dim);
        matmul(s->v, s->xb, std::submdspan(w->wv, l, std::full_extent, std::full_extent), p->dim, kv_dim);

        rope(s->q, s->k, head_size, p->dim, kv_dim, pos);
    }
}