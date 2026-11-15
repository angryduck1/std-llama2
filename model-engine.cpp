//
// Created by angryduck001 on 29.10.2026.
//

#include "model-engine.hpp"

static void rms_norm(const vector_view o, const vector_view x, const vector_view weight, const int size) {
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

void safe_softmax(const vector_view x, const size_t size) {
    auto r = std::ranges::subrange(x.data_handle(), x.data_handle() + size);
    auto max_val = *std::ranges::max_element(r); // C++ 23, i want try it

    float *x_pointer = x.data_handle();

    simd_exp::native_simd<float> sum_acc(0.0f);

    size_t j = 0;
    // calc e^(x - max_x)
    for (; j + simd_size <= size; j += simd_size) {
        simd_exp::native_simd<float> vec_x;
        vec_x.copy_from(x_pointer + j, simd_exp::element_aligned);

        vec_x -= max_val;
        vec_x = simd_exp::exp(vec_x);

        vec_x.copy_to(x_pointer + j, simd_exp::element_aligned);

        sum_acc += vec_x;
    }

    float sum = simd_exp::reduce(sum_acc, std::plus<>());

    // tail or if pos < simd_size
    for (; j < size; ++j) {
        x_pointer[j] = std::expf(x_pointer[j] - max_val);
        sum += x_pointer[j];
    }

    float inv_sum = 1.0f / sum; // optimize for simd
    const simd_exp::native_simd<float> vec_inv_sum(inv_sum);

    j = 0;
    for (; j + simd_size <= size; j += simd_size) {
        simd_exp::native_simd<float> vec_x;
        vec_x.copy_from(x_pointer + j, simd_exp::element_aligned);

        vec_x *= vec_inv_sum;

        vec_x.copy_to(x_pointer + j, simd_exp::element_aligned);
    }

    for (; j < size; ++j) {
        x_pointer[j] *= inv_sum;
    }
}

static void matmul(const vector_view xout, const vector_view x, const matrix_view &weight, const int n, const int d) {
    const float *x_pointer = x.data_handle();
    const float *weight_base_pointer = weight.data_handle();

#pragma omp for
    for (size_t i = 0; i < d; i++) {
        simd_exp::native_simd<float> val_acc(0.0f);

        const float *weight_pointer = weight_base_pointer + (i * n);

        size_t j = 0;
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

void eval_init(std::vector<float> *eval_buffer_, matrix_view &fcr, matrix_view &fci, const int head_size,
               int n, int max_seq_len) {
    const size_t half_head = head_size / 2;
    const size_t total_eval = (half_head * max_seq_len) * 2;

    const float base_log = std::log(10000.0f); // change it in future

    eval_buffer_->resize(total_eval);

    float *pbe = eval_buffer_->data();

    fcr = matrix_view(pbe, max_seq_len, half_head);
    pbe += max_seq_len * half_head;

    fci = matrix_view(pbe, max_seq_len, half_head);

    auto freq_buffer = std::vector<float>(half_head);
    const float *freq_buffer_ptr = freq_buffer.data();

    float *fcr_ptr_base = fcr.data_handle();
    float *fci_ptr_base = fci.data_handle();

#pragma omp simd
    for (size_t i = 0; i < head_size; i += 2) {
        freq_buffer[i / 2] = std::exp(-(static_cast<float>(i) / static_cast<float>(head_size)) * base_log);
    }

#pragma omp for
    for (size_t i = 0; i < max_seq_len; i++) {
        float *fcr_row_ptr = fcr_ptr_base + (i * half_head);
        float *fci_row_ptr = fci_ptr_base + (i * half_head);

        int j = 0;

        for (; j + simd_size <= half_head; j += simd_size) {
            simd_exp::native_simd<float> val_vec;

            val_vec.copy_from(freq_buffer_ptr + j, simd_exp::element_aligned);

            val_vec *= static_cast<float>(i);

            simd_exp::native_simd<float> fcr_vec;
            simd_exp::native_simd<float> fci_vec;

            for (size_t x = 0; x < simd_exp::native_simd<float>::size(); ++x) {
                // compiler is optimize this. i use it because clangd bad work with cos/sin.
                fcr_vec[x] = std::cos(val_vec[x]);
                fci_vec[x] = std::sin(val_vec[x]);
            }

            fcr_vec.copy_to(fcr_row_ptr + j, simd_exp::element_aligned);
            fci_vec.copy_to(fci_row_ptr + j, simd_exp::element_aligned);
        }

        for (; j < half_head; ++j) {
            const float val = freq_buffer_ptr[j] * static_cast<float>(i);

            fcr_row_ptr[j] = std::cos(val);
            fci_row_ptr[j] = std::sin(val);
        }
    }
}

void rope(const vector_view q, const vector_view k, const vector_view fcr, const vector_view fci, const int head_size,
          const int n_heads, const int n_kv_heads) {
    // my own realization of rope (that`s was crazy...)
    const size_t half_head = head_size / 2; // because x and y in one

    const float *fcr_pointer = fcr.data_handle();
    const float *fci_pointer = fci.data_handle();

    float *q_pointer = q.data_handle();
    float *k_pointer = k.data_handle();

    // total sum of every existed heads
    const int total_heads = n_heads + n_kv_heads;

#pragma omp for
    for (size_t h = 0; h < total_heads; ++h) {
        // as example 0-5 (q_pointer), 6-11 (k_pointer).
        // n_heads for q, n_kv_heads for k.

        float *vec = h < n_heads
                         ? q_pointer + static_cast<size_t>(h) * static_cast<size_t>(head_size)
                         : k_pointer + static_cast<size_t>(h - n_heads) * static_cast<size_t>(head_size);
        size_t j = 0;

        for (; j + simd_size <= half_head; j += simd_size) {
            simd_exp::native_simd<float> v0_vec;
            simd_exp::native_simd<float> v1_vec;

            for (size_t x = 0; x < simd_size; ++x) {
                const size_t pair = j + x;

                v0_vec[x] = vec[2 * pair];
                v1_vec[x] = vec[2 * pair + 1];
            }

            simd_exp::native_simd<float> fcr_vec;
            simd_exp::native_simd<float> fci_vec;

            fcr_vec.copy_from(fcr_pointer + j, simd_exp::element_aligned);
            fci_vec.copy_from(fci_pointer + j, simd_exp::element_aligned);

            simd_exp::native_simd<float> v0_fcr_vec = v0_vec * fcr_vec;
            simd_exp::native_simd<float> v0_fci_vec = v0_vec * fci_vec;

            simd_exp::native_simd<float> v1_fcr_vec = v1_vec * fcr_vec;
            simd_exp::native_simd<float> v1_fci_vec = v1_vec * fci_vec;

            for (size_t x = 0; x < simd_size; ++x) {
                vec[2 * (j + x)] = v0_fcr_vec[x] - v1_fci_vec[x];
                vec[2 * (j + x) + 1] = v0_fci_vec[x] + v1_fcr_vec[x];
            }
        }

        for (; j < half_head; ++j) {
            const float v0 = vec[2 * j];
            const float v1 = vec[2 * j + 1];

            const float fcr_val = fcr_pointer[j];
            const float fci_val = fci_pointer[j];

            vec[2 * j] = v0 * fcr_val - v1 * fci_val;
            vec[2 * j + 1] = v0 * fci_val + v1 * fcr_val;
        }
    }
}

void multi_head_attention(matrix_view att, matrix_view key_cache, matrix_view value_cache, vector_view q,
                          vector_view xb, int head_size, int n_heads, int kv_dim, int kv_mul, int max_seq_len,
                          int pos) {
    const float sqr_head_size = 1.0f / std::sqrtf(static_cast<float>(head_size));

#pragma omp for
    for (size_t h = 0; h < n_heads; ++h) {
        const float *q_pointer = q.data_handle() + h * static_cast<size_t>(head_size);
        float *att_pointer = att.data_handle() + h * static_cast<size_t>(max_seq_len);

        size_t t = 0;
        const size_t kv_h = (h / kv_mul) * head_size;

        for (; t + 1 <= pos; t += 2) {
            // the optimize step. memory ec. maybe i scale it (???) idk.
            // GQA
            const float *key_cache_pointer_1 = key_cache.data_handle() + t * kv_dim + kv_h;
            const float *key_cache_pointer_2 = key_cache.data_handle() + (t + 1) * kv_dim + kv_h;

            simd_exp::native_simd<float> score_acc_1(0.0f);
            simd_exp::native_simd<float> score_acc_2(0.0f);

            size_t i = 0;
            for (; i + simd_size <= head_size; i += simd_size) {
                simd_exp::native_simd<float> q_vec;
                q_vec.copy_from(q_pointer + i, simd_exp::element_aligned);

                simd_exp::native_simd<float> k_vec_1;
                k_vec_1.copy_from(key_cache_pointer_1 + i, simd_exp::element_aligned);

                simd_exp::native_simd<float> k_vec_2;
                k_vec_2.copy_from(key_cache_pointer_2 + i, simd_exp::element_aligned);

                score_acc_1 = simd_exp::fma(q_vec, k_vec_1, score_acc_1);
                score_acc_2 = simd_exp::fma(q_vec, k_vec_2, score_acc_2);
            }

            // reduce sum of score_acc_1 and score_acc_2
            float score_1 = simd_exp::reduce(score_acc_1, std::plus<>());
            float score_2 = simd_exp::reduce(score_acc_2, std::plus<>());

            // tail
            for (; i < head_size; ++i) {
                score_1 += q_pointer[i] * key_cache_pointer_1[i];
                score_2 += q_pointer[i] * key_cache_pointer_2[i];
            }

            // score saving for t and t + 1
            att_pointer[t] = score_1 * sqr_head_size;
            att_pointer[t + 1] = score_2 * sqr_head_size;
        }

        // last t
        if (t <= pos) {
            const float *key_cache_pointer = key_cache.data_handle() + t * kv_dim + kv_h;

            simd_exp::native_simd<float> score_acc(0.0f);

            size_t i = 0;
            for (; i + simd_size <= head_size; i += simd_size) {
                simd_exp::native_simd<float> q_vec;
                q_vec.copy_from(q_pointer + i, simd_exp::element_aligned);

                simd_exp::native_simd<float> k_vec;
                k_vec.copy_from(key_cache_pointer + i, simd_exp::element_aligned);

                score_acc = simd_exp::fma(q_vec, k_vec, score_acc);
            }

            float score = simd_exp::reduce(score_acc, std::plus<>());

            // tail
            for (; i < head_size; ++i) {
                score += q_pointer[i] * key_cache_pointer[i];
            }

            // score saving for t
            att_pointer[t] = score * sqr_head_size;
        }

        safe_softmax(std::submdspan(att, h, std::full_extent), pos + 1);

        float *xb_pointer = xb.data_handle() + h * static_cast<size_t>(head_size);
        memset(xb_pointer, 0, static_cast<size_t>(head_size) * sizeof(float));

        for (t = 0; t + 1 <= pos; t += 2) {
            const float *value_cache_pointer_1 = value_cache.data_handle() + t * kv_dim + kv_h;
            const float *value_cache_pointer_2 = value_cache.data_handle() + (t + 1) * kv_dim + kv_h;

            simd_exp::native_simd<float> a_1(att_pointer[t]);
            simd_exp::native_simd<float> a_2(att_pointer[t + 1]);

            size_t j = 0;
            for (; j + simd_size <= head_size; j += simd_size) {
                simd_exp::native_simd<float> xb_vec;

                simd_exp::native_simd<float> value_vec_1;
                simd_exp::native_simd<float> value_vec_2;

                xb_vec.copy_from(xb_pointer + j, simd_exp::element_aligned);

                value_vec_1.copy_from(value_cache_pointer_1 + j, simd_exp::element_aligned);
                value_vec_2.copy_from(value_cache_pointer_2 + j, simd_exp::element_aligned);

                xb_vec += a_1 * value_vec_1;
                xb_vec += a_2 * value_vec_2;

                xb_vec.copy_to(xb_pointer + j, simd_exp::element_aligned);
            }

            for (; j < head_size; ++j) {
                xb_pointer[j] += att_pointer[t] * value_cache_pointer_1[j];
                xb_pointer[j] += att_pointer[t + 1] * value_cache_pointer_2[j];
            }
        }

        if (t <= pos) {
            const float *value_cache_pointer = value_cache.data_handle() + t * kv_dim + kv_h;

            simd_exp::native_simd<float> a(att_pointer[t]);

            size_t j = 0;
            for (; j + simd_size <= head_size; j += simd_size) {
                simd_exp::native_simd<float> xb_vec;

                simd_exp::native_simd<float> value_vec;

                xb_vec.copy_from(xb_pointer + j, simd_exp::element_aligned);

                value_vec.copy_from(value_cache_pointer + j, simd_exp::element_aligned);

                xb_vec += a * value_vec;

                xb_vec.copy_to(xb_pointer + j, simd_exp::element_aligned);
            }

            for (; j < head_size; ++j) {
                xb_pointer[j] += att_pointer[t] * value_cache_pointer[j];
            }
        }
    }
}

static void residual_connection(const vector_view x, const vector_view xb, const int n) {
    float* x_pointer = x.data_handle();
    const float* xb_pointer = xb.data_handle();

    size_t j = 0;
    for (; j + simd_size <= n; j += simd_size) {
        simd_exp::native_simd<float> vec_x;
        simd_exp::native_simd<float> xb_vec;

        xb_vec.copy_from(xb_pointer + j, simd_exp::element_aligned);
        vec_x.copy_from(x_pointer + j, simd_exp::element_aligned);

        xb_vec += vec_x;

        xb_vec.copy_to(x_pointer + j, simd_exp::element_aligned);
    }

    for (; j < n; ++j) {
        x_pointer[j] += xb_pointer[j];
    }
}

static void swi_glu(const vector_view hb, const vector_view hb2, const int d) {
    float* hb_pointer = hb.data_handle();
    const float* hb2_pointer = hb2.data_handle();

    const simd_exp::native_simd<float> negative_num_vec(-1.0f);

    size_t j = 0;
    for (; j + simd_size <= d; j += simd_size) {
        simd_exp::native_simd<float> hb_vec;
        simd_exp::native_simd<float> hb2_vec;

        hb_vec.copy_from(hb_pointer + j, simd_exp::element_aligned);
        hb2_vec.copy_from(hb2_pointer + j, simd_exp::element_aligned);

        // siLU func
        hb_vec *= (1.0f / (1.0f + simd_exp::exp(hb_vec * negative_num_vec)));
        // elementwise multiply with w3(x) or up(x)
        hb_vec *= hb2_vec;

        hb_vec.copy_to(hb_pointer + j, simd_exp::element_aligned);
    }

    for (; j < d; ++j) {
        float val = hb_pointer[j];
        val *= (1.0f / (1.0f + expf(-val)));

        val *= hb2_pointer[j];
        hb_pointer[j] = val;
    }
}

template <typename T>
void forward(const Config *p, const MatrixTransformerWeights<T> *w, RunState *s, const int head_size, const int kv_dim, const int kv_mul, const int token, const int pos) {
    const auto x_embedding = std::submdspan(w->token_embedding_table, token, std::full_extent);

    #pragma omp single
    std::memcpy(s->x.data_handle(), x_embedding.data_handle(),
                static_cast<size_t>(p->dim) * sizeof(float));

    for (unsigned long long l = 0; l < p->n_layers; l++) {
         #pragma omp single
         {
            rms_norm(s->xb, s->x, std::submdspan(w->rms_att_weight, l, std::full_extent), static_cast<float>(p->dim));

            s->k = std::submdspan(s->key_cache, l, pos, std::full_extent);
            s->v = std::submdspan(s->value_cache, l, pos, std::full_extent);
        }

        matmul(s->q, s->xb, std::submdspan(w->wq, l, std::full_extent, std::full_extent), p->dim, p->dim);
        matmul(s->k, s->xb, std::submdspan(w->wk, l, std::full_extent, std::full_extent), p->dim, kv_dim);
        matmul(s->v, s->xb, std::submdspan(w->wv, l, std::full_extent, std::full_extent), p->dim, kv_dim);

        rope(s->q, s->k, std::submdspan(s->fcr, pos, std::full_extent), std::submdspan(s->fci, pos, std::full_extent),
             head_size, p->n_heads, p->n_kv_heads);

        multi_head_attention(s->att, std::submdspan(s->key_cache, l, std::full_extent, std::full_extent),
                             std::submdspan(s->value_cache, l, std::full_extent, std::full_extent), s->q, s->xb,
                             head_size, p->n_heads, kv_dim, kv_mul, p->seq_len, pos);

        // final matmul to get the output of the attention
        matmul(s->xb2, s->xb, std::submdspan(w->wo, l, std::full_extent, std::full_extent), p->dim, p->dim);

        #pragma omp single
        residual_connection(s->x, s->xb2, p->dim);

        #pragma omp single
        // final (in this layer) rms norm for x
        rms_norm(s->xb, s->x, std::submdspan(w->rms_ffn_weight, l, std::full_extent), static_cast<float>(p->dim));

        // hidden layers mul, output hidden_dim
        matmul(s->hb, s->xb, std::submdspan(w->w1, l, std::full_extent, std::full_extent), p->dim, p->hidden_dim);
        matmul(s->hb2, s->xb, std::submdspan(w->w3, l, std::full_extent, std::full_extent), p->dim, p->hidden_dim);

        #pragma omp single
        swi_glu(s->hb, s->hb2, p->hidden_dim);

        // final matmul w2 (down) to get the output of the ffn
        matmul(s->xb, s->hb, std::submdspan(w->w2, l, std::full_extent, std::full_extent), p->hidden_dim, p->dim);

        #pragma omp single
        residual_connection(s->x, s->xb, p->dim);
    }

    #pragma omp single
    // final rms norm
    rms_norm(s->x, s->x, w->rms_final_weight, p->dim);

    matmul(s->logits, s->x, w->wcls, p->dim, p->vocab_size); // logits output (token probabilities)
}

template <>
void forward<int8_t>(const Config *p, const MatrixTransformerWeights<int8_t> *w, RunState *s, int head_size, int kv_dim, int kv_mul, int token, int pos) {
    // in future
}