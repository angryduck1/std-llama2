//
// Created by angryduck001 on 29.10.2026.
//

#include "model-config.hpp"

#include <cmath>

template <typename T>
QuantizedTensor3D<T> init_quantized_tensors(T **ptr, const int* GS, const int n, const int rows, const int cols) {
    QuantizedTensor3D<T> quantized_tensors;
    const size_t size_each = rows * cols;
    const size_t gs_step = size_each / *GS;

    quantized_tensors.q_buffer.resize(n * size_each);
    quantized_tensors.s_buffer.resize(n * gs_step);

    auto t_ptr = reinterpret_cast<char*>(*ptr);

    for (size_t j = 0; j < n; ++j) {
        const size_t q_size = size_each * sizeof(T);
        memcpy(quantized_tensors.q_buffer.data() + (j * size_each), t_ptr, q_size);
        t_ptr += q_size;

        const size_t s_size = gs_step * sizeof(float);
        memcpy(quantized_tensors.s_buffer.data() + (j * gs_step), t_ptr, s_size);
        t_ptr += s_size;
    }

    *ptr = reinterpret_cast<T*>(t_ptr);

    quantized_tensors.q = tensor3d_view(quantized_tensors.q_buffer.data(), n, rows, cols);
    quantized_tensors.s = QuantizedTensor3D<T>::scale_tensor3d_view_t(quantized_tensors.s_buffer.data(), n, size_each / *GS);

    return quantized_tensors;
}

template <typename T>
QuantizedMatrix<T> init_quantized_matrix(T **ptr, const int* GS, const int rows, const int cols) {
    QuantizedMatrix<T> quantized_tensors;
    const size_t size_each = rows * cols;
    const size_t gs_step = size_each / *GS;

    quantized_tensors.q_buffer.resize(size_each);
    quantized_tensors.s_buffer.resize(gs_step);

    auto t_ptr = reinterpret_cast<char*>(*ptr);

    const size_t q_size = size_each * sizeof(T);
    memcpy(quantized_tensors.q_buffer.data(), t_ptr, q_size);
    t_ptr += q_size;

    const size_t s_size = gs_step * sizeof(float);
    memcpy(quantized_tensors.s_buffer.data(), t_ptr, s_size);
    t_ptr += s_size;

    *ptr = reinterpret_cast<T*>(t_ptr);

    quantized_tensors.q = matrix_view(quantized_tensors.q_buffer.data(), rows, cols);
    quantized_tensors.s = QuantizedMatrix<T>::scale_matrix_view_t(quantized_tensors.s_buffer.data(), gs_step);

    return quantized_tensors;
}

template <typename T>
static void memory_map_weights(MatrixTransformerWeights<T> *w, Config *p, const int *version, float *ptr, const int shared_weights) {
    const int head_size = p->dim / p->n_heads;

    const unsigned long long n_layers = p->n_layers;

    if (*version == 0) {
        // v0
        w->token_embedding_table = matrix_view(ptr, p->vocab_size, p->dim);
        ptr += w->token_embedding_table.size();

        w->rms_att_weight = matrix_view(ptr, n_layers, p->dim);
        ptr += w->rms_att_weight.size();

        w->wq = tensor3d_view(ptr, n_layers, p->n_heads * head_size, p->dim);
        ptr += w->wq.size();

        w->wk = tensor3d_view(ptr, n_layers, p->n_kv_heads * head_size, p->dim);
        ptr += w->wk.size();

        w->wv = tensor3d_view(ptr, n_layers, p->n_kv_heads * head_size, p->dim);
        ptr += w->wv.size();

        w->wo = tensor3d_view(ptr, n_layers, p->n_heads * head_size, p->dim);
        ptr += w->wo.size();

        w->rms_ffn_weight = matrix_view(ptr, n_layers, p->dim);
        ptr += w->rms_ffn_weight.size();

        w->w1 = tensor3d_view(ptr, n_layers, p->hidden_dim, p->dim);
        ptr += w->w1.size();

        w->w2 = tensor3d_view(ptr, n_layers, p->dim, p->hidden_dim);
        ptr += w->w2.size();

        w->w3 = tensor3d_view(ptr, n_layers, p->hidden_dim, p->dim);
        ptr += w->w3.size();

        w->rms_final_weight = vector_view(ptr, p->dim);
        ptr += w->rms_final_weight.size();

        ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_real (for RoPE)
        ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_imag (for RoPE)

        if (shared_weights) {
            w->wcls = w->token_embedding_table;
        } else {
            w->wcls = matrix_view(ptr, p->vocab_size, p->dim);
            ptr += w->wcls.size();
        }
    } else if (*version == 1) {
        // v1
        w->rms_att_weight = matrix_view(ptr, n_layers, p->dim);
        ptr += w->rms_att_weight.size();

        w->rms_ffn_weight = matrix_view(ptr, n_layers, p->dim);
        ptr += w->rms_ffn_weight.size();

        w->rms_final_weight = vector_view(ptr, p->dim);
        ptr += w->rms_final_weight.size();

        w->token_embedding_table = matrix_view(ptr, p->vocab_size, p->dim);
        ptr += w->token_embedding_table.size();

        w->wq = tensor3d_view(ptr, n_layers, p->n_heads * head_size, p->dim);
        ptr += w->wq.size();

        w->wk = tensor3d_view(ptr, n_layers, p->n_kv_heads * head_size, p->dim);
        ptr += w->wk.size();

        w->wv = tensor3d_view(ptr, n_layers, p->n_kv_heads * head_size, p->dim);
        ptr += w->wv.size();

        w->wo = tensor3d_view(ptr, n_layers, p->n_heads * head_size, p->dim);
        ptr += w->wo.size();

        w->w1 = tensor3d_view(ptr, n_layers, p->hidden_dim, p->dim);
        ptr += w->w1.size();

        w->w2 = tensor3d_view(ptr, n_layers, p->dim, p->hidden_dim);
        ptr += w->w2.size();

        w->w3 = tensor3d_view(ptr, n_layers, p->hidden_dim, p->dim);
        ptr += w->w3.size();

        // skip RoPE

        if (shared_weights) {
            w->wcls = w->token_embedding_table;
        } else {
            w->wcls = matrix_view(ptr, p->vocab_size, p->dim);
            ptr += w->wcls.size();
        }
    } else {

    }
}

template <typename T>
static void read_config(const char *binary_filename, Config *config, int *fd, int *version, ssize_t *file_size, int* GS, char **data,
                        MatrixTransformerWeights<T> *weights) {
    FILE *file = fopen(binary_filename, "rb");

    if (!file) {
        std::cerr << "Error opening file " << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    // skip v2, now v1

    uint32_t magic_number;
    if (fread(&magic_number, sizeof(uint32_t), 1, file) != 1) {
        std::cerr << "Error reading magic number" << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    *version = 0;
    uint8_t shared;

    if (magic_number == 0x616b3432) {
        if (fread(version, sizeof(int), 1, file) != 1) {
            exit(EXIT_FAILURE);
        }
        if (*version != 1) {
            std::cerr << "Bad version " << *version << "need version " << version << std::endl;
            exit(EXIT_FAILURE);
        }

        if (fread(config, sizeof(Config), 1, file) != 1) {
            std::cerr << "Error reading config" << binary_filename << std::endl;
            exit(EXIT_FAILURE);
        }

        shared = 0;
        if (fread(&shared, sizeof(shared), 1, file) != 1) {
            std::cerr << "Error reading shared_classifier " << binary_filename << std::endl;
            exit(EXIT_FAILURE);
        }

        if (fread(GS, sizeof(int), 1, file) != 1) {
            std::cerr << "Error reading group size " << binary_filename << std::endl;
            exit(EXIT_FAILURE);
        }
    } else {
        if (fseek(file, 0, SEEK_SET) != 0) {
            std::cerr << "Error seeking to start " << binary_filename << std::endl;
            exit(EXIT_FAILURE);
        }

        if (fread(config, sizeof(Config), 1, file) != 1) {
            std::cerr << "Error reading config " << binary_filename << std::endl;
            exit(EXIT_FAILURE);
        }

        shared = config->vocab_size > 0 ? 1 : 0;
        config->vocab_size = abs(config->vocab_size);
    }

    fseek(file, 0, SEEK_END); // move file pointer to end of file
    *file_size = ftell(file); // get the file size, in bytes

    fclose(file);

    *fd = open(binary_filename, O_RDONLY); // open in read only mode
    if (*fd == -1) {
        std::cerr << "Error opening fd" << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    *data = static_cast<char *>(mmap(nullptr, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0));

    if (*data == MAP_FAILED) {
        std::cerr << "Error mapping file " << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    const size_t weights_offset = (*version == 1) ? 256 : sizeof(Config);
    auto *weights_ptr = reinterpret_cast<float *>(*data + weights_offset);
    memory_map_weights(weights, config, version, weights_ptr, shared);
}

void fill_run_state(RunState *s, Config *p) {
    const int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;

    const size_t total = static_cast<size_t>(p->dim) * 6
                         + static_cast<size_t>(p->hidden_dim) * 2
                         + static_cast<size_t>(p->vocab_size);
    const size_t total_matrix = static_cast<size_t>(p->n_heads) * static_cast<size_t>(p->seq_len)
                          + static_cast<size_t>(p->n_layers) * (static_cast<size_t>(p->seq_len) * static_cast<size_t>(kv_dim))
                          + static_cast<size_t>(p->n_layers) * (static_cast<size_t>(p->seq_len) * static_cast<size_t>(kv_dim));

    s->buffer_ = std::vector<float>(total);
    s->matrix_buffer_ = std::vector<float>(total_matrix);

    float *pbv = s->buffer_.data(); // pointer vector view
    float *pbm = s->matrix_buffer_.data(); // pointer matrix and tensor view

    s->x = vector_view(pbv, p->dim);
    pbv += p->dim;

    s->xb = vector_view(pbv, p->dim);
    pbv += p->dim;

    s->xb2 = vector_view(pbv, p->dim);
    pbv += p->dim;

    s->hb = vector_view(pbv, p->hidden_dim);
    pbv += p->hidden_dim;

    s->hb2 = vector_view(pbv, p->hidden_dim);
    pbv += p->hidden_dim;

    s->q = vector_view(pbv, p->dim);
    pbv += p->dim;

    s->k = vector_view(pbv, kv_dim);
    pbv += kv_dim;

    s->v = vector_view(pbv, kv_dim);
    pbv += kv_dim;

    s->logits = vector_view(pbv, p->vocab_size);
    pbv += p->vocab_size;

    s->key_cache = tensor3d_view(pbm, p->n_layers, p->seq_len, kv_dim);
    pbm += p->n_layers * (p->seq_len * kv_dim);

    s->value_cache = tensor3d_view(pbm, p->n_layers, p->seq_len, kv_dim);
    pbm += p->n_layers * (p->seq_len * kv_dim);

    s->att = matrix_view(pbm, p->n_heads, p->seq_len);
    pbm += p->n_heads * p->seq_len;
}

void mun_map_weights(char *data, const ssize_t *file_size, const int *fd) {
    if (data != nullptr && data != MAP_FAILED) { munmap(data, *file_size); }
    if (*fd != -1) { close(*fd); }
}
