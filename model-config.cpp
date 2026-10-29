//
// Created by angryduck001 on 29.10.2026.
//

#include "model-config.hpp"

void memory_map_weights(MatrixTransformerWeights *w, Config* p, float* ptr, int shared_weights) {
    const int head_size = p->dim / p->n_heads;

    const unsigned long long n_layers = p->n_layers;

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
}

void read_config(const char* binary_filename, Config* config, int* fd, ssize_t* file_size, char* data, MatrixTransformerWeights* weights) {
    FILE *file = fopen(binary_filename, "rb");

    if (!file) {
        std::cerr << "Error opening file " << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    /*uint32_t magic_number;

    if (fread(&magic_number, sizeof(uint32_t), 1, file) != 1) {
        std::cerr << "Error read magic number " << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    if (magic_number != 0x616b3432) {
        std::cerr << "Error reading magic number " << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    int version;

    if (fread(&version, sizeof(int), 1, file) != 1) {
        std::cerr << "Error reading version " << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    if (version != 1) {
        std::cerr << "Bad version " << version << " , need 1 version" << std::endl;
        exit(EXIT_FAILURE);
    }*/

    if (fread(config, sizeof(Config), 1, file) != 1) {
        std::cerr << "Error reading config" << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);

    fseek(file, 0, SEEK_END); // move file pointer to end of file
    *file_size = ftell(file); // get the file size, in bytes

    fclose(file);

    *fd = open(binary_filename, O_RDONLY); // open in read only mode
    if (*fd == -1) {
        std::cerr << "Error opening fd" << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    data = static_cast<char*>(mmap(nullptr, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0));

    if (data == MAP_FAILED) {
        std::cerr << "Error mapping file " << binary_filename << std::endl;
        exit(EXIT_FAILURE);
    }

    float* weights_ptr = reinterpret_cast<float*>(data + sizeof(Config));

    memory_map_weights(weights, config, weights_ptr, shared_weights);
}


void malloc_run_state(RunState* s, Config* p) {
    const int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;

    const size_t total = p->dim * 6 + p->hidden_dim * 2 + p->vocab_size;
    const size_t total_matrix = p->n_heads * p->seq_len + (p->n_layers * (p->seq_len * kv_dim)) + (p->n_layers * (p->seq_len * kv_dim));

    s->buffer_ = std::vector<float>(total);
    s->matrix_buffer_ = std::vector<float>(total_matrix);

    float* pb = s->buffer_.data();
    float* pbm = s->matrix_buffer_.data();

    s->x = pb;
    pb += p->dim;

    s->xb = pb;
    pb += p->dim;

    s->xb2 = pb;
    pb += p->dim;

    s->hb = pb;
    pb += p->hidden_dim;

    s->hb2 = pb;
    pb += p->hidden_dim;

    s->q = pb;
    pb += p->dim;

    s->k = pb;
    pb += kv_dim;

    s->v = pb;
    pb += kv_dim;

    s->logits = pb;
    pb += p->vocab_size;

    s->key_cache = tensor3d_view(pbm, p->n_layers, p->seq_len, kv_dim);
    pbm += p->n_layers * (p->seq_len * kv_dim);

    s->value_cache = tensor3d_view(pbm, p->n_layers, p->seq_len, kv_dim);
    pbm += p->n_layers * (p->seq_len * kv_dim);

    s->att = matrix_view(pbm, p->n_heads, p->seq_len);
    pbm += p->n_heads * p->seq_len;
}