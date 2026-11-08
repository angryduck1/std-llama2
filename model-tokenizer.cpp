//
// Created by angryduck001 on 30.10.2026.
//

#include "model-tokenizer.hpp"

void build_tokenizer(Tokenizer* t, const char* tokenizer_path, const int vocab_size) {
    t->vocab_size = vocab_size;

    t->vocab_buffer_ = std::vector<std::string_view>(t->vocab_size);
    t->scores_buffer_ = std::vector<float>(t->vocab_size);
    t->sorted_vocab = std::vector<TokenIndex>(t->vocab_size);

    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = static_cast<unsigned char>(i);
        t->byte_pieces[i * 2 + 1] = '\0';
    }

    FILE *file = fopen(tokenizer_path, "rb");

    if (!file) {
        std::cerr << "Failed open tokenizer file: " << tokenizer_path << std::endl;
        exit(EXIT_FAILURE);
    }

    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        std::cerr << "Failed read max_token_length" << std::endl;
        exit(EXIT_FAILURE);
    }

    t->byte_pool_buffer_.reserve(vocab_size * (t->max_token_length + 1));

    int len;

    for (int i = 0; i < vocab_size; i++) {
        if (fread(&t->scores_buffer_[i], sizeof(float), 1, file) != 1) {
           std::cerr << "Failed read vocab_scores" << std::endl;
            exit(EXIT_FAILURE);
        }

        if (fread(&len, sizeof(int), 1, file) != 1) {
            std::cerr << "Failed read len" << std::endl;
            exit(EXIT_FAILURE);
        }

        const auto offset = t->byte_pool_buffer_.size();
        t->byte_pool_buffer_.resize(offset + len + 1);

        if (fread(t->byte_pool_buffer_.data() + offset, len, 1, file) != 1) {
            std::cerr << "Failed read in vocab_buffer" << std::endl;
            exit(EXIT_FAILURE);
        }

        t->byte_pool_buffer_[offset + len] = '\0';

        t->vocab_buffer_[i] = std::string_view(t->byte_pool_buffer_.data() + offset, len);
    }

    fclose(file);

    t->vocab = vector_string_view(t->vocab_buffer_.data(), t->vocab_size);
    t->vocab_scores = vector_view(t->scores_buffer_.data(), t->vocab_size);
}