//
// Created by angryduck001 on 30.10.2026.
//

#ifndef SINFERENCE_MODEL_TOKENIZER_HPP
#define SINFERENCE_MODEL_TOKENIZER_HPP

#include "model-config.hpp"
#include <iostream>

using vector_string_view = std::span<const std::string_view>;

struct TokenIndex {
    char *str;
    int id;
};

struct Tokenizer {
    std::vector<std::string_view> vocab_buffer_;
    std::vector<float> scores_buffer_;
    std::vector<char> byte_pool_buffer_;

    vector_string_view vocab;
    vector_view vocab_scores;
    std::vector<TokenIndex> sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; // stores all single-byte strings
};


void build_tokenizer(Tokenizer* t, const char* tokenizer_path, int vocab_size);

#endif //SINFERENCE_MODEL_TOKENIZER_HPP
