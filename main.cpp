#include "model-config.hpp"
#include "model-tokenizer.hpp"
#include "model-engine.hpp"
#include <random>
#include <print>
#include <memory>

static std::random_device rd;
static std::mt19937 gen(rd());

int main(int argc, char *argv[]) {
    if (argc < 4) {
        std::cerr << "Argc < 3" << std::endl;
        exit(EXIT_FAILURE);
    }

    const auto config = std::make_unique<Config>();
    const auto weights = std::make_unique<MatrixTransformerWeights<int8_t>>();
    const auto run_state = std::make_unique<RunState>();
    const auto tokenizer_config = std::make_unique<Tokenizer>();

    int fd = -1;
    int version = 0;
    ssize_t file_size = 0;
    char *data = nullptr;
    int GS = 0;

    const auto *binary_filename = argv[argc - 3];
    const auto *tokenizer_filename = argv[argc - 2];

    read_config<int8_t>(binary_filename, config.get(), &fd, &version, &file_size, &GS, &data, weights.get());
    fill_run_state(run_state.get(), config.get());
    build_tokenizer(tokenizer_config.get(), tokenizer_filename, config->vocab_size);

    const int head_size = config->dim / config->n_heads;

    const int kv_dim = (config->dim * config->n_kv_heads) / config->n_heads;
    const int kv_mul = config->n_heads / config->n_kv_heads;

    int pos = 0;
    int token = 1;

    float temperature = std::stof(argv[argc - 1]);

    if (temperature == 0) {
        temperature = 1.0f;
    }

    const float inv_temperature = 1.0f / temperature;

    const simd_exp::native_simd<float> inv_temperature_vec(inv_temperature);

    float *run_state_pointer = run_state->logits.data_handle();

    eval_init(&run_state->eval_buffer_, run_state->fcr, run_state->fci, head_size, config->dim, config->seq_len);

#pragma omp parallel
    while (pos < 255) {
        forward<int8_t>(config.get(), weights.get(), run_state.get(), head_size, kv_dim, kv_mul, token, pos);

#pragma omp single
        {
            size_t j = 0;
            for (; j + simd_size <= config->vocab_size; j += simd_size) {
                simd_exp::native_simd<float> run_state_vec;

                run_state_vec.copy_from(run_state_pointer + j, simd_exp::element_aligned);

                run_state_vec *= inv_temperature_vec;

                run_state_vec.copy_to(run_state_pointer + j, simd_exp::element_aligned);
            }

            for (; j < config->vocab_size; ++j) {
                run_state_pointer[j] *= inv_temperature;
            }

            safe_softmax(run_state->logits, config->vocab_size);

            const auto begin = run_state->logits.data_handle();
            std::discrete_distribution<int> dist(begin, begin + config->vocab_size);

            token = dist(gen);
            const std::string_view token_str = tokenizer_config->vocab[token];

            std::printf("%.*s", static_cast<int>(token_str.size()), token_str.data());
            std::fflush(stdout);

            ++pos;
        }
    }


    mun_map_weights(data, &file_size, &fd);
}
