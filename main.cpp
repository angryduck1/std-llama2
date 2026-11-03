#include "model-config.hpp"
#include "model-tokenizer.hpp"
#include "model-engine.hpp"

int main (int argc, char *argv[]) {
    auto* binary_filename = "stories15M.bin";
    auto* config = new Config;
    auto* weights = new MatrixTransformerWeights;
    auto* fd = new int;
    auto* file_size = new ssize_t;
    auto* data = new char;

    auto* run_state = new RunState;

    auto* tokenizer_filename = "tokenizer.bin";
    auto* tokenizer_config = new Tokenizer;

    read_config(binary_filename, config, fd, file_size, data, weights);
    fill_run_state(run_state, config);
    build_tokenizer(tokenizer_config, tokenizer_filename, config->vocab_size);

    forward(config, weights, run_state, 1, 0);
    mun_map_weights(data, file_size, fd);

    delete config;
    delete run_state;
    delete tokenizer_config;
    delete weights;
    delete fd;
    delete file_size;
    delete data;
}