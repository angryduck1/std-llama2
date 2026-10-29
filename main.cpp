#include "model-config.hpp"

int main (int argc, char *argv[]) {
    auto* binary_filename = "stories15M.bin";
    auto* config = new Config;
    auto* fd = new int;
    auto* file_size = new ssize_t;
    auto** data = new float*;

    read_config(binary_filename, config, fd, file_size, data);
}