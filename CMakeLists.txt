cmake_minimum_required(VERSION 4.3)
project(Sinference)

add_compile_options(-fopenmp -march=native -O3)

add_link_options(-fopenmp)

set(CMAKE_CXX_STANDARD 26)

add_executable(Sinference main.cpp
        model-config.hpp
        model-config.cpp
        model-engine.cpp
        model-engine.hpp
        model-tokenizer.hpp
        model-tokenizer.cpp
        model-quantization.hpp
        model-quantization.cpp
        model-simd.hpp)
