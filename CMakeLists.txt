cmake_minimum_required(VERSION 4.3)
project(Sinference)

set(CMAKE_CXX_STANDARD 26)

add_executable(Sinference main.cpp
        model-config.hpp
        model-config.cpp
        model-engine.cpp
        model-engine.hpp)
