//
// Created by angryduck001 on 29.10.2026.
//

#ifndef SINFERENCE_MODEL_ENGINE_HPP
#define SINFERENCE_MODEL_ENGINE_HPP

#include "model-config.hpp"
#include <cmath>
#include <experimental/simd>

namespace simd_exp = std::experimental;

void rms_norm(vector_view o, vector_view x, matrix_view weight, int size);
void forward(Config* p, MatrixTransformerWeights* w, RunState* s, int token, int pos);

#endif //SINFERENCE_MODEL_ENGINE_HPP
