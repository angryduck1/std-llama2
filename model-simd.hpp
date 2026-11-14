//
// Created by angryduck001 on 13.11.2026.
//

#ifndef SINFERENCE_MODEL_SIMD_HPP
#define SINFERENCE_MODEL_SIMD_HPP

#include <mdspan>
#include <cstddef>
#include <experimental/simd>
#include <vector>
#include <mdspan>

namespace simd_exp = std::experimental;
constexpr size_t simd_size = simd_exp::native_simd<float>::size();
using vector_view   = std::mdspan<float, std::dextents<size_t, 1>>;
using matrix_view   = std::mdspan<float, std::dextents<size_t, 2>>;
using tensor3d_view = std::mdspan<float, std::dextents<size_t, 3>>;

#endif //SINFERENCE_MODEL_SIMD_HPP