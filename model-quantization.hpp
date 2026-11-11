//
// Created by angryduck001 on 11.11.2026.
//

#ifndef SINFERENCE_MODEL_QUANTIZATION_HPP
#define SINFERENCE_MODEL_QUANTIZATION_HPP

#include "model-engine.hpp"

using vector_view = std::mdspan<float, std::dextents<size_t, 1>>;
using matrix_view = std::mdspan<float, std::dextents<size_t, 2>>;
using tensor3d_view = std::mdspan<float, std::dextents<size_t, 3>>;

// btw, yes, i don't like templates, but need use them... to understand this, read code below carefully.
template <typename T>
struct QuantizedMatrix {
    using scale_matrix_view_t = std::mdspan<float, std::dextents<size_t, 1>>;

    std::vector<T> q_buffer; // quantized weights vector buffer
    std::vector<scale_matrix_view_t> s_buffer; // buffer weights vector buffer

    matrix_view q; // quantized weights
    scale_matrix_view_t s; // scaling factors
};

template <typename T>
struct QuantizedTensor3D {
    using scale_tensor3d_view_t = std::mdspan<float, std::dextents<size_t, 2>>;

    std::vector<T> q_buffer; // quantized weights vector buffer
    std::vector<scale_tensor3d_view_t> s_buffer; // buffer weights vector buffer

    tensor3d_view q; // quantized weights
    scale_tensor3d_view_t s; // scaling factors
};

template <typename T>
struct TensorTrait;

template <>
struct TensorTrait<float> {
    using matrix_view_t = ::matrix_view;
    using tensor3d_view_t = ::tensor3d_view;
};

template <>
struct TensorTrait<int8_t> {
    using matrix_view_t = QuantizedMatrix<uint8_t>;
    using tensor3d_view_t = QuantizedTensor3D<uint8_t>;
};

template <typename T>
QuantizedTensor3D<T> init_quantized_tensors(T **ptr, const int* GS, int n, int rows, int cols);

template <typename T>
QuantizedMatrix<T> init_quantized_matrix(T **ptr, const int* GS, int rows, int cols);

template <typename T>
void dequantize(QuantizedMatrix<T> qx, vector_view x, const int* GS, int n);

#endif //SINFERENCE_MODEL_QUANTIZATION_HPP
