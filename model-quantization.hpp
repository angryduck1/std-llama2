//
// Created by angryduck001 on 11.11.2026.
//

#ifndef SINFERENCE_MODEL_QUANTIZATION_HPP
#define SINFERENCE_MODEL_QUANTIZATION_HPP

#include "model-simd.hpp"

// btw, yes, i don't like templates, but need use them... to understand this, read code below carefully.
template <typename T>
struct QuantizedMatrix {
    using quantized_matrix_view_t = std::mdspan<T, std::dextents<size_t, 2>>;

    std::vector<T> q_buffer; // quantized weights vector buffer
    std::vector<float> s_buffer; // buffer weights vector buffer

    quantized_matrix_view_t q; // quantized weights
    vector_view s; // scaling factors
};

template <typename T>
struct QuantizedTensor3D {
    using quantized_tensor3d_view_t = std::mdspan<T, std::dextents<size_t, 3>>;

    std::vector<T> q_buffer; // quantized weights vector buffer
    std::vector<float> s_buffer; // buffer weights vector buffer

    quantized_tensor3d_view_t q; // quantized weights
    matrix_view s; // scaling factors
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
    using matrix_view_t = QuantizedMatrix<int8_t>;
    using tensor3d_view_t = QuantizedTensor3D<int8_t>;
};

template <typename T>
QuantizedTensor3D<T> init_quantized_tensors(T **ptr, int GS, int n, int rows, int cols);

template <typename T>
QuantizedMatrix<T> init_quantized_matrix(T **ptr, int GS, int rows, int cols);

template <typename T>
void dequantize(QuantizedMatrix<T> qx, matrix_view x, int GS, int n);

#endif //SINFERENCE_MODEL_QUANTIZATION_HPP
