//
// Created by angryduck001 on 11.11.2026.
//

#include "model-quantization.hpp"

template <typename T>
QuantizedTensor3D<T> init_quantized_tensors(T **ptr, const int GS, const int n, const int rows, const int cols) {
    QuantizedTensor3D<T> quantized_tensors;
    const size_t size_each = rows * cols;
    const size_t gs_step = size_each / GS;

    quantized_tensors.q_buffer.resize(n * size_each);
    quantized_tensors.s_buffer.resize(n * gs_step);

    auto t_ptr = reinterpret_cast<char*>(*ptr);

    for (size_t j = 0; j < n; ++j) {
        const size_t q_size = size_each * sizeof(T);
        memcpy(quantized_tensors.q_buffer.data() + (j * size_each), t_ptr, q_size);
        t_ptr += q_size;

        const size_t s_size = gs_step * sizeof(float);
        memcpy(quantized_tensors.s_buffer.data() + (j * gs_step), t_ptr, s_size);
        t_ptr += s_size;
    }

    *ptr = reinterpret_cast<T*>(t_ptr);

    quantized_tensors.q = typename QuantizedTensor3D<T>::quantized_tensor3d_view_t(quantized_tensors.q_buffer.data(), n, rows, cols);
    quantized_tensors.s = matrix_view(quantized_tensors.s_buffer.data(), n, gs_step);

    return quantized_tensors;

}

template <typename T>
QuantizedMatrix<T> init_quantized_matrix(T **ptr, const int GS, const int rows, const int cols) {
    QuantizedMatrix<T> quantized_tensors;
    const size_t size_each = rows * cols;
    const size_t gs_step = size_each / GS;

    quantized_tensors.q_buffer.resize(size_each);
    quantized_tensors.s_buffer.resize(gs_step);

    auto t_ptr = reinterpret_cast<char*>(*ptr);

    const size_t q_size = size_each * sizeof(T);
    memcpy(quantized_tensors.q_buffer.data(), t_ptr, q_size);
    t_ptr += q_size;

    const size_t s_size = gs_step * sizeof(float);
    memcpy(quantized_tensors.s_buffer.data(), t_ptr, s_size);
    t_ptr += s_size;

    *ptr = reinterpret_cast<T*>(t_ptr);

    quantized_tensors.q = typename QuantizedMatrix<T>::quantized_matrix_view_t(quantized_tensors.q_buffer.data(), rows, cols);
    quantized_tensors.s = vector_view(quantized_tensors.s_buffer.data(), gs_step);

    return quantized_tensors;
}

template <typename T>
void dequantize(QuantizedMatrix<T> qx, const matrix_view x, const int GS, const int n) { // check it function, its may be incorrect
    const T* qx_q_pointer = qx.q.data_handle(); // quantized weights pointer
    const float* qx_s_pointer = qx.s.data_handle(); // scale weights pointer

    float* x_pointer = x.data_handle();

    for (size_t j = 0; j < n; ++j) {
        x_pointer[j] = qx_q_pointer[j] * qx_s_pointer[j / GS];
    }
}

template QuantizedTensor3D<int8_t> init_quantized_tensors<int8_t>(int8_t **, int, int, int, int);
template QuantizedMatrix<int8_t>    init_quantized_matrix<int8_t>(int8_t **, int, int, int);
template void dequantize<int8_t>(QuantizedMatrix<int8_t>, matrix_view, int, int);