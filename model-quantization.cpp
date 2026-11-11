//
// Created by angryduck001 on 11.11.2026.
//

#include "model-quantization.hpp"

template <typename T>
QuantizedTensor3D<T> init_quantized_tensors(T **ptr, const int* GS, const int n, const int rows, const int cols) {
    QuantizedTensor3D<T> quantized_tensors;
    const size_t size_each = rows * cols;
    const size_t gs_step = size_each / *GS;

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

    quantized_tensors.q = tensor3d_view(quantized_tensors.q_buffer.data(), n, rows, cols);
    quantized_tensors.s = QuantizedTensor3D<T>::scale_tensor3d_view_t(quantized_tensors.s_buffer.data(), n, gs_step);

    return quantized_tensors;
}

template <typename T>
QuantizedMatrix<T> init_quantized_matrix(T **ptr, const int* GS, const int rows, const int cols) {
    QuantizedMatrix<T> quantized_tensors;
    const size_t size_each = rows * cols;
    const size_t gs_step = size_each / *GS;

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

    quantized_tensors.q = matrix_view(quantized_tensors.q_buffer.data(), rows, cols);
    quantized_tensors.s = QuantizedMatrix<T>::scale_matrix_view_t(quantized_tensors.s_buffer.data(), gs_step);

    return quantized_tensors;
}

template <typename T>
void dequantize(QuantizedMatrix<T> qx, vector_view x, const int* GS, const int n) {
    const float* qx_q_pointer = qx.q.data_handle(); // quantized weights pointer
    const float* qx_s_pointer = qx.s.data_handle(); // scale weights pointer

    float* x_pointer = x.data_handle();

    size_t j = 0;

    for (; j + simd_size <= n; j += simd_size) {
        simd_exp::native_simd<T> qx_q_vec;
        simd_exp::native_simd<T> qx_s_vec;

        simd_exp::native_simd<float> x_vec;

        qx_q_vec.copy_from(qx_q_pointer + j, simd_exp::element_aligned);
        qx_s_vec.copy_from(qx_s_pointer + (j / *GS), simd_exp::element_aligned);

        x_vec.copy_from(x_pointer + j, simd_exp::element_aligned);

        x_vec = qx_q_vec * qx_s_vec;

        x_vec.copy_to(x_pointer + j, simd_exp::element_aligned);
    }

    for (; j < n; ++j) {
        x_pointer[j] = qx_q_pointer[j] * qx_s_pointer[j];
    }
}