// SPDX-License-Identifier: Apache-2.0
// Copyright (c) Alibaba, Inc. and its affiliates.
#pragma once

#include <cuda_runtime_api.h>
#include <hiednn_cuda.h>

#include <cstddef>
#include <cstdint>

namespace allspark {
namespace cuda {
template <typename T>
void TopPSoftmaxLauncher(int* topp_count, T* topp_probs, int* topp_indices,
                         const T* input_logits, const float* p_values,
                         const float* temperatures, T* temp_probs,
                         void* workspace, size_t ws_size_in_bytes,
                         int batch_size, int length, bool input_is_sorted,
                         hiednnCudaHandle_t handle, cudaStream_t stream);
template <typename T>
void TopPSoftmaxGetWorkspaceSize(size_t* sizeInBytes, int batch_size,
                                 int length, bool input_is_sorted);

template <typename T>
void SampleKernelLauncher(int64_t* out, void** states, T* in, const int* indice,
                          int batch_size, int* num_arr, int stride,
                          cudaStream_t stream, void* device_prop);
void SampleKernelInitLauncher(void* state, unsigned long long seed,
                              int batch_size, cudaStream_t stream);
}  // namespace cuda
}  // namespace allspark
