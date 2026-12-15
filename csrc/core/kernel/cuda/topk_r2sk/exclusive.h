// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace allspark::cuda {

enum class R2skFormat { BF16, FP16, FP32 };

// Contiguous [batch, n] -> descending [batch, k], row-local indices.
// Non-overlapping buffers. NaNs rank last. Ties may return any occurrences.
// The caller owns scratch and keeps it alive until stream completion.
size_t ExclusiveBytes(R2skFormat format, int batch, int n, int k);
cudaError_t ExclusiveTopK(R2skFormat format, const void* input, void* output,
                          int* ids, int batch, int n, int k, void* scratch,
                          size_t bytes, cudaStream_t stream);

// Only flagged rows execute this slow path. The shared tile holds at most
// 4096 selected pairs. Input NaNs keep their raw payload and rank last.
void SelectNanRows(R2skFormat format, const void* input, void* output, int* ids,
                   int batch, int n, int k, const uint32_t* flags,
                   unsigned stride, cudaStream_t stream);

}  // namespace allspark::cuda
