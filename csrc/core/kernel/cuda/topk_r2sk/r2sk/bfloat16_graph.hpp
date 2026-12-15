// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "core.hpp"

namespace r2sk {

constexpr uint32_t kBFloat16MaxRank = 4096;

enum class SelectorFormat { bf16, fp16, fp32 };
using Float16Format = SelectorFormat;

struct SelectorShape {
  uint32_t batch;
  uint32_t vocabulary;
  uint32_t k;
  uint32_t sort_limit = 1024;
  uint32_t block_cap = 1280;
  // Deferred sorts all k together. Serial and overlap sort strict winner
  // runs separately. Overlap requires a fork, otherwise it runs serially.
  WinnerSort winner_sort = WinnerSort::overlap;
  bool wide_final_sort = true;
  SelectorFormat format = SelectorFormat::bf16;
  bool wide_first_sort = false;
};

using BFloat16GraphShape = SelectorShape;

enum class GraphRoute : uint32_t { exact, early_sort, refine, invalid_nan };

struct BFloat16GraphRow {
  GraphRoute route;
  uint32_t first_winners;
  uint32_t first_boundary;
  uint32_t passes;
  uint32_t last_winners;
  uint32_t last_ties;
};

// Resources are created before capture and kept alive for graph replay.
// Leaving these handles null selects the same schedule on one stream.
struct SelectorFork {
  cudaStream_t stream = nullptr;
  cudaEvent_t ready = nullptr;
  cudaEvent_t done = nullptr;
};

using BFloat16GraphFork = SelectorFork;

// FP32 [batch,vocabulary] -> descending [batch,k] values and row indices.
// Same arena and fork lifetime as the 16-bit API. With no pinned flag, the
// caller guarantees finite data. With a flag, decline before finish if set.
uint64_t float32_graph_bytes(SelectorShape shape);
void begin_float32_selection(SelectorShape shape, const float* input,
                             void* arena, uint64_t bytes, cudaStream_t stream,
                             uint32_t* pinned_nonfinite = nullptr);
void finish_float32_selection(SelectorShape shape, float* values,
                              uint32_t* indices, void* arena, uint64_t bytes,
                              cudaStream_t stream, SelectorFork fork = {});

uint64_t bfloat16_graph_bytes(BFloat16GraphShape shape);

// Start a selection and optionally copy the batch-wide nonfinite flag into
// pinned host memory. With that option, synchronize the stream and decline
// on a nonzero flag before finishing. The same arena, shape and stream must
// be used for both calls.
void begin_bfloat16_selection(BFloat16GraphShape shape, const void* input,
                              void* arena, uint64_t arena_bytes,
                              cudaStream_t stream,
                              uint32_t* pinned_nonfinite = nullptr);
void finish_bfloat16_selection(BFloat16GraphShape shape, void* values,
                               uint32_t* indices, void* arena,
                               uint64_t arena_bytes, cudaStream_t stream,
                               BFloat16GraphFork fork = {},
                               BFloat16GraphRow* rows = nullptr);

// Dense BF16 or FP16 [batch,vocabulary] in, descending [batch,k] in the
// original format and
// row-relative indices out. Signed zeros compare as equal numerically.
// Infinities are ordered numerically. NaN rows leave both outputs untouched
// and report invalid_nan. Callers omitting rows must ensure no NaNs.
// Buffers must be disjoint and survive until the graph or stream is done.
// The arena is borrowed, 256-byte aligned, and exclusive to an in-flight call.
void enqueue_bfloat16_graph(BFloat16GraphShape shape, const void* input,
                            void* values, uint32_t* indices, void* arena,
                            uint64_t arena_bytes, cudaStream_t stream,
                            BFloat16GraphFork fork = {},
                            BFloat16GraphRow* rows = nullptr);

#ifdef R2SK_EXCLUSIVE
// GPU-only graph entry. The caller owns the arena and optional fork.
// Infinities sort numerically and NaN rows use the device fallback.
void enqueue_selector_graph(SelectorShape shape, const void* input,
                            void* values, int* ids, void* arena, uint64_t bytes,
                            cudaStream_t stream, SelectorFork fork = {});
#endif

}  // namespace r2sk
