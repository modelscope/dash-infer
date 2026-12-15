// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>

#include "r2sk/bfloat16_graph.hpp"

namespace allspark::cuda {

// One instance per GenerateOp. Calls are serialized by that operator.
// Device storage is borrowed from the engine's top-k/top-p scratch arena.
class R2skSampling {
 public:
#ifdef R2SK_EXCLUSIVE
  static constexpr int kMaxEagerRank = r2sk::kBFloat16MaxRank;
#else
  static constexpr int kMaxEagerRank = 256;
#endif

  explicit R2skSampling(
      int device, r2sk::WinnerSort schedule = r2sk::WinnerSort::overlap,
      bool wide_final_sort = true,
      r2sk::SelectorFormat format = r2sk::SelectorFormat::bf16,
      bool wide_first_sort = false);
  ~R2skSampling();

  size_t ReserveBytes(int max_batch, int vocabulary);
  void Wait();

  // Start the first histogram without touching the outputs. Synchronize
  // stream before FinishPrepared, which leaves outputs untouched on fallback.
  bool Prepare(const void* logits, void* values, int* indices, int batch,
               int vocabulary, int k, void* arena, size_t arena_bytes,
               cudaStream_t stream);
  bool FinishPrepared();

  // True means the output is enqueued on stream. False leaves the output
  // untouched so the caller can use its fallback on that same stream.
  bool Try(const void* logits, void* values, int* indices, int batch,
           int vocabulary, int k, void* arena, size_t arena_bytes,
           cudaStream_t stream);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace allspark::cuda
