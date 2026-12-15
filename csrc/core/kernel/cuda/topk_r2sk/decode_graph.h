// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <hiednn_cuda.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "r2sk/bfloat16_graph.hpp"

namespace allspark::cuda {

// Post-logits preparation and pre-token-history device buffers for one batch.
struct DecodeGraphArgs {
  const void* logits;
  void* scores;
  void* temp_probs;
  int* indices;
  int64_t* tokens;
  void** rng_states;
  int* counts;
  const float* top_p;
  const float* temperature;
  void* scratch;
  size_t scratch_bytes;
  size_t workspace_bytes;
  hiednnCudaHandle_t hiednn;
  cudaStream_t stream;
  int batch;
  int vocabulary;
  int k;
  r2sk::SelectorFormat format = r2sk::SelectorFormat::bf16;
};

#ifdef R2SK_EXCLUSIVE
// For a caller already capturing a larger graph. All bindings, the HIE
// handle and optional worker resources must live through the last replay.
bool EnqueueDecodeSampling(const DecodeGraphArgs& args,
                           r2sk::SelectorFork fork = {});
#endif

struct DecodeGraphStats {
  uint64_t hits = 0, captures = 0, evictions = 0;
};

class R2skDecodeGraph {
 public:
  explicit R2skDecodeGraph(int device);
  ~R2skDecodeGraph();

  // Validate bindings before the caller's existing synchronization.
  // Returns false for unsupported shapes, leaving the caller's buffers intact.
  bool Prepare(const DecodeGraphArgs& args);

  // In mixed builds the first histogram runs in Prepare to preserve the
  // native fallback. Exclusive builds capture the complete sampler.
  bool LaunchPrepared();
  DecodeGraphStats Stats() const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace allspark::cuda
