// SPDX-License-Identifier: Apache-2.0
#ifdef R2SK_EXCLUSIVE
#include <core/kernel/cuda/sampling_launchers.h>
#include <core/kernel/cuda/topk_r2sk/exclusive.h>
#include <cuda_fp16.h>

#include <common/hie_bfloat16.hpp>
#else
#include <core/kernel/cuda/cuda_kernel.h>
#endif
#include <core/kernel/cuda/topk_r2sk/decode_graph.h>
#include <curand_kernel.h>

#include <algorithm>
#include <array>
#include <core/kernel/cuda/topk_r2sk/r2sk/bfloat16_graph.hpp>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using Bf16 = hie::bfloat16;
constexpr int kBatch = 2;
constexpr int kVocab = 2053;
constexpr int kRank = 20;

void Check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}
void Require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
void CheckHie(hiednnStatus_t result) {
  Require(result == HIEDNN_STATUS_SUCCESS, "HIE-DNN status");
}

struct Stream {
  Stream() { Check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
  cudaStream_t value;
};

struct HieHandle {
  explicit HieHandle(cudaStream_t stream) {
    CheckHie(hiednnCreateCudaHandle(&value));
    CheckHie(hiednnSetCudaStream(value, stream));
  }
  ~HieHandle() { hiednnDestroyCudaHandle(value); }
  hiednnCudaHandle_t value;
};

template <class T>
struct Buffer {
  explicit Buffer(size_t count) {
    Check(cudaMalloc(reinterpret_cast<void**>(&data), sizeof(T) * count));
  }
  ~Buffer() { cudaFree(data); }
  T* data = nullptr;
};

template <class T>
void Upload(Buffer<T>& buffer, const T* data, size_t count,
            cudaStream_t stream) {
  Check(cudaMemcpyAsync(buffer.data, data, sizeof(T) * count,
                        cudaMemcpyHostToDevice, stream));
}

template <class T>
std::vector<T> Read(const Buffer<T>& buffer, size_t count) {
  std::vector<T> data(count);
  Check(cudaMemcpy(data.data(), buffer.data, count * sizeof(T),
                   cudaMemcpyDeviceToHost));
  return data;
}

template <class Word>
struct Arm {
  explicit Arm(size_t bytes) : scratch(bytes) {}
  Buffer<Word> scores{kBatch * kRank};
  Buffer<Word> tmp{kBatch * kRank};
  Buffer<int> indices{kBatch * kRank}, counts{kBatch};
  Buffer<int64_t> tokens{kBatch};
  Buffer<curandState_t> state{kBatch};
  Buffer<void*> rng{kBatch};
  Buffer<unsigned char> scratch;
};

template <class T, class Word>
void Run(int device, r2sk::SelectorFormat format, Word one, Word two,
         Word inf) {
  using namespace allspark::cuda;
  Stream queue;
  const auto stream = queue.value;
  HieHandle handle(stream);
  Buffer<Word> logits(kBatch * kVocab);
  Buffer<float> p(kBatch), temperature(kBatch);
  size_t selection_bytes = 0, topp_bytes = 0;
  r2sk::SelectorShape shape{kBatch, kVocab, kRank};
  shape.format = format;
#ifdef R2SK_EXCLUSIVE
  const auto f = format == r2sk::SelectorFormat::fp32   ? R2skFormat::FP32
                 : format == r2sk::SelectorFormat::fp16 ? R2skFormat::FP16
                                                        : R2skFormat::BF16;
  selection_bytes = ExclusiveBytes(f, kBatch, kVocab, kRank);
#else
  TopKRadixGetWorkspaceSize<T>(&selection_bytes, kBatch, kVocab);
#endif
  TopPSoftmaxGetWorkspaceSize<T>(&topp_bytes, kBatch, kRank, true);
  const size_t graph_bytes = format == r2sk::SelectorFormat::fp32
                                 ? r2sk::float32_graph_bytes(shape)
                                 : r2sk::bfloat16_graph_bytes(shape);
  size_t bytes = std::max({selection_bytes, topp_bytes, graph_bytes}) + 256;
  Arm<Word> eager(bytes), graph(bytes);
  constexpr int slot_stride = 128;
  static_assert(slot_stride >= kBatch * kRank);
  Buffer<Word> alternate_tmp(24 * slot_stride);
  R2skDecodeGraph selector(device);
  for (auto* a : {&eager, &graph}) {
    for (int row = 0; row < kBatch; ++row) {
      SampleKernelInitLauncher(a->state.data + row, 1234 + row, 1, stream);
    }
  }

  std::vector<Word> input(kBatch * kVocab);
  const std::array<int, kBatch> initial_counts{kRank, kRank - 3};
  int graph_launches = 0;
#ifdef R2SK_EXCLUSIVE
  const bool stress_cache = format == r2sk::SelectorFormat::bf16;
  const int steps = stress_cache ? 47 : 21;
#else
  constexpr int steps = 20;
#endif
  for (int step = 0; step < steps; ++step) {
    std::fill(input.begin(), input.end(), one);
    for (int j = 0; j < kRank + 7; ++j) {
      input[(step * 7 + j) % kVocab] = two + j;
    }
    for (int j = 0; j < 24; ++j) {
      // Row one has nine higher-bin winners, fifteen distinct upper-boundary
      // values, and a large boundary bin. Its sorted selected values are
      // unique.
      input[kVocab + (step * 13 + j) % kVocab] =
          j < 9 ? two + j : one + 1 + j - 9;
    }
#ifdef R2SK_EXCLUSIVE
    const bool invalid = false;
#else
    const bool invalid = step == 8 || step == 12;
#endif
    if (step == 8) input.back() = inf + 1;
    if (step == 12) input.back() = inf | (Word{1} << (sizeof(Word) * 8 - 1));
    Upload(logits, input.data(), input.size(), stream);
    const std::array<float, kBatch> top_p{0.70f + (step % 3) * 0.1f, 0.85f};
    const std::array<float, kBatch> temp{0.65f, 0.85f + (step % 2) * 0.2f};
    Upload(p, top_p.data(), top_p.size(), stream);
    Upload(temperature, temp.data(), temp.size(), stream);
    for (auto* a : {&eager, &graph}) {
      // Pointer table stays in place across graph launches. Swap its contents
      // to model active requests changing slots in the packed decode batch.
      const int first = step >= 10 ? 1 : 0;
      const std::array<void*, kBatch> states{a->state.data + first,
                                             a->state.data + (1 - first)};
      Upload(a->rng, states.data(), states.size(), stream);
      Upload(a->counts, initial_counts.data(), initial_counts.size(), stream);
      Check(cudaMemsetAsync(a->tokens.data, 0xcc, kBatch * sizeof(int64_t),
                            stream));
      // Host arrays above may go out of scope after completion of these copies.
      Check(cudaStreamSynchronize(stream));
    }
    // Switch buffers to capture a second graph after eager work used the
    // handle.
    int slot = step % 2;
#ifdef R2SK_EXCLUSIVE
    // Fill the remaining 22 entries, refresh slot 0, then insert slot 24.
    // LRU must retain 0 and evict 1. FIFO would evict 0 instead.
    if (step >= 21 && step <= 42) slot = step - 19;
    if (step == 43 || step == 45) slot = 0;
    if (step == 44) slot = 24;
    if (step == 46) slot = 1;
#endif
    auto* temp_probs =
        slot ? alternate_tmp.data + (slot - 1) * slot_stride : graph.tmp.data;
    DecodeGraphArgs args{logits.data,
                         graph.scores.data,
                         temp_probs,
                         graph.indices.data,
                         graph.tokens.data,
                         graph.rng.data,
                         graph.counts.data,
                         p.data,
                         temperature.data,
                         graph.scratch.data,
                         bytes - 16 * (step % 3),
                         bytes,
                         handle.value,
                         stream,
                         kBatch,
                         kVocab,
                         kRank,
                         format};
#ifdef R2SK_EXCLUSIVE
    if (step == 20) {
      // A caller can own the capture, including input preparation nodes.
      cudaGraph_t outer;
      cudaGraphExec_t exec;
      Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      Check(cudaMemsetAsync(graph.tokens.data, 0, kBatch * sizeof(int64_t),
                            stream));
      Require(EnqueueDecodeSampling(args), "outer capture declined");
      Check(cudaStreamEndCapture(stream, &outer));
      Check(cudaGraphInstantiate(&exec, outer, 0));
      Check(cudaGraphLaunch(exec, stream));
      Check(cudaStreamSynchronize(stream));
      Check(cudaGraphExecDestroy(exec));
      Check(cudaGraphDestroy(outer));
    } else
#endif
    {
      if (step == 4) {
        auto small = args;
        small.scratch_bytes = graph_bytes - 1;
        Require(!selector.Prepare(small),
                "cached binding accepted short scratch");
      }
      Require(selector.Prepare(args), "valid graph shape failed preflight");
      Check(cudaStreamSynchronize(stream));
      Require(selector.LaunchPrepared() == !invalid,
              "preflight result mismatch");
      Check(cudaStreamSynchronize(stream));
      if (invalid) {
        Require(Read(graph.tokens, kBatch) == Read(eager.tokens, kBatch),
                "rejected graph changed its tokens");
        continue;
      }
      ++graph_launches;
    }
    auto* scores = reinterpret_cast<T*>(eager.scores.data);
#ifdef R2SK_EXCLUSIVE
    Check(ExclusiveTopK(f, logits.data, scores, eager.indices.data, kBatch,
                        kVocab, kRank, eager.scratch.data, bytes, stream));
#else
    TopKRadixKernelLauncher(scores, eager.indices.data,
                            reinterpret_cast<const T*>(logits.data),
                            eager.scratch.data, kBatch, kVocab, kRank, stream);
#endif
    TopPSoftmaxLauncher(eager.counts.data, scores, eager.indices.data,
                        static_cast<const T*>(scores), p.data, temperature.data,
                        reinterpret_cast<T*>(eager.tmp.data),
                        eager.scratch.data, bytes, kBatch, kRank, true,
                        handle.value, stream);
    SampleKernelLauncher(eager.tokens.data, eager.rng.data, scores,
                         eager.indices.data, kBatch, eager.counts.data, kRank,
                         stream, nullptr);
    Check(cudaStreamSynchronize(stream));

    const auto counts = Read(graph.counts, kBatch);
    Require(counts == Read(eager.counts, kBatch), "top-p counts differ");
    const auto ids = Read(graph.indices, kBatch * kRank);
    Require(ids == Read(eager.indices, kBatch * kRank),
            "top-k ranked IDs differ");
    const auto logits_graph = Read(graph.scores, kBatch * kRank);
    const auto logits_eager = Read(eager.scores, kBatch * kRank);
    for (int row = 0; row < kBatch; ++row) {
      for (int rank = 0; rank < counts[row]; ++rank) {
        const int j = row * kRank + rank;
        Require(logits_graph[j] == logits_eager[j],
                "top-p probabilities differ");
      }
    }
    Require(Read(graph.tokens, kBatch) == Read(eager.tokens, kBatch),
            "graph and eager sampled tokens differ");
  }
  const auto stats = selector.Stats();
  Require(stats.hits + stats.captures == graph_launches,
          "cache accounting mismatch");
#ifdef R2SK_EXCLUSIVE
  Require(graph_launches == steps - 1, "unexpected replay count");
  Require(stats.captures == (stress_cache ? 26 : 2) &&
              stats.evictions == (stress_cache ? 2 : 0),
          "LRU reuse mismatch");
  std::cout << "PASS decode sampling format=" << int(format)
            << " launches=" << graph_launches << " captures=" << stats.captures
            << " hits=" << stats.hits << " evictions=" << stats.evictions
            << ", outer capture, GPU fallback and exact tokens\n";
#else
  Require(stats.captures == 2 && stats.evictions == 0, "cache reuse mismatch");
  Require(graph_launches == 18, "unexpected replay count");
  std::cout << "PASS decode sampling parity: 18 graph calls, two captured "
               "bindings, changing logits, top-p, "
               "temperatures and RNG pointers, exact probabilities and tokens, "
               "NaN and infinity fallback.\n";
#endif
}

}  // namespace

int main() {
  try {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) {
      std::cout << "R2S-K decode graph tests require a visible CUDA device\n";
      return 77;
    }
    Check(status);
    int device = 0, major = 0;
    Check(cudaGetDevice(&device));
    Check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                 device));
    if (major < 8) return 77;
    Run<Bf16, uint16_t>(device, r2sk::SelectorFormat::bf16, 0x3f80, 0x4000,
                        0x7f80);
#ifdef R2SK_EXCLUSIVE
#ifdef ENABLE_FP16
    Run<half, uint16_t>(device, r2sk::SelectorFormat::fp16, 0x3c00, 0x4000,
                        0x7c00);
#endif
    Run<float, uint32_t>(device, r2sk::SelectorFormat::fp32, 0x3f800000,
                         0x40000000, 0x7f800000);
#endif
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
