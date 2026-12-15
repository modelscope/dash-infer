// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <tuple>
#include <vector>

#include "common/hie_bfloat16.hpp"
#include "core/kernel/cuda/sampling_launchers.h"
#include "decode_graph.h"
#include "r2sk/bfloat16_graph.hpp"
#include "r2sk/cuda.hpp"
#include "sampling.h"

namespace allspark::cuda {
namespace {

constexpr int kMaxGraphs = 24;

auto Arguments(const DecodeGraphArgs& a) {
  // Byte capacities are validated on every call. They do not change kernel
  // arguments once all fixed-address regions have enough room.
  return std::tie(a.logits, a.scores, a.temp_probs, a.indices, a.tokens,
                  a.rng_states, a.counts, a.top_p, a.temperature, a.scratch,
                  a.hiednn, a.stream, a.batch, a.vocabulary, a.k, a.format);
}

r2sk::SelectorShape Shape(const DecodeGraphArgs& a) {
  r2sk::SelectorShape shape{static_cast<uint32_t>(a.batch),
                            static_cast<uint32_t>(a.vocabulary),
                            static_cast<uint32_t>(a.k)};
  shape.format = a.format;
  shape.wide_first_sort = a.format != r2sk::SelectorFormat::bf16;
  return shape;
}

template <class T>
bool FitsTopP(const DecodeGraphArgs& a) {
  size_t required;
  TopPSoftmaxGetWorkspaceSize<T>(&required, a.batch, a.k, true);
  return a.scratch_bytes >= required;
}

bool Supported(const DecodeGraphArgs& a) {
  if (a.batch < 1 || a.batch > 65535 || a.k < 2 ||
      a.k > R2skSampling::kMaxEagerRank || a.vocabulary <= a.k || !a.scratch ||
      reinterpret_cast<uintptr_t>(a.scratch) % 256 ||
      a.workspace_bytes < a.scratch_bytes || !a.logits || !a.scores ||
      !a.temp_probs || !a.indices || !a.tokens || !a.rng_states || !a.counts ||
      !a.top_p || !a.temperature || !a.hiednn)
    return false;
  switch (a.format) {
    case r2sk::SelectorFormat::bf16:
      return a.scratch_bytes >= r2sk::bfloat16_graph_bytes(Shape(a)) &&
             FitsTopP<hie::bfloat16>(a);
#ifdef R2SK_EXCLUSIVE
#ifdef ENABLE_FP16
    case r2sk::SelectorFormat::fp16:
      return a.scratch_bytes >= r2sk::bfloat16_graph_bytes(Shape(a)) &&
             FitsTopP<half>(a);
#endif
    case r2sk::SelectorFormat::fp32:
      return a.scratch_bytes >= r2sk::float32_graph_bytes(Shape(a)) &&
             FitsTopP<float>(a);
#endif
    default:
      return false;
  }
}

template <class T>
void Sample(const DecodeGraphArgs& a) {
  auto* scores = static_cast<T*>(a.scores);
  TopPSoftmaxLauncher(a.counts, scores, a.indices,
                      static_cast<const T*>(scores), a.top_p, a.temperature,
                      static_cast<T*>(a.temp_probs), a.scratch, a.scratch_bytes,
                      a.batch, a.k, true, a.hiednn, a.stream);
  SampleKernelLauncher(a.tokens, a.rng_states, scores, a.indices, a.batch,
                       a.counts, a.k, a.stream, nullptr);
  r2sk::cuda_check(cudaGetLastError(), "enqueue graph sampler");
}

void Enqueue(const DecodeGraphArgs& a, r2sk::SelectorFork fork) {
#ifdef R2SK_EXCLUSIVE
  r2sk::enqueue_selector_graph(Shape(a), a.logits, a.scores, a.indices,
                               a.scratch, a.scratch_bytes, a.stream, fork);
  if (a.format == r2sk::SelectorFormat::fp32) return Sample<float>(a);
#ifdef ENABLE_FP16
  if (a.format == r2sk::SelectorFormat::fp16) return Sample<half>(a);
#endif
#else
  r2sk::finish_bfloat16_selection(Shape(a), a.scores,
                                  reinterpret_cast<uint32_t*>(a.indices),
                                  a.scratch, a.scratch_bytes, a.stream, fork);
#endif
  Sample<hie::bfloat16>(a);
}

cudaGraphExec_t Capture(const DecodeGraphArgs& a,
                        r2sk::BFloat16GraphFork fork) {
  cudaGraph_t graph = nullptr;
  r2sk::cuda_check(
      cudaStreamBeginCapture(a.stream, cudaStreamCaptureModeThreadLocal),
      "begin decode sampling capture");
  try {
    Enqueue(a, fork);
  } catch (...) {
    cudaStreamEndCapture(a.stream, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  r2sk::cuda_check(cudaStreamEndCapture(a.stream, &graph),
                   "end decode sampling capture");
  cudaGraphExec_t executable = nullptr;
  const auto result = cudaGraphInstantiate(&executable, graph, 0);
  cudaGraphDestroy(graph);
  r2sk::cuda_check(result, "instantiate decode sampling graph");
  return executable;
}

}  // namespace

#ifdef R2SK_EXCLUSIVE
bool EnqueueDecodeSampling(const DecodeGraphArgs& a, r2sk::SelectorFork fork) {
  if (!Supported(a)) return false;
  Enqueue(a, fork);
  return true;
}
#endif

struct R2skDecodeGraph::State {
  explicit State(int device_id)
      : device(device_id),
        trace(std::getenv("AS_TRACE_R2SK_DECODE_GRAPH") != nullptr) {}

  ~State() {
    if (!fork.stream && !flag && !done) return;
    int previous = device;
    const bool restore =
        cudaGetDevice(&previous) == cudaSuccess && previous != device;
    if (restore) cudaSetDevice(device);
    if (prepared.logits) cudaStreamSynchronize(prepared.stream);
    if (pending) cudaEventSynchronize(done);
    for (auto& entry : graphs) cudaGraphExecDestroy(entry.exec);
    if (done) cudaEventDestroy(done);
    if (fork.ready) cudaEventDestroy(fork.ready);
    if (fork.done) cudaEventDestroy(fork.done);
    if (fork.stream) cudaStreamDestroy(fork.stream);
    if (flag) cudaFreeHost(flag);
    if (restore) cudaSetDevice(previous);
  }

  void Initialize() {
    if (initialized) return;
    r2sk::cuda_check(
        cudaStreamCreateWithFlags(&fork.stream, cudaStreamNonBlocking),
        "create decode graph winner stream");
    r2sk::cuda_check(
        cudaEventCreateWithFlags(&fork.ready, cudaEventDisableTiming),
        "create decode graph ready event");
    r2sk::cuda_check(
        cudaEventCreateWithFlags(&fork.done, cudaEventDisableTiming),
        "create decode graph join event");
    r2sk::cuda_check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming),
                     "create decode graph completion event");
#ifndef R2SK_EXCLUSIVE
    r2sk::cuda_check(
        cudaMallocHost(reinterpret_cast<void**>(&flag), sizeof(*flag)),
        "allocate decode graph input status");
#endif
    graphs.reserve(kMaxGraphs);
    initialized = true;
  }

  struct Entry {
    DecodeGraphArgs args;
    cudaGraphExec_t exec;
  };

  int device;
  bool initialized = false;
  DecodeGraphStats stats;
  bool trace;
  uint32_t* flag = nullptr;
  cudaEvent_t done = nullptr;
  r2sk::BFloat16GraphFork fork;
  std::vector<Entry> graphs;
  DecodeGraphArgs prepared{};
  bool pending = false;
};

R2skDecodeGraph::R2skDecodeGraph(int device)
    : state_(std::make_unique<State>(device)) {}
R2skDecodeGraph::~R2skDecodeGraph() = default;

bool R2skDecodeGraph::Prepare(const DecodeGraphArgs& a) {
  auto& s = *state_;
  s.prepared = {};
  if (!Supported(a)) return false;
  cudaStreamCaptureStatus status;
  r2sk::cuda_check(cudaStreamIsCapturing(a.stream, &status),
                   "query decode sampling stream");
  if (status != cudaStreamCaptureStatusNone) return false;
  s.Initialize();
#ifndef R2SK_EXCLUSIVE
  r2sk::begin_bfloat16_selection(Shape(a), a.logits, a.scratch, a.scratch_bytes,
                                 a.stream, s.flag);
#endif
  s.prepared = a;
  return true;
}

bool R2skDecodeGraph::LaunchPrepared() {
  auto& s = *state_;
  const auto a = s.prepared;
  s.prepared = {};
  if (!a.logits || (s.flag && *s.flag)) return false;

  auto entry = std::find_if(
      s.graphs.begin(), s.graphs.end(),
      [&](const auto& e) { return Arguments(e.args) == Arguments(a); });
  const bool cached = entry != s.graphs.end();
  if (cached) {
    ++s.stats.hits;
    // Keep the most recently used binding last, including exact cache hits.
    std::rotate(entry, entry + 1, s.graphs.end());
    entry = s.graphs.end() - 1;
  } else {
    cudaGraphExec_t executable = Capture(a, s.fork);
    ++s.stats.captures;
    if (s.graphs.size() == kMaxGraphs) {
      // The caller serializes uses of the sampler and its shared scratch.
      cudaGraphExecDestroy(s.graphs.front().exec);
      s.graphs.erase(s.graphs.begin());
      ++s.stats.evictions;
    }
    s.graphs.push_back({a, executable});
    entry = s.graphs.end() - 1;
  }

  r2sk::cuda_check(cudaGraphLaunch(entry->exec, a.stream),
                   "launch decode sampler graph");
  const auto result = cudaEventRecord(s.done, a.stream);
  if (result != cudaSuccess) cudaStreamSynchronize(a.stream);
  r2sk::cuda_check(result, "record decode sampler completion");
  s.pending = true;
  if (s.trace) {
    LOG(INFO) << "R2SK_DECODE_GRAPH cached=" << cached << " batch=" << a.batch
              << " k=" << a.k << " hits=" << s.stats.hits
              << " captures=" << s.stats.captures
              << " evictions=" << s.stats.evictions;
  }
  return true;
}

DecodeGraphStats R2skDecodeGraph::Stats() const { return state_->stats; }

}  // namespace allspark::cuda
