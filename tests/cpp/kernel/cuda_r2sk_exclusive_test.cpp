// SPDX-License-Identifier: Apache-2.0
#include <core/kernel/cuda/topk_r2sk/exclusive.h>
#ifdef R2SK_EXCLUSIVE
#include <core/kernel/cuda/topk_r2sk/sampling.h>
#elif defined(R2SK_STANDALONE_CONTROL)
#include <cuda_fp16.h>

#include <cstdint>

// Match the C++ ABI of the exported native selector. The test uses only
// pointers to BF16 storage, so the type definition is unnecessary here.
namespace __hie_buildin {
struct bfloat16;
}
namespace hie {
using bfloat16 = __hie_buildin::bfloat16;
}
namespace allspark::cuda {
template <class T>
void TopKRadixKernelLauncher(T*, int*, const T*, void*, int, int, int64_t,
                             cudaStream_t);
template <class T>
void TopKRadixGetWorkspaceSize(size_t*, int, int);
}  // namespace allspark::cuda
#else
#include <core/kernel/cuda/cuda_kernel.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace allspark::cuda;
using F = R2skFormat;
using U = uint32_t;

void Check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void Require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
template <class T>
struct Device {
  T* p;
  explicit Device(size_t n) {
    Check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
  }
  ~Device() { cudaFree(p); }
};

template <F format, class T>
void Test(cudaStream_t stream, int b, int n, int k, bool edge, int reps,
          bool compare_wide = false, bool compare_worker = false,
          bool current = false, bool replay = false) {
  constexpr U sign = U{1} << (sizeof(T) * 8 - 1);
  constexpr U inf = format == F::FP32   ? 0x7f800000
                    : format == F::FP16 ? 0x7c00
                                        : 0x7f80;
  const char* name = format == F::BF16   ? "bf16"
                     : format == F::FP16 ? "fp16"
                                         : "fp32";
  // Numeric oracle by signed magnitude. Both zero encodings compare equal.
  auto score = [](T bits) -> int64_t {
    U magnitude = bits & (sign - 1);
    if (magnitude > inf) return INT64_MIN;
    return bits & sign ? -int64_t(magnitude) : int64_t(magnitude);
  };
  constexpr int guard_items = 128;
  size_t total = size_t(b) * n, kept = size_t(b) * k;
  Device<T> in(total), values(kept + 2 * guard_items);
  Device<int> ids(kept + 2 * guard_items);
  size_t bytes = 0;
#ifdef R2SK_EXCLUSIVE
  using Sort = r2sk::WinnerSort;
  using Format = r2sk::SelectorFormat;
  constexpr auto input_format = format == F::FP32   ? Format::fp32
                                : format == F::FP16 ? Format::fp16
                                                    : Format::bf16;
  constexpr bool fp32 = format == F::FP32;
  R2skSampling deferred(0, Sort::deferred, fp32, input_format, fp32);
  R2skSampling serial(0, Sort::serial, fp32, input_format, fp32);
  R2skSampling overlap(0, Sort::overlap, fp32, input_format, fp32);
  R2skSampling wide(0, Sort::overlap, true, input_format);
  R2skSampling wide_worker(0, Sort::overlap, true, input_format, true);
  R2skSampling* selectors[] = {&deferred, &serial, &overlap,
                               nullptr,   &wide,   &wide_worker};
  const bool fp16_optimized = format == F::FP16 && (compare_wide || !reps);
  const bool fp32_optimized = fp32 && (compare_wide || !reps);
  const bool optimized =
      !edge &&
      (current || format == F::BF16 || fp16_optimized || fp32_optimized) &&
      k >= 2 && k <= R2skSampling::kMaxEagerRank && k < n;
  bytes = ExclusiveBytes(format, b, n, k);
  if (optimized) bytes = std::max(bytes, overlap.ReserveBytes(b, n));
  for (auto* selector : {&deferred, &serial, &wide, &wide_worker})
    if (optimized) selector->ReserveBytes(b, n);
  const char* methods[] = {"r2sk_deferred",         "r2sk_serial",
                           "r2sk_overlap",          "r2sk_general",
                           "r2sk_overlap_sort1024", "r2sk_overlap_worker1024",
                           "r2sk_device",           "r2sk_graph"};
  std::vector<int> order =
      optimized ? std::vector<int>{0, 1, 2} : std::vector<int>{3};
  if (optimized && (k > 256 || fp32))
    order.push_back(
        3);  // Previous large-k backend, outside the schedule comparison.
  if (optimized && !fp32 && k > 2048 && (compare_wide || !reps))
    order.push_back(4);
  // The FP16 sweep compares the default controller with its general fallback.
  if (optimized && fp16_optimized && reps) order = {3, k > 2048 ? 4 : 2};
  if (optimized && compare_worker) order = {4, 5};
  if (current) {
    Require(optimized, "current sweep requires the optimized selector");
    // Match GenerateOp's eager configuration, including the wide FP16
    // and FP32 worker sort for k above 2048.
    const int mode = format == F::BF16 ? 4 : 5;
    order = replay ? std::vector<int>{mode, 6, 7} : std::vector<int>{mode};
    methods[mode] = "r2sk_current";
  }
  // Exercise both fallback and replay on identical exceptional inputs.
  const bool graph_edge = edge && k >= 2 && k <= 4096 && k < n;
  r2sk::SelectorShape shape{U(b), U(n), U(k)};
  shape.format = input_format;
  shape.wide_first_sort = format != F::BF16;
  r2sk::SelectorFork fork;
  cudaGraph_t captured = nullptr;
  cudaGraphExec_t replay_exec = nullptr;
  if (graph_edge || replay) {
    if (graph_edge) order.push_back(7);
    const size_t required = fp32 ? r2sk::float32_graph_bytes(shape)
                                 : r2sk::bfloat16_graph_bytes(shape);
    bytes = std::max(bytes, required);
    Check(cudaStreamCreateWithFlags(&fork.stream, cudaStreamNonBlocking));
    Check(cudaEventCreateWithFlags(&fork.ready, cudaEventDisableTiming));
    Check(cudaEventCreateWithFlags(&fork.done, cudaEventDisableTiming));
  }
#else
  using Native = std::conditional_t<
      format == F::FP16, half,
      std::conditional_t<format == F::BF16, hie::bfloat16, float> >;
  TopKRadixGetWorkspaceSize<Native>(&bytes, b, n);
  const char* methods[] = {"radik"};
  std::vector<int> order{0};
#endif
  Device<unsigned char> arena(bytes + 256);
  auto invoke = [&](int mode) {
#ifdef R2SK_EXCLUSIVE
    if (mode == 7) {
      Check(cudaGraphLaunch(replay_exec, stream));
    } else if (mode == 6) {
      r2sk::enqueue_selector_graph(shape, in.p, values.p + guard_items,
                                   ids.p + guard_items, arena.p, bytes, stream,
                                   fork);
    } else if (mode != 3) {
      Require(selectors[mode]->Try(in.p, values.p + guard_items,
                                   ids.p + guard_items, b, n, k, arena.p, bytes,
                                   stream),
              "finite fast path declined");
    } else {
      Check(ExclusiveTopK(format, in.p, values.p + guard_items,
                          ids.p + guard_items, b, n, k, arena.p, bytes,
                          stream));
    }
#else
    TopKRadixKernelLauncher(
        reinterpret_cast<Native*>(values.p + guard_items), ids.p + guard_items,
        reinterpret_cast<const Native*>(in.p), arena.p, b, n, k, stream);
#endif
  };
  std::vector<T> input(total), copy(total), got(kept + 2 * guard_items);
  std::vector<int> indices(kept + 2 * guard_items);
  std::mt19937 rng(42);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
#ifdef R2SK_EXCLUSIVE
  if (graph_edge || replay) {
    Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    invoke(6);
    Check(cudaStreamEndCapture(stream, &captured));
    Check(cudaGraphInstantiate(&replay_exec, captured, nullptr, nullptr, 0));
  }
  if (edge) {
    Require(
        ExclusiveTopK(format, in.p, values.p + guard_items, ids.p + guard_items,
                      b, n, k, arena.p, ExclusiveBytes(format, b, n, k) - 1,
                      stream) == cudaErrorInvalidValue,
        "short arena accepted");
    Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    invoke(3);
    Check(cudaStreamEndCapture(stream, &graph));
    Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  }
#endif
  const int validation_rounds = compare_worker && !reps ? 48 : 2;
  for (int repeat = 0; repeat < validation_rounds; ++repeat) {
    for (size_t i = 0; i < total; ++i) {
      // Deterministic finite mixed-sign values with exponents near one.
      constexpr U one = format == F::FP32   ? 0x3f800000
                        : format == F::FP16 ? 0x3c00
                                            : 0x3f80;
      constexpr U unit = format == F::FP32   ? (1u << 23)
                         : format == F::FP16 ? (1u << 10)
                                             : (1u << 7);
      const U polarity = rng() & sign;
      input[i] = polarity | (one - unit + rng() % (2 * unit));
      if (!edge) continue;
      U specials[] = {inf,     inf | sign,      0,       sign,
                      1,       sign | 1,        inf + 1, sign | inf | 3,
                      inf - 1, sign | (inf - 1)};
      switch ((i / n + repeat) % 5) {
        case 0:
          input[i] = specials[i % 10];
          break;
        case 1:
          input[i] = inf | sign;
          break;
        case 2:
          input[i] = (i % n < 7) ? inf : one + (rng() & 15);
          break;
        case 3:
          input[i] = rng();
          break;
        case 4:
          input[i] = i % n < 23 ? one : (sign | one);
          break;
      }
    }
    // A pageable H2D copy can return after staging. Order the upload
    // on the same stream as the first histogram and native selector.
    Check(cudaMemcpyAsync(in.p, input.data(), total * sizeof(T),
                          cudaMemcpyHostToDevice, stream));
    for (int mode : order) {
      Check(cudaMemsetAsync(arena.p, 0xad, bytes + 256, stream));
      Check(cudaMemsetAsync(values.p, 0xcc, got.size() * sizeof(T), stream));
      Check(cudaMemsetAsync(ids.p, 0xcc, indices.size() * sizeof(int), stream));
      if (exec && mode == 3)
        Check(cudaGraphLaunch(exec, stream));
      else
        invoke(mode);
      Check(cudaStreamSynchronize(stream));
      Check(cudaMemcpy(got.data(), values.p, got.size() * sizeof(T),
                       cudaMemcpyDeviceToHost));
      Check(cudaMemcpy(indices.data(), ids.p, indices.size() * sizeof(int),
                       cudaMemcpyDeviceToHost));
      Check(cudaMemcpy(copy.data(), in.p, total * sizeof(T),
                       cudaMemcpyDeviceToHost));
      unsigned char guard[256];
      Check(cudaMemcpy(guard, arena.p + bytes, sizeof(guard),
                       cudaMemcpyDeviceToHost));
      for (auto v : guard) Require(v == 0xad, "scratch overflow");
      Require(input == copy, "input changed");
      for (size_t j = 0; j < guard_items; ++j) {
        for (auto pos : {j, guard_items + kept + j})
          Require(got[pos] == T(0xcccccccc) && U(indices[pos]) == 0xcccccccc,
                  "output guard changed");
      }
      for (int row = 0; row < b; ++row) {
        const T* src = input.data() + size_t(row) * n;
        std::vector<T> expected(src, src + n);
        std::partial_sort(expected.begin(), expected.begin() + k,
                          expected.end(),
                          [&](T a, T b) { return score(a) > score(b); });
        std::vector<bool> seen(n);
        for (int j = 0; j < k; ++j) {
          size_t p = guard_items + size_t(row) * k + j;
          int id = indices[p];
          if (!(id >= 0 && id < n && !seen[id] && got[p] == src[id] &&
                score(got[p]) == score(expected[j]))) {
            std::cerr << methods[mode] << ' ' << name << " B=" << b
                      << " N=" << n << " k=" << k << " repeat=" << repeat
                      << " row=" << row << " pos=" << j << " id=" << id
                      << " got=" << U(got[p]) << " expected=" << U(expected[j]);
            if (id >= 0 && id < n)
              std::cerr << " source=" << U(src[id]) << " seen=" << seen[id];
            std::cerr << '\n';
            throw std::runtime_error("wrong rank, index or occurrence");
          }
          seen[id] = true;
        }
      }
    }
  }
  if (exec) {
    Check(cudaGraphExecDestroy(exec));
    Check(cudaGraphDestroy(graph));
  }
  auto release_graph = [&] {
#ifdef R2SK_EXCLUSIVE
    if (replay_exec) {
      Check(cudaGraphExecDestroy(replay_exec));
      Check(cudaGraphDestroy(captured));
      Check(cudaEventDestroy(fork.ready));
      Check(cudaEventDestroy(fork.done));
      Check(cudaStreamDestroy(fork.stream));
    }
#endif
  };
  if (!reps) {
    release_graph();
    return;
  }
  // Fingerprint the timed input, outside both timing regions. The native
  // control runs in a separate binary, so matching shape alone is insufficient.
  uint64_t fingerprint = 14695981039346656037ull;
  for (T word : input) {
    fingerprint ^= word;
    fingerprint *= 1099511628211ull;
  }
  cudaEvent_t start, stop;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));
  std::mt19937 schedule(95);
  for (int rep = -10; rep < reps; ++rep) {
    std::shuffle(order.begin(), order.end(), schedule);
    for (int mode : order) {
      auto t = std::chrono::steady_clock::now();
      invoke(mode);
      Check(cudaStreamSynchronize(stream));
      double us = std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - t)
                      .count();
      Check(cudaEventRecord(start, stream));
      invoke(mode);
      Check(cudaEventRecord(stop, stream));
      Check(cudaEventSynchronize(stop));
      float ms;
      Check(cudaEventElapsedTime(&ms, start, stop));
      if (rep >= 0)
        std::cout << methods[mode] << ',' << name << ',' << b << ',' << n << ','
                  << k << ',' << rep << ',' << bytes << ',' << us << ','
                  << ms * 1000 << ",mixed," << fingerprint << '\n';
    }
  }
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  release_graph();
}

#ifdef R2SK_EXCLUSIVE
// Replay with changing row routes. Poison the entire scratch buffer immediately
// after enqueue to catch a missing dependency on the winner stream.
void TestWinnerGraphs(cudaStream_t stream, r2sk::Float16Format format) {
  using namespace r2sk;
  constexpr U batch = 10, n = 9217;
  const U inf = format == Float16Format::fp16 ? 0x7c00 : 0x7f80;
  BFloat16GraphFork fork;
  Check(cudaStreamCreateWithFlags(&fork.stream, cudaStreamNonBlocking));
  Check(cudaEventCreateWithFlags(&fork.ready, cudaEventDisableTiming));
  Check(cudaEventCreateWithFlags(&fork.done, cudaEventDisableTiming));
  std::mt19937 rng(981);
  for (U k : {256u, 4096u}) {
    const U ties = k / 4;
    BFloat16GraphShape shape{batch, n, k};
    shape.format = format;
    shape.wide_first_sort = format == Float16Format::fp16;
    const size_t bytes = bfloat16_graph_bytes(shape);
    Device<unsigned char> scratch(bytes);
    Device<BFloat16GraphRow> reports(batch);
    Device<uint16_t> input(batch * n), values(batch * k + 2);
    Device<U> indices(batch * k + 2);
    std::vector<uint16_t> x(batch * n), y(batch * k + 2), saved(batch * n);
    std::vector<U> ids(batch * k + 2);
    std::array<BFloat16GraphRow, batch> rows;
    for (auto mode :
         {WinnerSort::deferred, WinnerSort::serial, WinnerSort::overlap}) {
      shape.winner_sort = mode;
      cudaGraph_t graph{};
      cudaGraphExec_t exec{};
      Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      enqueue_bfloat16_graph(shape, input.p, values.p + 1, indices.p + 1,
                             scratch.p, bytes, stream, fork, reports.p);
      Check(cudaMemsetAsync(scratch.p, 0xad, bytes, stream));
      Check(cudaStreamEndCapture(stream, &graph));
      Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      for (U rep = 0; rep < batch; ++rep) {
        for (U r = 0; r < batch; ++r) {
          auto* src = x.data() + r * n;
          const U pattern = (rep + r) % batch;
          std::fill_n(src, n, uint16_t{0x3f80});
          if (pattern == 0 || pattern == 1) {
            for (U j = 0; j < k - ties; ++j)
              src[j] = (pattern == 0 ? 0x4001u : 0x3f81u) + j % 15;
            std::shuffle(src, src + n, rng);
          } else if (pattern == 2 || pattern == 3) {
            for (U j = 0; j < k + (pattern == 3 ? 1 : 0); ++j)
              src[j] = 0x4000u + j % 16;
          } else if (pattern == 4) {
            // Both strict groups are nonempty and need sorting.
            for (U j = 0; j < k - ties; ++j)
              src[j] = j < k / 2 ? 0x4000u + j % 16 : 0x3f81u + j % 15;
            std::shuffle(src, src + n, rng);
          } else if (pattern == 5) {
            // Partial tile, negative boundary and alternating signed zeros.
            for (U j = 0; j < n; ++j)
              src[j] = j < 11 ? (j % 2 ? 0x8000u : 0) : 0xbf8fu - j % 16;
          } else if (pattern == 7) {
            src[n - 1] = inf + 1;
          } else if (pattern == 8) {
            for (U j = 0; j < n; ++j) src[j] = j % 64;
            src[0] = inf;
            src[1] = inf | 0x8000;
            src[2] = inf - 1;
          } else if (pattern == 9) {
            src[0] = (inf + 1) | 0x8000;
          }  // pattern 6 is all equal
        }
        Check(cudaMemcpyAsync(input.p, x.data(), x.size() * 2,
                              cudaMemcpyHostToDevice, stream));
        Check(cudaMemsetAsync(values.p, 0xcc, y.size() * 2, stream));
        Check(cudaMemsetAsync(indices.p, 0xcc, ids.size() * 4, stream));
        Check(cudaGraphLaunch(exec, stream));
        Check(cudaStreamSynchronize(stream));
        Check(cudaMemcpy(y.data(), values.p, y.size() * 2,
                         cudaMemcpyDeviceToHost));
        Check(cudaMemcpy(ids.data(), indices.p, ids.size() * 4,
                         cudaMemcpyDeviceToHost));
        Check(cudaMemcpy(saved.data(), input.p, x.size() * 2,
                         cudaMemcpyDeviceToHost));
        Check(cudaMemcpy(rows.data(), reports.p, sizeof(rows),
                         cudaMemcpyDeviceToHost));
        Require(saved == x && y.front() == 0xcccc && y.back() == 0xcccc &&
                    ids.front() == 0xcccccccc && ids.back() == 0xcccccccc,
                "replay guards or input");
        for (U r = 0; r < batch; ++r) {
          const auto& report = rows[r];
          const U pattern = (rep + r) % batch;
          if (pattern == 7 || pattern == 9) {
            Require(report.route == GraphRoute::invalid_nan,
                    "failed to detect a NaN in captured input");
            for (U j = 0; j < k; ++j) {
              const U pos = r * k + j + 1;
              Require(y[pos] == 0xcccc && ids[pos] == 0xcccccccc,
                      "NaN row wrote output");
            }
            continue;
          }
          const auto route = pattern == 2 ? GraphRoute::exact
                             : pattern == 3 && k < shape.sort_limit
                                 ? GraphRoute::early_sort
                                 : GraphRoute::refine;
          Require(report.route == route, "wrong graph route");
          if (route == GraphRoute::refine) {
            Require(
                report.first_winners + report.last_winners + report.last_ties ==
                        k &&
                    report.last_ties > 0 && report.passes == 2,
                "invalid winner partition");
            if (pattern == 0 || pattern == 1 || pattern == 4)
              Require(report.first_winners == (pattern == 0   ? k - ties
                                               : pattern == 1 ? 0u
                                                              : k / 2) &&
                          report.last_ties == ties,
                      "fixture did not force intended groups");
          }
          auto score = [](uint16_t v) {
            return v & 0x8000 ? -int(v & 0x7fff) : int(v);
          };
          const auto* src = x.data() + r * n;
          std::vector<uint16_t> expected(src, src + n);
          std::partial_sort(
              expected.begin(), expected.begin() + k, expected.end(),
              [&](uint16_t a, uint16_t b) { return score(a) > score(b); });
          std::vector<bool> seen(n);
          for (U j = 0; j < k; ++j) {
            const U pos = r * k + j + 1, id = ids[pos];
            Require(id < n && !seen[id] && src[id] == y[pos] &&
                        score(y[pos]) == score(expected[j]),
                    "wrong replay value/index");
            seen[id] = true;
          }
        }
      }
      Check(cudaGraphExecDestroy(exec));
      Check(cudaGraphDestroy(graph));
    }
  }
  Check(cudaEventDestroy(fork.ready));
  Check(cudaEventDestroy(fork.done));
  Check(cudaStreamDestroy(fork.stream));
  std::cerr << "PASS " << (format == Float16Format::fp16 ? "FP16" : "BF16")
            << " winner schedules, 60 graph replays\n";
}

// Replay changing routes in one graph. Odd row strides exercise float4
// alignment, and immediate arena reuse tests the final worker dependency.
void TestFloatGraphs(cudaStream_t stream) {
  using namespace r2sk;
  constexpr U b = 8, n = 9217;
  SelectorFork fork;
  Check(cudaStreamCreateWithFlags(&fork.stream, cudaStreamNonBlocking));
  Check(cudaEventCreateWithFlags(&fork.ready, cudaEventDisableTiming));
  Check(cudaEventCreateWithFlags(&fork.done, cudaEventDisableTiming));
  std::mt19937 rng(42);
  for (U k : {256u, 2049u, 4096u}) {
    SelectorShape shape{b, n, k};
    shape.format = SelectorFormat::fp32;
    shape.wide_first_sort = true;
    const size_t bytes = float32_graph_bytes(shape);
    Device<unsigned char> arena(bytes);
    Device<float> input(b * n), output(b * k + 2);
    Device<U> indices(b * k + 2);
    std::vector<U> x(b * n), saved(b * n), y(b * k + 2), ids(b * k + 2);
    for (auto mode :
         {WinnerSort::deferred, WinnerSort::serial, WinnerSort::overlap}) {
      shape.winner_sort = mode;
      cudaGraph_t graph{};
      cudaGraphExec_t exec{};
      Check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      begin_float32_selection(shape, input.p, arena.p, bytes, stream);
      finish_float32_selection(shape, output.p + 1, indices.p + 1, arena.p,
                               bytes, stream, fork);
      Check(cudaMemsetAsync(arena.p, 0xad, bytes, stream));
      Check(cudaStreamEndCapture(stream, &graph));
      Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      for (U rep = 0; rep < 3; ++rep) {
        for (U row = 0; row < b; ++row) {
          U* a = x.data() + row * n;
          for (U j = 0; j < n; ++j) {
            constexpr U one = 0x3f800000;
            switch ((row + rep) % b) {
              case 0:  // Strict runs on all three digits plus an equal suffix.
                a[j] = j < k / 4       ? 0x40000000 + j
                       : j < k / 2     ? one + 0x100 + j
                       : j < k * 3 / 4 ? one + 1 + j % 255
                                       : one;
                break;
              case 1:  // First-pass exact.
                a[j] = j < k ? one + j : 0;
                break;
              case 2:  // Second-pass exact after a nonempty first run.
              case 3:  // Second-pass overshoot.
                a[j] = j < k / 2                        ? 0x40000000 + j
                       : j < k + ((row + rep) % b == 3) ? one + 256 + j % 256
                                                        : one;
                break;
              case 4:
                a[j] = one;
                break;
              case 5:
                a[j] = j % 2 ? 0x80000000 : 0;
                break;
              case 6:
                a[j] = 0xbf800000 + j % 255;
                break;
              default:
                a[j] = j < k + 1 ? 0x00800000 + j : j % 256;
            }
          }
          std::shuffle(a, a + n, rng);
        }
        Check(cudaMemcpyAsync(input.p, x.data(), x.size() * sizeof(U),
                              cudaMemcpyHostToDevice, stream));
        Check(cudaMemsetAsync(output.p, 0xcc, y.size() * sizeof(U), stream));
        Check(cudaMemsetAsync(indices.p, 0xcc, ids.size() * sizeof(U), stream));
        Check(cudaGraphLaunch(exec, stream));
        Check(cudaStreamSynchronize(stream));
        Check(cudaMemcpy(y.data(), output.p, y.size() * sizeof(U),
                         cudaMemcpyDeviceToHost));
        Check(cudaMemcpy(ids.data(), indices.p, ids.size() * sizeof(U),
                         cudaMemcpyDeviceToHost));
        Check(cudaMemcpy(saved.data(), input.p, saved.size() * sizeof(U),
                         cudaMemcpyDeviceToHost));
        Require(saved == x, "FP32 graph changed input");
        for (auto i : {0u, b * k + 1})
          Require(y[i] == 0xcccccccc && ids[i] == 0xcccccccc, "FP32 guard");
        auto score = [](U bits) {
          return bits >> 31 ? -int64_t(bits & 0x7fffffff) : int64_t(bits);
        };
        for (U row = 0; row < b; ++row) {
          const U* a = x.data() + row * n;
          std::vector<U> expected(a, a + n);
          std::partial_sort(expected.begin(), expected.begin() + k,
                            expected.end(),
                            [&](U l, U r) { return score(l) > score(r); });
          std::vector<bool> seen(n);
          for (U j = 0; j < k; ++j) {
            const U pos = row * k + j + 1, id = ids[pos];
            Require(id < n && !seen[id] && y[pos] == a[id] &&
                        score(y[pos]) == score(expected[j]),
                    "FP32 replay rank or occurrence");
            seen[id] = true;
          }
        }
      }
      Check(cudaGraphExecDestroy(exec));
      Check(cudaGraphDestroy(graph));
    }
  }
  Check(cudaEventDestroy(fork.ready));
  Check(cudaEventDestroy(fork.done));
  Check(cudaStreamDestroy(fork.stream));
  std::cerr << "PASS FP32 winner schedules, 27 graph replays\n";
}

template <class Word>
void TestEagerFallback(cudaStream_t stream, r2sk::SelectorFormat format,
                       U inf) {
  constexpr int n = 257, k = 20;
  R2skSampling selector(0, r2sk::WinnerSort::overlap, true, format);
  const size_t bytes = selector.ReserveBytes(1, n);
  Device<unsigned char> scratch(bytes);
  Device<Word> input(n), values(k);
  Device<int> ids(k);
  const U sign = U{1} << (sizeof(Word) * 8 - 1);
  std::vector<Word> x(n, inf - 1);
  for (U bits : {1u, inf, sign | inf, inf + 1, sign | (inf + 1)}) {
    x.back() = bits;
    Check(cudaMemcpyAsync(input.p, x.data(), x.size() * sizeof(Word),
                          cudaMemcpyHostToDevice, stream));
    Check(cudaMemsetAsync(values.p, 0xcc, k * sizeof(Word), stream));
    Check(cudaMemsetAsync(ids.p, 0xcc, k * sizeof(int), stream));
    const bool finite = bits == 0x0001;
    Require(selector.Try(input.p, values.p, ids.p, 1, n, k, scratch.p, bytes,
                         stream) == finite,
            "wrong eager fallback");
    Check(cudaStreamSynchronize(stream));
    Word y[k];
    U indices[k];
    Check(cudaMemcpy(y, values.p, sizeof(y), cudaMemcpyDeviceToHost));
    Check(cudaMemcpy(indices, ids.p, sizeof(indices), cudaMemcpyDeviceToHost));
    for (int j = 0; j < k; ++j)
      Require(finite ? y[j] == inf - 1 && indices[j] < n - 1
                     : y[j] == Word(0xcccccccc) && indices[j] == 0xcccccccc,
              "wrong eager fallback output");
  }
}
#endif

void Run(cudaStream_t stream, int b, int n, int k, bool edge, int reps) {
  std::cerr << "CHECK b=" << b << " n=" << n << " k=" << k << " edge=" << edge
            << '\n';
  Test<F::BF16, uint16_t>(stream, b, n, k, edge, reps);
  Test<F::FP16, uint16_t>(stream, b, n, k, edge, reps);
  Test<F::FP32, U>(stream, b, n, k, edge, reps);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    int count = 0;
    auto e = cudaGetDeviceCount(&count);
    if (e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver ||
        (e == cudaSuccess && !count))
      return 77;
    Check(e);
    Check(cudaSetDevice(0));
    cudaStream_t stream;
    Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::string option = argc == 2 ? argv[1] : "";
    if (option == "--bench" || option == "--bench-current" ||
        option == "--bench-replay" || option == "--bench-wide-sort" ||
        option == "--bench-fp16" || option == "--bench-fp32" ||
        option == "--bench-worker-sort" || option == "--test-worker-sort") {
      std::cout << "method,dtype,batch,n,k,rep,scratch_bytes,host_us,event_us,"
                   "fixture,fingerprint\n";
      for (int b : {1, 16, 64}) {
        if (option == "--bench-wide-sort") {
          Test<F::BF16, uint16_t>(stream, b, 151936, 4096, false, 31, true);
        } else if (option == "--bench-worker-sort" ||
                   option == "--test-worker-sort") {
          const int reps = option == "--bench-worker-sort" ? 31 : 0;
          Test<F::FP16, uint16_t>(stream, b, 151936, 4096, false, reps, true,
                                  true);
        } else {
          for (int k : {20, 50, 256, 257, 512, 1024, 2048, 4096}) {
            if (option == "--bench-current" || option == "--bench-replay") {
              const bool replay = option == "--bench-replay";
              Test<F::BF16, uint16_t>(stream, b, 151936, k, false, 31, false,
                                      false, true, replay);
              Test<F::FP16, uint16_t>(stream, b, 151936, k, false, 31, false,
                                      false, true, replay);
              Test<F::FP32, U>(stream, b, 151936, k, false, 31, false, false,
                               true, replay);
            } else if (option == "--bench-fp32")
              Test<F::FP32, U>(stream, b, 151936, k, false, 31, true);
            else if (option == "--bench-fp16")
              Test<F::FP16, uint16_t>(stream, b, 151936, k, false, 31, true);
            else
              Run(stream, b, 151936, k, false, 31);
          }
        }
      }
    } else {
#ifdef R2SK_EXCLUSIVE
      TestWinnerGraphs(stream, r2sk::Float16Format::bf16);
      TestWinnerGraphs(stream, r2sk::Float16Format::fp16);
      TestEagerFallback<uint16_t>(stream, r2sk::SelectorFormat::fp16, 0x7c00);
      TestEagerFallback<U>(stream, r2sk::SelectorFormat::fp32, 0x7f800000);
      TestFloatGraphs(stream);
      for (int n : {1, 31, 32, 33, 255, 256, 257, 1025, 4097, 8201}) {
        Run(stream, 5, n, 1, true, 0);
        Run(stream, 5, n, n, true, 0);
      }
      for (int k : {20, 256, 257, 512, 1024, 1025, 2048, 4095, 4096, 4097})
        Run(stream, 5, 5003, k, true, 0);
#endif
      for (int k : {20, 256, 257, 1024, 4096})
        Run(stream, 3, 8192, k, false, 0);
      std::cout << "PASS selector validation\n";
    }
    Check(cudaStreamDestroy(stream));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
