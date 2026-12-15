// SPDX-License-Identifier: Apache-2.0
// Included after bfloat16_graph.cuh for the shared launch and sort primitives.
namespace {
using FloatJob = KernelJobT<float>;
using FloatRun = SortRun<float>;

struct FloatStorage {
  FloatJob* jobs;
  FloatRun* runs;
  Decision* decisions;
  uint32_t* hist;
  uint32_t* counters;
  Buffer candidates[2];
  Buffer potential;
};

uint64_t float_layout(SelectorShape s, void* arena, uint64_t bytes,
                      FloatStorage* storage) {
  validate_selector_shape(s);
  if (s.format != SelectorFormat::fp32)
    throw std::invalid_argument("expected FP32 selection format");
  const uint64_t b = s.batch;
  detail::ArenaPlanner p;
  auto jobs = p.add(3 * b, sizeof(FloatJob));
  auto runs = p.add(3 * b, sizeof(FloatRun));
  auto decisions = p.add(b, sizeof(Decision));
  auto hist = p.add(b * kGraphHistogramStride + 1, sizeof(uint32_t));
  auto counters = p.add(2 * b, sizeof(uint32_t));
  const uint64_t n = b * s.vocabulary;
  auto values = p.add(2 * n, sizeof(float));
  auto indices = p.add(2 * n, sizeof(uint32_t));
  auto pv = p.add(b * graph_stride(s), sizeof(float));
  auto pi = p.add(b * graph_stride(s), sizeof(uint32_t));
  const uint64_t required = p.finish();
  if (storage) {
    if (!arena || reinterpret_cast<uintptr_t>(arena) % 256 || bytes < required)
      throw std::invalid_argument("invalid FP32 selection arena");
    auto* v = graph_region<float>(arena, values);
    auto* i = graph_region<uint32_t>(arena, indices);
    *storage = {
        graph_region<FloatJob>(arena, jobs),
        graph_region<FloatRun>(arena, runs),
        graph_region<Decision>(arena, decisions),
        graph_region<uint32_t>(arena, hist),
        graph_region<uint32_t>(arena, counters),
        {{v, i}, {v + n, i + n}},
        {graph_region<float>(arena, pv), graph_region<uint32_t>(arena, pi)}};
  }
  return required;
}

__global__ void init_float_jobs(SelectorShape s, const float* input,
                                FloatStorage a) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= s.batch) return;
  FloatJob job{};
  job.src.v = input + uint64_t(row) * s.vocabulary;
  job.n = s.vocabulary;
  job.rank = s.k;
  // Keep per-row flags past the histogram clears for passes two and three.
  job.hist = a.hist + uint64_t(row) * kGraphFirstBins;
  job.scale_unsafe = a.hist + uint64_t(s.batch) * kGraphFirstBins + row;
  job.decision = a.decisions + row;
  job.counters = a.counters + 2 * row;
  a.jobs[row] = job;
  for (int pass = 0; pass < 3; ++pass)
    a.runs[pass * s.batch + row] = FloatRun{};
}

__device__ Buffer float_row(Buffer b, uint64_t start) {
  return {b.v + start, b.i + start};
}

// Each pass owns a distinct sort descriptor. Later passes only write beyond
// the confirmed prefix, even if the worker has not started sorting it yet.
template <int Pass>
__global__ void plan_float_pass(SelectorShape s, FloatStorage a,
                                Buffer output) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= s.batch) return;
  const uint32_t slot = Pass * s.batch + row;
  FloatJob job = a.jobs[slot];
  FloatJob next{};
  next.hist = job.hist;
  next.decision = job.decision;
  next.counters = job.counters;
  next.pass = Pass + 1;
  if constexpr (Pass == 0) {
    if (job.decision->scale_unsafe) {
      job.n = 0;
      a.jobs[slot] = job;
    }
  }
  if (job.n) {
    const Decision d = *job.decision;
    const uint32_t w = s.k - job.rank;
    const uint32_t retained = w + d.h + d.B;
    const bool deferred = s.winner_sort == WinnerSort::deferred;
    const Buffer dst = float_row(output, uint64_t(row) * s.k);
    const Buffer tmp = float_row(a.potential, uint64_t(row) * graph_stride(s));
    const Buffer suffix = float_row(deferred ? tmp : dst, w);
    job.boundary = d.bin;
    job.gcap = d.h;
    job.ecap = d.B;
    job.G = suffix;
    job.counters[0] = job.counters[1] = 0;
    FloatRun run{suffix, suffix, d.h, d.h};
    if constexpr (Pass == 2) {
      // All remaining boundary keys are identical. Write the bounded tie
      // suffix directly after this run, without sorting those occurrences.
      job.ecap = job.rank - d.h;
      job.E = float_row(suffix, d.h);
      if (d.B == job.n) job.n = job.ecap;
    } else if (retained == s.k || retained <= s.sort_limit) {
      // Previously saved runs precede this entire superset in key order.
      job.G = deferred ? suffix : tmp;
      job.E = float_row(job.G, d.h);
      run = {job.G, suffix, d.h + d.B, job.rank};
    } else {
      next.rank = job.rank - d.h;
      next.n = d.B;
      if (d.B == job.n) {
        next.src = job.src;
        job.n = 0;
      } else {
        job.E = float_row(a.candidates[Pass], uint64_t(row) * s.vocabulary);
        next.src = {job.E.v, job.E.i};
      }
    }
    if (!deferred) {
      a.runs[slot] = run;
    } else if (!next.n) {
      a.runs[2 * s.batch + row] = {tmp, dst, w + d.h + job.ecap, s.k};
    }
    a.jobs[slot] = job;
  }
  if constexpr (Pass < 2) a.jobs[slot + s.batch] = next;
}

template <int Pass>
void float_pass(SelectorShape s, FloatStorage a, Buffer output,
                cudaStream_t stream, SelectorFork fork) {
  constexpr int bins = Pass == 2 ? 256 : 4096;
  constexpr int threads = Pass == 2 ? BLOCK : 1024;
  const auto* jobs = a.jobs + Pass * s.batch;
  if constexpr (Pass > 0) {
    CK(cudaMemsetAsync(a.hist, 0,
                       uint64_t(s.batch) * kGraphFirstBins * sizeof(uint32_t),
                       stream));
    count_packed<bins, threads, true, float, true>
        <<<graph_grid(s, threads), threads, 0, stream>>>({}, 0, Pass, nullptr,
                                                         jobs);
  }
  select_bin_warp<bins, true, false, float>
      <<<dim3(1, s.batch), threads, 0, stream>>>(nullptr, 0, nullptr, jobs);
  plan_float_pass<Pass><<<(s.batch + kGraphPlanThreads - 1) / kGraphPlanThreads,
                          kGraphPlanThreads, 0, stream>>>(s, a, output);
  gather_packed<true, false, true, true, float, true>
      <<<graph_grid(s, BLOCK), BLOCK, gather_shared_bytes(s.k, true, true),
         stream>>>({}, 0, Pass, 0, {}, 0, {}, 0, nullptr, jobs);

  if (Pass < 2 && s.winner_sort == WinnerSort::deferred) return;
  const bool worker =
      Pass < 2 && s.winner_sort == WinnerSort::overlap && fork.stream;
  if (worker) {
    CK(cudaEventRecord(fork.ready, stream));
    CK(cudaStreamWaitEvent(fork.stream, fork.ready, 0));
  }
  auto target = worker ? fork.stream : stream;
  auto* runs = a.runs + Pass * s.batch;
  const uint32_t shared = padded(graph_stride(s)) * 2 * sizeof(uint32_t);
  if (s.k > 2048 && (Pass == 2 ? s.wide_final_sort : s.wide_first_sort)) {
    sort_graph_run_wide<<<s.batch, kWideSortThreads, shared, target>>>(runs);
  } else {
    sort_graph_run<<<s.batch, BLOCK, shared, target>>>(runs);
  }
  // Both worker sorts are ordered on one stream. Join only after pass 3.
  if (worker && Pass == 1) CK(cudaEventRecord(fork.done, target));
}
}  // namespace

uint64_t float32_graph_bytes(SelectorShape s) {
  return float_layout(s, nullptr, 0, nullptr);
}

void begin_float32_selection(SelectorShape s, const float* input, void* arena,
                             uint64_t bytes, cudaStream_t stream,
                             uint32_t* pinned_nonfinite) {
  if (!input) throw std::invalid_argument("missing FP32 input");
  FloatStorage a;
  float_layout(s, arena, bytes, &a);
  const uint64_t size = uint64_t(s.batch) * kGraphHistogramStride;
  CK(cudaMemsetAsync(a.hist, 0, (size + 1) * sizeof(uint32_t), stream));
  init_float_jobs<<<(s.batch + kGraphPlanThreads - 1) / kGraphPlanThreads,
                    kGraphPlanThreads, 0, stream>>>(s, input, a);
  if (pinned_nonfinite) {
    count_packed<4096, 1024, true, float, true, true>
        <<<graph_grid(s, 1024), 1024, 0, stream>>>({}, 0, 0, nullptr, a.jobs,
                                                   nullptr, a.hist + size);
    CK(cudaMemcpyAsync(pinned_nonfinite, a.hist + size, sizeof(uint32_t),
                       cudaMemcpyDeviceToHost, stream));
  } else {
    count_packed<4096, 1024, true, float, true>
        <<<graph_grid(s, 1024), 1024, 0, stream>>>({}, 0, 0, nullptr, a.jobs);
  }
  CK(cudaGetLastError());
}

void finish_float32_selection(SelectorShape s, float* values, uint32_t* indices,
                              void* arena, uint64_t bytes, cudaStream_t stream,
                              SelectorFork fork) {
  if (!values || !indices ||
      (fork.stream && (!fork.ready || !fork.done || fork.ready == fork.done ||
                       fork.stream == stream)))
    throw std::invalid_argument("invalid FP32 output or fork");
  FloatStorage a;
  float_layout(s, arena, bytes, &a);
  Buffer out{values, indices};
  float_pass<0>(s, a, out, stream, fork);
  float_pass<1>(s, a, out, stream, fork);
  float_pass<2>(s, a, out, stream, fork);
  if (s.winner_sort == WinnerSort::overlap && fork.stream)
    CK(cudaStreamWaitEvent(stream, fork.done, 0));
  CK(cudaGetLastError());
}

#ifdef R2SK_EXCLUSIVE
void enqueue_selector_graph(SelectorShape s, const void* input, void* values,
                            int* ids, void* arena, uint64_t bytes,
                            cudaStream_t stream, SelectorFork fork) {
  using allspark::cuda::R2skFormat;
  const uint32_t* flags;
  uint32_t stride;
  R2skFormat format;
  auto* indices = reinterpret_cast<uint32_t*>(ids);
  if (s.format == SelectorFormat::fp32) {
    begin_float32_selection(s, static_cast<const float*>(input), arena, bytes,
                            stream);
    finish_float32_selection(s, static_cast<float*>(values), indices, arena,
                             bytes, stream, fork);
    FloatStorage storage;
    float_layout(s, arena, bytes, &storage);
    flags = storage.hist + uint64_t(s.batch) * kGraphFirstBins;
    stride = 1;
    format = R2skFormat::FP32;
  } else {
    enqueue_bfloat16_graph(s, input, values, indices, arena, bytes, stream,
                           fork);
    const auto storage = bind_graph_storage(arena, bytes, graph_layout(s));
    flags = storage.histogram + kGraphFirstBins;
    stride = kGraphHistogramStride;
    format =
        s.format == SelectorFormat::bf16 ? R2skFormat::BF16 : R2skFormat::FP16;
  }
  allspark::cuda::SelectNanRows(format, input, values, ids, s.batch,
                                s.vocabulary, s.k, flags, stride, stream);
  CK(cudaGetLastError());
}
#endif
