// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "exclusive.h"

namespace allspark::cuda {
namespace {
using Format = R2skFormat;
using U = uint32_t;
constexpr U kThreads = 256;
constexpr U kEarly = 1024;
constexpr U kShared = 4096;
constexpr U kBins = 4096;

struct Pair {
  U bits, index;
};

struct Row {
  U n, winners, boundary, above, equal, take, count;
  U g_counter, e_counter;
};

struct Storage {
  Row* rows;
  U* hist;
  Pair* candidates[2];
  Pair* potential;
  U width;
};

bool Valid(Format f, int b, int n, int k) {
  return (f == Format::BF16 || f == Format::FP16 || f == Format::FP32) &&
         b > 0 && b <= 65535 && n > 0 && k > 0 && k <= n;
}

// Each region is a multiple of four bytes. Include initial alignment slack.
size_t Layout(Format f, size_t b, U n, U k, void* scratch, Storage& s) {
  uintptr_t base = reinterpret_cast<uintptr_t>(scratch);
  uintptr_t p = (base + 3) & ~uintptr_t{3};
  s.width = kEarly;
  while (s.width < k) s.width <<= 1;
  s.rows = reinterpret_cast<Row*>(p);
  p += b * sizeof(Row);
  s.hist = reinterpret_cast<U*>(p);
  p += b * kBins * sizeof(U);
  for (int i = 0; i < (f == Format::FP32 ? 2 : 1); ++i) {
    s.candidates[i] = reinterpret_cast<Pair*>(p);
    p += b * n * sizeof(Pair);
  }
  s.potential = reinterpret_cast<Pair*>(p);
  return p - base + b * s.width * sizeof(Pair);
}

template <Format F>
using Raw = std::conditional_t<F == Format::FP32, U, uint16_t>;

// Keep raw storage, including subnormals, signed zero and NaN payloads.
template <Format F>
__device__ U Key(U bits) {
  constexpr U sign = F == Format::FP32 ? 0x80000000u : 0x8000u;
  constexpr U inf = F == Format::FP32   ? 0x7f800000u
                    : F == Format::BF16 ? 0x7f80u
                                        : 0x7c00u;
  if ((bits & (sign - 1)) > inf) return 0;
  return bits ^ ((bits & sign) ? (sign | (sign - 1)) : sign);
}

template <Format F, int P>
__device__ U Digit(U bits) {
  if constexpr (F == Format::FP32) {
    return P == 0   ? Key<F>(bits) >> 20
           : P == 1 ? (Key<F>(bits) >> 8) & 4095
                    : Key<F>(bits) & 255;
  } else {
    return P == 0 ? Key<F>(bits) >> 4 : Key<F>(bits) & 15;
  }
}

template <Format F, int P>
__device__ Pair Read(Storage s, const Raw<F>* input, size_t base, U i) {
  if constexpr (P == 0)
    return {input[base + i], i};
  else
    return s.candidates[P - 1][base + i];
}

template <Format F, int P, int Bins>
__global__ void Count(Storage s, const Raw<F>* in, U n) {
  const U row = blockIdx.y;
  const U length = P == 0 ? n : s.rows[row].n;
  const U start = blockIdx.x * kThreads + threadIdx.x;
  if (blockIdx.x * kThreads >= length) return;
  __shared__ U local[Bins];
  for (U i = threadIdx.x; i < Bins; i += kThreads) local[i] = 0;
  __syncthreads();
  for (U i = start; i < length; i += gridDim.x * kThreads) {
    Pair item = Read<F, P>(s, in, size_t(row) * n, i);
    atomicAdd(local + Digit<F, P>(item.bits), 1u);
  }
  __syncthreads();
  for (U i = threadIdx.x; i < Bins; i += kThreads)
    if (local[i]) atomicAdd(s.hist + row * kBins + i, local[i]);
}

// Scan consecutive ranges from high to low. Exactly one lane owns rank r.
template <int Bins, bool Last>
__global__ void Plan(Storage s, U k) {
  constexpr U span = (Bins + kThreads - 1) / kThreads;
  Row& row = s.rows[blockIdx.x];
  if (!row.n) return;
  const U r = k - row.winners;
  U* hist = s.hist + blockIdx.x * kBins;
  const int hi = Bins - 1 - int(threadIdx.x * span);
  __shared__ U prefix[kThreads];
  U own = 0;
  for (int j = 0; j < int(span) && hi >= j; ++j) own += hist[hi - j];
  prefix[threadIdx.x] = own;
  __syncthreads();
  for (U delta = 1; delta < kThreads; delta <<= 1) {
    U prev = threadIdx.x >= delta ? prefix[threadIdx.x - delta] : 0;
    __syncthreads();
    prefix[threadIdx.x] += prev;
    __syncthreads();
  }
  U above = prefix[threadIdx.x] - own;
  if (above >= r || above + own < r) return;
  for (int bin = hi; bin >= 0; --bin) {
    U equal = hist[bin];
    if (above + equal >= r) {
      row.boundary = bin;
      row.above = above;
      row.equal = equal;
      row.g_counter = row.e_counter = 0;
      U retained = row.winners + above + equal;
      bool finish = Last || retained == k || retained <= kEarly;
      row.take = Last ? r - above : equal;
      row.count = finish ? row.winners + above + row.take : 0;
      return;
    }
    above += equal;
  }
}

// One reservation per accepting warp. Both ballots include every active lane.
__device__ U Reserve(U mask, U* counter) {
  const int leader = __ffs(mask) - 1;
  const U lane = threadIdx.x & 31;
  U pos = lane == leader ? atomicAdd(counter, __popc(mask)) : 0;
  return __shfl_sync(mask, pos, leader) + __popc(mask & ((1u << lane) - 1));
}

template <Format F, int P, bool Last>
__global__ void Partition(Storage s, const Raw<F>* in, U n) {
  const U row = blockIdx.y;
  Row& state = s.rows[row];
  Pair* winners = s.potential + size_t(row) * s.width + state.winners;
  for (U i = blockIdx.x * kThreads + threadIdx.x; i < state.n;
       i += gridDim.x * kThreads) {
    const U active = __activemask();
    Pair item = Read<F, P>(s, in, size_t(row) * n, i);
    U digit = Digit<F, P>(item.bits);
    U g = __ballot_sync(active, digit > state.boundary);
    U e = __ballot_sync(active, digit == state.boundary);
    if (digit > state.boundary) {
      U pos = Reserve(g, &state.g_counter);
      if (pos < state.above) winners[pos] = item;
    } else if (digit == state.boundary) {
      U pos = Reserve(e, &state.e_counter);
      if (pos >= state.take) continue;
      if (state.count)
        winners[state.above + pos] = item;
      else if constexpr (!Last)
        s.candidates[P][size_t(row) * n + pos] = item;
    }
  }
}

__global__ void Advance(Storage s, U n, bool init) {
  U i = blockIdx.x;
  Row& row = s.rows[i];
  if (init)
    row = Row{n};
  else if (row.n) {
    row.n = row.count ? 0 : row.equal;
    row.winners += row.above;
  }
}

template <Format F>
__device__ void Compare(Pair& a, Pair& b, bool descending) {
  // Padding is strictly below a real NaN.
  U x = a.index == ~0u ? 0 : Key<F>(a.bits) + 1;
  U y = b.index == ~0u ? 0 : Key<F>(b.bits) + 1;
  if (descending ? x < y : x > y) {
    Pair t = a;
    a = b;
    b = t;
  }
}

template <Format F>
__device__ void SortTile(Pair* buf, U base, U tile) {
  for (U size = 2; size <= tile; size *= 2) {
    for (U step = size / 2; step; step /= 2) {
      for (U i = threadIdx.x; i < tile; i += kThreads)
        if (!(i & step))
          Compare<F>(buf[i], buf[i ^ step], !((base + i) & size));
      __syncthreads();
    }
  }
}

// A single block handles each exceptional row, so the common finite case
// needs just one flag read per row. Share the histogram and selected pairs
// within the block. No extra N-element workspace is required.
template <Format F>
__global__ void NanRows(const Raw<F>* input, Raw<F>* output, int* ids, U n, U k,
                        U tile, const U* flags, U stride) {
  const U row = blockIdx.x;
  if (!flags[row * stride]) return;
  extern __shared__ Pair buf[];
  __shared__ U hist[256], pivot, residual, above, equal;
  const auto* src = input + size_t(row) * n;
  if (threadIdx.x == 0) {
    pivot = above = equal = 0;
    residual = k;
  }
  __syncthreads();
  U mask = 0;
  for (int shift = sizeof(Raw<F>) * 8 - 8; shift >= 0; shift -= 8) {
    hist[threadIdx.x] = 0;
    __syncthreads();
    for (U i = threadIdx.x; i < n; i += kThreads) {
      const U key = Key<F>(src[i]);
      if ((key & mask) == pivot) atomicAdd(hist + ((key >> shift) & 255), 1u);
    }
    __syncthreads();
    if (!threadIdx.x) {
      for (int bin = 255; bin >= 0; --bin) {
        if (hist[bin] >= residual) {
          pivot |= U(bin) << shift;
          break;
        }
        residual -= hist[bin];
      }
    }
    mask |= 255u << shift;
    __syncthreads();
  }
  for (U i = threadIdx.x; i < n; i += kThreads) {
    const U bits = src[i], key = Key<F>(bits);
    if (key > pivot) {
      buf[atomicAdd(&above, 1u)] = {bits, i};
    } else if (key == pivot) {
      const U j = atomicAdd(&equal, 1u);
      if (j < residual) buf[k - 1 - j] = {bits, i};
    }
  }
  for (U i = k + threadIdx.x; i < tile; i += kThreads) buf[i] = {0, ~0u};
  __syncthreads();
  SortTile<F>(buf, 0, tile);
  for (U i = threadIdx.x; i < k; i += kThreads) {
    const size_t dst = size_t(row) * k + i;
    output[dst] = buf[i].bits;
    ids[dst] = buf[i].index;
  }
}

template <Format F>
__global__ void SortTiles(Storage s, U tile) {
  extern __shared__ Pair buf[];
  const U row = blockIdx.y;
  const U count = s.rows[row].count;
  Pair* p = s.potential + size_t(row) * s.width;
  for (U base = blockIdx.x * tile; base < s.width; base += gridDim.x * tile) {
    for (U i = threadIdx.x; i < tile; i += kThreads)
      buf[i] = base + i < count ? p[base + i] : Pair{0, ~0u};
    __syncthreads();
    SortTile<F>(buf, base, tile);
    for (U i = threadIdx.x; i < tile; i += kThreads) p[base + i] = buf[i];
    __syncthreads();
  }
}

// Launch boundaries provide global synchronization for cross-tile sorts.
template <Format F>
__global__ void Merge(Storage s, U size, U step) {
  Pair* p = s.potential + size_t(blockIdx.y) * s.width;
  for (U i = blockIdx.x * kThreads + threadIdx.x; i < s.width;
       i += gridDim.x * kThreads)
    if (!(i & step)) Compare<F>(p[i], p[i ^ step], !(i & size));
}

template <Format F>
__global__ void Write(Storage s, U k, Raw<F>* values, int* ids) {
  size_t row = blockIdx.y;
  for (U i = blockIdx.x * kThreads + threadIdx.x; i < k;
       i += gridDim.x * kThreads) {
    Pair p = s.potential[row * s.width + i];
    values[row * k + i] = p.bits;
    ids[row * k + i] = p.index;
  }
}

template <Format F, int P>
void Pass(Storage s, dim3 grid, const Raw<F>* input, U n, U k,
          cudaStream_t stream) {
  constexpr bool last = P == (F == Format::FP32 ? 2 : 1);
  constexpr int bins = !last ? 4096 : F == Format::FP32 ? 256 : 16;
  Count<F, P, bins><<<grid, kThreads, 0, stream>>>(s, input, n);
  Plan<bins, last><<<grid.y, kThreads, 0, stream>>>(s, k);
  Partition<F, P, last><<<grid, kThreads, 0, stream>>>(s, input, n);
}

template <Format F>
cudaError_t Launch(Storage s, U b, U n, U k, const void* in, void* out,
                   int* ids, cudaStream_t stream) {
  const auto* input = static_cast<const Raw<F>*>(in);
  const U cap = std::max(1u, 1280u / b);
  dim3 grid(std::min(cap, (n + kThreads - 1) / kThreads), b);
  for (int pass = 0; pass < (F == Format::FP32 ? 3 : 2); ++pass) {
    auto err =
        cudaMemsetAsync(s.hist, 0, size_t(b) * kBins * sizeof(U), stream);
    if (err != cudaSuccess) return err;
    Advance<<<b, 1, 0, stream>>>(s, n, pass == 0);
    if (pass == 0)
      Pass<F, 0>(s, grid, input, n, k, stream);
    else if (pass == 1)
      Pass<F, 1>(s, grid, input, n, k, stream);
    else if constexpr (F == Format::FP32)
      Pass<F, 2>(s, grid, input, n, k, stream);
  }
  U tile = std::min(kShared, s.width);
  SortTiles<F><<<dim3(std::min(cap, s.width / tile), b), kThreads,
                 tile * sizeof(Pair), stream>>>(s, tile);
  grid.x = std::min(cap, (s.width + kThreads - 1) / kThreads);
  for (uint64_t size = 2 * tile; size <= s.width; size *= 2)
    for (U step = size / 2; step; step /= 2)
      Merge<F><<<grid, kThreads, 0, stream>>>(s, size, step);
  Write<F><<<grid, kThreads, 0, stream>>>(s, k, static_cast<Raw<F>*>(out), ids);
  return cudaGetLastError();
}
}  // namespace

void SelectNanRows(R2skFormat f, const void* in, void* out, int* ids, int b,
                   int n, int k, const U* flags, U stride,
                   cudaStream_t stream) {
  U tile = 1;
  while (tile < U(k)) tile *= 2;
  if (f == Format::FP32) {
    NanRows<Format::FP32><<<b, kThreads, tile * sizeof(Pair), stream>>>(
        static_cast<const U*>(in), static_cast<U*>(out), ids, n, k, tile, flags,
        stride);
  } else {
    auto* src = static_cast<const uint16_t*>(in);
    auto* dst = static_cast<uint16_t*>(out);
    if (f == Format::FP16)
      NanRows<Format::FP16><<<b, kThreads, tile * sizeof(Pair), stream>>>(
          src, dst, ids, n, k, tile, flags, stride);
    else
      NanRows<Format::BF16><<<b, kThreads, tile * sizeof(Pair), stream>>>(
          src, dst, ids, n, k, tile, flags, stride);
  }
}

size_t ExclusiveBytes(R2skFormat f, int b, int n, int k) {
  if (!Valid(f, b, n, k)) return 0;
  Storage s{};
  return Layout(f, b, n, k, nullptr, s) + 3;
}

cudaError_t ExclusiveTopK(R2skFormat f, const void* input, void* output,
                          int* ids, int b, int n, int k, void* scratch,
                          size_t bytes, cudaStream_t stream) {
  size_t required = ExclusiveBytes(f, b, n, k);
  if (!input || !output || !ids || !scratch || !required || bytes < required)
    return cudaErrorInvalidValue;
  Storage s{};
  Layout(f, b, n, k, scratch, s);
  if (f == Format::BF16)
    return Launch<Format::BF16>(s, b, n, k, input, output, ids, stream);
  if (f == Format::FP16)
    return Launch<Format::FP16>(s, b, n, k, input, output, ids, stream);
  return Launch<Format::FP32>(s, b, n, k, input, output, ids, stream);
}
}  // namespace allspark::cuda
