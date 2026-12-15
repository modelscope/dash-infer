<!-- SPDX-License-Identifier: Apache-2.0 -->

# Exclusive CUDA selector experiment

Use separate clean source/build directories for the two builds. The control
uses the in-tree RadiK launcher. The experimental library omits the
`cuda/topk_radix` translation units and routes both sampling and top log
probabilities through R2S-K. The GPU log-probability host vectors are resized
before copies in both builds so subsequent indexing stays within their size.

```sh
# Control
AS_BUILD_R2SK_SAMPLING=OFF AS_R2SK_CONTROL_TEST=ON AS_CUDA_SM=90a bash build.sh

# Exclusive, in a separate checkout
AS_BUILD_R2SK_SAMPLING=ON AS_R2SK_EXCLUSIVE=ON AS_CUDA_SM=90a bash build.sh

# In each build, on a CUDA GPU
build/bin/cpp_r2sk_exclusive_test
build/bin/cpp_r2sk_exclusive_test --bench-replay > selector.csv

# Exclusive build only
build/bin/cpp_r2sk_decode_graph_test
```

The exclusive option forces R2S-K even when the runtime sampling flag is
unset. On SM80 and newer the optimized controller handles BF16, FP16 and
FP32 for ranks 2 through 4096 below the vocabulary size. It uses 12/4 digits
for 16-bit inputs and 12/12/8 for FP32. First and intermediate winner runs
can sort on the worker stream while the main stream refines the boundary.
FP16 and FP32 use the wide worker sort above 2048. The final sort uses the
wide kernel above 2048 in all three formats. Other ranks use the general
route. Greedy and full-vocabulary sampling keep their existing dispatch.

## Decode sampler graph

Set `AS_ENABLE_R2SK_DECODE_GRAPH=1` to capture top-k, top-p/softmax and the
native token draw for eligible single-GPU decode steps without log probabilities.
The exclusive sampler captures the first histogram, including a per-row NaN
check. Infinities follow numeric order. A final kernel checks one flag per row
and reselects only NaN rows on the device, using eight-bit digits, a bounded
shared tile and the general selector's ordering. Finite rows incur a flag
check and kernel launch. The eager wrapper still reads a batch flag during
the engine's existing synchronization and uses the general fallback.

Each operator caches up to 24 graphs in least-recently-used order. Shape,
format, stream, handle and buffer addresses must match. Capacity changes
can reuse an entry after size checks. Set `AS_TRACE_R2SK_DECODE_GRAPH=1`
for cumulative hits, captures and evictions. A caller already capturing can
call `EnqueueDecodeSampling` with stable buffers, a warmed HIE handle and
an optional pre-created worker fork. The caller owns their lifetime and
must serialize use of scratch. The engine still synchronizes for per-step
preparation and does not capture the entire model.

The decode test compares changing inputs, RNG slots, IDs, probabilities and
tokens against eager general selection plus native sampling. It exercises
cache eviction, undersized scratch rejection and an outer capture. The
selector benchmark separately compares eager RadiK, eager R2S-K with the
standalone host flag check, direct GPU-only dispatch and replay of that same
dispatch. Capture and instantiation are outside timing.

## General selector

The input is a dense array of up to 65535 rows. Each row returns k descending
values and distinct row-local indices, for 1 <= k <= row length. The caller
supplies disjoint device buffers and a reusable arena. The caller stream owns
all work. No host decision or allocation occurs inside the general selector.

The first pass reads original storage. Each later pass reads only the compacted
boundary and carries original indices. Histogram counts locate the boundary,
then one traversal appends guaranteed winners and gathers the boundary.
The rank is k minus the saved prefix length. If the complete retained superset
fits 1024 slots, or has exactly k occurrences, that row stops refining.
The final digit takes only the required ties. The fixed launch schedule skips
completed rows. General selection defers sorting the saved prefix until the
end. BF16 and FP16 use 12/4 bits and FP32 uses 12/12/8. Padding ranks below
all real occurrences. A shared bitonic network handles up to 4096 slots,
then global bitonic merge stages support larger sorts.

Infinities follow numeric order, positive zero precedes negative zero, and all
NaNs tie below negative infinity. Raw bits are copied unchanged. A selector
ordering does not guarantee valid softmax probabilities for NaN, positive
infinity or entirely masked rows. Tests for those values concern selection only.

General scratch includes an eight-byte pair per candidate per buffer (one
buffer for 16-bit, two for FP32), plus histogram, state and padded potential
output per row. The engine reserves enough for the general route even for
small BF16 ranks. Do not apply previous BF16 scratch savings to this build.

The test checks a CPU partial sort, raw pair correspondence, guards, input
preservation, reuse and graph replay with changed data. The control receives
only finite benchmark inputs. The old tests directly reference RadiK and
remain available in the ordinary combined build. CUDA tests return 77 without
a usable device. Performance and graph correctness require hardware validation.
