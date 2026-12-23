// src/kernels/cuda/sampler_parts.cuh - a row's draw when its logits lie on two cards: the first words of the one card's part,
// and those among the other card's (sampler.hpp).
#pragma once

#include "sampler_split.cuh"

namespace basalt::kernels {
namespace {

/// One warp per row merges its blocks' lists (sampler_split_part_kernel) into the row's first k, their ids from `id0` on.
__global__ void __launch_bounds__(32)
sampler_first_kernel(const int2* __restrict__ cand, int n_blocks, int n, int k, int id0, RowWord* __restrict__ out) {
    const int t = blockIdx.x;
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    const int2* src = cand + (size_t) t * n_blocks * k;
    for (int e = lane; e < n_blocks * k; e += 32) lists[e] = src[e];
    __syncwarp();
    warp_merge_lists(lists, n_blocks, k, k, n, [&](int i, float v, int id) {
        if (lane == 0) out[(size_t) t * k + i] = {id < n ? id0 + id : -1, v};
    });
}

/// One block per row: its words from `id0` on banned, then the listed ones put back.
__global__ void __launch_bounds__(1024)
sampler_place_kernel(const RowWord* __restrict__ words, int k, int id0, int n_vocab, float* __restrict__ logits) {
    const int t = blockIdx.x;
    float* l = logits + (size_t) t * n_vocab;
    for (int v = id0 + (int) threadIdx.x; v < n_vocab; v += blockDim.x) l[v] = __int_as_float(0xff800000);   // -inf
    __syncthreads();
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const RowWord w = words[(size_t) t * k + i];
        if (w.id >= id0 && w.id < n_vocab) l[w.id] = w.logit;
    }
}

}  // namespace
}  // namespace basalt::kernels
