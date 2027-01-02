// src/kernels/cuda/route_tail_stage.cuh - lab: route_tail_skip_kernel's decision (route_tail_skip.cu) with the entries in shared memory, for a kernel that has just chosen them (router.cu, route_decide).
#pragma once

#include "basalt/kernels/route_lossy.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {

template <int N>
struct TailScratch {
    int32_t ids[N];
    float w[N];
    uint8_t tail[N];
};

/// Entry tid of n (n <= N) a thread; the block may have more threads. On return the entries left out have id -1 and weight 0; `wants` as route_tail_skip writes it. The caller synchronizes.
template <int N>
__device__ void route_tail_stage(TailScratch<N>& s, const ResidentTabs& held, int n, int k, int R, int n_expert, unsigned long long* counts, int32_t* wants) {
    const int tid = threadIdx.x, first = tid - tid % k;
    const bool in = tid < n;
    float sum = 0.f;   // of this entry's token, in the order of its entries
    if (in)
        for (int j = first; j < first + k; ++j) sum += s.w[j];
    bool miss = false;
    if (in) {
        const int32_t e = s.ids[tid];
        const float w = s.w[tid];
        const int at = e >= 0 && e < n_expert ? held.where(e) : 0;
        if (held.wait > 0.f) {
            const bool careful = held.live != nullptr && tid / k < 32 && (((uint32_t) held.live[2] >> (tid / k)) & 1u);
            const float from = at == 0 ? 0.f : at == 1 ? held.wait_ram : held.live != nullptr ? __int_as_float(held.live[careful ? 1 : 0]) : held.wait;
            s.tail[tid] = w < from * sum;
            miss = from > 0.f;
        } else {
            s.tail[tid] = route_weight_rank(s.w, tid, k) >= R;
            miss = e >= 0 && e < n_expert && !held.held(e);
        }
        if (wants != nullptr) wants[tid] = at != 0 ? e : -1;
    }
    __syncthreads();
    const bool drop = in && route_tail_drop(s.ids, s.tail, n, tid, miss);
    const int n_miss = __syncthreads_count(miss), n_drop = __syncthreads_count(drop);
    if (drop && counts != nullptr) atomicAdd(&counts[6], (unsigned long long) (s.w[tid] / (sum + 1e-20f) * 1e6f));
    if (counts != nullptr && tid == 0) {
        atomicAdd(&counts[0], (unsigned long long) n);
        atomicAdd(&counts[1], (unsigned long long) n_miss);
        atomicAdd(&counts[2], (unsigned long long) n_drop);
    }
    if (drop) {
        s.ids[tid] = -1;
        s.w[tid] = 0.0f;
    }
}

}  // namespace basalt::kernels
