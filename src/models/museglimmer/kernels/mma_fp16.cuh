// src/models/museglimmer/kernels/mma_fp16.cuh - what the attention kernels (attn_mma.cu, attn_prompt.cu) share: tensor core products
// whose sums run in fp16 over a few steps, which a GeForce card does at twice the rate of fp32 ones, and are then added up in fp32,
// and the running softmax over the tiles of keys.
#pragma once

#include <cuda_fp16.h>

namespace basalt::models::museglimmer {

// d += A B, m16n8k16: d[0] the thread's two columns of its first row, d[1] of its second one
__device__ __forceinline__ void mma_fp16(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// c += d, each fp16 value turned to fp32 (exact) and added in one instruction
__device__ __forceinline__ void add_fp16(float (&c)[4], const unsigned (&d)[2]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned short h = (unsigned short) (i & 1 ? d[i >> 1] >> 16 : d[i >> 1]);
        asm("add.rn.f32.f16 %0, %1, %2;" : "=f"(c[i]) : "h"(h), "f"(c[i]));
    }
}

constexpr int kScoreSteps = 1;   // the steps of 16 dims a score's fp16 sum runs over (a score is at most q_scale, far inside fp16's range)

// ---- the running softmax, in fp32 and base 2
constexpr float kLog2e = 1.4426950408889634f;   // a query's factor, so that its scores are in units of log2

// 2^x, 0 under fp32's normal range
__device__ __forceinline__ float exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// The next tile of 8 NK keys for row `e` of a thread's two: from its scores `v` (-inf: not a key of the row) the chances `p`, against
// the largest score so far, m. The sum l of the chances and the values o they gave follow when m grows. p, and with it l and o, is
// over the next power of two from the tile's keys on: a tile's values are then one fp16 sum that cannot leave fp16's range, and the
// division by l at the row's end takes the factor away.
template <int NK, int NT>
__device__ __forceinline__ void soft_tile(int e, const float (&v)[NK][2], float& m, float& l, float (&o)[NT][4], float (&p)[NK][2]) {
    constexpr float kOver = NK <= 2 ? 4.f : NK <= 4 ? 5.f : 6.f;
    static_assert(NK <= 8);
    float mx = -INFINITY, sum = 0.f;
#pragma unroll
    for (int nt = 0; nt < NK; ++nt) mx = fmaxf(mx, fmaxf(v[nt][0], v[nt][1]));
    const float mn = fmaxf(m, quad_max(mx)), corr = mn == -INFINITY ? 1.f : exp2_ftz(m - mn);
    const float base = fmaxf(mn, -1e30f) + kOver;   // (finite, so that a row without keys yet has chances of 0)
#pragma unroll
    for (int nt = 0; nt < NK; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) sum += p[nt][c] = exp2_ftz(v[nt][c] - base);
    l = l * corr + sum;
    m = mn;
    if (__any_sync(0xffffffffu, corr != 1.f))   // a new largest score, which few tiles bring
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) o[dt][2 * e] *= corr, o[dt][2 * e + 1] *= corr;
}

}  // namespace basalt::models::museglimmer
