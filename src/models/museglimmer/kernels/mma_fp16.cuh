// src/models/museglimmer/kernels/mma_fp16.cuh - the attention's tensor core products (attn_mma.cu, attn_prompt.cu): their sums run in
// fp16 over a few steps, which a GeForce card's tensor cores do at twice the rate of fp32 ones, and are then added up in fp32.
#pragma once

#include <cuda_fp16.h>

namespace basalt::models::museglimmer {

// d += A B, m16n8k16: d[0] the thread's two columns of its first row, d[1] of its second one
__device__ __forceinline__ void mma_fp16(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// c += kScale d
template <int kScale = 1> __device__ __forceinline__ void add_fp16(float (&c)[4], const unsigned (&d)[2]) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
    if constexpr (kScale == 1) {
        c[0] += lo.x, c[1] += lo.y, c[2] += hi.x, c[3] += hi.y;
    } else {
        c[0] = __fmaf_rn(lo.x, (float) kScale, c[0]), c[1] = __fmaf_rn(lo.y, (float) kScale, c[1]);
        c[2] = __fmaf_rn(hi.x, (float) kScale, c[2]), c[3] = __fmaf_rn(hi.y, (float) kScale, c[3]);
    }
}

constexpr int kScoreSteps = 2;   // the steps of 16 dims a score's fp16 sum runs over (a score is at most q_scale, far inside fp16's range)

}  // namespace basalt::models::museglimmer
