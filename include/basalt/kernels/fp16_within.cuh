// include/basalt/kernels/fp16_within.cuh - an fp32 value as an fp16 activation of a window product (window_gemm.hpp, Call::fp16).
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::kernels {

/// v held within +-most, as fp16 bits; a NaN stays one.
__device__ __forceinline__ uint16_t fp16_within(float v, float most) {
    return __half_as_ushort(__float2half_rn(v > most ? most : v < -most ? -most : v));
}

}  // namespace basalt::kernels
