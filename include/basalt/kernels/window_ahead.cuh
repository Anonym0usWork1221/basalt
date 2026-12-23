// include/basalt/kernels/window_ahead.cuh - device side of window_ahead.hpp: prefetches, which hold no register or buffer of the
// caller and need no answer. The memory drops them when they come faster than it reads, so the callers pace them.
#pragma once

#include "basalt/kernels/window_ahead.hpp"

namespace basalt::kernels::wgemm {

__device__ __forceinline__ void call_line(const uint8_t* line) {
    if (line) asm volatile("prefetch.global.L2 [%0];" ::"l"(line) : "memory");
}

/// Caller `me` of `callers` warps: 32 lines every `clocks`, until the picks are called or lane 0's `stop()` is true.
template <typename Stop>
__device__ __forceinline__ void call_ahead(const Ahead& a, int me, int callers, int clocks, const Stop& stop) {
    const int lane = threadIdx.x & 31;
    const int64_t lines = ahead_lines(a);
    uint64_t t = clock64();
    for (int64_t i = (int64_t) me * 32; i < lines; i += (int64_t) callers * 32, t += clocks) {
        if (__shfl_sync(0xffffffffu, (int) (lane == 0 && stop()), 0)) return;
        while ((int64_t) (clock64() - t) < 0) {}
        if (i + lane < lines) call_line(ahead_line(a, i + lane));
    }
}

}  // namespace basalt::kernels::wgemm
