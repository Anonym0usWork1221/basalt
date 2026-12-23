#pragma once
// include/basalt/kernels/window_ahead.hpp - part of a decode window product's weights in the L2 before the product runs.
//
// A narrow window's products wait for memory, and memory idles while the window's other kernels run: the attention, an exchange
// between two cards. Those kernels meanwhile call some of the weights of a product to come into the L2 (window_ahead.cuh): every
// other chunk its blocks stream, so that the product computes these while the chunks between them come from memory. Which weights
// are called, and whether the L2 still has them, changes when memory is read and no result.
#include "basalt/kernels/window_gemm.hpp"

#include <climits>
#include <cstdint>

#if defined(__CUDACC__)
#define BASALT_AHEAD_FN __host__ __device__ __forceinline__
#else
#define BASALT_AHEAD_FN inline
#endif

namespace basalt::kernels::wgemm {

/// Picks [from, to) of a product's weights, each one chunk of what every block of its first round streams. Block b takes items
/// b, b + blocks, ...: first the `whole` tiles, then the others' `ks` slices of `cps` chunks.
struct Ahead {
    const uint8_t* w[2] = {};    ///< the matrices' codes, [rows][K / 2] bytes
    const uint8_t* sp[2] = {};   ///< their scale lines
    int32_t K = 0, n = 0;
    int32_t tiles = 0, whole = 0, ks = 1, cps = 0, nchunks = 0, blocks = 0;   ///< in tiles of 128 rows and chunks of 256 values
    int32_t from = 0, to = 0;
};

/// The picks of call `c` run on T rows (NVFP4: one matrix, or a SwiGLU pair), from `from` up to `to`, the walk's end or as many as
/// the L2 keeps. None for a window so wide that its products wait for the tensor cores, not for memory.
Ahead ahead(const Call& c, int T, int from = 0, int to = INT_MAX);

constexpr int kAheadLines = 144;   // of 128 bytes in a tile's chunk: 128 rows' codes, then the scales
/// A block stages its first chunks itself, before it waits for its activations.
constexpr int kAheadFirst = 3, kAheadStep = 2;

BASALT_AHEAD_FN int64_t ahead_lines(const Ahead& a) { return (int64_t) (a.to - a.from) * a.blocks * a.n * kAheadLines; }

/// Line i of the picks, or null where a block's walk has ended.
BASALT_AHEAD_FN const uint8_t* ahead_line(const Ahead& a, int64_t i) {
    const int box = (int) (i / kAheadLines), line = (int) (i - (int64_t) box * kAheadLines), per = a.blocks * a.n;
    const int pick = box / per, q = box - pick * per, m = a.n > 1 ? q & 1 : 0;
    const int items = a.whole + (a.tiles - a.whole) * a.ks;
    int c = kAheadFirst + (a.from + pick) * kAheadStep;
    for (int u = a.n > 1 ? q >> 1 : q; u < items; u += a.blocks) {
        const int cut = u - a.whole, slice = cut < 0 ? 0 : cut % a.ks, tile = cut < 0 ? u : a.whole + cut / a.ks;
        const int left = a.nchunks - slice * a.cps, chunks = cut < 0 ? a.nchunks : left < a.cps ? left : a.cps;
        if (c >= chunks) {
            c -= chunks;
            continue;
        }
        const int64_t chunk = (int64_t) slice * a.cps + c;
        if (line < 128) return a.w[m] + ((int64_t) tile * 128 + line) * (a.K / 2) + chunk * 128;
        return a.sp[m] + ((int64_t) tile * (a.K / 64) + chunk * 4) * 512 + (int64_t) (line - 128) * 128;
    }
    return nullptr;
}

}  // namespace basalt::kernels::wgemm
