// tests/core/cells_move_test.cpp - cells_copy by way of cells_move (pooled_kv.hpp): the rows of a cache whose cells lie a stride apart go to the card
// and back unchanged, from any byte of a cell to any other, for rows of whole words and odd ones, in one piece of page-locked
// memory and in several; what lies between the rows keeps its bytes. Needs a CUDA card; exits 77 without one.
#include "basalt/core/pooled_kv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

uint8_t value(size_t i) { return (uint8_t) (i * 2654435761u >> 13); }

// `rows` rows of `row` bytes, cells `cs` apart from byte `off` of the allocation on; bytes [at, at + n) move
void one(size_t row, int64_t cs, size_t rows, size_t off, size_t at, size_t n) {
    const std::string name = std::to_string(rows) + " rows of " + std::to_string(row) + " every " + std::to_string(cs) + " from " +
                             std::to_string(off) + ", bytes " + std::to_string(at) + " + " + std::to_string(n);
    const size_t step = cs == 0 ? row : (size_t) cs, total = off + rows * step + 64;
    uint8_t* dev = nullptr;
    if (cudaMalloc(&dev, total) != cudaSuccess || cudaMemset(dev, 0xEE, total) != cudaSuccess) {
        check(false, name + ": no memory on the card");
        return;
    }
    std::vector<uint8_t> flat(n), want(total, 0xEE), got(total), back(n);
    for (size_t i = 0; i < n; ++i) {
        flat[i] = value(at + i);
        want[off + (at + i) / row * step + (at + i) % row] = flat[i];
    }
    bool ok = basalt::core::cells_copy(flat.data(), dev + off, at, n, row, cs, false);
    ok = ok && cudaMemcpy(got.data(), dev, total, cudaMemcpyDeviceToHost) == cudaSuccess;
    check(ok && got == want, name + ": to the card");
    ok = basalt::core::cells_copy(back.data(), dev + off, at, n, row, cs, true);
    check(ok && back == flat, name + ": back");
    cudaFree(dev);
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    one(72, 2080, 200000, 16, 0, 72 * 200000);          // four pieces, 8-byte words
    one(144, 4160, 60000, 0, 5, 144 * 60000 - 5 - 9);   // from the middle of a cell to the middle of another
    one(12, 48, 400000, 4, 24, 12 * 400000 - 24);       // 4-byte words
    one(7, 32, 5000, 0, 3, 7 * 5000 - 3);               // odd rows
    one(72, 80, 3, 0, 0, 72 * 3);                       // few
    one(72, 80, 40, 8, 80, 1);                          // one byte
    one(256, 0, 9000, 0, 100, 256 * 9000 - 100);        // end to end on the card too
    std::printf("%s\n", g_failures ? "FAILED" : "all passed");
    return g_failures ? 1 : 0;
}
