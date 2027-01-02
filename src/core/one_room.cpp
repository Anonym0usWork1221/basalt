// src/core/one_room.cpp - see one_room.hpp.
#include "basalt/core/one_room.hpp"

#include "basalt/core/elastic_array.hpp"

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>

namespace basalt::core::one_room {
namespace {

constexpr uint64_t kRange = 12ull << 30;   // address space only
constexpr uint64_t kAlign = 512;           // as cudaMalloc gives it
constexpr int kCards = 8;

struct Room {
    ElasticArray array;
    uint8_t* base = nullptr;
    uint64_t used = 0;
    bool tried = false;
};

std::mutex& lock() { static std::mutex m; return m; }
Room* rooms() { static Room* const r = new Room[kCards]; return r; }   // never destroyed: the driver may be gone before static objects are

bool on() {
    static const bool v = [] { const char* const e = std::getenv("LAB_ONE_ROOM"); return e != nullptr && e[0] == '1'; }();
    return v;
}

}  // namespace

cudaError_t take(void** p, size_t bytes) {
    int dev = 0;
    if (!on() || bytes == 0 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kCards) return cudaMalloc(p, bytes);
    const std::lock_guard<std::mutex> hold(lock());
    Room& r = rooms()[dev];
    std::string err;
    if (!r.tried) {
        r.tried = true;
        if (r.array.open(kRange, err, /*step_granules=*/1)) r.base = (uint8_t*) r.array.data();
    }
    const uint64_t at = (r.used + kAlign - 1) / kAlign * kAlign;
    if (r.base == nullptr || at + bytes > kRange || !r.array.ensure(at + bytes, 0, err)) return cudaMalloc(p, bytes);
    r.used = at + bytes;
    *p = r.base + at;
    return cudaSuccess;
}

cudaError_t give(void* p) {
    if (on() && p != nullptr) {
        const std::lock_guard<std::mutex> hold(lock());
        for (int d = 0; d < kCards; ++d)
            if (const Room& r = rooms()[d]; r.base != nullptr && (uint8_t*) p >= r.base && (uint8_t*) p < r.base + kRange) return cudaSuccess;
    }
    return cudaFree(p);
}

}  // namespace basalt::core::one_room
