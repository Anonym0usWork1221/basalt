// src/models/deepseek41/kernels/tensor_sum.cu - lab: LAB_TENSOR: the partial rows of two cards become their sum on both, through page-locked memory.
//
// A row crosses as pieces of 16 bytes for 8 values: 13-bit codes, their BF16 scale, and the row's count twice (4 bits at either end). A piece is complete when both ends carry the count the reader is at, so
// nothing else has to cross and nobody waits for a fence. Two buffers take turns: a card that writes sum k + 1 has the other's
// rows of sum k, and that one may still be reading this card's. Both add the same two decoded values, card 0's first, so they hold the same bits.
#include "models/deepseek41/tensor_sum.hpp"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::models::deepseek41 {
namespace {

using kernels::tp_detail::global_ns;

constexpr int kThreads = 640;                       // 8 values each: a row of 5120
constexpr uint64_t kGiveUpNs = 20000000000ULL;      // the other card may have to wait for the drive
constexpr int kCode = 4095;

__device__ __forceinline__ uint4 load_piece(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// Bits 0..3 the count, 4..107 the codes, 108..123 the scale, 124..127 the count again.
__device__ __forceinline__ uint4 join(const int c[8], uint32_t scale, uint32_t tag) {
    const auto u = [&](int k) { return (uint64_t) ((uint32_t) c[k] & 0x1fffu); };
    const uint64_t lo = (uint64_t) tag | u(0) << 4 | u(1) << 17 | u(2) << 30 | u(3) << 43 | u(4) << 56;
    const uint64_t hi = u(4) >> 8 | u(5) << 5 | u(6) << 18 | u(7) << 31 | (uint64_t) scale << 44 | (uint64_t) tag << 60;
    return make_uint4((uint32_t) lo, (uint32_t) (lo >> 32), (uint32_t) hi, (uint32_t) (hi >> 32));
}

__device__ __forceinline__ void part(uint4 p, float v[8]) {
    const uint64_t lo = (uint64_t) p.x | (uint64_t) p.y << 32, hi = (uint64_t) p.z | (uint64_t) p.w << 32;
    const float s = __uint_as_float(((uint32_t) (hi >> 44) & 0xffffu) << 16);
    const auto at = [](uint64_t x) { return (float) ((int) ((uint32_t) x << 19) >> 19); };   // 13 bits, sign-extended
    v[0] = at(lo >> 4) * s;
    v[1] = at(lo >> 17) * s;
    v[2] = at(lo >> 30) * s;
    v[3] = at(lo >> 43) * s;
    v[4] = at(lo >> 56 | hi << 8) * s;
    v[5] = at(hi >> 5) * s;
    v[6] = at(hi >> 18) * s;
    v[7] = at(hi >> 31) * s;
}

__device__ __forceinline__ bool whole(uint4 p, uint32_t tag) { return (p.x & 15u) == tag && p.w >> 28 == tag; }

__device__ __forceinline__ bool wait_piece(const uint4* p, uint32_t tag, uint4& v, const uint32_t* abort, uint32_t* timeout) {
    const uint64_t t0 = global_ns();
    for (uint32_t spins = 1;; ++spins) {
        v = load_piece(p);
        if (whole(v, tag)) return true;
        if ((spins & 1023u) == 0u && (kernels::doorbell_load_relaxed(abort) != 0u || global_ns() - t0 > kGiveUpNs)) {
            kernels::tp_detail::give_up(abort, timeout);
            return false;
        }
    }
}

// CacheAhead's state: [0], [1] the next piece of the list, in turns (a word clears the other's place, which the layer before has done with), [2] whose turn it is, [3] how many waits for the other card have ended, [4] the last word
// that came, [8 + b] how often block b has read beside a sum.
constexpr int kNext = 0, kSlot = 2, kSums = 3, kWord = 4, kTurns = 8;

// A piece a turn, a load of 4 bytes in each of its sectors, past the first-level cache; to the end of the list or until `over` says that the wait has ended (then behind the piece under way).
template <class Slot, class Over>
__device__ __forceinline__ void read_ahead(const CacheAhead& a, const Slot& slot, const Over& over) {
    __shared__ int s_k;
    const int tid = (int) threadIdx.x, threads = (int) blockDim.x;
    uint32_t sum = 0;
    for (;;) {
        if (tid == 0) s_k = over() ? a.n : (int) atomicAdd(a.state + kNext + slot(), 1u);
        __syncthreads();
        const int k = s_k;
        if (k >= a.n) break;
        const char* const p = (const char*) a.pieces[k];
        for (int i = tid; i < 1024; i += threads) {
            uint32_t v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + 32 * i));
            sum += v;
        }
        if (sum == 0x12345679u) *a.sink = sum;   // (a load whose value nobody uses is not made)
        __syncthreads();
    }
}

// A block a row; behind them, with a list, the blocks that read ahead until row 0 has the other card's.
__global__ void __launch_bounds__(kThreads) tensor_sum_kernel(float* __restrict__ rows, const TensorLink l, int n_rows, const CacheAhead ahead) {
    kernels::pdl_wait();
    __shared__ uint32_t s_gen;
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x;
    if (r >= n_rows) {
        uint32_t turn = 0;
        if (tid == 0) turn = ++ahead.state[kTurns + r - n_rows];
        if (ahead.own && tid == 0 && r == n_rows) kernels::doorbell_store_relaxed(ahead.state + kNext + ((turn + 1) & 1), 0);
        kernels::pdl_launch_dependents();
        read_ahead(ahead, [&] { return (ahead.own ? turn : kernels::doorbell_load_relaxed(ahead.state + kSlot)) & 1u; }, [&] { return (int32_t) (kernels::doorbell_load_relaxed(ahead.state + kSums) - turn) >= 0; });
        return;
    }
    if (tid == 0) s_gen = ++l.count[r];
    __syncthreads();
    const uint32_t tag = s_gen & 15u;
    const size_t at = ((size_t) (s_gen & 1u) * kTensorSumRows + r) * kThreads + tid;
    float4* x = reinterpret_cast<float4*>(rows + (size_t) r * kThreads * 8) + 2 * tid;
    const float4 a = x[0], b = x[1];
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(v[k]));
    const __nv_bfloat16 sb = __float2bfloat16_ru(m * (1.0f / kCode));   // rounded up: no code passes kCode
    const float s = __bfloat162float(sb), inv = s > 0.f ? 1.0f / s : 0.f;
    int c[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) c[k] = __float2int_rn(v[k] * inv);
    const uint4 mine = join(c, *reinterpret_cast<const uint16_t*>(&sb), tag);
    kernels::tp_detail::st_wt_v4_u32(l.to + at, mine);
    part(mine, v);
    __syncthreads();
    kernels::pdl_launch_dependents();
    // one thread looks for the last piece; then the others find theirs at the first look as a rule. (Every warp looking for its own is slower: the requests stand behind this card's own writes on the link.)
    uint4 got = make_uint4(0, 0, 0, 0);
    bool ok = true;
    if (tid == kThreads - 1) {
        ok = wait_piece(l.from + at, tag, got, l.abort, l.timeout);
        if (ahead.n > 0 && r == 0) atomicAdd(ahead.state + kSums, 1u);
    }
    if (__syncthreads_or(!ok)) return;
    if (tid != kThreads - 1) ok = wait_piece(l.from + at, tag, got, l.abort, l.timeout);
    if (!ok) return;
    float o[8], y[8];
    part(got, o);
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = l.rank == 0 ? v[k] + o[k] : o[k] + v[k];
    x[0] = make_float4(y[0], y[1], y[2], y[3]);
    x[1] = make_float4(y[4], y[5], y[6], y[7]);
}

constexpr size_t kHalfPieces = (size_t) kHalvesRows * (kHalvesWidth / 4);   // of 16 bytes, one place's

__global__ void k_halves_give(const float4* __restrict__ half, float4* __restrict__ to, int pieces) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pieces; i += gridDim.x * blockDim.x) kernels::tp_detail::st_wt_v4_f32(to + i, half[i]);
}

// Behind this card's half the flag goes up; then the other card's is waited for.
__global__ void k_halves_turn(uint32_t* count, uint32_t* mine, const uint32_t* other, const uint32_t* abort, uint32_t* timeout) {
    const uint32_t n = ++*count;
    __threadfence_system();
    kernels::doorbell_store_release(mine, n);
    const uint64_t t0 = global_ns();
    for (uint32_t spins = 1; kernels::doorbell_load_acquire(other) != n; ++spins)
        if ((spins & 1023u) == 0u && (kernels::doorbell_load_relaxed(abort) != 0u || global_ns() - t0 > kGiveUpNs)) {
            kernels::tp_detail::give_up(abort, timeout);
            return;
        }
}

__global__ void k_halves_take(const float4* __restrict__ half, const float4* from, float4* __restrict__ whole, int rows, int rank) {
    constexpr int w = kHalvesWidth / 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * w; i += gridDim.x * blockDim.x) {
        const int r = i / w, c = i % w;
        const uint4 v = load_piece(reinterpret_cast<const uint4*>(from + i));
        whole[(size_t) (2 * r + rank) * w + c] = half[i];
        whole[(size_t) (2 * r + 1 - rank) * w + c] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
    }
}

// The second card's half of the output table is there.
__global__ void k_scan_give(uint32_t* count, uint32_t* flag) {
    const uint32_t n = ++*count;
    __threadfence_system();
    kernels::doorbell_store_release(flag, n);
}

__global__ void k_scan_wait(uint32_t* count, const uint32_t* flag, const uint32_t* abort, uint32_t* timeout) {
    const uint32_t n = ++*count;
    const uint64_t t0 = global_ns();
    for (uint32_t spins = 1; kernels::doorbell_load_acquire(flag) != n; ++spins)
        if ((spins & 1023u) == 0u && (kernels::doorbell_load_relaxed(abort) != 0u || global_ns() - t0 > kGiveUpNs)) {
            kernels::tp_detail::give_up(abort, timeout);
            return;
        }
}

__global__ void k_scan_take(const uint4* from, float* __restrict__ y, int ncols, int rows, int stride) {
    const int w = rows / 8;   // pieces of 8 values a column
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ncols * w; i += gridDim.x * blockDim.x) {
        const int c = i / w, at = i - c * w;
        const uint4 v = load_piece(from + i);
        float* const to = y + (size_t) c * stride + (stride - rows) + 8 * at;
        const uint32_t x[4] = {v.x, v.y, v.z, v.w};
        float a[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = __half2float(__ushort_as_half((uint16_t) (x[k >> 1] >> (16 * (k & 1)))));
        *reinterpret_cast<float4*>(to) = make_float4(a[0], a[1], a[2], a[3]);
        *reinterpret_cast<float4*>(to + 4) = make_float4(a[4], a[5], a[6], a[7]);
    }
}

__global__ void k_wait_word_ahead(const uint32_t* word, uint32_t value, const CacheAhead a) {
    if (blockIdx.x == 0) {
        if (threadIdx.x != 0) return;
        kernels::doorbell_store_relaxed(a.state + kNext + ((value + 1) & 1), 0);
        kernels::doorbell_store_relaxed(a.state + kSlot, value & 1);
        kernels::doorbell_spin(word, value, nullptr, 1);
        kernels::doorbell_store_relaxed(a.state + kWord, value);
        return;
    }
    read_ahead(a, [&] { return value & 1; }, [&] { return kernels::doorbell_load_relaxed(a.state + kWord) == value; });
}

}  // namespace

void wait_word_ahead(const uint32_t* word, uint32_t value, const CacheAhead& ahead, void* stream) {
    k_wait_word_ahead<<<1 + kAheadBlocks, 256, 0, (cudaStream_t) stream>>>(word, value, ahead);
}

size_t tensor_halves_bytes() { return kHalvesPlaces * (kHalfPieces + 4) * sizeof(float4); }   // (each flag in 64 bytes of its own)

void tensor_halves(const float* half, float* whole, int n_rows, int place, const TensorLink& l, void* stream) {
    if (n_rows < 1 || n_rows > kHalvesRows || place < 0 || place >= kHalvesPlaces) {
        basalt::log::error("basalt deepseek41", "lab tensor: %d rows at place %d", n_rows, place);
        std::exit(1);
    }
    const auto st = (cudaStream_t) stream;
    const int pieces = n_rows * (kHalvesWidth / 4);
    const auto flag = [&](const float4* base) { return (uint32_t*) const_cast<float4*>(base + kHalvesPlaces * kHalfPieces + 4 * (size_t) place); };
    k_halves_give<<<(pieces + 255) / 256, 256, 0, st>>>((const float4*) half, l.give + place * kHalfPieces, pieces);
    k_halves_turn<<<1, 1, 0, st>>>(l.count + kTensorSumRows + place, flag(l.give), flag(l.take), l.abort, l.timeout);
    k_halves_take<<<(pieces + 255) / 256, 256, 0, st>>>((const float4*) half, l.take + place * kHalfPieces, (float4*) whole, n_rows, l.rank);
}

namespace {
constexpr size_t kScanMaxima = (size_t) kScanCols * 1024 * 4;   // q6k_vmaxima_bytes(kScanCols)
size_t scan_place_bytes(int rows) { return ((size_t) kScanCols * rows * 2 + kScanMaxima + 64 + 4095) & ~(size_t) 4095; }
uint32_t* scan_flag(const TensorLink& l, int place) { return (uint32_t*) (l.scan + (size_t) place * scan_place_bytes(l.scan_rows) + (size_t) kScanCols * l.scan_rows * 2 + kScanMaxima); }
}  // namespace

bool tensor_head_wanted() {
    static const bool on = [] { const char* v = std::getenv("LAB_TENSOR_HEAD"); return v != nullptr && v[0] == '1'; }();
    return on;
}
void tensor_scan_load() {   // (a kernel that is loaded at its first launch may wait for the whole card, and there the other card's word is being waited for)
    cudaFuncAttributes a{};
    cudaFuncGetAttributes(&a, k_scan_give), cudaFuncGetAttributes(&a, k_scan_wait), cudaFuncGetAttributes(&a, k_scan_take);
}
size_t tensor_scan_bytes(int rows) { return kScanPlaces * scan_place_bytes(rows); }
uint16_t* tensor_scan_logits(const TensorLink& l, int place) { return (uint16_t*) (l.scan + (size_t) place * scan_place_bytes(l.scan_rows)); }
void* tensor_scan_maxima(const TensorLink& l, int place) { return l.scan + (size_t) place * scan_place_bytes(l.scan_rows) + (size_t) kScanCols * l.scan_rows * 2; }

void tensor_scan_give(const TensorLink& l, int place, void* stream) {
    k_scan_give<<<1, 1, 0, (cudaStream_t) stream>>>(l.count + kTensorSumRows + kHalvesPlaces + place, scan_flag(l, place));
}

void tensor_scan_take(const TensorLink& l, int place, float* y, int ncols, int stride, void* stream) {
    const auto st = (cudaStream_t) stream;
    k_scan_wait<<<1, 1, 0, st>>>(l.count + kTensorSumRows + kHalvesPlaces + place, scan_flag(l, place), l.abort, l.timeout);
    const int pieces = ncols * (l.scan_rows / 8);
    k_scan_take<<<(pieces + 255) / 256, 256, 0, st>>>((const uint4*) tensor_scan_logits(l, place), y, ncols, l.scan_rows, stride);
}

size_t tensor_link_bytes() { return (size_t) 2 * kTensorSumRows * kThreads * sizeof(uint4); }

void tensor_sum(float* rows, int n_rows, int width, const TensorLink& l, void* stream, const CacheAhead& ahead) {
    if (width != kThreads * 8) {
        basalt::log::error("basalt deepseek41", "lab tensor: rows of %d values", width);
        std::exit(1);
    }
    for (int r = 0; r < n_rows; r += kTensorSumRows) {
        const int n = n_rows - r < kTensorSumRows ? n_rows - r : kTensorSumRows;
        const bool reads = ahead.n > 0 && r == 0;
        kernels::launch_pdl(tensor_sum_kernel, dim3((unsigned) (n + (reads ? kAheadBlocks : 0))), dim3(kThreads), 0, (cudaStream_t) stream, rows + (size_t) r * width, l, n, reads ? ahead : CacheAhead{});
    }
}

}  // namespace basalt::models::deepseek41
