// src/models/deepseek41/kernels/tensor_rows.cu - lab: LAB_TENSOR: a prompt's partial rows packed for the way to the other card, and the sum of two packed ones (tensor_rows.hpp).
#include "models/deepseek41/tensor_rows.hpp"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kWords = (int) TensorRows::kGroupBytes / 4, kBits = 10;

// 8 values: their codes of 10 bits, then the BF16 scale in the last half word
__global__ void k_tensor_pack(const float* __restrict__ rows, uint32_t* __restrict__ out) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const float4* const x = reinterpret_cast<const float4*>(rows) + 2 * at;
    const float4 a = x[0], b = x[1];
    uint32_t* const o = out + kWords * at;
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    constexpr int kCode = (1 << (kBits - 1)) - 1;
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(v[k]));
    const __nv_bfloat16 sb = __float2bfloat16_ru(m * (1.0f / kCode));   // rounded up: no code passes kCode
    const float s = __bfloat162float(sb), inv = s > 0.f ? 1.0f / s : 0.f;
    uint64_t w[2] = {0, 0};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint64_t c = (uint64_t) ((uint32_t) __float2int_rn(v[k] * inv) & ((1u << kBits) - 1u));
        const int p = k * kBits;
        if (p < 64) w[0] |= c << p;
        if (p >= 64) w[1] |= c << (p - 64);
        else if (p + kBits > 64) w[1] |= c >> (64 - p);
    }
    o[0] = (uint32_t) w[0];
    o[1] = (uint32_t) (w[0] >> 32);
    o[2] = (uint32_t) w[1] | (uint32_t) *reinterpret_cast<const uint16_t*>(&sb) << 16;
}

__device__ __forceinline__ void unpack(const uint32_t* p, float v[8]) {
    const uint64_t lo = (uint64_t) p[0] | (uint64_t) p[1] << 32, hi = (uint64_t) p[2];
    const float s = __uint_as_float(p[2] & 0xffff0000u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int at = k * kBits;
        const uint64_t c = at >= 64 ? hi >> (at - 64) : at + kBits > 64 ? lo >> at | hi << (64 - at) : lo >> at;
        v[k] = (float) ((int) ((uint32_t) c << (32 - kBits)) >> (32 - kBits)) * s;
    }
}

__global__ void k_tensor_add(const uint32_t* __restrict__ first, const uint32_t* __restrict__ second, float* __restrict__ rows) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    float a[8], b[8];
    unpack(first + kWords * at, a);
    unpack(second + kWords * at, b);
    float4* const y = reinterpret_cast<float4*>(rows) + 2 * at;
    y[0] = make_float4(a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]);
    y[1] = make_float4(a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7]);
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void tensor_pack(const float* rows, uint32_t* out, int n, int width, void* stream) {
    k_tensor_pack<<<n * (width / 8) / 320, 320, 0, (cudaStream_t) stream>>>(rows, out);
    check("tensor_pack");
}

void tensor_add(const uint32_t* first, const uint32_t* second, float* rows, int n, int width, void* stream) {
    k_tensor_add<<<n * (width / 8) / 320, 320, 0, (cudaStream_t) stream>>>(first, second, rows);
    check("tensor_add");
}

}  // namespace basalt::models::deepseek41
