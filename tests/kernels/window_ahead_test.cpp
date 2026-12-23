// tests/kernels/window_ahead_test.cpp - what a window's products read besides their call: the weights other kernels call into the L2
// ahead of them (window_ahead.hpp), and a BF16 matrix rounded to NVFP4 planes for them (nvfp4_planes.hpp). Exit 77 without a GPU.
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_ahead.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace wg = basalt::kernels::wgemm;
namespace np = basalt::kernels::nvfp4p;

namespace {

std::mt19937 rng(7);
int fails = 0;
constexpr int R = wg::kRows;

uint16_t bf16_of(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// A BF16 matrix rounded to NVFP4 planes (nvfp4_planes.hpp from_bf16), a DFlash 2 drafter's convolution: every value within half a
// code step of its group's scale, a group's largest within the scale's rounding, and the product close to the BF16 one.
void parity_from_bf16(int64_t rows, int64_t K) {
    std::normal_distribution<float> nd;
    std::vector<uint16_t> w((size_t) rows * K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = bf16_of(0.01f * nd(rng) * (i % 211 == 0 ? 6.0f : 1.0f));
    const auto value = [&](size_t i) { const uint32_t u = (uint32_t) w[i] << 16; float f; std::memcpy(&f, &u, 4); return (double) f; };
    uint16_t* d_w = up(w);
    uint8_t* d_p;
    float* d_s;
    cudaMalloc(&d_p, np::bytes(rows, K));
    cudaMalloc(&d_s, 4);
    np::from_bf16(d_w, rows, K, d_p, d_s, nullptr);
    const auto p = down((const uint8_t*) d_p, np::bytes(rows, K));
    const double gs = down(d_s, 1)[0], code[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    double worst = 0, top = 0;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t g = 0; g < K / 16; ++g) {
            const int sb = p[np::scale_offset(rows, K) + np::scale_index(r, g, K)] & 127, e = sb >> 3, f = sb & 7;
            const double s = gs * (e ? std::ldexp(1.0 + f / 8.0, e - 7) : std::ldexp(f / 8.0, -6));
            double most = 0, got = 0;
            for (int j = 0; j < 16; ++j) {
                const size_t i = (size_t) (r * K + g * 16 + j);
                const int c = p[i / 2] >> (i % 2 ? 4 : 0) & 15;
                const double v = value(i), q = (c & 8 ? -1 : 1) * code[c & 7] * s;
                worst = std::max(worst, std::fabs(q - v) / s);
                if (std::fabs(v) > most) most = std::fabs(v), got = std::fabs(q);
            }
            if (most > 0) top = std::max(top, std::fabs(got - most) / most);
        }
    std::vector<float> x((size_t) R * K);
    for (auto& v : x) v = nd(rng);
    float *d_x = up(x), *d_y, *d_z;
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    cudaMalloc(&d_y, (size_t) R * rows * 4);
    cudaMalloc(&d_z, (size_t) R * rows * 4);
    wg::pack(d_x, K, K, R, act, nullptr);
    wg::Call a, b;
    a.fmt = wg::Format::Nvfp4, a.K = b.K = K, b.fmt = wg::Format::Bf16;
    a.m[0] = {d_p, rows, d_s, d_y, rows}, b.m[0] = {(const uint8_t*) d_w, rows, nullptr, d_z, rows};
    for (const wg::Call* c : {&a, &b}) {
        wg::Workspace ws;
        wg::workspace_need(*c, ws.partial_floats, ws.tickets_n);
        cudaMalloc(&ws.partial, std::max<size_t>(ws.partial_floats, 1) * 4);
        cudaMalloc(&ws.tickets, std::max<size_t>(ws.tickets_n, 1) * 4);
        cudaMemset(ws.tickets, 0, std::max<size_t>(ws.tickets_n, 1) * 4);
        wg::gemm(*c, act, R, ws, nullptr);
        cudaDeviceSynchronize();
        cudaFree(ws.partial);
        cudaFree(ws.tickets);
    }
    const auto y = down(d_y, (size_t) R * rows), z = down(d_z, (size_t) R * rows);
    double off = 0, all = 0;
    for (size_t i = 0; i < y.size(); ++i) off += (y[i] - z[i]) * (double) (y[i] - z[i]), all += z[i] * (double) z[i];
    const double rms = std::sqrt(off / all);
    const bool ok = worst <= 1.0 + 1e-6 && top <= 0.07 && rms < 0.15;
    std::printf("%s bf16 to nvfp4 planes %lldx%lld: a value off by at most %.3f of its group's step, a group's largest by %.1f%%, the product by %.1f%%\n",
                ok ? "ok  " : "FAIL", (long long) rows, (long long) K, worst, 100 * top, 100 * rms);
    fails += !ok;
    for (void* q : {(void*) d_w, (void*) d_p, (void*) d_s, (void*) d_x, act, (void*) d_y, (void*) d_z}) cudaFree(q);
}

// The weights called ahead of a product (window_ahead.hpp): every line lies in its matrix, none comes twice, a first pick is one chunk
// of every block, a walk cut in two calls the same lines, and all picks fit in the L2.
void ahead_walk() {
    struct S { const char* name; int64_t rows, K; bool swiglu; };
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    for (const S& s : {S{"qgkv, half", 4352, 6656, false}, S{"o, half", 6656, 2048, false}, S{"gate+up, half", 9984, 6656, true},
                       S{"down, half", 6656, 9984, false}, S{"gate+up", 19968, 6656, true}, S{"128 rows", 128, 2048, false}}) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4, c.K = s.K, c.n = s.swiglu ? 2 : 1;
        if (s.swiglu) c.epi = wg::Epilogue::SwiGLU;
        const int64_t codes = s.rows * (s.K / 2), scales = (s.rows / 128) * (s.K / 64) * 512;
        for (int i = 0; i < c.n; ++i) c.m[i] = {reinterpret_cast<const uint8_t*>((uintptr_t) (i + 1) << 40), s.rows, nullptr, nullptr, s.rows};
        for (const int T : {1, 8, 9, 16, 24, 25, 48}) {
            const wg::Ahead a = wg::ahead(c, T);
            std::set<const uint8_t*> seen;
            bool inside = true, whole = true, once = true;
            for (int64_t i = 0; i < wg::ahead_lines(a); ++i) {
                const uint8_t* p = wg::ahead_line(a, i);
                if (!p) {
                    whole = whole && i >= (int64_t) a.blocks * a.n * wg::kAheadLines;
                    continue;
                }
                const int m = p >= a.w[1] && a.n > 1 ? 1 : 0;
                const int64_t at = p - a.w[m];
                inside = inside && at >= 0 && at + 128 <= codes + scales && at % 128 == 0;
                once = seen.insert(p).second && once;
            }
            std::set<const uint8_t*> parts;
            for (const wg::Ahead& h : {wg::ahead(c, T, 0, 5), wg::ahead(c, T, 5)})
                for (int64_t i = 0; i < wg::ahead_lines(h); ++i)
                    if (const uint8_t* p = wg::ahead_line(h, i)) parts.insert(p);
            const bool fits = (int64_t) seen.size() * 128 <= (int64_t) prop.l2CacheSize;
            const bool ok = inside && whole && once && fits && parts == seen && (T <= 24 || seen.empty()) && (T > 24 || s.rows == 128 || !seen.empty());
            std::printf("%s called ahead: %-14s T=%2d %5.1f MB of %5.1f, inside %d, once %d, whole picks %d, the same in parts %d\n", ok ? "ok  " : "FAIL", s.name, T,
                        (double) seen.size() * 128 / 1e6, (double) (codes + scales) * c.n / 1e6, inside, once, whole, parts == seen);
            fails += !ok;
        }
    }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    parity_from_bf16(1664, 6656);   // Glimmer's drafter
    ahead_walk();
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
