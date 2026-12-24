// tests/kernels/window_gemm_fp16_parity.cpp - the NVFP4 decode products over fp16 rows, with their sums of 64 products in fp16
// (window_gemm.hpp, Call::fp16): they are nearer the exact products of the fp32 rows than those over bf16 rows with fp32 sums; a
// row's bits are the same at every T, whatever the rows beside it hold, and in a call of several row groups; SwiGLU leaves its fp16
// rows held within kFp16Most; and rows as large as that, every product of one sign, do not overflow.  Exit 77 without a GPU.
#include "window_gemm_parity_util.hpp"

namespace {

// rows as a layer's norm leaves them: most values near 1, a few up to 60 times that
std::vector<float> rows_like_norm(int64_t K, int T) {
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) T * K);
    for (auto& v : x) v = nd(rng) * (rng() % 2000 == 0 ? 20.0f : 1.0f);
    return x;
}

struct Error {
    double sum = 0, worst = 0;
    int64_t n = 0;
    void add(double got, double want, double scale) {
        const double e = std::fabs(got - want) / scale;
        sum += e * e, worst = std::max(worst, e), ++n;
    }
    double rms() const { return std::sqrt(sum / (double) std::max<int64_t>(n, 1)); }
};

// y of every 7th row against the exact product of the fp32 rows, in units of the root of the sum of the squared products
Error distance(const Mat& m, const std::vector<float>& x, const std::vector<float>& y, double sc, int T) {
    Error e;
    for (int t = 0; t < T; t += 3)
        for (int64_t r = 0; r < m.rows; r += 7) {
            double s = 0, sq = 0;
            for (int64_t k = 0; k < m.K; ++k) {
                const double p = (double) m.value(r, k) * (double) x[(size_t) t * m.K + k];
                s += p, sq += p * p;
            }
            e.add(y[(size_t) t * m.rows + r], s * sc, std::sqrt(sq) * sc + 1e-30);
        }
    return e;
}

void single(int64_t rows, int64_t K) {
    const Mat m = make_mat(wg::Format::Nvfp4, rows, K);
    const auto x = rows_like_norm(K, R);
    uint8_t* d_w = up(m.bytes);
    float *d_x = up(x), *d_y, *d_sc = up(std::vector<float>{0.03f});
    void* act;
    cudaMalloc(&act, 2 * wg::act_bytes(K));
    cudaMalloc(&d_y, (size_t) 2 * R * rows * 4);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = K;
    c.m[0] = {d_w, rows, d_sc, d_y, rows};
    need(c, 2);
    Error e[2];
    std::vector<float> y;
    for (int fp16 = 0; fp16 < 2; ++fp16) {
        c.fp16 = fp16;
        wg::pack(d_x, K, K, R, act, nullptr, fp16);
        wg::gemm(c, act, R, ws, nullptr);
        y = down(d_y, (size_t) R * rows);
        e[fp16] = distance(m, x, y, 0.03, R);
    }
    const bool near = e[1].rms() < 0.5 * e[0].rms() && e[1].worst < e[0].worst;
    std::printf("%5lld x %-5lld off the exact product, rms (worst): bf16 rows %.2e (%.2e), fp16 rows and sums %.2e (%.2e)%s\n", (long long) rows,
                (long long) K, e[0].rms(), e[0].worst, e[1].rms(), e[1].worst, near ? "" : "  FAIL");
    if (!near) ++fails;
    int diff = 0;
    for (int T : {1, 2, 7, 8, 9, 16, 17, 24, 25, 32, 33, 48, 49, 63}) {   // the first T rows, large ones behind them
        std::vector<float> x2 = x;
        for (size_t i = (size_t) T * K; i < x2.size(); ++i) x2[i] *= 100.0f;
        float* d_x2 = up(x2);
        wg::pack(d_x2, K, K, R, act, nullptr, true);
        cudaMemset(d_y, 0xFF, (size_t) R * rows * 4);
        wg::gemm(c, act, T, ws, nullptr);
        const auto yt = down(d_y, (size_t) R * rows);
        diff += std::memcmp(yt.data(), y.data(), (size_t) T * rows * 4) != 0;
        for (size_t i = (size_t) T * rows; i < yt.size(); ++i) diff += !std::isnan(yt[i]);   // rows past T untouched
        cudaFree(d_x2);
    }
    {   // two groups of rows in one call, the second one the first again
        wg::pack(d_x, K, K, R, act, nullptr, true);
        cudaMemcpy((uint8_t*) act + wg::act_bytes(K), act, wg::act_bytes(K), cudaMemcpyDeviceToDevice);
        wg::gemm(c, act, 2 * R, ws, nullptr);
        const auto yt = down(d_y, (size_t) 2 * R * rows);
        for (int g = 0; g < 2; ++g) diff += std::memcmp(yt.data() + (size_t) g * R * rows, y.data(), (size_t) R * rows * 4) != 0;
    }
    std::printf("%5lld x %-5lld rows bitwise at any T, beside any rows, in two groups: %s\n", (long long) rows, (long long) K, diff ? "DIFFER  FAIL" : "yes");
    if (diff) ++fails;
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_sc); cudaFree(act);
}

void swiglu(int64_t rows, int64_t K) {
    const Mat g = make_mat(wg::Format::Nvfp4, rows, K), u = make_mat(wg::Format::Nvfp4, rows, K);
    const auto x = rows_like_norm(K, R);
    uint8_t *d_g = up(g.bytes), *d_u = up(u.bytes);
    float *d_x = up(x), *d_h, *d_yg, *d_yu, *d_sg = up(std::vector<float>{2e-5f}), *d_su = up(std::vector<float>{5e-5f});
    void *act, *d_h16;
    cudaMalloc(&act, wg::act_bytes(K));
    cudaMalloc(&d_h16, wg::act_bytes(rows));
    for (float** p : {&d_h, &d_yg, &d_yu}) cudaMalloc(p, (size_t) R * rows * 4);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = K;
    c.n = 2;
    c.epi = wg::Epilogue::SwiGLU;
    c.m[0] = {d_g, rows, d_sg, d_h, rows};
    c.m[1] = {d_u, rows, d_su, nullptr, rows};
    c.act_out = d_h16;
    c.fp16 = true;
    need(c);
    wg::pack(d_x, K, K, R, act, nullptr, true);
    wg::gemm(c, act, R, ws, nullptr);
    const auto h = down(d_h, (size_t) R * rows);
    const auto h16 = down((const uint16_t*) d_h16, (size_t) R * rows);
    int bad = 0;
    for (size_t i = 0; i < h.size(); ++i) bad += h16[i] != __half_as_ushort(__float2half_rn(std::clamp(h[i], -wg::kFp16Most, wg::kFp16Most)));
    std::printf("%5lld x %-5lld SwiGLU's fp16 rows == fp16(h) within the bound: %s\n", (long long) rows, (long long) K, bad ? "NO  FAIL" : "yes");
    if (bad) ++fails;
    Error e;   // against the formula over the exact products, in units of what the two products' own spread leaves
    for (int t = 0; t < R; t += 5)
        for (int64_t r = 0; r < rows; r += 29) {
            double sg = 0, su = 0, qg = 0, qu = 0;
            for (int64_t k = 0; k < K; ++k) {
                const double xv = x[(size_t) t * K + k], pg = g.value(r, k) * xv, pu = u.value(r, k) * xv;
                sg += pg, su += pu, qg += pg * pg, qu += pu * pu;
            }
            const double gv = sg * 2e-5, uv = su * 5e-5;
            e.add(h[(size_t) t * rows + r], gv / (1.0 + std::exp(-gv)) * uv,
                  std::sqrt(qg) * 2e-5 * std::fabs(uv) + std::sqrt(qu) * 5e-5 * std::max(std::fabs(gv), 1.0) + 1e-30);
        }
    std::printf("%5lld x %-5lld SwiGLU off the exact one, rms (worst): %.2e (%.2e)%s\n", (long long) rows, (long long) K, e.rms(), e.worst, e.worst < 3e-3 ? "" : "  FAIL");
    if (e.worst >= 3e-3) ++fails;
    int diff = 0;
    for (int T : {1, 8, 9, 16, 17, 24, 25, 32, 33, 48, 49, 63}) {   // the last rows of the window, in other columns each time
        wg::pack(d_x + (size_t) (R - T) * K, K, K, T, act, nullptr, true);
        cudaMemset(d_h, 0xFF, (size_t) T * rows * 4);
        cudaMemset(d_h16, 0xFF, (size_t) T * rows * 2);
        wg::gemm(c, act, T, ws, nullptr);
        diff += std::memcmp(down(d_h, (size_t) T * rows).data(), h.data() + (size_t) (R - T) * rows, (size_t) T * rows * 4) != 0;
        diff += std::memcmp(down((const uint16_t*) d_h16, (size_t) T * rows).data(), h16.data() + (size_t) (R - T) * rows, (size_t) T * rows * 2) != 0;
    }
    std::printf("%5lld x %-5lld SwiGLU rows bitwise at any T: %s\n", (long long) rows, (long long) K, diff ? "DIFFER  FAIL" : "yes");
    if (diff) ++fails;
    for (void* p : {(void*) d_g, (void*) d_u, (void*) d_x, (void*) d_h, (void*) d_yg, (void*) d_yu, (void*) d_sg, (void*) d_su, act, d_h16}) cudaFree(p);
}

// every code 6, every scale 448, every input kFp16Most: 64 products of one sign reach 65,478 of fp16's 65,504; and a SwiGLU whose
// values are past the bound leaves the bound
void largest() {
    const int64_t rows = 1024, K = 2048;
    Mat m{wg::Format::Nvfp4, rows, K, std::vector<uint8_t>(np::bytes(rows, K), 0x77)};
    std::fill(m.bytes.begin() + (int64_t) np::scale_offset(rows, K), m.bytes.end(), (uint8_t) 0x7e);
    uint8_t* d_w = up(m.bytes);
    float *d_x = up(std::vector<float>((size_t) R * K, wg::kFp16Most)), *d_y;
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    cudaMalloc(&d_y, (size_t) R * rows * 4);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = K;
    c.m[0] = {d_w, rows, nullptr, d_y, rows};
    c.fp16 = true;
    need(c);
    wg::pack(d_x, K, K, R, act, nullptr, true);
    wg::gemm(c, act, R, ws, nullptr);
    const double want = 6.0 * 448.0 * wg::kFp16Most * (double) K;
    double worst = 0;
    for (float v : down(d_y, (size_t) R * rows)) worst = std::max(worst, std::isfinite(v) ? std::fabs(v - want) / want : 1.0);
    std::printf("the largest rows the sums allow: %.2e off%s\n", worst, worst < 1e-3 ? "" : "  FAIL");
    if (worst >= 1e-3) ++fails;
    void* d_h16;
    cudaMalloc(&d_h16, wg::act_bytes(rows));
    c.n = 2, c.epi = wg::Epilogue::SwiGLU, c.act_out = d_h16;
    c.m[0] = {d_w, rows, nullptr, nullptr, rows}, c.m[1] = c.m[0];
    need(c);
    wg::gemm(c, act, R, ws, nullptr);
    const uint16_t most = __half_as_ushort(__float2half_rn(wg::kFp16Most));
    int past = 0;
    for (uint16_t v : down((const uint16_t*) d_h16, (size_t) R * rows)) past += v != most;
    std::printf("SwiGLU rows past the bound are held at it: %s\n", past ? "NO  FAIL" : "yes");
    if (past) ++fails;
    cudaFree(d_h16);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(act);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("no GPU\n");
        return 77;
    }
    single(4352, 6656), single(6656, 2048), single(6656, 9984), single(6656, 19968);   // Muse Glimmer's, whole and in halves
    swiglu(9984, 6656), swiglu(19968, 6656);
    largest();
    if (cudaGetLastError() != cudaSuccess) ++fails;
    std::printf(fails ? "%d FAILED\n" : "ok\n", fails);
    return fails ? 1 : 0;
}
