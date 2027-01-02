// src/models/deepseek41/foresee.cu - see foresee.hpp.
#include "models/deepseek41/foresee.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/one_room.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kRows = 8;        // the most rows of a window
constexpr int kMaxRank = 4096;

// z[t][r] = x[t] . a[r], or where there is a shift max(0, x[t] . a[r] + shift[r]): a block a direction, 256 threads
__global__ void k_see_down(const float* __restrict__ x, const uint16_t* __restrict__ a, const float* __restrict__ shift, int n, int T, int rank, float* __restrict__ z) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const __half* const w = (const __half*) a + (size_t) r * n;
    float s[kRows] = {};
    for (int i = tid; i < n; i += 256) {
        const float f = __half2float(w[i]);
        for (int t = 0; t < T; ++t) s[t] += f * x[(size_t) t * n + i];
    }
    __shared__ float sh[kRows][256];
    for (int t = 0; t < T; ++t) sh[t][tid] = s[t];
    for (int h = 128; h > 0; h >>= 1) {
        __syncthreads();
        if (tid < h)
            for (int t = 0; t < T; ++t) sh[t][tid] += sh[t][tid + h];
    }
    __syncthreads();
    if (tid < T) z[(size_t) tid * rank + r] = shift != nullptr ? fmaxf(sh[tid][0] + shift[r], 0.f) : sh[tid][0];
}

// an expert a block of 256 threads: z[t] . b[e] + bias[e], its best among the rows; those from `least` on are named
__global__ void k_see_up(const float* __restrict__ z, const uint16_t* __restrict__ b, const float* __restrict__ bias, int from, int T, int rank, float least, int* count, Foresee::Name* names, const int32_t* __restrict__ ids) {
    const int e = blockIdx.x, tid = threadIdx.x;
    const __half* const w = (const __half*) b + (size_t) e * rank;
    float s[kRows] = {};
    for (int r = tid; r < rank; r += 256) {
        const float f = __half2float(w[r]);
        for (int t = 0; t < T; ++t) s[t] += f * z[t * rank + r];
    }
    __shared__ float sh[kRows][256];
    for (int t = 0; t < T; ++t) sh[t][tid] = s[t];
    for (int h = 128; h > 0; h >>= 1) {
        __syncthreads();
        if (tid < h)
            for (int t = 0; t < T; ++t) sh[t][tid] += sh[t][tid + h];
    }
    __syncthreads();
    if (tid != 0) return;
    float m = sh[0][0];
    for (int t = 1; t < T; ++t) m = fmaxf(m, sh[t][0]);
    m += bias[e];
    if (!(m >= least)) return;
    const int at = atomicAdd(count, 1);
    if (at < Foresee::kMost) names[at] = {ids != nullptr ? ids[e] : from + e, m};
}

// The same two with the matrices in 8 bits, a scale a direction and an expert: what is named only decides what is read ahead, and half the bytes stand in the layer's way.
// A block's 256 threads hold their part of every row in registers and go through four of the matrix's rows: 1.97 MB in 6 us (a warp a product: 74, and the names came too late).
constexpr int kTogether = 4;   ///< matrix rows a block
struct Sums {
    float v[kTogether][4][8];   ///< [matrix row][row][warp]
};

template <int R, int V>   // n = 1024 V
__device__ __forceinline__ void dots8(const float* __restrict__ x, const int8_t* __restrict__ w, int first, int all, Sums& sh) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int n = 1024 * V;
    float4 v[R][V];
#pragma unroll
    for (int t = 0; t < R; ++t)
#pragma unroll
        for (int k = 0; k < V; ++k) v[t][k] = ((const float4*) x)[(size_t) t * (n / 4) + k * 256 + tid];
#pragma unroll 1
    for (int p = 0; p < kTogether && first + p < all; ++p) {
        const int32_t* const q = (const int32_t*) (w + (size_t) (first + p) * n);
        float s[R] = {};
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const int b = q[k * 256 + tid];
            const float f0 = (float) (int8_t) b, f1 = (float) (int8_t) (b >> 8), f2 = (float) (int8_t) (b >> 16), f3 = (float) (b >> 24);
#pragma unroll
            for (int t = 0; t < R; ++t) s[t] += f0 * v[t][k].x + f1 * v[t][k].y + f2 * v[t][k].z + f3 * v[t][k].w;
        }
#pragma unroll
        for (int t = 0; t < R; ++t) {
#pragma unroll
            for (int h = 16; h > 0; h >>= 1) s[t] += __shfl_xor_sync(0xffffffffu, s[t], h);
            if (lane == 0) sh.v[p][t][warp] = s[t];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float all_warps(const float (&v)[8]) { return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7])); }

template <int R, int V>
__global__ void k_see_down8(const float* __restrict__ x, const int8_t* __restrict__ a, const float* __restrict__ scale, const float* __restrict__ shift, int rank, float* __restrict__ z) {
    __shared__ Sums sh;
    const int first = blockIdx.x * kTogether, tid = threadIdx.x, p = tid / R, t = tid % R, r = first + p;
    dots8<R, V>(x, a, first, rank, sh);
    if (p >= kTogether || r >= rank) return;
    const float s = all_warps(sh.v[p][t]) * scale[r];
    z[(size_t) t * rank + r] = shift != nullptr ? fmaxf(s + shift[r], 0.f) : s;
}

template <int R, int V>
__global__ void k_see_up8(const float* __restrict__ z, const int8_t* __restrict__ b, const float* __restrict__ scale, const float* __restrict__ bias, int from, int E, float least, int* count, Foresee::Name* names, const int32_t* __restrict__ ids) {
    __shared__ Sums sh;
    const int first = blockIdx.x * kTogether, tid = threadIdx.x, e = first + tid;
    dots8<R, V>(z, b, first, E, sh);
    if (tid >= kTogether || e >= E) return;
    float m = all_warps(sh.v[tid][0]);
    for (int t = 1; t < R; ++t) m = fmaxf(m, all_warps(sh.v[tid][t]));
    m = m * scale[e] + bias[e];
    if (!(m >= least)) return;
    const int at = atomicAdd(count, 1);
    if (at < Foresee::kMost) names[at] = {ids != nullptr ? ids[e] : from + e, m};
}

// logits[t][e] = x[t] . w[e] * scale[e] + shift[e]
template <int R, int V>
__global__ void k_names8(const float* __restrict__ x, const int8_t* __restrict__ w, const float* __restrict__ scale, const float* __restrict__ shift, int E, float* __restrict__ logits) {
    __shared__ Sums sh;
    const int first = blockIdx.x * kTogether, tid = threadIdx.x, p = tid / R, t = tid % R, e = first + p;
    dots8<R, V>(x, w, first, E, sh);
    if (p < kTogether && e < E) logits[(size_t) t * E + e] = all_warps(sh.v[p][t]) * scale[e] + shift[e];
}

/// f.operator()<rows, n / 1024>() for 1 to 4 rows.
template <class F>
bool by_shape(int rows, int n, const F& f) {
    const auto wide = [&]<int R>() {
        switch (n) {
            case 1024: f.template operator()<R, 1>(); return true;
            case 2048: f.template operator()<R, 2>(); return true;
            case 5120: f.template operator()<R, 5>(); return true;
            default: return false;
        }
    };
    switch (rows) {
        case 1: return wide.template operator()<1>();
        case 2: return wide.template operator()<2>();
        case 3: return wide.template operator()<3>();
        case 4: return wide.template operator()<4>();
        default: return false;
    }
}

// the rows the map reads, out of the layer's way: its next head writes over them
__global__ void k_see_rows(const float* __restrict__ x, float* __restrict__ y, int n) {
    for (int i = blockIdx.x * 1024 + threadIdx.x; i < n; i += gridDim.x * 1024) y[i] = x[i];
}

__global__ void k_see_end(int* count, int* n, volatile uint32_t* seq, uint32_t value) {
    *n = min(*count, Foresee::kMost);
    *count = 0;
    __threadfence_system();
    *seq = value;
    __threadfence_system();
}

uint16_t half_bits(float f) {
    const __half h = __float2half(f);
    uint16_t v;
    std::memcpy(&v, &h, 2);
    return v;
}

float least_score() {
    static const float v = [] { const char* p = std::getenv("LAB_FORESEE_FROM"); return p != nullptr ? (float) std::atof(p) : 0.15f; }();
    return v;
}

// Rows of 32-bit numbers as 8 bits behind a scale each.
void to_bytes(const float* w, size_t rows, size_t n, std::vector<int8_t>& q, std::vector<float>& scale) {
    q.resize(rows * n), scale.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        float m = 1e-12f;
        for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(w[r * n + i]));
        scale[r] = m / 127.f;
        for (size_t i = 0; i < n; ++i) q[r * n + i] = (int8_t) std::lround(w[r * n + i] / scale[r]);
    }
}

}  // namespace

Names8::~Names8() {
    for (void* p : {(void*) w, (void*) scale, (void*) shift}) core::one_room::give(p);
}

const char* Names8::files() {
    static const char* const p = std::getenv("LAB_NAMES");
    return p != nullptr && *p != 0 ? p : nullptr;
}

bool Names8::take(const int8_t* q, const float* sc, const float* add, int n_expert, int n_embd) {
    E = n_expert, n = n_embd;
    const auto put = [](auto*& p, const void* from, size_t bytes) { return core::one_room::take((void**) &p, bytes) == cudaSuccess && cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess; };
    return put(w, q, (size_t) n_expert * n_embd) && put(scale, sc, (size_t) n_expert * 4) && put(shift, add, (size_t) n_expert * 4);
}

bool Names8::open(const float* gate, const float* add, int n_expert, int n_embd) {
    std::vector<int8_t> q;
    std::vector<float> sc;
    const std::vector<float> none((size_t) n_expert, 0.f);
    to_bytes(gate, (size_t) n_expert, (size_t) n_embd, q, sc);
    E = n_expert, n = n_embd;
    const auto put = [](auto*& p, const void* from, size_t bytes) { return core::one_room::take((void**) &p, bytes) == cudaSuccess && cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess; };
    return put(w, q.data(), q.size()) && put(scale, sc.data(), sc.size() * 4) && put(shift, add != nullptr ? add : none.data(), (size_t) n_expert * 4);
}

void Names8::logits(const float* x, int T, float* out, void* stream) const {
    for (int t = 0; t < T; t += 4)
        by_shape(std::min(4, T - t), n, [&]<int R, int V>() { k_names8<R, V><<<(E + kTogether - 1) / kTogether, 256, 0, (cudaStream_t) stream>>>(x + (size_t) t * n, w, scale, shift, E, out + (size_t) t * E); });
}

const char* Foresee::paths() {
    static const char* const p = std::getenv("LAB_FORESEE");
    return p != nullptr && *p != 0 ? p : nullptr;
}

// The file: int32 {kind, layer, hidden, n_embd, first layer named, layers named}, then fp32 A [n_embd][hidden], with kind 2 the shift [hidden], bias [names], B [hidden][names].
static bool head_of(std::FILE* f, int32_t (&head)[6]) { return f != nullptr && std::fread(head, 4, 6, f) == 6 && (head[0] == 0x4d415041 || head[0] == 0x4d415042); }

static constexpr int32_t kBefore = 0x4d415045;   // {kind, inputs, hidden, n_embd, 0, layers named}, int32 what each input is, then as kind 2 with A [inputs * n_embd][hidden]

bool Foresee::before_step(const std::string& path) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    int32_t kind = 0;
    const bool ok = f != nullptr && std::fread(&kind, 4, 1, f) == 1 && kind == kBefore;
    if (f != nullptr) std::fclose(f);
    return ok;
}

int Foresee::layer_of(const std::string& path) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    int32_t head[6] = {};
    const bool ok = head_of(f, head);
    if (f != nullptr) std::fclose(f);
    return ok ? head[1] : -1;
}

bool Foresee::open(const std::string& path, int n_embd, int n_expert, int n_layers, std::string& err, const std::function<bool(int, int)>& mine) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    int32_t head[6] = {};
    if (f != nullptr && std::fread(head, 4, 6, f) == 6 && head[0] == kBefore && head[1] >= 1 && head[1] <= 6 && head[3] == n_embd) {
        reads_.resize((size_t) head[1]);
        if (std::fread(reads_.data(), 4, reads_.size(), f) != reads_.size()) reads_.clear();
        for (const int32_t r : reads_)
            if (r < 0 || (r >= 8 && r < 1000) || r >= 1000 + n_layers) return std::fclose(f), err = "LAB_FORESEE: not a map for this model: " + path, false;
        n_embd *= head[1], head[1] = -1, head[3] = n_embd, head[0] = 0x4d415042;
    } else if (f != nullptr) std::rewind(f);
    if ((reads_.empty() && !head_of(f, head)) || head[3] != n_embd || head[4] <= head[1] || head[5] < 1 || head[4] + head[5] > n_layers || head[2] < 1 || head[2] > kMaxRank) {
        if (f != nullptr) std::fclose(f);
        err = "LAB_FORESEE: not a map for this model: " + path;
        return false;
    }
    k_ = head[1], rank_ = head[2], n_embd_ = n_embd, from_ = head[4] * n_expert, n_ = head[5] * n_expert;
    std::vector<float> a((size_t) n_embd * rank_), bias((size_t) n_), b((size_t) rank_ * n_), shift(head[0] == 0x4d415042 ? (size_t) rank_ : 0);
    const bool read = std::fread(a.data(), 4, a.size(), f) == a.size() && std::fread(shift.data(), 4, shift.size(), f) == shift.size() && std::fread(bias.data(), 4, bias.size(), f) == bias.size() && std::fread(b.data(), 4, b.size(), f) == b.size();
    std::fclose(f);
    std::vector<int32_t> ids;
    if (mine && read) {   // lab: LAB_TENSOR: the columns of this card's experts alone
        for (int i = 0; i < n_; ++i)
            if (mine((from_ + i) / n_expert, (from_ + i) % n_expert)) ids.push_back(from_ + i);
        std::vector<float> own((size_t) rank_ * ids.size()), few(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            few[i] = bias[(size_t) (ids[i] - from_)];
            for (int r = 0; r < rank_; ++r) own[(size_t) r * ids.size() + i] = b[(size_t) r * n_ + (size_t) (ids[i] - from_)];
        }
        b = std::move(own), bias = std::move(few), n_ = (int) ids.size();
    }
    if (mine && read && n_embd == 5120 && (rank_ == 1024 || rank_ == 2048)) {
        std::vector<float> ta(a.size()), tb(b.size()), sa, sb;
        for (int i = 0; i < n_embd; ++i)
            for (int r = 0; r < rank_; ++r) ta[(size_t) r * n_embd + i] = a[(size_t) i * rank_ + r];
        for (int r = 0; r < rank_; ++r)
            for (int i = 0; i < n_; ++i) tb[(size_t) i * rank_ + r] = b[(size_t) r * n_ + i];
        std::vector<int8_t> qa, qb;
        to_bytes(ta.data(), (size_t) rank_, (size_t) n_embd, qa, sa), to_bytes(tb.data(), (size_t) n_, (size_t) rank_, qb, sb);
        const auto to_card = [](auto*& p, const void* from, size_t bytes) { return core::one_room::take((void**) &p, bytes) == cudaSuccess && cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess; };
        if (!to_card(a8_, qa.data(), qa.size()) || !to_card(b8_, qb.data(), qb.size()) || !to_card(as_, sa.data(), sa.size() * 4) || !to_card(bs_, sb.data(), sb.size() * 4)) {
            err = "LAB_FORESEE: no room for the map";
            return false;
        }
        a.assign(1, 0.f), b.assign(1, 0.f);
    }
    std::vector<uint16_t> ha(a.size()), hb(b.size());
    if (a8_ == nullptr)
    for (int i = 0; i < n_embd; ++i)
        for (int r = 0; r < rank_; ++r) ha[(size_t) r * n_embd + i] = half_bits(a[(size_t) i * rank_ + r]);   // a direction's numbers beside each other
    for (int r = 0; r < rank_ && a8_ == nullptr; ++r)
        for (int i = 0; i < n_; ++i) hb[(size_t) i * rank_ + r] = half_bits(b[(size_t) r * n_ + i]);
    const auto put = [](auto*& p, const void* from, size_t bytes) { return core::one_room::take((void**) &p, bytes) == cudaSuccess && (from == nullptr || cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess); };
    const bool ok = read && (ids.empty() || put(ids_, ids.data(), ids.size() * 4)) && put(a_, ha.data(), ha.size() * 2) && put(b_, hb.data(), hb.size() * 2) && put(bias_, bias.data(), bias.size() * 4) && (shift.empty() || put(shift_, shift.data(), shift.size() * 4)) && put(z_, nullptr, (size_t) kRows * rank_ * 4) && put(x_, nullptr, (size_t) kRows * n_embd * 4) &&
                    cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking) == cudaSuccess && cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming) == cudaSuccess && put(count_, nullptr, 4) &&
                    cudaMemset(count_, 0, 4) == cudaSuccess && cudaHostAlloc((void**) &out_, sizeof(Out), cudaHostAllocMapped) == cudaSuccess;
    if (!ok) {
        err = "LAB_FORESEE: the map could not be read, or no room for it";
        return false;
    }
    out_->seq = 0;
    if (!reads_.empty() && (!put(in_dev_, nullptr, (size_t) n_embd_ * 4) || cudaHostAlloc((void**) &in_, (size_t) n_embd_ * 4, cudaHostAllocDefault) != cudaSuccess)) {
        err = "LAB_FORESEE: no room for the map";
        return false;
    }
    basalt::log::info("basalt deepseek41", "lab: a learned map names the heavy experts of layers %d to %d at layer %d (%d hidden, %.0f MiB)", head[4], head[4] + head[5] - 1, k_, rank_, (double) (ha.size() + hb.size()) * 2 / 1048576.0);
    return true;
}

Foresee::~Foresee() {
    for (void* p : {(void*) a8_, (void*) b8_, (void*) as_, (void*) bs_, (void*) a_, (void*) b_, (void*) bias_, (void*) shift_, (void*) z_, (void*) count_, (void*) in_dev_, (void*) ids_, (void*) x_}) core::one_room::give(p);
    if (ev_ != nullptr) cudaEventDestroy(ev_);
    if (st_ != nullptr) cudaStreamDestroy(st_);
    if (in_ != nullptr) cudaFreeHost(in_);
    if (out_ != nullptr) cudaFreeHost(out_);
}

void Foresee::ask(const float* x, int n_tokens, void* stream) {
    const int T = std::min(n_tokens, kRows);
    k_see_rows<<<8, 1024, 0, (cudaStream_t) stream>>>(x, x_, T * n_embd_);
    cudaEventRecord(ev_, (cudaStream_t) stream);
    cudaStreamWaitEvent(st_, ev_, 0);   // beside the layer's experts, which do not wait for the map
    if (a8_ != nullptr) {
        for (int t = 0; t < T; t += 4) {   // (a window has 4 rows at most; more of them, as many names again: take() sorts, the caller takes each once)
            const int R = std::min(4, T - t);
            const float* const x = x_ + (size_t) t * n_embd_;
            by_shape(R, n_embd_, [&]<int N, int V>() { k_see_down8<N, V><<<(rank_ + kTogether - 1) / kTogether, 256, 0, st_>>>(x, a8_, as_, shift_, rank_, z_); });
            by_shape(R, rank_, [&]<int N, int V>() { k_see_up8<N, V><<<(n_ + kTogether - 1) / kTogether, 256, 0, st_>>>(z_, b8_, bs_, bias_, from_, n_, least_score(), count_, out_->name, ids_); });
        }
    } else {
        k_see_down<<<rank_, 256, 0, st_>>>(x_, a_, shift_, n_embd_, T, rank_, z_);
        k_see_up<<<n_, 256, 0, st_>>>(z_, b_, bias_, from_, T, rank_, least_score(), count_, out_->name, ids_);
    }
    k_see_end<<<1, 1, 0, st_>>>(count_, &out_->n, &out_->seq, ++seq_);
    asked_ = true;
}

void Foresee::ask_before(void* stream) {
    if (cudaMemcpyAsync(in_dev_, in_, (size_t) n_embd_ * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream) == cudaSuccess) ask(in_dev_, 1, stream);
}

int Foresee::take(const Name*& names) {
    if (!asked_ || out_->seq != seq_) return -1;
    asked_ = false;
    const int n = out_->n;
    std::sort(out_->name, out_->name + n, [](const Name& a, const Name& b) { return a.score > b.score; });
    names = out_->name;
    return n;
}

bool SeeShared::open(const std::function<int(int)>& device_of, int n_embd, int n_expert, int n_layers, std::string& err, const std::function<bool(int, int)>& mine) {
    for (const char* p = Foresee::paths(); *p != 0;) {
        const char* const end = std::strchr(p, ':');
        const std::string file = end != nullptr ? std::string(p, end) : std::string(p);
        p = end != nullptr ? end + 1 : p + file.size();
        if (Foresee::before_step(file)) {
            core::OnDevice here(device_of(0));
            before = std::make_unique<Foresee>();
            if (!before->open(file, n_embd, n_expert, n_layers, err, mine)) return false;
            for (const int32_t r : before->reads())
                if (r >= 1000) {
                    kept.push_back({r - 1000, nullptr});
                    if (cudaHostAlloc((void**) &kept.back().at, (size_t) kRows * n_embd * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return err = "LAB_FORESEE: no page-locked memory", false;
                }
            continue;
        }
        const int k = Foresee::layer_of(file);
        if (k < 0 || k >= n_layers) {
            err = "LAB_FORESEE: cannot read " + file;
            return false;
        }
        device_.push_back(device_of(k));
        core::OnDevice here(device_.back());
        maps.push_back(std::make_unique<Foresee>());
        if (!maps.back()->open(file, n_embd, n_expert, n_layers, err, mine)) return false;
    }
    return true;
}

SeeShared::~SeeShared() {
    for (const Rows& r : kept)
        if (r.at != nullptr) cudaFreeHost(r.at);
    for (size_t i = 0; i < maps.size(); ++i) {
        core::OnDevice here(device_[i]);
        maps[i].reset();
    }
}

uint64_t SeeShared::bytes() const {
    uint64_t n = 0;
    for (const auto& m : maps) n += m->bytes();
    return n + (before ? before->bytes() : 0);
}

}  // namespace basalt::models::deepseek41
