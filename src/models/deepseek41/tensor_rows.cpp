// src/models/deepseek41/tensor_rows.cpp - lab: LAB_TENSOR: the exchange of a prompt's partial rows (tensor_rows.hpp).
#include "models/deepseek41/tensor_rows.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::deepseek41 {

bool TensorRows::open(const int dev[2], std::string& err) {
    for (int r = 0; r < 2; ++r) {
        End& e = end_[r];
        e.dev = dev[r];
        const core::OnDevice here(e.dev);
        bool ok = cudaStreamCreateWithFlags(&e.out, cudaStreamNonBlocking) == cudaSuccess && cudaStreamCreateWithFlags(&e.in, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaHostAlloc((void**) &e.host, kSlots * kBytes, cudaHostAllocPortable) == cudaSuccess;
        for (Slot& s : e.slot) {
            ok = ok && cudaMalloc((void**) &s.send, kBytes) == cudaSuccess && cudaMalloc((void**) &s.recv, kBytes) == cudaSuccess;
            for (cudaEvent_t* ev : {&s.packed, &s.sent, &s.got, &s.added}) ok = ok && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
            err = "no memory for the exchange of a prompt's rows";
            return false;
        }
    }
    return true;
}

TensorRows::~TensorRows() {
    for (End& e : end_) {
        if (e.out == nullptr) continue;
        const core::OnDevice here(e.dev);
        cudaStreamSynchronize(e.out);
        if (e.in) cudaStreamSynchronize(e.in);
        for (Slot& s : e.slot) {
            if (s.send) cudaFree(s.send);
            if (s.recv) cudaFree(s.recv);
            for (cudaEvent_t ev : {s.packed, s.sent, s.got, s.added})
                if (ev) cudaEventDestroy(ev);
        }
        cudaStreamDestroy(e.out);
        if (e.in) cudaStreamDestroy(e.in);
        if (e.host) cudaFreeHost(e.host);
    }
}

void TensorRows::begin() {
    for (End& e : end_) {
        if (broken()) {   // what the last job had queued is through before the slots are used again
            const core::OnDevice here(e.dev);
            cudaStreamSynchronize(e.out);
            cudaStreamSynchronize(e.in);
        }
    }
    for (End& e : end_) {
        e.pushed = e.taken = 0;
        e.n_sent = 0, e.n_got = 0, e.turn = 0;
    }
    broken_ = false;
}

bool TensorRows::until(const std::atomic<uint64_t>& a, uint64_t least) const {
    while (a.load(std::memory_order_acquire) < least) {
        if (broken()) return false;
        platform::cpu_relax();
    }
    return true;
}

uint64_t TensorRows::least(int rank, uint64_t v) {
    End &me = end_[rank], &other = end_[1 - rank];
    const uint64_t n = me.turn.load(std::memory_order_relaxed) + 1;
    me.said[n & 1] = v;
    me.turn.store(n, std::memory_order_release);
    return until(other.turn, n) ? std::min(v, other.said[n & 1]) : 0;
}

bool TensorRows::push(int rank, float* rows, int n, cudaStream_t stream) {
    End &me = end_[rank], &other = end_[1 - rank];
    for (int r0 = 0; r0 < n; r0 += kRows) {
        if (me.pushed - me.taken == kSlots && !take(rank, stream)) return false;
        const uint64_t s = me.pushed;
        const size_t k = (size_t) (s % kSlots);
        Slot& b = me.slot[k];
        b.rows = rows + (size_t) r0 * kWidth, b.n = std::min(kRows, n - r0);
        if (s >= kSlots && cudaStreamWaitEvent(stream, b.sent, 0) != cudaSuccess) return false;   // the slot's last rows are still on their way out of `send` where this card's link is the slower one
        tensor_pack(b.rows, b.send, b.n, kWidth, stream);
        bool ok = cudaEventRecord(b.packed, stream) == cudaSuccess && cudaStreamWaitEvent(me.out, b.packed, 0) == cudaSuccess;
        if (s >= kSlots) ok = ok && until(other.n_got, s - kSlots + 1) && cudaStreamWaitEvent(me.out, other.slot[k].got, 0) == cudaSuccess;   // the page-locked place has been read
        ok = ok && cudaMemcpyAsync(me.host + k * kBytes, b.send, (size_t) b.n * (kWidth / 8) * kGroupBytes, cudaMemcpyDeviceToHost, me.out) == cudaSuccess && cudaEventRecord(b.sent, me.out) == cudaSuccess;
        if (!ok) return false;
        me.pushed = s + 1;
        me.n_sent.store(s + 1, std::memory_order_release);
    }
    return true;
}

bool TensorRows::take(int rank, cudaStream_t stream) {
    End &me = end_[rank], &other = end_[1 - rank];
    const uint64_t s = me.taken;
    const size_t k = (size_t) (s % kSlots);
    Slot& b = me.slot[k];
    if (!until(other.n_sent, s + 1)) return false;
    bool ok = cudaStreamWaitEvent(me.in, other.slot[k].sent, 0) == cudaSuccess;
    if (s >= kSlots) ok = ok && cudaStreamWaitEvent(me.in, b.added, 0) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(b.recv, other.host + k * kBytes, (size_t) b.n * (kWidth / 8) * kGroupBytes, cudaMemcpyHostToDevice, me.in) == cudaSuccess && cudaEventRecord(b.got, me.in) == cudaSuccess;
    if (!ok) return false;
    me.n_got.store(s + 1, std::memory_order_release);
    if (cudaStreamWaitEvent(stream, b.got, 0) != cudaSuccess) return false;
    tensor_add(rank == 0 ? b.send : b.recv, rank == 0 ? b.recv : b.send, b.rows, b.n, kWidth, stream);
    if (cudaEventRecord(b.added, stream) != cudaSuccess) return false;
    me.taken = s + 1;
    return true;
}

bool TensorRows::finish(int rank, cudaStream_t stream) {
    while (end_[rank].taken < end_[rank].pushed)
        if (!take(rank, stream)) return false;
    return true;
}

}  // namespace basalt::models::deepseek41
