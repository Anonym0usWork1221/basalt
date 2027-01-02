// src/models/deepseek41/tensor_pair.cpp - lab: the two cards of LAB_TENSOR=1 (tensor_pair.hpp).
#include "models/deepseek41/tensor_pair.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <exception>

namespace basalt::models::deepseek41 {

namespace {
/// Waits until `a` is no longer (or, `equal`, is) `v`: looks for a while before it sleeps, as the next job comes within some milliseconds of a reply.
void until(const std::atomic<uint32_t>& a, uint32_t v, bool equal) {
    for (int spin = 0;; ++spin) {
        const uint32_t now = a.load(std::memory_order_acquire);
        if ((now == v) == equal) return;
        if (spin < 400000) platform::cpu_relax();
        else a.wait(now, std::memory_order_acquire);
    }
}
}  // namespace

bool tensor_wanted() {
    static const bool on = [] { const char* v = std::getenv("LAB_TENSOR"); return v != nullptr && v[0] == '1'; }();
    return on;
}

bool tensor_batches() {
    static const bool on = [] { const char* v = std::getenv("LAB_TENSOR_BATCH"); return v != nullptr && v[0] == '1'; }();
    return on && tensor_wanted();
}

bool TensorPair::open(int dev0, int dev1, int floats, std::string& err) {
    dev_[0] = dev0, dev_[1] = dev1;
    kernels::TpLink link = kernels::TpLink::Host;
    if (!kernels::tp_link_choose(dev0, dev1, "", link, err)) return false;
    if (!kernels::tp_sync_alloc(sync_, dev0, dev1, (floats + 3) & ~3, 0, link, err)) return false;
    open_ = true;
    if (cudaHostAlloc((void**) &pieces_, 2 * (tensor_link_bytes() + tensor_halves_bytes()), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        err = "no page-locked memory for the two cards' sums";
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice here(dev_[r]);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, pieces_, 0) != cudaSuccess || cudaMalloc((void**) &link_[r].count, (kTensorSumRows + kHalvesPlaces + kScanPlaces) * 4) != cudaSuccess) {
            err = "no device memory for the two cards' sums";
            return false;
        }
        uint8_t* const both = static_cast<uint8_t*>(d);
        link_[r].to = reinterpret_cast<uint4*>(both + (size_t) r * tensor_link_bytes());
        link_[r].from = reinterpret_cast<const uint4*>(both + (size_t) (1 - r) * tensor_link_bytes());
        link_[r].give = reinterpret_cast<float4*>(both + 2 * tensor_link_bytes() + (size_t) r * tensor_halves_bytes());
        link_[r].take = reinterpret_cast<const float4*>(both + 2 * tensor_link_bytes() + (size_t) (1 - r) * tensor_halves_bytes());
        link_[r].abort = sync_[r].d_abort, link_[r].timeout = sync_[r].d_timeout, link_[r].rank = r;
    }
    if (!clear_links(err) || !rows_.open(dev_, err)) return false;
    thread_ = std::thread([this] { loop(); });
    basalt::log::info("basalt deepseek41", "lab tensor: cards %d and %d compute every layer together, their sums cross %s", dev0, dev1,
                      link == kernels::TpLink::P2P ? "from card to card" : "through page-locked memory");
    return true;
}

bool TensorPair::open_scan(int rows, std::string& err) {
    if (cudaHostAlloc((void**) &scan_, tensor_scan_bytes(rows), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        err = "no page-locked memory for the divided output table";
        return false;
    }
    std::memset(scan_, 0, tensor_scan_bytes(rows));
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice here(dev_[r]);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, scan_, 0) != cudaSuccess) {
            err = "the divided output table: no device address";
            return false;
        }
        link_[r].scan = static_cast<uint8_t*>(d), link_[r].scan_rows = rows;
        tensor_scan_load();
    }
    return true;
}

TensorPair::~TensorPair() {
    if (thread_.joinable()) {
        quit_ = true;
        given_.fetch_add(1, std::memory_order_release);
        given_.notify_all();
        thread_.join();
    }
    for (TensorLink& l : link_)
        if (l.count) cudaFree(l.count);
    if (pieces_) cudaFreeHost(pieces_);
    if (scan_) cudaFreeHost(scan_);
    if (open_) kernels::tp_sync_free(sync_);
}

bool TensorPair::clear_links(std::string& err) {
    std::memset(pieces_, 0, 2 * (tensor_link_bytes() + tensor_halves_bytes()));
    if (scan_) std::memset(scan_, 0, tensor_scan_bytes(link_[0].scan_rows));
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice here(dev_[r]);
        if (cudaMemset(link_[r].count, 0, (kTensorSumRows + kHalvesPlaces + kScanPlaces) * 4) != cudaSuccess) {
            err = "the two cards' sums cannot start anew";
            return false;
        }
    }
    return true;
}

bool TensorPair::recover(std::string& err) {
    if (!failed()) return true;
    return kernels::tp_sync_recover(sync_, 20000, err) && clear_links(err);
}

void TensorPair::loop() {
    cudaSetDevice(dev_[1]);
    for (uint32_t seen = 0;; ++seen) {
        until(given_, seen, /*equal=*/false);
        if (quit_) return;
        bool ok = false;
        try {
            ok = job_();
        } catch (const std::exception& e) {
            basalt::log::error("basalt deepseek41", "lab tensor: the second card: %s", e.what());
        }
        if (!ok) abort();
        ok_ = ok;
        done_.store(seen + 1, std::memory_order_release);
        done_.notify_all();
    }
}

void TensorPair::begin(std::function<bool()> job) {
    (void) wait();
    job_ = std::move(job);
    given_.fetch_add(1, std::memory_order_release);
    given_.notify_all();
}

bool TensorPair::wait() {
    until(done_, given_.load(std::memory_order_relaxed), /*equal=*/true);
    return ok_;
}

}  // namespace basalt::models::deepseek41
