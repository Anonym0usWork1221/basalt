// src/models/deepseek41/tensor_rows.hpp - lab: LAB_TENSOR: the sums of two cards' partial rows, for prompts: hundreds to thousands of rows at once.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::deepseek41 {

/// The rows cross in pieces of up to kRows: packed on the card (8 values: 10-bit codes and a BF16 scale, 12 bytes), copied to page-locked memory, from there to the other card, and added there.
/// Both cards add the same two unpacked values, card 0's first, so they hold the same bits. Each end belongs to one thread; the copies run on streams of their own, beside what the layers compute.
class TensorRows {
public:
    static constexpr int kRows = 256, kWidth = 5120, kSlots = 4;
    static constexpr size_t kGroupBytes = 12;   ///< of 8 values
    static constexpr size_t kBytes = (size_t) kRows * (kWidth / 8) * kGroupBytes;
    TensorRows() = default;
    ~TensorRows();
    TensorRows(const TensorRows&) = delete;
    TensorRows& operator=(const TensorRows&) = delete;
    bool open(const int dev[2], std::string& err);
    /// Both ends start anew: before a job of both cards, when no thread is inside.
    void begin();
    /// The partial rows [n][kWidth] of `rank`'s card go to the other one; behind finish() they are the sum for whatever is queued on `stream`. Both ends make the same calls in the same order.
    bool push(int rank, float* rows, int n, cudaStream_t stream);
    bool finish(int rank, cudaStream_t stream);
    /// The smaller of both ends' values, for decisions that must come out the same; 0 when the other end has given up.
    uint64_t least(int rank, uint64_t v);
    bool both(int rank, bool yes) { return least(rank, yes ? 1 : 0) != 0; }
    /// This end failed: the other one does not wait for it.
    void give_up() { broken_.store(true, std::memory_order_release); }
    bool broken() const { return broken_.load(std::memory_order_acquire); }

private:
    struct Slot {
        uint32_t *send = nullptr, *recv = nullptr;   ///< device
        cudaEvent_t packed = nullptr, sent = nullptr, got = nullptr, added = nullptr;
        float* rows = nullptr;
        int n = 0;
    };
    struct End {
        int dev = 0;
        cudaStream_t out = nullptr, in = nullptr;
        std::array<Slot, kSlots> slot;
        uint8_t* host = nullptr;   ///< page-locked [kSlots][kBytes]: what this end writes and the other one reads
        uint64_t pushed = 0, taken = 0;
        std::atomic<uint64_t> n_sent{0}, n_got{0}, turn{0};
        uint64_t said[2] = {0, 0};
    };
    bool take(int rank, cudaStream_t stream);
    bool until(const std::atomic<uint64_t>& a, uint64_t least) const;
    End end_[2];
    std::atomic<bool> broken_{false};
};

/// rows [n][width] -> packed; and the sum of two packed ones, `first` card 0's.
void tensor_pack(const float* rows, uint32_t* out, int n, int width, void* stream);
void tensor_add(const uint32_t* first, const uint32_t* second, float* rows, int n, int width, void* stream);

}  // namespace basalt::models::deepseek41
