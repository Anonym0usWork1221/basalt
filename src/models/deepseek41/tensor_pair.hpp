// src/models/deepseek41/tensor_pair.hpp - lab: LAB_TENSOR=1 (two cards, gpu-mode split): two one-card engines in step. Each
// card runs all layers: its half of the attention's heads, its part of the shared expert's width and the routed experts
// that are its own. The two partial sums of a layer cross through page-locked memory (kernels::tp_allreduce_f32); what
// else a layer does (the hyper-connections, the query's latent, the router, the caches) both do, on the same bits.
#pragma once

#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "models/deepseek41/prompt_lend.hpp"
#include "models/deepseek41/tensor_rows.hpp"
#include "models/deepseek41/tensor_sum.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>

namespace basalt::models::deepseek41 {

/// What one card computes of every layer.
struct TensorPart {
    static constexpr int kBlock = 256;   ///< values of a K-quant block: a row can only be cut between two of them
    int rank = 0, of = 1;
    bool on() const { return of > 1; }
    int heads() const { return kAttnHeads / of; }
    int head0() const { return rank * heads(); }
    int groups() const { return kAttnGroups / of; }
    int group0() const { return rank * groups(); }
    /// [from, from + n) of a width `all` (a multiple of kBlock): the first card takes the odd block.
    int from(int all) const { return rank == 0 ? 0 : first(all); }
    int width(int all) const { return of == 1 ? all : rank == 0 ? first(all) : all - first(all); }
    /// Every routed expert belongs to one card for good, so each card's store knows its own ones alone.
    static int owner(int layer, int expert) { return (layer + expert) & 1; }
    bool owns(int layer, int expert) const { return of == 1 || owner(layer, expert) == rank; }

private:
    static int first(int all) { return (all / kBlock + 1) / 2 * kBlock; }
};

/// lab: LAB_TENSOR=1
bool tensor_wanted();
/// lab: LAB_TENSOR_BATCH=1: the windows of several chats go through both cards as one (session_tensor.cpp), of at most kPairRows rows; else the chats take turns.
bool tensor_batches();
constexpr int kPairRows = 16;
/// lab: the drafter's stages are divided as well (LAB_TENSOR_DRAFT=0: the first card drafts alone).

/// The exchange of the two cards and the thread that drives the second one.
class TensorPair {
public:
    TensorPair() = default;
    ~TensorPair();
    TensorPair(const TensorPair&) = delete;
    TensorPair& operator=(const TensorPair&) = delete;
    /// `floats`: the most values of one sum.
    bool open(int dev0, int dev1, int floats, std::string& err);
    /// lab: LAB_TENSOR_HEAD: room for what the second card finds in its half of the output table, `rows` tokens.
    bool open_scan(int rows, std::string& err);
    const kernels::TpSync& sync(int rank) const { return sync_[rank]; }
    /// A decode window's sums (tensor_sum.hpp).
    const TensorLink& link(int rank) const { return link_[rank]; }
    /// A prompt's sums (tensor_rows.hpp).
    TensorRows& rows() { return rows_; }
    /// Who computes those experts of a prompt's layer that no card holds (prompt_lend.hpp).
    PromptLend& lend() { return lend_; }
    int device(int rank) const { return dev_[rank]; }
    /// The second card's part of the work, on its own thread with that card current: one job at a time. `job` says whether it went well.
    void begin(std::function<bool()> job);
    /// Whether the job went well. A card whose job failed never answers the other's sums, so `begin`'s thread raises the abort word then.
    bool wait();
    bool run(std::function<bool()> job) { begin(std::move(job)); return wait(); }
    std::shared_ptr<kernels::cpu::ExpertPool> pool;   ///< the first model's workers, for the second one to find
    bool busy() const { return given_.load(std::memory_order_relaxed) != done_.load(std::memory_order_acquire); }
    /// No kernel of either card waits for the other one any longer.
    void abort() { rows_.give_up(); kernels::tp_sync_abort(sync_[0]); }
    bool failed() const { return kernels::tp_sync_timed_out(sync_[0]); }
    /// After a failed window (no job may be running): both cards finish, and the counters start again.
    bool recover(std::string& err);

private:
    void loop();
    bool clear_links(std::string& err);
    int dev_[2] = {0, 0};
    kernels::TpSync sync_[2];
    TensorLink link_[2];
    TensorRows rows_;
    PromptLend lend_;
    uint8_t* pieces_ = nullptr;   ///< page-locked: what card 0 writes, then what card 1 writes
    uint8_t* scan_ = nullptr;     ///< page-locked: tensor_scan_bytes
    bool open_ = false, quit_ = false, ok_ = true;
    std::function<bool()> job_;
    std::atomic<uint32_t> given_{0}, done_{0};
    std::thread thread_;
};

}  // namespace basalt::models::deepseek41
