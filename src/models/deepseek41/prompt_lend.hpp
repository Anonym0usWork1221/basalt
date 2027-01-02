// src/models/deepseek41/prompt_lend.hpp - lab: LAB_LEND=1 (with LAB_TENSOR): who computes those experts of a prompt's layer that no card holds.
#pragma once

#include "models/deepseek41/tensor_rows.hpp"

#include <atomic>
#include <cstdint>
#include <vector>

namespace basalt::models::deepseek41 {

/// Every expert belongs to the store of one card, and most of those a prompt needs lie in RAM or on the drive. When each card computes its own ones, the card behind the slow link (here PCIe 4.0 x4, a fifth of the other's) makes both
/// wait. So the second card keeps what its link carries in the time, the processor takes some experts of both stores, its rows and results going over the first card's link alone, and the first card computes the rest of the second one's.
/// The two threads come to every layer together. The second one plans, because what is given away is its store's.
class PromptLend {
public:
    struct Cand {
        int expert = -1, rows = 0;
        const uint8_t* ram = nullptr;   ///< null: it has to come from the drive
    };
    struct Lent {
        int expert = -1;
        const uint8_t* ram = nullptr;   ///< null: the first card's thread reads it from the file
        uint8_t* keep = nullptr;        ///< the place in the second card's RAM store that takes it then
    };
    /// ms: an expert over each link, a row of n_embd floats over the first one, an expert from the drive; a pool's start, its time for an expert and for a row
    struct Costs {
        double link[2] = {0.26, 1.1}, row = 0.00075, drive = 1.5, cpu_begin = 1.5, cpu_expert = 0.2, cpu_row = 0.02;
    };
    /// One layer's: each part is written by one thread before the sign that hands it over.
    struct Page {
        std::vector<Cand> lacks;      ///< first card (kAsked)
        const float* rows = nullptr;  ///< first card: where the layer's rows will be in RAM, null: no processor in this layer
        std::vector<int> cpu[2];      ///< second card (kTold): what the processor computes of each store
        std::vector<Lent> lent;       ///< second card
        const float* out = nullptr;   ///< second card: where its pool leaves its rows
        bool sum = false;             ///< second card: they are summed by token
    };
    /// kAsked: lacks is there. kTold: the plan. kRows: the rows are in RAM. kPacked: the second pool has read them. kCounted: the second pool's results are there.
    enum Sign { kAsked, kTold, kRows, kPacked, kCounted, kSigns };

    Page page;
    /// Before a job of both cards, when no thread is inside.
    void begin() {
        for (Flag& f : sign_) f.at.store(0, std::memory_order_relaxed);
        for (Table& t : table_) t.chunk.store(0, std::memory_order_relaxed);
        turn_[0] = turn_[1] = chunk_[0] = chunk_[1] = 0;
    }
    /// LAB_ROWS_ONCE=1: the first card's thread reads a chunk's rows of the word table, and both cards take them from where it put them. Each thread says when it begins a chunk; `k`: the table's layer.
    static bool rows_once();
    static constexpr int kTables = 4;
    void next_chunk(int rank) { ++chunk_[rank]; }
    void table_is(int k, const uint8_t* at) {
        table_[k].at = at;
        table_[k].chunk.store(chunk_[0], std::memory_order_release);
    }
    bool table_there(int k) const { return table_[k].chunk.load(std::memory_order_acquire) >= chunk_[1]; }
    /// Null when the other card has given up.
    const uint8_t* table_wait(int k, const TensorRows& rows) const;
    /// This thread comes to the next layer that is shared out.
    uint64_t next(int rank) { return ++turn_[rank]; }
    void say(Sign s, uint64_t turn) { sign_[s].at.store(turn, std::memory_order_release); }
    /// False when the other card has given up.
    bool wait(Sign s, uint64_t turn, const TensorRows& rows) const;
    /// The plan: page.cpu and page.lent from page.lacks and the second card's `own`. `behind`: experts that its link still carries; `pools`: whether the processor takes part.
    void share_out(int tokens, const std::vector<Cand>& own, int behind, bool pools, const Costs& c);

private:
    struct alignas(64) Flag {
        std::atomic<uint64_t> at{0};
    };
    struct Table {
        std::atomic<uint64_t> chunk{0};
        const uint8_t* at = nullptr;
    };
    Flag sign_[kSigns];
    Table table_[kTables];
    uint64_t turn_[2] = {0, 0}, chunk_[2] = {0, 0};
};

}  // namespace basalt::models::deepseek41
