// src/models/deepseek41/foresee.hpp - lab: LAB_FORESEE=file: a learned map from what the experts of an early layer read to "expert e of a later layer carries a fifth of the
// token or more". It is asked once a window, on the card that runs the early layer; what it names and nobody holds is read from the drive while the layers in between run.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class Foresee {
public:
    static constexpr int kMost = 2048;   ///< names a window
    static constexpr int kReads = 8;     ///< reads that the names of one answer begin at most
    struct Name {
        int32_t id;      ///< layer * n_expert + expert
        float score;
    };

    /// A map that is asked before a step begins, while the drafter runs: it reads the next token's row of the token table and what some layers read for the token before.
    static bool before_step(const std::string& path);
    /// ... what it reads: 0, 1, 2: the row of the next token, of the one before it, ...; 1000 + K: what layer K's experts read for the last token.
    const std::vector<int32_t>& reads() const { return reads_; }
    float* input(int i) { return in_ + (size_t) i * (n_embd_ / (int) reads_.size()); }   ///< page-locked, to be filled before ask_before()
    void ask_before(void* stream);

    static const char* paths();   ///< LAB_FORESEE: one file, or several with a colon between them; null: off
    /// The layer whose experts' input the map in this file reads, or -1.
    static int layer_of(const std::string& path);
    /// Reads the file and puts the map on the current card. `mine` (layer, expert; lab: LAB_TENSOR): only the experts it says yes to are named.
    bool open(const std::string& path, int n_embd, int n_expert, int n_layers, std::string& err, const std::function<bool(int, int)>& mine = {});
    ~Foresee();

    int layer() const { return k_; }
    uint64_t bytes() const { return ((uint64_t) rank_ * (uint64_t) (n_embd_ + n_)) * (a8_ != nullptr ? 1 : 2); }
    /// Starts the map on the rows x [n_tokens][n_embd] (on the card) behind what `stream` holds, on a stream of its own: what comes next on `stream` waits only until the rows are copied.
    void ask(const float* x, int n_tokens, void* stream);
    /// The names of the last ask once they have landed, best first: how many, or -1 while they have not; each answer is given once.
    int take(const Name*& names);
    void forget() { asked_ = false; }

private:
    int k_ = -1, rank_ = 0, n_embd_ = 0, n_ = 0, from_ = 0;   ///< n_: the experts it names, all of the layers from `from_ / n_expert` on
    std::vector<int32_t> reads_;
    float *in_ = nullptr, *in_dev_ = nullptr;
    uint16_t *a_ = nullptr, *b_ = nullptr;   ///< fp16 [rank][n_embd], [n][rank]
    int8_t *a8_ = nullptr, *b8_ = nullptr;   ///< ... or 8 bits behind a scale a direction and an expert (LAB_TENSOR)
    float *as_ = nullptr, *bs_ = nullptr;
    float* x_ = nullptr;                     ///< [kRows][n_embd]: the rows of the last ask
    cudaStream_t st_ = nullptr;
    cudaEvent_t ev_ = nullptr;
    float *bias_ = nullptr, *shift_ = nullptr, *z_ = nullptr;   ///< [n], [rank] (null: a plain product), [rows][rank]
    int* count_ = nullptr;
    int32_t* ids_ = nullptr;   ///< the experts behind the columns, where they are not all of them
    struct Out {
        volatile uint32_t seq;
        int n;
        Name name[kMost];
    };
    Out* out_ = nullptr;   ///< mapped host memory
    uint32_t seq_ = 0;
    bool asked_ = false;
};

/// A look ahead's matrix in 8 bits: the router of a later layer for the rows an earlier one reads (DsModel::early_gate), or one fitted to what was recorded. It names what is read ahead, no more.
struct Names8 {
    Names8() = default;
    ~Names8();
    Names8(const Names8&) = delete;
    Names8& operator=(const Names8&) = delete;
    /// gate [n_expert][n_embd], add [n_expert] or null, on the current card.
    bool open(const float* gate, const float* add, int n_expert, int n_embd);
    /// LAB_NAMES=FILE[:FILE]: matrices fitted to recorded rows, for the next layer and for the one behind it: int32 {0x464d414e, layers ahead, matrices, n_expert, n_embd, 0}, then per layer int8 [n_expert][n_embd], fp32 scale and shift [n_expert].
    static const char* files();
    bool take(const int8_t* q, const float* sc, const float* add, int n_expert, int n_embd);
    void logits(const float* x, int T, float* out, void* stream) const;   ///< x [T][n_embd], out [T][n_expert]
    int8_t* w = nullptr;
    float *scale = nullptr, *shift = nullptr;
    int E = 0, n = 0;
};

/// The maps of a running model, once for all its chats (they take turns), and which window asked them last.
class SeeShared {
public:
    static bool wanted() { return Foresee::paths() != nullptr; }
    /// Opens every file of LAB_FORESEE on the card (`device_of(layer)`) that runs its layer.
    bool open(const std::function<int(int)>& device_of, int n_embd, int n_expert, int n_layers, std::string& err, const std::function<bool(int, int)>& mine = {});
    ~SeeShared();
    uint64_t bytes() const;

    std::vector<std::unique_ptr<Foresee>> maps;
    std::unique_ptr<Foresee> before;   ///< the one that is asked before the step, on the first card
    struct Rows {
        int layer;
        float* at;   ///< page-locked [kRows][n_embd]: what the layer's experts read in the last window
    };
    static constexpr int kRows = 8;
    std::vector<Rows> kept;
    const void* asked_by = nullptr;   ///< the session of the last window, that window's first position and its rows
    int64_t pos = -1;
    int rows = 0;
    std::mutex sent_mu;
    std::vector<Foresee::Name> sent;   ///< LAB_PAIR: names of the first card's map for the second card's layers, whose store is the other thread's

private:
    std::vector<int> device_;
};

}  // namespace basalt::models::deepseek41
