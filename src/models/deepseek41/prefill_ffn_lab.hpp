// src/models/deepseek41/prefill_ffn_lab.hpp - lab: the switches that the files of a prompt's experts share.
#pragma once

#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {

// lab: see routed()
inline double prompt_skip() {
    static const double v = [] { const char* p = std::getenv("LAB_PROMPT_SKIP"); return p != nullptr ? std::atof(p) : 0.0; }();
    return v;
}
// lab: LAB_TILES=1: a launch's tiles as wide as costs least; 2: that, and IQ1_S experts through their own kernels (iq1s_tiles.hpp), with those the card holds beside the staged ones of a launch
inline int lab_tiles() {
    static const int n = [] { const char* v = std::getenv("LAB_TILES"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}
// the width of the tiles (moe_mmq.hpp, Product::opt_rows) that costs least for a launch's experts: a tile costs a fixed part, its weights unpacked, and a part for each column, filled or not
// (us measured on a 16 GB card; only their ratio counts)
inline int64_t best_tile(const std::vector<std::vector<int32_t>>& by, const int* used, int nb) {
    constexpr double kTile = 20.0, kColumn = 1.0;
    int64_t best = 0;
    double least = 0.0;
    for (int64_t w : {8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128}) {
        double all = 0.0;
        for (int q = 0; q < nb; ++q) all += (double) (((int64_t) by[(size_t) used[q]].size() + w - 1) / w) * (kTile + kColumn * (double) w);
        if (best == 0 || all < least) best = w, least = all;
    }
    return best;
}
// a switch "N" or "N:M": M is the second card's
inline int lab_of_card(const char* name, int rank, int otherwise) {
    const char* v = std::getenv(name);
    if (v == nullptr) return otherwise;
    if (const char* const c = std::strchr(v, ':'); rank == 1 && c != nullptr) v = c + 1;
    return std::atoi(v);
}
// lab: LAB_UP_LATE=1 (with LAB_TENSOR): what crosses early for the next layer begins when this layer's sum is through: the copy engine takes the copies as they come, and the sum stood behind up to 16 experts, 17 ms on a PCIe 4.0 x4 link
inline bool up_late() {
    static const bool on = [] { const char* v = std::getenv("LAB_UP_LATE"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// lab: LAB_UP_TURNS=F:P:L[,F:P:L] (behind the comma the second card's): from 512 tokens on F of a layer's early experts cross at once, P behind each piece of the attention and L behind the last one, while the router
// runs. The copy engine takes the copies as they come: eight experts in a row on the second card's slow link held the attention's incoming rows up by 3.5 ms in every layer of 860 tokens
struct UpTurns {
    int first = 0, piece = 0, last = 0;
    bool on(int T) const { return first > 0 && T >= 512; }
    int all(int T, int rows) const { return first + piece * ((T + rows - 1) / rows - 1) + last; }
};
inline const UpTurns& up_turns(int rank) {
    static const std::array<UpTurns, 2> t = [] {
        std::array<UpTurns, 2> u;
        const char* v = std::getenv("LAB_UP_TURNS");
        for (int r = 0; r < 2 && v != nullptr; ++r) {
            if (std::sscanf(v, "%d:%d:%d", &u[(size_t) r].first, &u[(size_t) r].piece, &u[(size_t) r].last) != 3) u[(size_t) r] = {};
            const char* const c = std::strchr(v, ',');
            if (r == 0 && c == nullptr) u[1] = u[0];
            v = c != nullptr ? c + 1 : nullptr;
        }
        return u;
    }();
    return t[(size_t) (rank & 1)];
}
inline int early_up_most() {
    static const int n = [] { const char* v = std::getenv("LAB_EARLY_UP"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}
inline int next_most() {
    static const int n = [] { const char* v = std::getenv("LAB_NEXT"); return v != nullptr ? std::atoi(v) : -1; }();
    return n;
}
// LAB_PROMPT_VOTES=N: while the cards work on a layer the drive reads the N experts of the next one, at most, that this layer's rows would weigh the heaviest there. More would stand in
// the way of what that layer turns out to need.
inline int prompt_votes_most() {
    static const int n = [] { const char* v = std::getenv("LAB_PROMPT_VOTES"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

inline bool stage_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: staging prompt experts: ") + cudaGetErrorString(rc);
    return false;
}

}  // namespace basalt::models::deepseek41
