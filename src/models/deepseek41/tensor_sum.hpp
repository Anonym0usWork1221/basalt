// src/models/deepseek41/tensor_sum.hpp - lab: LAB_TENSOR: the sum of two cards' partial rows, for decode windows.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

constexpr int kTensorSumRows = 8;   ///< rows of one launch

/// One card's end.
struct TensorLink {
    uint4* to = nullptr;               ///< mapped page-locked memory (tensor_link_bytes) that the other card reads
    const uint4* from = nullptr;       ///< ... and that it writes
    uint32_t* count = nullptr;         ///< device [kTensorSumRows + kHalvesPlaces + kScanPlaces]: the sums so far, by the row's place in the launch; then the halves' exchanges
    const uint32_t* abort = nullptr;   ///< mapped: nobody waits any longer
    uint32_t* timeout = nullptr;
    int rank = 0;
    float4* give = nullptr;            ///< mapped page-locked memory (tensor_halves_bytes): this card's halves, behind them a flag for each of their places
    const float4* take = nullptr;      ///< ... and the other card's
    uint8_t* scan = nullptr;           ///< LAB_TENSOR_HEAD: mapped page-locked memory (tensor_scan_bytes): what the second card writes of the output table's scan
    int scan_rows = 0;                 ///< ... of so many tokens of the vocabulary: its half
};

/// lab: LAB_TENSOR_HEAD=1: the second card looks through the second half of the output table. Its approximate logits (fp16) and their maxima stand in page-locked memory, a place with a flag for each kScanCols rows:
/// the model's first, then the drafter's. Both cards go through a place equally often (DsModel::divided_head).
constexpr int kScanCols = 8, kScanPlaces = 5;
enum : int { kScanModel = 0, kScanDraft = 2 };   ///< (two for a window of several chats, three for the drafter's pass over four of them)
bool tensor_head_wanted();
void tensor_scan_load();   ///< the kernels below, on the current card
size_t tensor_scan_bytes(int rows);
uint16_t* tensor_scan_logits(const TensorLink& l, int place);   ///< [kScanCols][scan_rows]
void* tensor_scan_maxima(const TensorLink& l, int place);
/// The second card, behind its scan: the flag.
void tensor_scan_give(const TensorLink& l, int place, void* stream);
/// The first card: waits for the flag, then column j's values to y[j * stride + stride - scan_rows ...].
void tensor_scan_take(const TensorLink& l, int place, float* y, int ncols, int stride, void* stream);

constexpr int kHalvesPlaces = 4, kHalvesRows = 8, kHalvesWidth = 12800;   ///< the n-gram layers, and again for a window's rows from the ninth on; rows [25600] of their projection
size_t tensor_halves_bytes();
/// whole [n_rows][2 * 12800] from this card's half [n_rows][12800] and the other's, the values as they are. `place`: which of the exchanges (each with its own memory: the two cards may make them in any order).
void tensor_halves(const float* half, float* whole, int n_rows, int place, const TensorLink& l, void* stream);

/// lab: LAB_L2_MB: what the next products of this card multiply with, as pieces of 32 KB: while a kernel waits (for the host's word, for the other card's half) some blocks of its own read them into the card's second-level
/// cache, and stop when what it waits for has come. Three waits of a layer go through one list: the later ones go on where the first stopped.
struct CacheAhead {
    const unsigned long long* pieces = nullptr;   ///< device addresses of kCachePiece bytes each
    int n = 0;                                    ///< 0: nothing is read
    uint32_t* state = nullptr;                    ///< device [kAheadWords], zero at the start
    uint32_t* sink = nullptr;
    bool own = false;                             ///< a list for one sum alone, which begins it (its state is not shared with a wait for the word)
};
constexpr int kAheadBlocks = 18, kAheadWords = 64;

size_t tensor_link_bytes();

/// rows [n_rows][5120] in place: card 0's + card 1's, the same bits on both. Both cards call it with the same n_rows, in the same order; it may stand in a captured graph.
void tensor_sum(float* rows, int n_rows, int width, const TensorLink& l, void* stream, const CacheAhead& ahead = {});

/// kernels::wait_word, reading ahead meanwhile. It begins a new list: the tensor_sum behind it goes on with what it left.
void wait_word_ahead(const uint32_t* word, uint32_t value, const CacheAhead& ahead, void* stream);

}  // namespace basalt::models::deepseek41
