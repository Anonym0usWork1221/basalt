// include/basalt/kernels/q6k_vhead.hpp - the two-stage Q6_K verify head (2-bit int8 tensor-core proxy scoring + exact
// Q6_K rescoring of rows near each column's top) for 1..64 columns at 10 or 20 Q6_K blocks per row (n_in = 256 * BPR),
// bitwise equal on rescored rows to native_mmvq (type 14, exact layout).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Widest column count q6k_vhead accepts in a single call.
inline constexpr int kQ6kVheadMaxCols = 64;

/// The verify head's 2-bit copy of all n rows of a Q6_K head (10 or 20 Q6_K blocks per row, n a multiple of 16),
/// fitted as head_proxy.cuh fits them and laid out for int8 tensor-core scoring.
size_t q6k_vproxy_bytes(int n_in, int64_t n);
void q6k_vproxy_pack(const void* q6k_rows, int n_in, int64_t n, void* proxy, void* stream);

/// The two-stage verify head for 1..kQ6kVheadMaxCols columns: y[j * n_out + r] is row r's approximate logit from the
/// copy, except for the rows within a margin of column j's 64th largest approximate logit, which are rescored exactly
/// (the bits of native_mmvq type 14), however many there are, so a column's logits do not depend on the other columns.
/// The sampler's top-k list and the argmax come from the exact rows; the other rows keep their approximate logits, so
/// log-probabilities stay finite.  `scratch`: q6k_vhead_scratch_bytes(), zeroed once before first use (each call leaves
/// it zeroed).
size_t q6k_vhead_scratch_bytes();
bool q6k_vhead_supported(int n_in, int n_out, int ncols);
/// `col_from` (device-readable, may be null: 0): the columns below it have their picks discarded, so they are left
/// approximate (no rescoring); at `ncols` or more nothing is scored and `y` is left as it was.
void q6k_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
               void* scratch, void* stream, const int* col_from = nullptr);
/// lab: the second stage alone, for inputs close to those of the last q6k_vhead on this scratch (same `y`, as many columns or more): the rows that stood out there are scored exactly for the new inputs, the others keep their logits.
void q6k_vrescore(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* scratch, void* stream);
/// lab: the first stage for a part of a table, which two cards divide: the approximate logits of the n_out rows `proxy` holds go to y[j * stride + r], or with `half_out` (mapped host memory) as fp16 to
/// half_out[j * stride + r] instead (a store at a time, while the scan runs). At most 8 columns. What q6k_vrescore's thresholds are made of stays in `scratch` until q6k_vjoin.
void q6k_vscan(const void* proxy, const void* x_q8_1, float* y, uint16_t* half_out, int n_in, int n_out, int ncols, int stride, void* scratch, void* stream);
/// ... behind it: with `give` (mapped host memory, q6k_vmaxima_bytes) this card's maxima go there; else the thresholds are made of its own and `other`'s (may be null), so that the rows q6k_vrescore takes are
/// those within the margin of the 64th largest of the whole table.
size_t q6k_vmaxima_bytes(int ncols);
void q6k_vjoin(void* scratch, int ncols, const void* other, void* give, void* stream);

}  // namespace basalt::kernels
