// src/kernels/cpu/iq1s_planes.hpp - lab: LAB_IQ1_PLANES=1: IQ1_S rows for a few tokens without a table load a grid entry. The grid (2,048 entries of eight values -1, 0, 1) stands as
// 16 bit planes of 2,048 bits (a place's "not zero" and "below zero"); 64 indices at once are looked up in a plane with two byte permutes: the low 8 index bits choose a byte of the
// plane, the high 3 bits the bit in it. The integer sums are ggml's, the floats are added in another order. One token: twice the speed of iq1s_row_dot (AVX-512 VBMI).
// For iq_avx512.cpp alone: it is built with that file's flags.
#pragma once
#include "basalt/kernels/cpu/lab_read.hpp"

#include <immintrin.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels::cpu::planes {
constexpr int kBlock = 50, kMaxChunks = 12;
struct Planes {
    alignas(64) uint8_t nz[8][256], ng[8][256];
    explicit Planes(const uint64_t* grid) {
        std::memset(this, 0, sizeof *this);
        for (int i = 0; i < 2048; ++i)
            for (int p = 0; p < 8; ++p) {
                const int8_t v = (int8_t) (grid[i] >> (8 * p));
                nz[p][i & 255] |= (uint8_t) ((v != 0) << (i >> 8));
                ng[p][i & 255] |= (uint8_t) ((v < 0) << (i >> 8));
            }
    }
};
/// One token's activations in the kernel's order: a chunk is two blocks (512 values); [place in the grid entry][index]; the sums of a scale's 32 values; the blocks' scales.
struct Act {
    alignas(64) int8_t y[kMaxChunks][8][64];
    alignas(64) int32_t pair[kMaxChunks][16];
    alignas(64) float d[kMaxChunks][16];
};
template <class Q8K>
inline void prep(const Q8K* q, int nb, Act& a) {
    // eight bytes of index k, place p: byte 8 k + p of the block. A 8 x 8 byte transpose in each 64 bytes, then the pieces of the 8 vectors together
    alignas(64) static const uint8_t turn[64] = {0, 8, 16, 24, 32, 40, 48, 56, 1, 9, 17, 25, 33, 41, 49, 57, 2, 10, 18, 26, 34, 42, 50, 58, 3, 11, 19, 27, 35, 43, 51, 59,
                                                 4, 12, 20, 28, 36, 44, 52, 60, 5, 13, 21, 29, 37, 45, 53, 61, 6, 14, 22, 30, 38, 46, 54, 62, 7, 15, 23, 31, 39, 47, 55, 63};
    const __m512i t = _mm512_load_si512(turn);
    for (int c = 0; c < (nb + 1) / 2; ++c) {
        const bool half = 2 * c + 1 == nb;
        alignas(64) uint64_t w[8][8] = {};
        for (int v = 0; v < 8; ++v)
            if (v < 4 || !half) _mm512_store_si512(w[v], _mm512_permutexvar_epi8(t, _mm512_loadu_si512(q[2 * c + v / 4].qs + 64 * (v % 4))));
        for (int p = 0; p < 8; ++p)
            for (int v = 0; v < 8; ++v) std::memcpy(a.y[c][p] + 8 * v, &w[v][p], 8);
        for (int g = 0; g < 16; ++g) {
            const bool there = g < 8 || !half;
            const Q8K* const b = &q[2 * c + (there ? g / 8 : 0)];
            a.pair[c][g] = there ? (uint16_t) (int16_t) (b->bsums[2 * (g % 8)] + b->bsums[2 * (g % 8) + 1]) : 0;   // the low word alone: dpwssd's
            a.d[c][g] = there ? b->d * 0.125f : 0.f;
        }
    }
}
struct Consts {
    alignas(64) uint8_t hi[64], sc[64], bit[64], ls[64];
    alignas(64) int16_t sl[32];
    Consts() {
        for (int i = 0; i < 64; ++i) {
            hi[i] = (uint8_t) (16 * ((i % 8) / 4) + 3 * (i % 4)), sc[i] = (uint8_t) (16 * ((i % 8) / 4) + 12);
            bit[i] = (uint8_t) (1u << (i & 7)), ls[i] = (uint8_t) (2 * (i & 7) + 1);
        }
        for (int i = 0; i < 32; ++i) sl[i] = (int16_t) ((i & 8 ? -1 : 1) * (2 * (i & 7) + 1));
    }
};
inline const Consts& consts() { static const Consts c; return c; }

/// C chunks of a row from block 2 c0 on for NT tokens: adds to res[t] (16 lanes). `last`: the last chunk has one block only.
template <int C, int NT>
inline __attribute__((always_inline)) void chunks(const uint8_t* row, int c0, bool last, const Planes& T, const Consts& K, const Act* const* act, __m512* res) {
    __m512i L[C], M[C], ls[C], qd[C], acc[NT][C];
    __mmask64 up[C], lo[C];
    const uint8_t* b = row + (size_t) c0 * 2 * kBlock;
    if (const int far = lab_read.hint == 1 ? lab_read.ahead : lab_read.hint == 0 ? 2048 : 0; far > 0)
        for (int o = 0; o < C * 2 * kBlock + 63; o += 64) {
            if (lab_read.hint == 1) _mm_prefetch((const char*) b + far + o, _MM_HINT_NTA);
            else _mm_prefetch((const char*) b + far + o, _MM_HINT_T0);
        }
    for (int c = 0; c < C; ++c) {
        const uint8_t *b0 = b + c * 2 * kBlock, *b1 = b0 + kBlock;
        const bool one = last && c == C - 1;
        __m512i l = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (b0 + 2)));
        __m256i q = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (b0 + 34)));
        if (!one) l = _mm512_inserti64x4(l, _mm256_loadu_si256((const __m256i*) (b1 + 2)), 1), q = _mm256_inserti128_si256(q, _mm_loadu_si128((const __m128i*) (b1 + 34)), 1);
        else l = _mm512_maskz_mov_epi64(0x0f, l), q = _mm256_zextsi128_si256(_mm256_castsi256_si128(q));
        L[c] = l;
        const __m512i qz = _mm512_cvtepu32_epi64(q);   // two groups' words a lane
        M[c] = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(_mm512_load_si512(K.hi), qz), _mm512_load_si512(K.bit));
        ls[c] = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(_mm512_load_si512(K.sc), qz), _mm512_load_si512(K.ls));
        qd[c] = _mm512_cvtepu16_epi32(q);
        up[c] = _mm512_movepi8_mask(l), lo[c] = _knot_mask64(up[c]);
        for (int t = 0; t < NT; ++t) acc[t][c] = _mm512_setzero_si512();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int p = 0; p < 8; ++p) {
        const __m512i a0 = _mm512_load_si512(T.nz[p]), a1 = _mm512_load_si512(T.nz[p] + 64), a2 = _mm512_load_si512(T.nz[p] + 128), a3 = _mm512_load_si512(T.nz[p] + 192);
        const __m512i n0 = _mm512_load_si512(T.ng[p]), n1 = _mm512_load_si512(T.ng[p] + 64), n2 = _mm512_load_si512(T.ng[p] + 128), n3 = _mm512_load_si512(T.ng[p] + 192);
        for (int c = 0; c < C; ++c) {
            // a byte that is looked up in the lower half keeps its index for the second permute otherwise
            const __m512i z = _mm512_mask2_permutex2var_epi8(a2, _mm512_mask2_permutex2var_epi8(a0, L[c], lo[c], a1), up[c], a3);
            const __m512i n = _mm512_mask2_permutex2var_epi8(n2, _mm512_mask2_permutex2var_epi8(n0, L[c], lo[c], n1), up[c], n3);
            const __m512i w = _mm512_maskz_mov_epi8(_mm512_test_epi8_mask(z, M[c]), ls[c]);
            const __mmask64 neg = _mm512_test_epi8_mask(n, M[c]);
            for (int t = 0; t < NT; ++t) {
                const __m512i y = _mm512_load_si512(act[t]->y[c0 + c][p]);
                acc[t][c] = _mm512_dpbusd_epi32(acc[t][c], w, _mm512_mask_sub_epi8(y, neg, zero, y));
            }
        }
    }
    for (int c = 0; c < C; ++c) {
        const uint8_t *b0 = b + c * 2 * kBlock, *b1 = last && c == C - 1 ? b0 : b0 + kBlock;
        const __m512i s = _mm512_permutexvar_epi16(_mm512_srli_epi32(qd[c], 12), _mm512_load_si512(K.sl));
        uint16_t h0, h1; std::memcpy(&h0, b0, 2), std::memcpy(&h1, b1, 2);
        const __m512 dw = _mm512_cvtph_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short) h0)), _mm_set1_epi16((short) h1), 1));
        for (int t = 0; t < NT; ++t) {
            const __m512i sum = _mm512_dpwssd_epi32(_mm512_slli_epi32(acc[t][c], 3), s, _mm512_load_si512(act[t]->pair[c0 + c]));
            res[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_mul_ps(dw, _mm512_load_ps(act[t]->d[c0 + c])), res[t]);
        }
    }
}
template <int NT, int G>
inline void row(const uint8_t* w, int nb, const Planes& T, const Consts& K, const Act* const* act, float* out) {
    __m512 res[NT];
    for (int t = 0; t < NT; ++t) res[t] = _mm512_setzero_ps();
    const int nc = (nb + 1) / 2; const bool half = nb & 1;
    int c = 0;
    for (; c + G <= nc; c += G) chunks<G, NT>(w, c, half && c + G == nc, T, K, act, res);
    switch (nc - c) {
        case 1: chunks<1, NT>(w, c, half, T, K, act, res); break;
        case 2: chunks<2, NT>(w, c, half, T, K, act, res); break;
        case 3: chunks<3, NT>(w, c, half, T, K, act, res); break;
        case 4: chunks<4, NT>(w, c, half, T, K, act, res); break;
    }
    for (int t = 0; t < NT; ++t) out[t] = _mm512_reduce_add_ps(res[t]);
}

inline bool on() {
    static const bool v = [] { const char* e = std::getenv("LAB_IQ1_PLANES"); return e != nullptr && e[0] == '1'; }();
    return v;
}
constexpr int kMostTokens = 4;   ///< at once; the rest in further calls: a token's sums are added in the same order whatever stands beside it
template <int NT> constexpr int kGroup = NT == 1 ? 4 : NT < 4 ? 3 : 2;   ///< chunks a pass: what the registers hold (measured)
}  // namespace basalt::kernels::cpu::planes
