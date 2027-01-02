// src/models/deepseek41/ops_kernels_lab.cpp - lab: KernelOps beside the usual routed experts: windows that the cards plan themselves (LAB_PLAN), a layer's books kept late, what the look ahead is told.
#include "models/deepseek41/ops_kernels_internal.hpp"

#include "basalt/core/lab_clock.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {

// CUDA loads a kernel at its first launch, and that may wait for the whole card: behind a word that the host has yet to raise it would wait for good. So the kernels that
// planned_window launches behind its word run once here, with nothing to do.
void KernelOps::set_plan(const int32_t* ids) {
    plan_ids_ = ids;
    if (ids == nullptr || plan_loaded_) return;
    core::OnDevice here(dev_);
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return;
    make_card_plan(ids, {}, nullptr, 0, 1, static_cast<CardPlan*>(ex_plan_), s);
    weighted_sum_choices(ids, {}, ex_rows_, ex_rows_, ex_rows_, 1, 0, 0, ex_rows_, s, nullptr);
    weighted_sum_late(ids, {}, ex_rows_, ex_rows_, ex_rows_, nullptr, nullptr, ex_rows_, 1.f, 1, 0, 0, ex_rows_, s, nullptr);
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);   // the experts go before the shared expert beside them, and behind the attention's own first stream
    if (ex_st_ == nullptr && (cudaEventCreateWithFlags(&ex_ev_, cudaEventDisableTiming) != cudaSuccess || cudaStreamCreateWithPriority(&ex_st_, cudaStreamNonBlocking, greatest < least ? greatest + 1 : greatest) != cudaSuccess)) ex_st_ = nullptr;
    if (warm_open() && l2_most_ > 0) wait_word_ahead(d_join_, *h_join_, cache_ahead(0), s);
    kernels::wait_word(d_join_, *h_join_, s);
    cudaStreamSynchronize(s);
    cudaStreamDestroy(s);
    plan_loaded_ = true;
}

// lab: LAB_L2_MB, LAB_L2_FFN_MB: where the pieces lie that a waiting card reads into its second-level cache.
bool KernelOps::warm_open() {
    if (std::exchange(l2_tried_, true)) return l2_most_ + l2_ffn_most_ > 0;
    const auto mb = [](const char* name) { const char* v = std::getenv(name); return v != nullptr ? std::atof(v) : 0.0; };
    const double attention = mb("LAB_L2_MB"), ffn = mb("LAB_L2_FFN_MB");
    const bool index = mb("LAB_L2_INDEX") > 0;   // in the layers with an indexer its large matrix too: it is used beside attn_q_b
    if (attention <= 0 && ffn <= 0) return false;
    // the pieces of every layer's matrices in the order of their use, as many as fit into `size` MB
    const auto lay_out = [&](double size, std::initializer_list<const char*> names, unsigned long long*& to, std::vector<int>& n, int& most) {
        std::vector<std::vector<unsigned long long>> all((size_t) g_.n_layers);
        for (int il = 0; il < g_.n_layers; ++il) {
            size_t room = (size_t) (size * 1e6) / kCachePiece;
            for (const char* name : names) {
                const DevTensor* const t = m_.tensor(il, name);
                const Names8* const eight = std::strcmp(name, "names") == 0 ? m_.names8(il) : nullptr;
                const unsigned long long from = (unsigned long long) (eight != nullptr ? (void*) eight->w : t != nullptr ? t->ptr : nullptr);
                const size_t bytes = eight != nullptr ? (size_t) eight->E * eight->n : t != nullptr ? (size_t) t->bytes : 0;
                for (size_t at = 0; from != 0 && at + kCachePiece <= bytes && room > 0; at += kCachePiece, --room) all[(size_t) il].push_back(from + at);
            }
            most = std::max(most, (int) all[(size_t) il].size());
        }
        std::vector<unsigned long long> flat((size_t) g_.n_layers * most);
        for (size_t il = 0; il < all.size(); ++il) std::copy(all[il].begin(), all[il].end(), flat.begin() + (ptrdiff_t) (il * most)), n.push_back((int) all[il].size());
        if (most == 0) return true;
        return cudaMalloc((void**) &to, flat.size() * 8) == cudaSuccess && cudaMemcpy(to, flat.data(), flat.size() * 8, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    const bool ok = cudaMalloc((void**) &l2_sink_, 64) == cudaSuccess && cudaMalloc((void**) &l2_state_, 2 * kAheadWords * 4) == cudaSuccess && cudaMemset(l2_state_, 0, 2 * kAheadWords * 4) == cudaSuccess &&
                    lay_out(attention, {"hc_attn_fn.weight", "attn_q_a.weight", "attn_kv.weight", "attn_q_b.weight", index ? "indexer.attn_q_b.weight" : "-", "attn_output_a.weight", "attn_output_b.weight"}, l2_pieces_, l2_n_, l2_most_) &&
                    lay_out(ffn, {"ffn_gate_inp.weight", "hc_ffn_fn.weight", "names", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}, l2_ffn_, l2_ffn_n_, l2_ffn_most_);
    if (!ok) l2_most_ = l2_ffn_most_ = 0;
    else basalt::log::info("basalt deepseek41", "lab: a waiting card reads %.1f MB of the next layer's attention into its cache, and %.1f MB for a layer's second half beside the exchange of its first", l2_n_.empty() ? 0.0 : (double) l2_n_[l2_n_.size() / 2] * kCachePiece / 1e6,
                           l2_ffn_n_.empty() ? 0.0 : (double) l2_ffn_n_[l2_ffn_n_.size() / 2] * kCachePiece / 1e6);
    return ok;
}

// lab: LAB_PLAN=1: the same for a window that waits for no read (ExpertTier::waits_for_reads). What the card computes is settled by what it was told at the window's start,
// so its share, the sum behind the host's word and the next layer's head are launched before the choices are known here: the card never waits for a launch. The host then
// reads the choices, has the processor compute what RAM holds and raises the word.
bool KernelOps::planned_window(int il, int T, const float* w, float* out, float* shared_out, void* stream, std::string& err) {
    const int tl = il - tier_lo_, K = g_.n_used, n = g_.n_embd, N = T * K;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    const kernels::GroupedTokens tokens(T);
    auto& lab = lab::Clock::get();
    if (il == 0) lab.window(T);
    auto lap = lab::Clock::C::now();
    const kernels::ResidentTabs held = tier_->held_tabs(tl);
    auto* const plan = static_cast<CardPlan*>(ex_plan_);
    const cudaEvent_t routed = std::exchange(routed_, nullptr);
    const bool aside = routed != nullptr && ex_st_ != nullptr;   // from the choices on, beside what the head still computes
    const cudaStream_t ex = aside ? ex_st_ : st;
    if (aside) cudaStreamWaitEvent(ex, routed, 0);
    make_card_plan(plan_ids_, held, tier_->card_addrs(tl), N, K, plan, ex);
    kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], plan->ptr, plan->start, &plan->ng, plan->dst, plan->tok, N, N, ex_xq_, ex_scr_, ex_rows_, ex);
    if (aside) cudaEventRecord(ex_ev_, ex);
    core::JoinWord jw;
    CpuJoin join;
    jw.word = h_join_;
    jw.value = ++sc_->join_seq;
    jw.armed = true;
    if (const CacheAhead ahead = cache_ahead(il + 1); ahead.n > 0) wait_word_ahead(d_join_, jw.value, ahead, stream);
    else kernels::wait_word(d_join_, jw.value, stream);
    if (aside) cudaStreamWaitEvent(st, ex_ev_, 0);
    const bool before = late_open_, later = plan_late() && il + 1 < g_.n_layers && m_.card_of(il + 1) == card_ && N <= kLateRows;   // the last layer's experts from RAM come in here; this layer's go to the next one
    if (before || later)
        weighted_sum_late(plan_ids_, held, ex_rows_, d_rows_, w, later ? sc_->d_pend[il & 1] : nullptr, before ? sc_->d_pend[(il - 1) & 1] : nullptr, sc_->d_late[(il - 1) & 1],
                          late_most(), T, K, n, out, stream, shared_out);
    else
        weighted_sum_choices(plan_ids_, held, ex_rows_, d_rows_, w, T, K, n, out, stream, shared_out);
    settle();   // the last layer's books, now that the card has work
    tier_->pump(tl, 0);
    next_head(tl, true, st);
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    lab.lap(lab::kLaunch, lap);
    if (!await_ids(st, N, /*blocked=*/true)) {
        err = "deepseek41: layer " + std::to_string(il) + "'s choices never came";
        return false;
    }
    if (before) {   // done long since as a rule: the processor had the time from the last layer's choices to these
        lab.lap(lab::kIds, lap);
        tier_->finish_cpu();
        late_open_ = false;
        lab.lap(lab::kCpu, lap);
    }
    if (tier_->learning()) take_wants(T), lab_quiet(il);
    lab.lap(lab::kIds, lap);
    take_choices(T);
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK], start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    for (int r = 0; r < N; ++r) {
        const int32_t e = h_ids_[r];
        int u = 0;
        while (u < nu && uniq[u] != e) ++u;
        if (u == nu) uniq[nu++] = e;
        uidx[r] = u;
        if (e != -1) ++start[u + 1];
    }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < N; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    for (int r = 0; r < N; ++r) h_ids_[r] = kIdPending;   // before the word: the next layer's head stands behind the sum and writes its own
    sc_->ids_read = false;
    core::ExpertTier::Lookup lk;
    float part[core::ExpertTier::kMaxK] = {};   // the largest part of a token's weight that each expert carries
    for (int t = 0; t < T && sc_->h_rw != nullptr && core::ExpertTier::hot_from() > 0.f; ++t) {
        float sum = 0.f;
        for (int j = 0; j < K; ++j) sum += sc_->h_rw[t * K + j];
        for (int j = 0; j < K && sum > 0.f; ++j) part[uidx[t * K + j]] = std::max(part[uidx[t * K + j]], sc_->h_rw[t * K + j] / sum);
    }
    tier_->set_parts(sc_->h_rw != nullptr && core::ExpertTier::hot_from() > 0.f ? part : nullptr);
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    bool cpu = false, reading = false;
    for (int i = 0; i < nu; ++i) {
        reading = reading || lk.reading[i];
        const bool now = !lk.dev[i] && !lk.reading[i] && !lk.dropped[i];
        cpu = cpu || now;
        lab.now_ += now;
    }
    if (later) {
        // What the card counts as RAM's goes to the next layer's sum. What it does not know of (landed since the window began), what weighs much (LAB_LATE_MOST) and what the
        // drive has to bring counts in this one and has to be there before the word; a light row of such an expert lies ready for the next sum as well.
        bool any = false, now = false;
        core::ExpertTier::Lookup rest = lk, here = lk;
        for (int i = 0; i < nu; ++i) {
            if (lk.dev[i] || lk.dropped[i] || lk.reading[i]) continue;
            bool waits = !tier_->published_in_ram(tl, uniq[i]);
            for (int j = start[i]; !waits && j < start[i + 1]; ++j) waits = !comes_late(sc_->h_rw, row[j], K, late_most());
            rest.dropped[i] = waits, here.dropped[i] = !waits;
            any = any || !waits, now = now || waits;
        }
        const auto also_late = [&](const core::ExpertTier::Lookup& of, bool read) {
            for (int i = 0; i < nu; ++i)
                if (!of.dev[i] && !of.dropped[i] && of.reading[i] == read && tier_->published_in_ram(tl, uniq[i]))
                    for (int j = start[i]; j < start[i + 1]; ++j) std::memcpy(sc_->h_late[il & 1] + (size_t) row[j] * n, h_rows_ + (size_t) row[j] * n, (size_t) n * 4);
        };
        if (now) tier_->start_cpu_rows(tl, h_x_, here, start, tok, row, h_rows_), tier_->finish_cpu(), also_late(here, false);
        if (reading) {
            if (!tier_->run_reading_cpu(tl, h_x_, lk, start, tok, row, h_rows_, err)) return false;
            also_late(lk, true);
        }
        lab.lap(lab::kCpu, lap);
        tier_->cpu_aside(two_windows_);
        if (any) tier_->start_cpu_rows(tl, h_x_, rest, start, tok, row, sc_->h_late[il & 1]);   // it takes the inputs at once: the next head may write its own after the word
        tier_->cpu_aside(false);
        late_open_ = true;
        jw.raise();
        if (lab.every) { int nr = 0; for (int i = 0; i < lk.k; ++i) nr += lk.reading[i]; lab.layer(nr, cpu); }
        keep_books(tl, T, lk, uniq, nu, cpu || reading, 2 + T, st);
        lab.lap(lab::kLaunch, lap);
        return overlap_ok;
    }
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
        join.tier = tier_.get();
    }
    if (sc_->h_early) ask_early(il, T);
    lab.lap(lab::kLaunch, lap);
    if (cpu) join.now();
    if (sc_->h_early) tier_->warm_start(card_ & 1);
    lab.lap(lab::kCpu, lap);
    if (lab.every) { int nr = 0; for (int i = 0; i < lk.k; ++i) nr += lk.reading[i]; lab.layer(nr, cpu); }
    if (reading && !tier_->run_reading_cpu(tl, h_x_, lk, start, tok, row, h_rows_, err)) return false;   // it left RAM since the window began
    lap = lab::Clock::C::now();
    jw.raise();
    keep_books(tl, T, lk, uniq, nu, cpu || reading, 2 + T, st);
    lab.lap(lab::kRest, lap);
    return overlap_ok;
}

void KernelOps::keep_books(int tl, int T, const core::ExpertTier::Lookup& lk, const int32_t* ids, int n, bool promote, int pieces, cudaStream_t st) {
    books_.open = true, books_.promote = promote, books_.tl = tl, books_.T = T, books_.n = n, books_.pieces = pieces;
    std::copy(ids, ids + n, books_.ids);
    if (promote) books_.lk = lk;
    if (!gap_marked_) tier_->mark_gap(st, promote);
    gap_marked_ = false;
}

// The next layer's head behind this layer's sum, while the processor still computes. The mark for the copies to the card stands between the two.
void KernelOps::next_head(int tl, bool copies, cudaStream_t st) {
    (void) tl;
    if (next_fn_ == nullptr) return;
    auto fn = next_fn_;
    next_fn_ = nullptr;
    tier_->mark_gap(st, copies);
    gap_marked_ = true;
    (void) fn(next_ctx_);   // where it did not go out the session launches it itself, and says why it cannot
}

void KernelOps::settle() {
    if (!books_.open) return;
    books_.open = false;
    if (n_choice_ == books_.T * g_.n_used && n_choice_ > 0) {
        float reach[kLookupK];   // how likely a row is reached at all, about: the drafter is right seven times in eight
        for (int t = 0; t < books_.T; ++t) reach[t] = t == 0 ? 1.0f : reach[t - 1] * 0.875f;
        tier_->note_choices(books_.tl, choice_, books_.T, g_.n_used, reach);
    }
    n_choice_ = 0;
    if (books_.promote) tier_->promote(books_.tl, books_.lk);
    tier_->pump(-1, books_.pieces);
    if (tier_->learning()) learn_wants(books_.tl, books_.T, books_.ids, books_.n);
}

void KernelOps::end_late() {
    settle();
    if (late_open_ && tier_) tier_->finish_cpu();   // a window that failed
    late_open_ = false;
}

// lab: the window's missing experts by the plain routing, the first choices of all rows before the second ones. They were
// written before the ids; a window without the lossy flags writes none.
void KernelOps::learn_wants(int tl, int T, const int32_t* ids, int k) {
    if (n_want_ != T * g_.n_used) return;
    n_want_ = 0;
    tier_->learn(tl, want_, T * g_.n_used, ids, k);
}

// lab: from the last layer to the second no background read starts: the next window's n-gram rows are read meanwhile, and layer 1 waits for them.
// What is out has to land by then: it goes for the last layer, and for one more for every 3 pieces in flight.
void KernelOps::lab_quiet(int il) const {
    static const int last = 1 + core::LabQueueReads::low_depth() / 3;
    core::LabQueueReads::quiet(!two_windows_ && (il == 0 || il >= g_.n_layers - last));
}

void KernelOps::take_choices(int T) {
    n_choice_ = 0;
    const int K = g_.n_used;
    if (core::ExpertTier::lab_rule() != 1 || n_want_ != T * K) return;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) choice_[t * K + k] = h_ids_[t * K + k] >= 0 ? h_ids_[t * K + k] : want_[k * T + t];
    n_choice_ = T * K;
}

// Right behind the ids: a look ahead routes the next layers into the same words.
void KernelOps::take_wants(int T) {
    volatile int32_t* const w = sc_->h_wants;
    const int K = g_.n_used;
    n_want_ = 0;
    if (w[0] == kIdPending) return;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < K; ++r) {
            want_[r * T + t] = w[t * K + r];
            w[t * K + r] = kIdPending;
        }
    n_want_ = T * K;
}

// lab: LAB_NAMES: what the maps name for the first layers of the next window goes onto the workers' list, two of them before their layers come: the smaller of the two caches
// holds four experts.
void KernelOps::warm_far(int layer, const std::vector<int32_t>& ids) {
    kernels::cpu::ExpertPool* const own = core::ExpertTier::lab_warm() > 0 ? tier_->pool() : nullptr;
    if (own == nullptr || !own->live_on()) return;
    own->live_begin(1, layer + 1, 2);
    for (const int32_t x : ids) tier_->warm_live(x / g_.n_expert - tier_lo_, x % g_.n_expert, 1, x / g_.n_expert);
}

// LAB_NAMES_DRIVE: an expert that only the drive holds, named a layer or two ahead: its read starts now, and what the layer still has to wait for is the rest of it.
void KernelOps::read_named(int layer, int e, bool far) {
    if (e < 0 || e >= g_.n_expert || !m_.part().owns(layer, e)) return;
    const int tl = layer - tier_lo_;
    if (tier_->at_hand_or_coming(tl, e)) return;
    (void) tier_->early(tl, e, nullptr, 0, far ? 2 : 0);
}

// lab: LAB_TENSOR: each card has its own workers, in one cache: the next layer's names, by rank, all rows' first choices before the second ones.
void KernelOps::ask_named(int il, int T) {
    const int E = g_.n_expert, warm = core::ExpertTier::lab_warm();
    kernels::cpu::ExpertPool* const own = warm > 0 ? tier_->pool() : nullptr;
    if (own == nullptr || !own->live_on() || !named_) return;
    named_ = false;
    static const int ranks = [] { const char* v = std::getenv("LAB_WARM_RANKS"); return v != nullptr ? std::clamp(std::atoi(v), 1, (int) kEarlyIds) : (int) kEarlyIds; }();
    volatile int32_t* const names = (volatile int32_t*) (sc_->h_early + (size_t) il * sc_->early_rows * E);
    const int n = T * kEarlyIds;
    bool here = false;
    for (int spin = 0; !here && spin < 1 << 13; ++spin) {
        here = true;
        for (int i = 0; here && i < n; ++i) here = names[i] != kIdPending;
        if (!here) platform::cpu_relax();
    }
    own->live_begin(0, il + 1, 64);
    own->live_reach(1, il + 2);   // (the next layer's: its own router knows better)
    int m = 0;
    for (int r = 0; here && r < ranks && m < warm; ++r)
        for (int t = 0; t < T && m < warm; ++t) {
            const int32_t e = names[t * kEarlyIds + r];
            bool twice = false;
            for (int i = 0; i < r * T + t && !twice; ++i) twice = names[(i % T) * kEarlyIds + i / T] == e;
            if (e >= 0 && e < E && !twice) tier_->warm_live(il + 1 - tier_lo_, e, 0, il + 1), ++m;
            else if (e >= E && !twice) read_named(il + 1, e - kernels::kWantFromDrive, /*far=*/false);
        }
    for (int i = 0; i < n; ++i) names[i] = kIdPending;
    if (m_.names_far(il) != nullptr) {   // LAB_NAMES: two layers ahead: read behind the next layer's, and there when that one's turn comes
        volatile int32_t* const far = names + kEarlyFar;
        here = false;
        for (int spin = 0; !here && spin < 1 << 13; ++spin) {
            here = true;
            for (int i = 0; here && i < n; ++i) here = far[i] != kIdPending;
            if (!here) platform::cpu_relax();
        }
        if (il == 0) own->live_begin(1, 2, 64);
        m = 0;
        for (int r = 0; here && r < 4 && m < warm; ++r)
            for (int t = 0; t < T && m < warm; ++t) {
                const int32_t e = far[t * kEarlyIds + r];
                bool twice = false;
                for (int i = 0; i < r * T + t && !twice; ++i) twice = far[(i % T) * kEarlyIds + i / T] == e;
                if (e >= 0 && e < E && !twice) tier_->warm_live(il + 2 - tier_lo_, e, 1, il + 2), ++m;
                else if (e >= E && !twice) read_named(il + 2, e - kernels::kWantFromDrive, /*far=*/true);
            }
        for (int i = 0; i < n; ++i) far[i] = kIdPending;
    }
}

// lab: layer il's rows were shown to the router of the layer LAB_EARLY further on. The experts it would choose there (their biased score at
// least the middle between the last chosen and the first left out), and that only the file holds, are read ahead, the
// surest first, at most LAB_EARLY_MOST a row. A guess never changes the output: the layer's own router decides.
void KernelOps::ask_early(int il, int T) {
    if (m_.part().on()) return ask_named(il, T);
    static const int most = [] { const char* v = std::getenv("LAB_EARLY_MOST"); return v != nullptr ? std::atoi(v) : 2; }();
    const int to = il + core::ExpertTier::lab_early(), E = g_.n_expert, K = g_.n_used, warm = core::ExpertTier::lab_warm();
    kernels::cpu::ExpertPool* const pool = warm > 0 && tier_->pool() != nullptr && tier_->pool()->groups() > 1 ? tier_->pool() : nullptr;   // both cards' tiers share it
    if (pool) pool->warm_clear(card_ & 1, tier_->cpu_batch_active());
    if (m_.early_gate(il) == nullptr || to >= g_.n_layers) return;
    const int card = m_.card_of(to);
    core::ExpertTier* const tier = m_.shared_tier(card).tier.get();
    if (warm > 0) {   // the cards named them: by rank, all rows' first choices before the second ones
        if (tier == nullptr || !named_) return;
        named_ = false;
        volatile int32_t* const names = (volatile int32_t*) (sc_->h_early + (size_t) il * sc_->early_rows * E);
        const int n = T * kEarlyIds;
        bool here = false;
        for (int spin = 0; !here && spin < 1 << 14; ++spin) {   // a few microseconds: later they are of no use
            here = true;
            for (int i = 0; i < n; ++i) here = here && names[i] != kIdPending;
            if (!here) platform::cpu_relax();
        }
        int m = 0;
        for (int r = 0; here && pool != nullptr && r < kEarlyIds && m < warm; ++r)
            for (int t = 0; t < T && m < warm; ++t) {
                const int32_t e = names[t * kEarlyIds + r];
                bool twice = false;
                for (int i = 0; i < r * T + t && !twice; ++i) twice = names[(i % T) * kEarlyIds + i / T] == e;
                if (e >= 0 && e < E && !twice) m += tier->warm(to - m_.tier_lo(card), e, card_ & 1);
            }
        for (int i = 0; i < n; ++i) names[i] = kIdPending;
        return;
    }
    if (tier == nullptr) return;
    const int tl = to - m_.tier_lo(card);
    const core::OnDevice there(m_.card_device(card));   // the layer may be the other card's
    const std::vector<float>& bias = m_.early_bias(to);
    float* const z = sc_->h_early + (size_t) il * sc_->early_rows * E;
    const volatile int32_t* const landed = (const volatile int32_t*) z;
    const int n = T * E;
    for (int s = 0, i = 0; i < n; ++i)
        while (landed[i] == kIdPending) {
            if (++s > 1 << 16) return;   // not there within some 100 us: no guess
            platform::cpu_relax();
        }
    std::atomic_thread_fence(std::memory_order_acquire);
    float s[512], o[512], near[512];   // near: an expert's best distance from a row's border between chosen and left out
    std::fill(near, near + E, -1e9f);
    for (int t = 0; t < T; ++t) {
        const float* const x = z + (size_t) t * E;
        for (int e = 0; e < E; ++e) s[e] = std::sqrt(x[e] > 20.0f ? x[e] : std::log1p(std::exp(x[e]))) + bias[(size_t) e];
        std::copy(s, s + E, o);
        std::nth_element(o, o + K, o + E, std::greater<float>());
        const float next = o[K], last = *std::min_element(o, o + K), line = 0.5f * (last + next);
        for (int e = 0; e < E; ++e) near[e] = std::max(near[e], s[e] - 0.5f * (last + next));
        for (int m = 0; m < most; ++m) {
            int b = -1;
            for (int e = 0; e < E; ++e)
                if (s[e] > line && (b < 0 || s[e] > s[b]) && !tier->at_hand(tl, e)) b = e;
            if (b < 0) break;
            tier->early(tl, b);
            s[b] = -1e9f;
        }
    }
    for (int i = 0; i < n; ++i) ((int32_t*) z)[i] = kIdPending;
    for (int m = 0; pool != nullptr && m < warm;) {   // the surest first; what there is no time for is not read
        const int e = (int) (std::max_element(near, near + E) - near);
        if (near[e] < -0.05f) break;
        near[e] = -1e9f;
        m += tier->warm(tl, e, card_ & 1);
    }
}

}  // namespace basalt::models::deepseek41
