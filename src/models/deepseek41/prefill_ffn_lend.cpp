// src/models/deepseek41/prefill_ffn_lend.cpp - lab: LAB_LEND (prompt_lend.hpp): a prompt layer's experts shared out between both cards and the processor.
#include "models/deepseek41/prompt_lend.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/lab_clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "models/deepseek41/prefill_ffn_lab.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace basalt::models::deepseek41 {

bool PromptLend::wait(Sign s, uint64_t turn, const TensorRows& rows) const {
    while (sign_[s].at.load(std::memory_order_acquire) < turn) {
        if (rows.broken()) return false;
        platform::cpu_relax();
    }
    return true;
}

bool PromptLend::rows_once() {
    static const bool on = [] { const char* v = std::getenv("LAB_ROWS_ONCE"); return v != nullptr && v[0] == '1'; }();
    return on;
}

const uint8_t* PromptLend::table_wait(int k, const TensorRows& rows) const {
    while (!table_there(k)) {
        if (rows.broken()) return nullptr;
        platform::cpu_relax();
    }
    return table_[k].at;
}

void PromptLend::share_out(int T, const std::vector<Cand>& own, int behind, bool pools, const Costs& c) {
    page.cpu[0].clear(), page.cpu[1].clear(), page.lent.clear();
    std::vector<Cand> ram[2];
    int files = 0;
    for (const Cand& x : page.lacks) x.ram != nullptr ? ram[0].push_back(x) : (void) ++files;
    for (const Cand& x : own) x.ram != nullptr ? ram[1].push_back(x) : (void) ++files;
    for (auto& v : ram) std::sort(v.begin(), v.end(), [](const Cand& a, const Cand& b) { return a.rows != b.rows ? a.rows < b.rows : a.expert < b.expert; });
    const double late = behind * c.link[1];
    const auto bus = [&](int n) {   // the time in which both links bring n experts, the second one behind what it still carries
        const double alone = n * c.link[0];
        return alone <= late ? alone : (n + late / c.link[1]) / (1.0 / c.link[0] + 1.0 / c.link[1]);
    };
    // the processor takes those with the fewest rows, as long as its results are home before the links are through
    int left = files + (int) (ram[0].size() + ram[1].size()), rows[2] = {0, 0};
    size_t at[2] = {0, 0};
    double busy[2] = {c.cpu_begin + T * c.row, c.cpu_begin + T * c.row};
    bool open[2] = {pools, pools};
    while (open[0] || open[1]) {
        const int k = !open[1] || (open[0] && busy[0] <= busy[1]) ? 0 : 1;
        if (at[k] == ram[k].size()) {
            open[k] = false;
            continue;
        }
        const Cand& x = ram[k][at[k]];
        const double t = busy[k] + c.cpu_expert + c.cpu_row * x.rows;
        const double home = (std::min(T, rows[k] + x.rows) + std::min(T, rows[1 - k])) * c.row;
        if (std::max(t, rows[1 - k] > 0 ? busy[1 - k] : 0.0) + home > bus(left - 1)) {
            open[k] = false;
            continue;
        }
        page.cpu[k].push_back(x.expert);
        busy[k] = t, rows[k] += x.rows, ++at[k], --left;
    }
    // the second card keeps those of its own with the most rows, as many as cross meanwhile
    const double t = std::max(bus(left), files * c.drive);
    const size_t keep = (size_t) std::clamp((int) ((t - late) / c.link[1]), 0, (int) (ram[1].size() - at[1]));
    for (size_t i = at[1]; i + keep < ram[1].size(); ++i) page.lent.push_back({ram[1][i].expert, ram[1][i].ram, nullptr});
    for (const Cand& x : own)
        if (x.ram == nullptr) page.lent.push_back({x.expert, nullptr, nullptr});
}

bool PrefillFfnImpl::lends() const {
    static const bool on = [] { const char* v = std::getenv("LAB_LEND"); return v != nullptr && v[0] == '1'; }();
    return on && m_.pair() != nullptr && m_.part().on() && tier_ != nullptr && !has_stq_ && lab_tiles() >= 2 && core::ExpertTier::prompt_heat() > 0.0;
}

const PromptLend::Costs& PrefillFfnImpl::lend_costs(int il) {
    PromptLend::Costs& c = lend_costs_;
    if (lend_link_[0] == 0.0) {
        for (int r = 0; r < 2; ++r) lend_link_[r] = std::max(1e9, 0.85 * (double) core::device_rates(m_.pair()->device(r)).link_bytes);
        c.row = 1e3 * 4.0 * (double) g_.n_embd / lend_link_[0];
    }
    for (int r = 0; r < 2; ++r) c.link[r] = 1e3 * (double) m_.pack().experts[(size_t) il].blob_bytes / lend_link_[r];
    return c;
}

// What was given a place in RAM before its bytes were there is given up when the prompt broke off: they may not have come.
void PrefillFfnImpl::lend_settle() {
    if (promised_.empty()) return;
    if (m_.pair()->rows().broken())
        for (const auto& [tl, e] : promised_) tier_->heat_forget(tl, e);
    promised_.clear();
}

// The layer's experts that no card holds: who computes which. `used` comes with this card's own ones and leaves with what this card computes, the other one's among them (lent_at_ says where those lie).
bool PrefillFfnImpl::lend_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by, std::vector<int>& used, Share& s, int32_t* map_h, std::string& err) {
    PromptLend& lend = m_.pair()->lend();
    const TensorRows& xr = m_.pair()->rows();
    const int rank = m_.part().rank, K = g_.n_used, tl = il - tier_lo_;
    const size_t n = (size_t) g_.n_embd, E = (size_t) g_.n_expert;
    const uint64_t turn = lend.next(rank);
    const PromptHost& host = m_.prompt_host();
    const auto other_gone = [&] { err = "deepseek41: the other card gave up the prompt"; return false; };
    if (!wait_cpu_rows(err)) return false;
    lent_at_.assign(E, nullptr), lent_keep_.assign(E, nullptr);
    s.lend_turn = turn;
    // what this card lacks; what is on its way to it already counts as held
    std::vector<PromptLend::Cand> lacks;
    int behind = 0;
    for (int e : used) {
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        if (src.dev != nullptr) continue;
        if (crossed(il, e) != nullptr || (src.pinned == nullptr && next_piece(il, e) >= 0)) {
            ++behind;
            continue;
        }
        lacks.push_back({e, (int) by[(size_t) e].size(), src.pinned});
    }
    const bool pools = T <= 3072 && kernels::cpu::ManyRows::fits(tier_->fmt(tl));
    float* const room = pools ? host.many((size_t) T, n) : nullptr;
    PromptLend::Page& p = lend.page;
    if (rank == 0) {
        p.lacks = lacks, p.rows = room;
        lend.say(PromptLend::kAsked, turn);
        if (!lend.wait(PromptLend::kTold, turn, xr)) return other_gone();
    } else {
        if (!lend.wait(PromptLend::kAsked, turn, xr)) return other_gone();
        lend.share_out(T, lacks, behind, room != nullptr && p.rows != nullptr, lend_costs(il));
        lend_places(tl, by, p.lent);
        int rows = 0;
        for (int e : p.cpu[1]) rows += (int) by[(size_t) e].size();
        p.out = room, p.sum = rows >= T;
        lend.say(PromptLend::kTold, turn);
    }
    auto& pc = lab::PromptClock::get();
    std::vector<uint8_t> gone(E, 0);
    for (int e : p.cpu[rank]) s.many.push_back({tier_->locate(tl, e).pinned, by[(size_t) e]}), gone[(size_t) e] = 1;
    if (rank == 1)
        for (const PromptLend::Lent& x1 : p.lent) {
            gone[(size_t) x1.expert] = 1;
            for (int32_t pair : by[(size_t) x1.expert]) map_h[(size_t) pair] = -1;
        }
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return gone[(size_t) e] != 0; }), used.end());
    if (rank == 0)
        for (const PromptLend::Lent& x1 : p.lent) used.push_back(x1.expert), lent_at_[(size_t) x1.expert] = x1.ram, lent_keep_[(size_t) x1.expert] = x1.keep;
    pc.lent += (long) p.lent.size();
    // the processor's rows come home to the first card: behind those its own products make
    int64_t at = 0;
    for (int e : used) at += (int64_t) by[(size_t) e].size();
    const auto lay = [&](const std::vector<int>& experts, bool sum) {
        for (int e : experts)
            for (int32_t pair : by[(size_t) e]) map_h[(size_t) pair] = sum ? -1 : (int32_t) at++;
        if (sum) at += T;
    };
    int rows = 0;
    for (const auto& x1 : s.many) rows += (int) x1.pairs.size();
    s.many_sum = rows >= T;
    s.many_rows = (size_t) (s.many_sum ? T : rows);
    if (s.many_sum) {
        s.many_w = many_hw_;
        if (s.many_w.size() != (size_t) T * (size_t) K) {
            s.many_w.resize((size_t) T * (size_t) K);
            if (!stage_ok(cudaMemcpy(s.many_w.data(), w, s.many_w.size() * 4, cudaMemcpyDeviceToHost), err)) return false;
        }
    }
    s.cpu_at = at;
    if (rank == 0) {
        lay(p.cpu[0], s.many_sum);
        s.mate_at = at, s.mate_sum = p.sum, s.mate_rows = 0;
        for (int e : p.cpu[1]) s.mate_rows += by[(size_t) e].size();
        if (s.mate_sum && s.mate_rows > 0) s.mate_rows = (size_t) T;
        lay(p.cpu[1], s.mate_sum && s.mate_rows > 0);
        if (p.cpu[0].empty() && p.cpu[1].empty()) return true;
        s.cpu_thread = std::thread([this, tl, T, K, n, x, room, turn, &s, &lend, &xr] {
            core::OnDevice here(device_);
            auto t = lab::PromptClock::C::now();
            // the ids came after these rows on the layers' stream: they are whole
            s.many_ok = cudaMemcpyAsync(room, x, (size_t) T * n * sizeof(float), cudaMemcpyDeviceToHost, ids_st_) == cudaSuccess && cudaStreamSynchronize(ids_st_) == cudaSuccess;
            lab::PromptClock::lap(s.many_in, t);
            if (!s.many_ok) return;
            lend.say(PromptLend::kRows, turn);
            // the results are written over the rows: not before the second pool has read them
            if (!s.many.empty()) many_.run(tier_->fmt(tl), s.many, K, room, T, s.many_w.data(), s.many_sum, room, *tier_->pool(), {}, [&] { if (s.mate_rows > 0) (void) lend.wait(PromptLend::kPacked, turn, xr); });
            lab::PromptClock::lap(s.many_run, t);
        });
        return true;
    }
    for (int e : p.cpu[1])
        for (int32_t pair : by[(size_t) e]) map_h[(size_t) pair] = -1;
    if (s.many.empty()) return true;
    s.cpu_thread = std::thread([this, tl, T, K, room, turn, &s, &lend, &xr] {
        auto t = lab::PromptClock::C::now();
        if (!lend.wait(PromptLend::kRows, turn, xr)) {
            s.many_ok = false;
            return;
        }
        lab::PromptClock::lap(s.many_in, t);
        many_.run(tier_->fmt(tl), s.many, K, lend.page.rows, T, s.many_w.data(), s.many_sum, room, *tier_->pool(), [&] { lend.say(PromptLend::kPacked, turn); }, {});
        lend.say(PromptLend::kCounted, turn);
        lab::PromptClock::lap(s.many_run, t);
    });
    return true;
}

// The second card's store: which of the lent experts that come from the drive stay in RAM, the hottest first, each in the place of a colder one that the chunk does not use or that the first card takes before it.
void PrefillFfnImpl::lend_places(int tl, const std::vector<std::vector<int32_t>>& by, std::vector<PromptLend::Lent>& lent) {
    std::vector<PromptLend::Lent*> file;
    std::vector<uint8_t> free((size_t) g_.n_expert, 0);
    for (int e = 0; e < g_.n_expert; ++e) {
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        free[(size_t) e] = by[(size_t) e].empty() && src.pinned != nullptr && src.dev == nullptr;
    }
    for (PromptLend::Lent& x : lent)
        if (x.ram != nullptr) free[(size_t) x.expert] = 1;
        else file.push_back(&x);
    const auto hot = [&](const PromptLend::Lent* x) { return tier_->heat_of(tl, x->expert); };
    std::sort(file.begin(), file.end(), [&](const PromptLend::Lent* a, const PromptLend::Lent* b) { return hot(a) != hot(b) ? hot(a) > hot(b) : a->expert < b->expert; });
    for (PromptLend::Lent* x : file) {
        const core::ExpertTier::Coldest c = tier_->heat_coldest(tl, free, false);
        if (c.expert < 0 || c.on_card || (!c.twice && hot(x) <= c.heat + 0.5f)) break;
        x->keep = tier_->heat_take(tl, x->expert, c.expert);
        free[(size_t) c.expert] = 0;
        promised_.push_back({tl, x->expert});
    }
}

// The first card: the processor's rows of both stores go over its link. The second one: nothing to wait for before its sum.
bool PrefillFfnImpl::lend_home(Share& s, void* rows_over, std::string& err) {
    if (m_.part().rank != 0) return true;
    auto& pc = lab::PromptClock::get();
    auto lap = lab::PromptClock::C::now();
    s.join();
    if (!s.many_ok) {
        err = "deepseek41: the processor's rows of a prompt did not come to RAM";
        return false;
    }
    PromptLend& lend = m_.pair()->lend();
    if (s.mate_rows > 0 && !lend.wait(PromptLend::kCounted, s.lend_turn, m_.pair()->rows())) {
        err = "deepseek41: the other card gave up the prompt";
        return false;
    }
    pc.lap(pc.join, lap);
    lend_count(s);
    const size_t n = (size_t) g_.n_embd;
    const auto over = [&](int64_t at, const float* from, size_t rows) {
        return rows == 0 || stage_ok(cudaMemcpyAsync(rows_ + (size_t) at * n, from, rows * n * sizeof(float), cudaMemcpyHostToDevice, (cudaStream_t) rows_over), err);
    };
    if (!over(s.cpu_at, m_.prompt_host().many(1, n), s.many.empty() ? 0 : s.many_rows) || !over(s.mate_at, lend.page.out, s.mate_rows)) return false;
    if (s.many_sum && !s.many.empty()) s.peer_acc = rows_ + (size_t) s.cpu_at * n;
    if (s.mate_sum && s.mate_rows > 0) s.mate_acc = rows_ + (size_t) s.mate_at * n;
    return true;
}

void PrefillFfnImpl::lend_count(const Share& s) {
    auto& pc = lab::PromptClock::get();
    pc.cpu_in += s.many_in, pc.cpu_run += s.many_run, pc.cpu_experts += (long) s.many.size();
    for (const auto& x : s.many) pc.cpu_rows += (long) x.pairs.size();
}

// The layer's sum has crossed on `stream`: now the link is free for what the next layer will probably need.
bool PrefillFfnImpl::sums_over(int il, void* stream, std::string& err) {
    if (!up_waits_) return true;
    up_waits_ = false;
    core::OnDevice here(device_);
    if (!stage_ok(cudaEventRecord(over_ev_, (cudaStream_t) stream), err) || !stage_ok(cudaStreamWaitEvent(copy_, over_ev_, 0), err)) return false;
    return early_up(il, err);
}

}  // namespace basalt::models::deepseek41
