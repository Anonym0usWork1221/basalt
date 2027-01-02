// src/core/tier_reports.cpp - a session's reports over its expert tiers and ExpertTier::report.
#include "basalt/core/tier_reports.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/platform/lab_mirror.hpp"

namespace basalt::core {

model::ModelSession::ExpertCounts tier_counts(Tiers tiers) {
    model::ModelSession::ExpertCounts n;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        n.hits += t->hits();
        n.lookups += t->lookups();
        n.offloaded += t->offloaded();
        n.peer += t->peer_lookups();
        n.files += t->file_lookups();
    }
    return n;
}

std::vector<model::ModelSession::CardExperts> tier_cards(Tiers tiers) {
    std::vector<model::ModelSession::CardExperts> out;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        for (const ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
    }
    return out;
}

bool tier_map(Tiers tiers, int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    bool any = false;
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> lookups;
    for (ExpertTier* t : tiers) {
        if (!t) continue;
        std::vector<uint8_t> c_home;
        std::vector<uint32_t> c_look;
        t->expert_pairs(c_home, c_look);
        pair_home.insert(pair_home.end(), c_home.begin(), c_home.end());
        lookups.insert(lookups.end(), c_look.begin(), c_look.end());
        any = true;
    }
    total = (int64_t) pair_home.size();
    expert_map_build(pair_home, lookups, homes, routed);   // one map over the tiers' pairs in layer order
    return any;
}

std::string tier_info_words(Tiers tiers, const std::string& kv) {
    int64_t slots = 0, primary = 0, ram_mib = 0;
    program::ExpertSpill spill{};
    bool any = false;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        slots += (int64_t) t->gpu_slots();
        primary += (int64_t) t->slots();
        ram_mib += t->ram_bytes() >> 20;
        spill.experts += t->spill().experts;
        spill.total += t->spill().total;
        spill.bytes += t->spill().bytes;
        any = true;
    }
    if (!any) return {};
    return "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
           " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill);
}

void ExpertTier::report(const char* tag) const {
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_;
    if (n == 0) return;
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%, home claims %lld, peer moves %lld, peer up %lld", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed), (long long) promoted_home_, (long long) promoted_peer_,
                 (long long) upgraded_peer_);
    if (const kernels::cpu::ExpertPool* pl = pool(); pl && pl->multi_bytes > 0) {
        const double ms = pl->ms_multi_gu + pl->ms_multi_down;
        basalt::log::info(s_.area.c_str(), "TIER %s: the CPU pool's batches: %.0f MB in %.1f ms, %.1f GB/s", tag,
                          (double) pl->multi_bytes / 1e6, ms, (double) pl->multi_bytes / 1e6 / (ms > 0 ? ms : 1e-9));
        if (const auto& r = pl->runs; r.n > 0)
            basalt::log::info(s_.area.c_str(), "TIER %s: lab batches: %lld of %.2f experts and %.2f rows, %.0f us each to the last task's end (%.0f until the host was through), %.1f GB/s; under 100 us %lld, 200 %lld, 300 %lld, 500 %lld, 1000 %lld, longer %lld; %.1f of %.1f tasks a batch done for the other pool",
                              tag, (long long) r.n, (double) r.experts / r.n, (double) r.rows / r.n, 1e3 * r.ms / r.n, 1e3 * r.host_ms / r.n, (double) pl->multi_bytes / 1e6 / std::max(1e-9, r.ms), (long long) r.by[0], (long long) r.by[1],
                              (long long) r.by[2], (long long) r.by[3], (long long) r.by[4], (long long) r.by[5], (double) pl->helped() / r.n, (double) r.tasks / r.n);
        if (pl->live_on()) {
            const auto& c = pl->live_count;
            const auto jobs = [&](int i) { return 100.0 * (double) c.jobs[i] / (double) std::max<int64_t>(1, c.jobs[0] + c.jobs[1] + c.jobs[2] + c.jobs[3]); };
            const auto speed = [&](int i) { return (double) c.bytes[i] / 1e6 / (c.ms[i] > 0 ? c.ms[i] : 1e-9); };
            basalt::log::info(s_.area.c_str(), "TIER %s: lab warm: batches not read ahead %lld (%.0f MB, %.1f GB/s), in part %lld (%.0f MB, %.1f GB/s), read ahead %lld (%.0f MB, %.1f GB/s); %.0f MB read ahead, %.0f MB of them used; of the experts %.0f%% not named, %.0f%% named and not begun, %.0f%% read in part, %.0f%% read", tag,
                              (long long) c.n[0], (double) c.bytes[0] / 1e6, speed(0), (long long) c.n[1], (double) c.bytes[1] / 1e6, speed(1), (long long) c.n[2], (double) c.bytes[2] / 1e6, speed(2),
                              (double) c.read / 1e6, (double) c.used / 1e6, jobs(0), jobs(1), jobs(2), jobs(3));
        }
    }
    if (ready_ && ready_->uses() > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: ready experts: %.1f%% of %lld CPU experts from bit planes, %.1f%% written", tag,
                          100.0 * (double) ready_->hits() / (double) ready_->uses(), (long long) ready_->uses(),
                          100.0 * (double) ready_->fills() / (double) ready_->uses());
    // The join may already have waited for CPU rows. This counts only time spent polling each peer stream.
    for (const auto& peer : peers_) {
        if (peer && peer->ms_wait > 0)
            basalt::log::info(s_.area.c_str(), "TIER %s: host wait for peer GPU %d stream: %.1f ms", tag, peer->device(), peer->ms_wait);
    }
    if (reads_.is_open())
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read into %s (%s)", tag, (long long) read_,
                          direct_vram_ssd_ ? "the staging ring" : visit_reads_ ? "the RAM tier by the windows" : "the RAM tier",
                          reads_.unbuffered() ? "unbuffered" : "through the file cache");
    if (const std::string drives = platform::LabMirror::get().line(); !drives.empty()) basalt::log::info(s_.area.c_str(), "TIER %s: lab mirror: %s", tag, drives.c_str());
    if (heated_ + heated_card_ > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: lab heat: %lld experts of prompts kept on the card, %lld in RAM", tag, (long long) heated_card_, (long long) heated_);
    if (looks_ahead())
        basalt::log::info(s_.area.c_str(), "TIER %s: lab early: %lld experts read ahead, %lld of them asked for (%lld still on their way), %lld found no free reader", tag,
                          (long long) early_reads_, (long long) early_used_, (long long) early_met_, (long long) unlearned_);
    if (core::LabQueueReads::order() > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: lab order: %lld sure reads and %lld patient ones asked for; %lld experts kept their place that way", tag,
                          (long long) asked_[0], (long long) asked_[1], (long long) stayed_);
    if (wait_[0].n + wait_[1].n + wait_[2].n > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: lab waits: %ld for an expert nobody had named (%ld experts), %.2f ms each; %ld for one a map had named (%ld), %.2f ms; %ld for one a look ahead had named (%ld), %.2f ms", tag, wait_[0].n,
                          wait_[0].experts, wait_[0].ms / std::max(1L, wait_[0].n), wait_[1].n, wait_[1].experts, wait_[1].ms / std::max(1L, wait_[1].n), wait_[2].n, wait_[2].experts, wait_[2].ms / std::max(1L, wait_[2].n));
    if (!wait_by_.empty()) {
        std::string by;
        for (int l = 0; l < n_layers_; ++l) by += " " + std::to_string((int) wait_by_[(size_t) l * 2]) + "+" + std::to_string((int) wait_by_[(size_t) l * 2 + 1]);
        basalt::log::info(s_.area.c_str(), "TIER %s: lab waits by layer, ms, not named + named:%s", tag, by.c_str());
    }
    if (learning())
        basalt::log::info(s_.area.c_str(), "TIER %s: lab learn: %lld experts read behind the decode, %lld wishes found every reader busy", tag,
                          (long long) learned_, (long long) unlearned_);
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && basalt::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            basalt::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
    if (c[0] > 0 && c[6] > 0)   // lab: LAB_WAIT (route_by_weight counts it, route_tail_skip does not)
        basalt::log::info(s_.area.c_str(), "TIER %s: lab: the entries left out carried %.2f%% of the routed weight", tag, 100.0 * (double) c[6] * 1e-6 / ((double) c[0] / s_.top_k));
}

}  // namespace basalt::core
