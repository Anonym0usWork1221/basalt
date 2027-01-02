// ExpertPool worker affinity and cache-local warming.
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/pool_balance.hpp"
#include "basalt/log.hpp"

namespace basalt::kernels::cpu {

bool ExpertPool::split_by_groups(const std::vector<std::vector<int>>& groups, const std::vector<std::vector<int>>& cores) {
    const int G = (int) groups.size();
    if (G < 2 || G > kMaxGroups || n_ < G || (!cores.empty() && cores.size() != groups.size())) return false;
    for (const auto& c : cores)
        if (c.empty()) return false;
    int max_cpu = 0;
    for (const auto& g : groups) {
        if (g.empty()) return false;
        for (int c : g) max_cpu = (std::max)(max_cpu, c);
    }
    std::vector<int> cg((size_t) max_cpu + 1, -1);
    for (int g = 0; g < G; ++g)
        for (int c : groups[(size_t) g]) cg[(size_t) c] = g;
    idle_stop();
    wait_parked("before pinning the workers to their groups");
    std::vector<int> wg((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        wg[(size_t) i] = i % G;
        std::vector<int> on = groups[(size_t) (i % G)];
        if (!cores.empty()) on = {cores[(size_t) (i % G)][(size_t) (i / G) % cores[(size_t) (i % G)].size()]};
        if (!basalt::platform::pin_thread_to_cpus(threads_[(size_t) i], on)) {
            basalt::log::warn("basalt", "expert pool: cannot pin worker %d to its L3 group", i);
            return false;
        }
    }
    cpu_group_ = std::move(cg);
    worker_group_ = std::move(wg);
    n_groups_ = G;
    return true;
}

int ExpertPool::group_here() const {
    const int c = basalt::platform::current_cpu();
    return c >= 0 && c < (int) cpu_group_.size() && cpu_group_[(size_t) c] >= 0 ? cpu_group_[(size_t) c] : 0;
}

void ExpertPool::warm_clear(int list, bool mine) {
    WarmList& w = warm_[list];
    w.skip = !mine && !batch_gate_.try_acquire();
    if (w.skip) return;   // the other driver's batch
    idle_stop();
    for (int g = 0; g < n_groups_; ++g) {
        w.spans[g].clear();
        w.next[g].store(0, std::memory_order_relaxed);
    }
    w.pool = this;
    if (!mine) batch_gate_.release();
}

void ExpertPool::warm_expert(const NativeFmt& f, const uint8_t* blob, int list) {
    WarmList& w = warm_[list];
    if (w.skip) return;
    constexpr uint64_t kChunk = 64u << 10;   // a worker's claim
    const auto add = [&](int g, const uint8_t* p, uint64_t n) {
        for (uint64_t o = 0; o < n; o += kChunk) w.spans[g].push_back({p + o, (uint32_t) (std::min)(kChunk, n - o)});
    };
    for (int g = 0; g < n_groups_; ++g) {
        int flo = 0, fhi = 0, dlo = 0, dhi = 0;
        group_rows(g, n_groups_, (int) f.n_ff, flo, fhi);
        group_rows(g, n_groups_, (int) f.n_embd, dlo, dhi);
        if (f.relu2_cap <= 0.f) add(g, blob + (size_t) flo * f.gu_row, (uint64_t) (fhi - flo) * f.gu_row);   // gateless: no gate rows
        add(g, blob + f.up_off + (size_t) flo * f.up_row, (uint64_t) (fhi - flo) * f.up_row);
        add(g, blob + f.down_off + (size_t) dlo * f.d_row, (uint64_t) (dhi - dlo) * f.d_row);
    }
}

void ExpertPool::warm_start(int list) {
    WarmList& w = warm_[list];
    if (n_groups_ < 1 || w.skip) return;
    bool any = false;
    for (int g = 0; g < n_groups_ && !any; ++g) any = w.next[g].load(std::memory_order_relaxed) < (int) w.spans[g].size();
    if (!any || n_ == 1 || !batch_gate_.try_acquire()) return;   // nothing left to read, or the other driver's batch
    idle_start_locked(&ExpertPool::warm_work, &w, 0);
    batch_gate_.release();
}

// A parked worker's warm work: its group's spans, a claim at a time, one load a cache line, until they run out or the
// pool stops the work (checked every 4 KiB).
void ExpertPool::warm_work(void* ctx, int, int, const std::atomic<bool>& stop) {
    WarmList& w = *(WarmList*) ctx;
    ExpertPool& pool = *w.pool;
    const int g = pool.group_here();
    const std::vector<WarmSpan>& sp = w.spans[g];
    uint64_t acc = 0;
    for (;;) {
        const int i = w.next[g].fetch_add(1, std::memory_order_relaxed);
        if (i >= (int) sp.size()) break;
        const uint8_t* p = sp[(size_t) i].p;
        const uint32_t n = sp[(size_t) i].n;
        for (uint32_t o = 0; o < n; o += 4096) {
            if (stop.load(std::memory_order_relaxed)) {
                pool.warm_sink_.fetch_add(acc, std::memory_order_relaxed);
                return;
            }
            const uint32_t end = (std::min)(n, o + 4096);
            for (uint32_t q = o; q < end; q += 64) acc += *(const volatile uint8_t*) (p + q);
        }
    }
    pool.warm_sink_.fetch_add(acc, std::memory_order_relaxed);
}

void ExpertPool::read_ahead() {
    if (live_on_.load(std::memory_order_acquire) || n_groups_ > 1) return;
    worker_group_.assign((size_t) n_, std::max(pair_rank_, 0));
    live_.reset(new LiveList[2]);
    for (int l = 0; l < 2; ++l) {
        for (int g = 0; g < live_groups(); ++g) live_[l].ring[g].resize(kLiveRing);
        live_[l].item.reset(new LiveItem[kLiveItems]);
    }
    live_on_.store(true, std::memory_order_release);
}

void ExpertPool::live_begin(int list, int layer, int most) {
    LiveList& w = live_[list];
    for (int g = 0; g < live_groups(); ++g) w.next[g].v.store(w.tail[g].v.load(std::memory_order_relaxed), std::memory_order_release);
    w.from = w.items, w.most = most;
    w.at.store(layer, std::memory_order_relaxed);
    w.to.v.store(w.from + (uint32_t) most, std::memory_order_release);
}

void ExpertPool::live_add(int list, int layer, const NativeFmt& f, const uint8_t* blob) {
    LiveList& w = live_[list];
    const uint32_t id = w.items;
    LiveItem& it = w.item[id % kLiveItems];
    live_count.read += (int64_t) it.so_far() * kLivePiece;
    it.blob = blob, it.layer = layer, it.pieces = 0;
    for (LiveWord& w : it.read) w.v.store(0, std::memory_order_relaxed);
    for (int g = 0; g < live_groups(); ++g) {
        uint32_t t = w.tail[g].v.load(std::memory_order_relaxed);
        it.first[g] = t;
        const uint32_t room = kLiveRing - (t - w.next[g].v.load(std::memory_order_acquire));
        if (room < f.bytes / kLivePiece + 8) continue;   // more than the ring takes: it goes without
        const auto add = [&](const uint8_t* p, uint64_t n) {
            for (uint64_t o = 0; o < n; o += kLivePiece, ++t, ++it.pieces) w.ring[g][t % kLiveRing] = {p + o, (uint32_t) (std::min)((uint64_t) kLivePiece, n - o), id};
        };
        int flo = 0, fhi = 0, dlo = 0, dhi = 0;
        group_rows(g, live_groups(), (int) f.n_ff, flo, fhi);
        group_rows(g, live_groups(), (int) f.n_embd, dlo, dhi);
        if (f.relu2_cap <= 0.f) add(blob + (size_t) flo * f.gu_row, (uint64_t) (fhi - flo) * f.gu_row);
        add(blob + f.up_off + (size_t) flo * f.up_row, (uint64_t) (fhi - flo) * f.up_row);
        add(blob + f.down_off + (size_t) dlo * f.d_row, (uint64_t) (dhi - dlo) * f.d_row);
        w.tail[g].v.store(t, std::memory_order_release);
    }
    ++w.items;
}

void ExpertPool::live_reach(int list, int layer) {
    LiveList& w = live_[list];
    while (w.from != w.items && w.item[w.from % kLiveItems].layer < layer) ++w.from;
    w.at.store(layer, std::memory_order_relaxed);
    for (int g = 0; g < live_groups(); ++g) {   // on to the first piece that is still of use
        const uint32_t first = w.from == w.items ? w.tail[g].v.load(std::memory_order_relaxed) : w.item[w.from % kLiveItems].first[g];
        uint32_t i = w.next[g].v.load(std::memory_order_acquire);
        while ((int32_t) (first - i) > 0 && !w.next[g].v.compare_exchange_weak(i, first, std::memory_order_acq_rel, std::memory_order_acquire)) {}
    }
    w.to.v.store(w.from + (uint32_t) w.most, std::memory_order_release);
}

// A look at the two lists: false when neither has a piece for the group. `seen`: a parked worker's epoch: it leaves the lists alone while a batch is at work (its last tasks need the
// memory) and ends for the next one; a reader (null) goes on.
// `theirs` (LAB_TENSOR_HALVES): the other pool's epoch: its lists count as well, and a batch of its own ends the reading too.
bool ExpertPool::live_piece(int g, uint32_t seen, const uint32_t* theirs) {
    if (batch_held_.load(std::memory_order_acquire)) return false;
    ExpertPool* const other = helps_.load(std::memory_order_acquire);
    if (other != nullptr && other->batch_held_.load(std::memory_order_acquire)) return false;   // LAB_TENSOR: the memory is that batch's
    int best = -1, near = 1 << 30;
    uint32_t at = 0;
    LivePiece p{};
    const bool both = theirs != nullptr && other != nullptr && other->live_on_.load(std::memory_order_acquire);
    for (int l = 0; l < (both ? 4 : 2); ++l) {
        LiveList& w = l < 2 ? live_[l] : other->live_[l - 2];
        const uint32_t i = w.next[g].v.load(std::memory_order_acquire);
        if (i == w.tail[g].v.load(std::memory_order_acquire)) continue;
        const LivePiece q = w.ring[g][i % kLiveRing];
        if ((int32_t) (q.item - w.to.v.load(std::memory_order_acquire)) >= 0) continue;
        const int d = w.item[q.item % kLiveItems].layer - w.at.load(std::memory_order_relaxed);
        if (d < near) near = d, best = l, at = i, p = q;
    }
    if (best < 0) return false;
    LiveList& w = best < 2 ? live_[best] : other->live_[best - 2];
    if (!w.next[g].v.compare_exchange_strong(at, at + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) return true;   // another worker took it: look again
    for (uint32_t o = 0; o < p.n; o += 512) {
        if (epoch_.load(std::memory_order_relaxed) != seen || (both && other->epoch_.load(std::memory_order_relaxed) != *theirs)) return true;
        const uint32_t end = (std::min)(p.n, o + 512);
        for (uint32_t q = o; q < end; q += 64) (void) *(const volatile uint8_t*) (p.p + q);
    }
    w.item[p.item % kLiveItems].read[g].v.fetch_add(1, std::memory_order_relaxed);
    return true;
}

double ExpertPool::live_seen(int list, const uint8_t* blob) const {
    const LiveList& w = live_[list];
    const uint32_t have = w.items, far = (std::min)(have, have - w.from + 12);   // (from the pool a glance, for the count alone: a driver may have gone on to its next layer)
    double part = -1;
    for (uint32_t b = 1; b <= far && b < kLiveItems / 2; ++b) {
        const LiveItem& it = w.item[(have - b) % kLiveItems];
        if (it.blob == blob && it.pieces > 0) part = (std::max)(part, (double) it.so_far() / it.pieces);
    }
    return part;
}

// How much of a batch had been read ahead: 0 none, 1 a part, 2 over 90%.
int ExpertPool::live_class(const ExpertJobMulti* jobs, int n) {
    double all = 0, read = 0;
    for (int e = 0; e < n; ++e) {
        const double seen = (std::max)(live_seen(0, jobs[e].blob), live_seen(1, jobs[e].blob));
        all += 1, read += (std::max)(0.0, seen);
        ++live_count.jobs[seen < 0 ? 0 : seen < 0.05 ? 1 : seen < 0.95 ? 2 : 3];
    }
    live_count.used += (int64_t) (read * (double) nfmt_->bytes);
    return read < 0.1 * all ? 0 : read < 0.9 * all ? 1 : 2;
}

// lab: LAB_TENSOR: two pools at work at once, each on its own half of the processor.
void ExpertPool::stand_on(const std::vector<int>& cores) {
    for (size_t i = 0; i < threads_.size() && !cores.empty(); ++i) (void) basalt::platform::pin_thread_to_cpus(threads_[i], {cores[i % cores.size()]});
}

void ExpertPool::halves(int rank) { pair_rank_ = rank; }

// The gate and up rows of this cache's half of both batches first (this pool's, then the other's: the cards wait for the later one), then the down rows of its half, then whatever the other cache has left, in the same order.
// A host's thread takes its own batch's tasks alone: its card waits for that one. A claim that succeeds names a batch at work, whose description stands until the task is done; `gu_tasks_` may be an older batch's, which only changes the order.
bool ExpertPool::pair_task(bool host) {
    ExpertPool* const both[2] = {this, host ? nullptr : helps_.load(std::memory_order_acquire)};
    for (int k = 0; k < 4; ++k) {
        const int g = k < 2 ? pair_rank_ : 1 - pair_rank_;
        for (ExpertPool* const p : both) {
            if (p == nullptr) continue;
            const uint32_t e = p->epoch_.load(std::memory_order_acquire);
            const int i = claim_from(p->ghead_[g].h, e, k % 2 == 0 ? p->gu_tasks_.load(std::memory_order_relaxed) : 0xffffu);
            if (i < 0) continue;
            p->run_group_task(g, i, e);
            p->task_done();
            if (p != this) helped_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}

void ExpertPool::help(std::shared_ptr<ExpertPool> other) {
    helps_.store(nullptr, std::memory_order_seq_cst);
    if (other_) std::this_thread::sleep_for(std::chrono::milliseconds(5));   // a worker that has just read the pointer is through with it
    other_ = std::move(other);
    helps_.store(other_.get(), std::memory_order_seq_cst);
}

// A claim succeeds only for the batch it names, and the other pool's host keeps a batch as it is until every claimed task is done: whoever claims may be any thread.
void ExpertPool::lend(ExpertPool& other, uint32_t own, uint32_t& theirs) {
    const uint32_t e = other.epoch_.load(std::memory_order_acquire);
    if (e == theirs) return;
    theirs = e;
    if (other.mode_.load(std::memory_order_acquire) != 8) return;
    int64_t n = 0;
    while (epoch_.load(std::memory_order_acquire) == own) {
        const int i = other.claim(e);
        if (i < 0) break;
        other.fused_task(i);
        other.task_done();
        ++n;
    }
    if (n > 0) helped_.fetch_add(n, std::memory_order_relaxed);
}

}  // namespace basalt::kernels::cpu
