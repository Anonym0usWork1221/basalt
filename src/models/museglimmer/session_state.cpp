// src/models/museglimmer/session_state.cpp - a Muse Glimmer session's state out of the forward: the rings' checkpoints, the
// global layers' cells, the KV pool's growth and trim.
#include "models/museglimmer/session_internal.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

namespace basalt::models::museglimmer {

namespace {

// A cell holds every head's codes, then every head's scales; a card's half cell holds only its own heads'.
struct CellParts {
    size_t code = 0;
    size_t scale = 0;
};

CellParts cell_parts(KvType t, int hd) {
    return {t == KvType::N4 ? (size_t) hd / 2 : (size_t) hd * (size_t) kv_elem_bytes(t),
            t == KvType::I8 ? (size_t) (hd / kKvGroup) * 2 : t == KvType::N4 ? (size_t) hd / kKvGroup4 : 0};
}

/// What a card holds of a cell cut over two: `n` bytes at `half` of its own cell, at `full` of the whole one.
struct HalfPart {
    size_t half = 0, full = 0, n = 0;
};

/// Rows [at, at + n) of a layer's whole cells (`row` bytes each) in the host image `buf`, their `part`s to or from `p`, `used` bytes
/// a row there. The image's segments end anywhere in a cell.
template <bool kOut, class Buffer>
bool move_halves(Buffer& buf, size_t row, const HalfPart (&part)[2], uint8_t* p, size_t used, int64_t at, int64_t n) {
    return buf.visit((size_t) at * row, (size_t) n * row, [&](auto* seg, size_t bytes, size_t from) {
        const size_t end = from + bytes;
        for (size_t c = from / row; c * row < end; ++c) {
            const size_t cell = c * row;
            uint8_t* const h = p + (c - (size_t) at) * used;
            for (const HalfPart& s : part) {
                const size_t a = std::max(cell + s.full, from), b = std::min(cell + s.full + s.n, end);
                if (a >= b) continue;
                uint8_t* const mine = h + s.half + (a - cell - s.full);
                if constexpr (kOut) std::memcpy(seg + (a - from), mine, b - a);
                else std::memcpy(mine, seg + (a - from), b - a);
            }
        }
        return true;
    });
}

/// Zeros in rows [at, at + n) of the whole cells from byte `used` of each on.
bool zero_tails(core::ConversationBuffer& buf, size_t row, size_t used, int64_t at, int64_t n) {
    for (int64_t c = at; c < at + n; ++c)
        if (!buf.visit((size_t) c * row + used, row - used, [](uint8_t* p, size_t k, size_t) { std::memset(p, 0, k); return true; })) return false;
    return true;
}
bool zero_tails(const core::ConversationBuffer&, size_t, size_t, int64_t, int64_t) { return true; }

/// Runs fn(card) for both cards at once, each on its device; false when one says so or throws.
template <class Fn>
bool on_both_cards(const int (&device)[2], const Fn& fn) {
    bool ok[2] = {};
    const auto run = [&](int card) {
        try {
            const core::OnDevice on(device[card]);
            ok[card] = fn(card);
        } catch (const std::exception&) {
            ok[card] = false;
        }
    };
    std::thread other(run, 1);
    run(0);
    other.join();
    return ok[0] && ok[1];
}

}  // namespace

size_t Session::running_bytes() const {
    size_t n = 0;
    if (m_.tensor()) {
        for (int l = 0; l < g_.n_layers; ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) g_.window * (size_t) caches_[(size_t) l].cs;
                n += (size_t) g_.window * (size_t) tensor_caches_[(size_t) l].cs;
                break;
            }
        return n;
    }
    for (int c = 0; c < m_.cut().cards(); ++c)   // a card's rings in one range
        for (int l = m_.cut().begin(c); l < m_.cut().end(c); ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) g_.window * (size_t) caches_[(size_t) l].cs;
                break;
            }
    return n;
}

// A checkpoint is each card's rings as they lie, its layers side by side in a cell: over other cards the same number of bytes
// is another order. One card's is a cut nowhere: a file without words may be a split's from before there were any.
bool Session::disk_identity_extra(std::string& out) const {
    out = m_.tensor() ? "rings halves" : "rings cut";
    for (int c = 1; !m_.tensor() && c < m_.cut().cards(); ++c) out += " " + std::to_string(m_.cut().begin(c));
    return true;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > g_.chunk)
        return {model::Status::Error, "museglimmer: the rings have moved on more than " + std::to_string(g_.chunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "museglimmer: a checkpoint past the session's position"};
    st.peer_regions.clear();
    st.further.clear();
    for (int card = 0; card < m_.cards(); ++card) {
        // a later card's rings: the first one's in peer_regions, the rest's in further
        std::vector<core::DeviceRegion> regions;
        bool rings_done = false;
        const int l0 = m_.tensor() ? 0 : m_.cut().begin(card);
        const int l1 = m_.tensor() ? g_.n_layers : m_.cut().end(card);
        const std::vector<SegKv>& src = m_.tensor() && card == 1 ? tensor_caches_ : caches_;
        for (int l = l0; l < l1; ++l)
            if (g_.swa[(size_t) l]) {
                const SegKv& c = src[(size_t) l];
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
                if (pos < g_.window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                    regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                regions.push_back({base, (size_t) (w - run) * c.cs});
            }
        if (card == 0) {
            st.regions.insert(st.regions.end(), regions.begin(), regions.end());
        } else if (card == 1) {
            st.peer_regions = std::move(regions);
            st.peer_stream = m_.tensor() ? sh_->tensor->stream1 : sh_->split->cards[1].stream;
            st.peer_device = m_.device_of(1);
        } else {
            core::RunningState::LaterCard later;
            later.regions = std::move(regions);
            later.stream = sh_->split->cards[(size_t) card].stream;
            later.device = m_.device_of(card);
            st.further.push_back(std::move(later));
        }
    }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    keep_before(pos);
    mirrored_ = 0;
    cells_valid_ = std::min(cells_valid_, std::max<int64_t>(pos, 0));
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    const bool was_stale = stale_;
    stale_ = false;
    if (was_stale) draft_reset(pos);
    else if (ds_) note_rewind(*ds_, pos);   // restore_cells already reset a parked or swapped slot
    return {};
}

bool Session::cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const {
    if (&from == this || &from.m_ != &m_ || from.stale_ || positions < 0 || positions > m_.context() ||
        positions > from.cells_valid_ || caches_.size() != from.caches_.size() ||
        pooled_.size() != from.pooled_.size() || pooled_.size() != (size_t) m_.cards())
        return false;
    for (int c = 0; c < m_.cards(); ++c) {
        if (!pooled_[(size_t) c].usable() || !from.pooled_[(size_t) c].usable()) return false;
        if (!from.pooled_[(size_t) c].empty() && positions > from.pooled_[(size_t) c].backed()) return false;
    }
    const auto card_stream = [](const Session& s, int c) -> cudaStream_t {
        if (c == 0) return s.stream_;
        if (s.sh_ && s.sh_->tensor) return s.sh_->tensor->stream1;
        return s.sh_ && s.sh_->split && (size_t) c < s.sh_->split->cards.size()
            ? s.sh_->split->cards[(size_t) c].stream
            : nullptr;
    };
    plan.add_stream(m_.device_of(0), stream_);
    plan.add_stream(m_.device_of(0), from.stream_);
    for (const Session* owner : {this, &from}) {
        if (!owner->sh_) continue;
        if (cudaStream_t bs = owner->sh_->prompt.beside_stream()) plan.add_stream(m_.device_of(0), bs);
        if (!owner->sh_->split) continue;
        const SplitShared& sp = *owner->sh_->split;
        if (sp.stage0_stream) plan.add_stream(m_.device_of(0), sp.stage0_stream);
        if (sp.head_stream) plan.add_stream(m_.device_of(0), sp.head_stream);
        for (int c = 1; c < m_.cut().cards(); ++c)
            if ((size_t) c < sp.cards.size() && sp.cards[(size_t) c].stream)
                plan.add_stream(m_.device_of(c), sp.cards[(size_t) c].stream);
    }
    std::string err;
    if (m_.tensor()) {   // each card has half of every cell, and a position's of all global layers lie side by side: one run a card
        size_t l = 0;
        while (g_.swa[l]) ++l;
        for (int c = 0; c < m_.cards(); ++c) {
            const SegKv& a = (c ? tensor_caches_ : caches_)[l];
            const SegKv& b = (c ? from.tensor_caches_ : from.caches_)[l];
            if (a.cs <= 0 || a.cs != b.cs || a.cap != b.cap || positions > a.cap) return false;
            plan.contiguous(a.k, b.k, (size_t) (positions * a.cs), m_.device_of(c), card_stream(*this, c), card_stream(from, c));
        }
        return plan.valid(err);
    }
    const size_t row = cell_bytes();
    for (int l = 0; l < g_.n_layers; ++l) {
        const SegKv& a = caches_[(size_t) l];
        const SegKv& b = from.caches_[(size_t) l];
        if (a.cap != b.cap || a.cs != b.cs || a.vcs != b.vcs) return false;
        if (g_.swa[(size_t) l]) continue;   // window cells are restored from the checkpoint's rings
        if (positions > a.cap) return false;
        const int c = m_.card_of(l);
        const int dev = m_.device_of(c);
        const cudaStream_t to_s = card_stream(*this, c), from_s = card_stream(from, c);
        if (!to_s || !from_s) return false;
        plan.rows(a.k, b.k, row, positions, a.cs, b.cs, dev, to_s, from_s);
        plan.rows(a.v, b.v, row, positions, a.vcs, b.vcs, dev, to_s, from_s);
    }
    return plan.valid(err);
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    return src != nullptr && cells_plan(*src, positions, plan);
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    const auto* src = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    if (src == nullptr || !cells_plan(*src, positions, plan))
        return {model::Status::Refused, "museglimmer: incompatible positional caches"};
    std::string err;
    if (!plan.drain(err) || !tensor_sync()) {
        cells_valid_ = 0;
        stale_ = true;
        return {model::Status::Error, "museglimmer: " + err};
    }
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    keep_before(0);
    mirrored_ = 0;
    cells_valid_ = 0;
    draft_reset(positions);
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "museglimmer: " + err};
    }
    stale_ = false;
    cells_valid_ = positions;
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += 2 * (size_t) positions * cell_bytes();
    return n;
}

// A global layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
int64_t Session::reusable_prefix(int64_t positions, const core::ConversationKvReuse& reuse) const {
    if (!reuses_restored_cells() || positions <= 0 || positions > m_.context() || restored_tokens_ <= 0 ||
        reuse.unchanged_tokens <= 0 || reuse.unchanged_tokens > reuse.captured_tokens ||
        reuse.captured_tokens > m_.context() || !reuse.stages.empty() || reuse.kv.empty() ||
        restored_image_ != reinterpret_cast<uintptr_t>(reuse.kv.data())) return 0;
    const size_t run = (size_t) reuse.captured_tokens * cell_bytes();
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        if (i >= reuse.kv.size()) return 0;
        const auto& k = reuse.kv[i++];
        const LayerShape s = g_.shape(l);
        if (k.format != cell_format() || k.page_size != 1 || k.cells != reuse.captured_tokens ||
            k.heads != s.n_kv || k.head_dim != s.hd || k.k.size() != run || k.v.size() != run ||
            !k.k_scale.empty() || !k.v_scale.empty() || !k.pooled.empty()) return 0;
    }
    return i == reuse.kv.size() ? std::min({positions, restored_tokens_, reuse.unchanged_tokens}) : 0;
}

size_t Session::cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const {
    if (!reuse) return cells_bytes(positions);
    if (!reusable_prefix(positions, *reuse)) return SIZE_MAX;
    const size_t run = (size_t) positions * cell_bytes();
    size_t peak = reuse->bytes();
    for (const auto& k : reuse->kv) {
        for (const auto* b : {&k.k, &k.v}) {
            const size_t now = b->bytes(), next = b->allocation_peak(run, true);
            if (next == SIZE_MAX || next < now || next - now > SIZE_MAX - peak) return SIZE_MAX;
            peak += next - now;
        }
    }
    return peak;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_global(kv, positions, nullptr, nullptr);
}

model::Result Session::save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                         core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    return save_global(kv, positions, &reuse, reused_bytes);
}

model::Result Session::save_global(std::vector<core::ConversationKv>& kv, int64_t positions,
                                  core::ConversationKvReuse* reuse, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: stream failed before transferring global KV"};
    if (!split_sync() || !tensor_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    const int64_t prefix = reuse ? reusable_prefix(positions, *reuse) : 0;
    const size_t skip = (size_t) prefix * cell_bytes();
    if (skip) {
        if (&kv != &reuse->kv) kv = std::move(reuse->kv);
        reuse->unchanged_tokens = prefix;
        restored_tokens_ = 0;
    } else {
        if (reuse) *reuse = {};
        kv.clear();
    }
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        core::ConversationKv& k = skip ? kv[i] : kv.emplace_back();
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(skip, to.size() - skip, [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run, nullptr, skip != 0);
        k.v.resize_for_overwrite(run, nullptr, skip != 0);
        if (!m_.tensor()) {
            const core::OnDevice on(m_.device_of(m_.card_of(l)));   // [split] the cells' card: its pool maps them for it alone
            if (!down(caches_[(size_t) l].k, k.k) || !down(caches_[(size_t) l].v, k.v))
                return {model::Status::Error, "museglimmer: reading a cache back failed"};
        }
        ++i;
    }
    // [tensor] the cards' halves are joined anew: nothing is kept (reuses_restored_cells), so `skip` is 0
    if (m_.tensor() && !tensor_cells<true>(kv, positions)) return {model::Status::Error, "museglimmer: reading a cache back failed"};
    if (reused_bytes) *reused_bytes = 2 * i * skip;
    return {};
}

// [tensor] Every global layer's cells between the image and the cards, each card's half of the heads on a thread of its own: a cell
// holds every head's codes, then every head's scales, then zeros up to its size.
template <bool kSave, class Image>
bool Session::tensor_cells(Image& kv, int64_t positions) {
    if (g_.n_kv % 2 != 0) return false;
    const CellParts part = cell_parts(layer_kv(m_.kv_type(), false), g_.hd);
    const size_t codes = (size_t) g_.n_kv / 2 * part.code, scales = (size_t) g_.n_kv / 2 * part.scale, row = cell_bytes(), used = codes + scales;
    return on_both_cards({m_.device_of(0), m_.device_of(1)}, [&](int card) {
        const HalfPart mine[2] = {{0, (size_t) card * codes, codes}, {codes, 2 * codes + (size_t) card * scales, scales}};
        size_t i = 0;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (g_.swa[(size_t) l]) continue;
            const SegKv& c = (card == 0 ? caches_ : tensor_caches_)[(size_t) l];
            const auto move = [&](void* dev, auto& image) {
                bool ok = true;
                const auto host = [&](uint8_t* p, int64_t at, int64_t n) {
                    ok = move_halves<kSave>(image, row, mine, p, used, at, n) && ok;
                    if (kSave && card == 0 && row > 2 * used) ok = zero_tails(image, row, 2 * used, at, n) && ok;
                };
                return core::cells_move(static_cast<uint8_t*>(dev), used, c.cs, positions, kSave, host) && ok;
            };
            if (!move(c.k, kv[i].k) || !move(c.v, kv[i].v)) return false;
            ++i;
        }
        return true;
    });
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    keep_before(0);
    mirrored_ = 0;
    cells_valid_ = 0;
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: stream failed before restoring global KV"};
    draft_reset(positions);
    if (!split_sync() || !tensor_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || kv[i].v.size() < run)
            return {model::Status::Error, "museglimmer: a parked conversation has other caches"};
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        if (!m_.tensor()) {
            const core::OnDevice on(m_.device_of(m_.card_of(l)));
            if (!up(caches_[(size_t) l].k, kv[i].k) || !up(caches_[(size_t) l].v, kv[i].v))
                return {model::Status::Error, "museglimmer: writing a cache back failed"};
        }
        ++i;
    }
    if (m_.tensor() && !tensor_cells<false>(kv, positions)) return {model::Status::Error, "museglimmer: writing a cache back failed"};
    cells_valid_ = positions;
    if (reuses_restored_cells()) {
        restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
        restored_tokens_ = positions;
    }
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    for (int c = 0; c < m_.cards(); ++c) {   // each card's layers from its own pool
        bool refused = false;
        std::string err;
        const core::OnDevice on(m_.device_of(c));
        if (!pooled_[(size_t) c].back(std::min<int64_t>(positions, m_.context()), m_.kv_pool(c), m_.clear_stream(c), refused, err))
            return {refused ? model::Status::Refused : model::Status::Error, "museglimmer: " + err};
    }
    return {};
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::clear_graphs() {
    graphs_.clear();
    direct_.clear();
    nocapture_.clear();
    split_graphs_.clear();
    drop_draft_graphs();
    heads_.reset();
    mirrored_ = 0;
    tried_heads_ = false;
}

void Session::evict_graphs(uint64_t keep_bucket) {
    for (auto it = graphs_.begin(); it != graphs_.end();) {
        if (((it->first >> 40) & 0x3fffffull) != keep_bucket) it = graphs_.erase(it);
        else ++it;
    }
    for (auto it = direct_.begin(); it != direct_.end();) {
        if (((*it >> 40) & 0x3fffffull) != keep_bucket) it = direct_.erase(it);
        else ++it;
    }
}

void Session::kv_trim(int64_t positions) {
    keep_before(positions);
    mirrored_ = std::clamp<int64_t>(positions, 0, mirrored_);
    cells_valid_ = std::min(cells_valid_, std::max<int64_t>(positions, 0));
    nocapture_.clear();   // each request may find the memory for a graph that an earlier one did not
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        if (alone()) split_sync();
        tensor_sync();
        clear_graphs();
        draft_reset(0);   // the drafter's rings go with the fixed region
    } else if (ds_ && positions < ds_->end) {
        ds_->rewind(positions);
    }
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.device_of(c));
        pooled_[(size_t) c].trim(positions, m_.kv_pool(c));
    }
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty() || pooled_[0].empty()) return {};
    uint64_t free = 0, budget = 0, dev_backing = 0, all_backing = 0;
    for (int c = 0; c < m_.cards(); ++c) {
        free += m_.kv_pool(c).pool.free();
        budget += m_.kv_pool(c).pool.budget();
        dev_backing += pooled_[(size_t) c].device_backing();
        all_backing += pooled_[(size_t) c].backing();
    }
    const uint64_t host_backing = all_backing > dev_backing ? all_backing - dev_backing : 0;
    char line[240];
    if (host_backing > 0)
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB VRAM, %.0f MiB host VMM)",
                      (double) free / 1048576.0, (double) budget / 1048576.0, (long long) pooled_[0].backed(),
                      (double) dev_backing / 1048576.0, (double) host_backing / 1048576.0);
    else
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                      (double) free / 1048576.0, (double) budget / 1048576.0, (long long) pooled_[0].backed(),
                      (double) dev_backing / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pooled_.empty() || pooled_[0].empty()) return -1;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    const int64_t want = std::min<int64_t>(positions, m_.context());
    std::vector<core::KvCardNeed> cards;
    cards.reserve((size_t) m_.cards());
    for (int c = 0; c < m_.cards(); ++c) {
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const core::PooledKv& pk = pooled_[(size_t) c];
        const std::lock_guard<std::mutex> lk(shared.mu);
        cards.push_back({want > pk.backed() ? pk.growth(want) : 0, shared.pool.free(), other->pooled_[(size_t) c].pool_held()});
    }
    return core::kv_pool_fits_after(cards.data(), cards.size());
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cards(); ++c) v.push_back({m_.device_of(c), pooled_[(size_t) c].device_backing()});
    return v;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes()) v.push_back({m_.device_of(c), held});
    return v;
}

}  // namespace basalt::models::museglimmer
