// src/models/deepseek41/session_tensor.cpp - lab: LAB_TENSOR_BATCH=1 (with LAB_TENSOR=1): the next windows of several chats go through both cards as one window. What a lone one does for
// its rows (session_step.cpp) is done once for the rows of all of them; every chat keeps its own caches, its rows of the word table and those for the drafter. The leader of each card runs it
// on its scratch and stream; the second card's goes on the pair's thread.
#include "models/deepseek41/session_internal.hpp"

#include "basalt/core/lab_clock.hpp"
#include "basalt/kernels/pdl.hpp"

#include <algorithm>

namespace basalt::models::deepseek41 {

bool Session::batch_attention(const model::BatchView& v, int il, void* st) {
    LayerOps* segs[kMaxRows];
    int row0[kMaxRows], rows[kMaxRows];
    for (int i = 0; i < v.n; ++i) {
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        segs[i] = static_cast<Session*>(v.ss[i])->op_[0].get(), row0[i] = sg.row0, rows[i] = sg.rows;
    }
    return op_[0]->attention_rows(il, v.n, segs, row0, rows, v.w.rows, batch_pos_, normed_, attn_out_, st, err_);
}

void Session::batch_taps(const model::BatchView& v, int slot, void* st) {
    const size_t n = (size_t) g_.n_embd;
    for (int i = 0; i < v.n; ++i) {
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        dspark_hc_mean(x_ + (size_t) sg.row0 * kHcMult * n, sg.rows, (int) n, static_cast<Session*>(v.ss[i])->dfeat_ + (size_t) slot * n, drafter_->feature_floats(), st);
    }
}

// Layer il's rows of the word table: every chat's into one table, that one through the projection eight rows at a time (each card makes half of its outputs), then behind the gate into the streams.
bool Session::batch_table(const model::BatchView& v, size_t k, int il, void* st) {
    const EngramInfo& en = m_.pack().engram;
    const size_t cols = (size_t) en.hash.n_cols() * 256, n = (size_t) g_.n_embd, all = (size_t) m_.batch_rows();
    WindowRows& wr = *rows_[0];
    if (wr.table_h == nullptr && (!wr.host(wr.table_h, en.layers.size() * all * cols) || cudaHostGetDevicePointer((void**) &wr.table_d, wr.table_h, 0) != cudaSuccess))
        return fail("deepseek41: no page-locked memory for several chats' rows of the word table");
    const DevTensor* const gate = m_.tensor(il, "engram_gate.weight");
    if (gate == nullptr) return fail("layer " + std::to_string(il) + " has no Engram tensors");
    std::string e;
    for (int i = 0; i < v.n; ++i) {
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (!static_cast<Session*>(v.ss[i])->engram_rows_of(k, sg.rows, e, wr.table_h + (k * all + (size_t) sg.row0) * cols)) return fail(e);
    }
    EngramArgs ea;
    ea.n_embd = (int) n;
    for (int r = 0, group = 0; r < v.w.rows; r += kHalvesRows, ++group) {
        const int rows = std::min(v.w.rows - r, kHalvesRows);
        if (!engram_project_of(il, rows, st, wr.table_d + (k * all + (size_t) r) * cols, eq8_[k], ekv_[k], group)) return fail("layer " + std::to_string(il) + " has no Engram tensors");
        engram_apply(ekv_[k], (const float*) gate->ptr, nullptr, rows, ea, x_ + (size_t) r * kHcMult * n, st);
    }
    return true;
}

// All layers, this card's part of each. As step_impl goes through them, without captured graphs: every mix of chats would need its own.
bool Session::batch_layers_pair(const model::BatchView& v) {
    const int R = v.w.rows, L = g_.n_layers;
    const int64_t pos = v.reqs[0].pos;
    const int32_t token = v.reqs[0].tokens[0];
    void* const st = stream_;
    const std::vector<int>& el = m_.pack().engram.layers;
    fused_ = true, half_ = Half::Whole;
    ops_->set_ghost(nullptr), ops_->end_late(), ops_->set_two_windows(false);
    if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router
    ops_->warm_ready();
    const bool plan = core::ExpertTier::lab_plan() && R * g_.n_used <= CardPlan::kMax && lossy_ && lossy_->card_addrs(0) != nullptr && !lossy_->waits_for_reads();
    ops_->set_plan(plan ? ids_ : nullptr);
    if (lossy_) lossy_->set_published(plan);
    lab::Clock::get().planned = plan;
    if (SeeShared* const see = m_.see(); see != nullptr) {   // the maps teach and learn from a lone chat's windows
        for (const auto& map : see->maps) map->forget();
        see->asked_by = nullptr, see->rows = 0;
    }
    {
        int32_t at[kMaxRows], adapter[kMaxRows];
        for (int i = 0; i < v.n; ++i)
            for (int t = 0; t < v.w.segs[(size_t) i].rows; ++t) at[v.w.segs[(size_t) i].row0 + t] = (int32_t) (v.reqs[i].pos + t), adapter[v.w.segs[(size_t) i].row0 + t] = static_cast<Session*>(v.ss[i])->adapter_;
        batch_pos_ = op_[0]->window_positions(at, R, st);
        op_[0]->stage_adapters({adapter, (size_t) R}, st);
    }
    // A layer's head may stand behind the host's word of the layer before it only once a window of this kind has gone through without that: a kernel's first launch may wait for the whole
    // card, which would wait for the word. Which kernels run depends on the rows of the window and of each chat.
    uint64_t kind = (uint64_t) R | (uint64_t) plan << 7;
    for (const model::BatchWindow::Seg& sg : v.w.segs) kind |= 1ull << (8 + sg.rows);
    std::vector<uint64_t>& ran = rows_[0]->ran;
    const bool known = std::find(ran.begin(), ran.end(), kind) != ran.end();
    bool tail = false, went = false;   // a layer's sum and expansion are still to be launched; the layer's head is out already
    struct Next {
        Session* self;
        const model::BatchView* v;
        int il;
        bool* went;
    } next{this, &v, 0, &went};
    const auto go = [](void* c) {
        auto* const h = static_cast<Next*>(c);
        return *h->went = h->self->enqueue_head(h->il, h->v->reqs[0].pos, h->v->reqs[0].tokens[0], h->self->stream_, true, h->v->w.rows, h->v);
    };
    for (int il = 0; il < L; ++il) {
        if (drafter_ && il == feat_first_on_[0]) drafter_->after_staging(stream_);   // the last staging has read the drafter's rows before this window writes its own
        if (const auto k = std::find(el.begin(), el.end(), il); k != el.end()) {
            if (std::exchange(tail, false) && !enqueue_tail(il - 1, pos, st, R)) return false;
            if (!batch_table(v, (size_t) (k - el.begin()), il, st)) return false;
        }
        if (!std::exchange(went, false) && !enqueue_head(il, pos, token, st, tail, R, &v)) return false;
        if (!foresee(il, R, st)) return false;
        if (il == 0) ops_->begin_token(pos, R);
        tail = true;
        if (drafter_ && il == feat_last_) {   // the drafter stages one chat's rows beside the window (it holds one staging), the others' go in when they draft
            Session* const s = static_cast<Session*>(v.ss[v.n - 1]);
            std::string e;
            DS_CUDA(cudaEventRecord(s->feat_ev_, stream_));
            s->staged_ = drafter_->stage(s->dwin_, v.reqs[v.n - 1].pos, v.w.segs[(size_t) v.n - 1].rows, s->dfeat_, s->feat_ev_, e);
            if (!e.empty()) return fail(e);
        }
        next.il = il + 1;
        if (known && il + 1 < L && !engram_at(il + 1) && !(drafter_ && il + 1 == feat_first_on_[0])) ops_->set_next_head(go, &next);
        if (names_next(il)) ops_->set_named();
        ops_->set_routed(shared_beside() ? routed_ev_[il & 1] : nullptr);
        const bool ok = ops_->routed_shared_window(il, R, rw_, ffn_sum_, sh_out_, st, err_);
        ops_->set_next_head(nullptr, nullptr);
        if (!ok) return false;
    }
    if (!enqueue_tail(L - 1, pos, st, R)) return false;
    if (!known) ran.push_back(kind);
    return true;
}

// The divided output table for the window's rows (LAB_TENSOR_HEAD).
void Session::batch_head_rows(int R, void* st) {
    const kernels::PdlScope pdl_head(true, true);
    const int n = (int) g_.n_embd;
    hc_pre_rms_norm(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, (const float*) m_.tensor("output_norm.weight")->ptr, R, n, g_.rms_eps, nullptr, normed_, st);
    kernels::native_quantize_q8_1(normed_, q8_, n, R, st);
    m_.divided_head(q8_, blogits_, R, kScanModel, m_.vhead_ws(), st);
}

// The first card's side: the second one's goes along, and batch_end waits for it.
bool Session::batch_pair(const model::BatchView& v, const std::optional<Care>& care) {
    static_assert(kPairRows <= (kScanDraft - kScanModel) * kScanCols && kPairRows <= 2 * kHalvesRows);
    const int R = v.w.rows;
    std::vector<model::BatchSession*> mates;
    bool share = m_.head_divided() && m_.vhead_proxy() != nullptr && R <= kPairRows;
    for (int i = 0; i < v.n; ++i) {
        auto& s = *static_cast<Session*>(v.ss[i]);
        mates.push_back(s.mate_);
        s.head_share_ = true;
        share = share && (v.head[i] == 0 || s.can_use_vhead(v.head[i], v.reqs[i].logits != nullptr));
    }
    for (int i = 0; i < v.n; ++i) static_cast<Session*>(v.ss[i])->head_share_ = share;
    pair_open_ = true;
    also([&v, mates, care, loose = lossy_ != nullptr, share](Session& m) {
        if (m.follow_batch(v, mates, care, loose, share)) return true;
        basalt::log::error("basalt deepseek41", "lab tensor: the second card's window of %d rows of %d chats: %s", v.w.rows, v.n, m.err_.c_str());
        return false;
    });
    bool ok = batch_layers_pair(v);
    if (ok && share) {
        batch_head_rows(R, stream_);
        batch_head_approx_ = true;
        ++head_looks_[0];
    } else if (ok) {
        hc_pre_rms_norm(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) g_.n_embd, g_.rms_eps, nullptr, normed_, stream_);
        ok = run_batch_head(v, R, stream_);
        ++head_looks_[1];
    }
    op_[0]->end_window();
    if (!ok) {   // before the driver waits for this card, which may wait for the other one
        pair_open_ = false;
        std::string e;
        if (!together(false, e) && err_.empty()) err_ = e;
    }
    return ok;
}

// The second card's side of it, on the pair's thread: its sessions ready themselves, then its part of the layers.
bool Session::follow_batch(const model::BatchView& lead, const std::vector<model::BatchSession*>& mine, const std::optional<Care>& care, bool loose, bool share) {
    const model::BatchView v{lead.w, mine.data(), lead.reqs, lead.head, lead.n, stream_};
    std::string e;
    err_.clear();
    for (int i = 0; i < v.n; ++i) {
        auto& s = *static_cast<Session*>(mine[(size_t) i]);
        const model::DecodeRequest& r = v.reqs[i];
        s.reply_from_ = static_cast<const Session*>(lead.ss[i])->reply_from_;
        if (!s.flush_features(r.pos, e)) return fail(e);
        if (!s.batch_prologue(r.tokens, r.n_tokens, r.pos, /*card0_only=*/false)) return &s == this ? false : fail(s.err_);
    }
    for (int i = 1; i < v.n; ++i)   // whatever they queued on streams of their own has run
        DS_CUDA(cudaStreamSynchronize(static_cast<Session*>(mine[(size_t) i])->stream_));
    model::GraphLru<core::CapturedGraph>::Key key;
    if (!batch_stage(v, key, e)) return fail(e);
    std::optional<LossyWindow> rules;
    if (loose) rules.emplace(*this);
    if (lossy_ && care) lossy_->set_care(care->rows, care->fast, care->slow);
    const bool ok = batch_layers_pair(v);
    if (ok && share) batch_head_rows(v.w.rows, stream_);
    op_[0]->end_window();
    if (!ok) return false;
    DS_CUDA(core::window_sync::host_sync(stream_));
    (void) batch_end(cudaSuccess);
    if (drafter_)
        for (int i = 0; i < v.n; ++i) {
            auto& s = *static_cast<Session*>(mine[(size_t) i]);
            s.feat_pos0_ = v.reqs[i].pos, s.feat_n_ = v.reqs[i].n_tokens;
        }
    return true;
}

}  // namespace basalt::models::deepseek41
