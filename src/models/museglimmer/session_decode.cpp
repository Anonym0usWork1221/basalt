// src/models/museglimmer/session_decode.cpp - a Muse Glimmer session's decode windows (its own and a batch's) and the sampling
// calls on a window's rows.
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "museglimmer: an empty window"};
    keep_before(r.pos);
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (model::Result t; tree_window(r, t)) return t;
    std::string err;
    cells_valid_ = std::min(cells_valid_, r.pos);
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    const int cap = m_.verify_rows();
    for (int t0 = 0; t0 < r.n_tokens; t0 += cap) {
        const int n = std::min(cap, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        window_words(words_needed(r), head);
        const int64_t left = std::min<int64_t>(r.output_remaining, m_.context() - r.pos);
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err, nullptr, false, left > t0 ? left - t0 : 0))
            return {model::Status::Error, "museglimmer: " + err};
        draft_commit(x_->draft.dacc, n, r.pos + t0, stream_);
        cells_valid_ = r.pos + t0 + n;
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        head_logits_ = window_logits(head);
        if (words_ > 0) head_logits1_ = window_logits1(head);
        head_gen_ = head_logits_ == sh_->blog ? sh_->blog_gen : 0;
        if (!want) continue;
        err.clear();
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p) return {model::Status::Error, model::pick_failure_message("museglimmer", nullptr, err)};
        if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess)
            return {model::Status::Error, model::pick_failure_message("museglimmer", "host sync", {}, cudaGetErrorString(se))};
        if (!cards_met()) return {model::Status::Error, model::pick_failure_message("museglimmer", "the cards' exchange", {})};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, head_logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "museglimmer: copying the logits failed"};
    }
    if (!alone() && !settled()) return {model::Status::Error, "museglimmer: the window failed"};
    return {};
}

// A window's rows may be the drafter's tree: the request's drafts are the tree's first nodes (draft_end; best-first, so a
// prefix is a tree), row t node t at position pos + depth(t), its k and v in the cell of pos + t, its keys the cells of its
// ancestors (attention.hpp's key table), so each row gets the bits of a path window of its own path. Row t draws at its
// depth, as that window's row would; the kept path runs from the root through the nodes whose token is their parent's
// pick. Its cells, tap sums and logits then move to rows 0 .. L - 1: the session is where a path window of the kept drafts
// leaves it, and the output is the plain decode's.
int Session::take_tree(const model::DecodeRequest& r) {
    if (!ds_ || !ds_->tree_ready) return 0;
    ds_->tree_ready = false;
    const bk::DraftTree& tr = *ds_->tree_h;
    if (!r.tree_accepted || !r.row_tokens || r.history_len > 0 || r.n_tokens < 2 || tr.n_nodes > kTreeNodes || r.tokens[0] != tr.tokens[0])
        return 0;
    const int most = std::min({r.n_tokens, tr.n_nodes, ds_->tree_offered + 1});
    int N = 1;
    while (N < most && r.tokens[N] == tr.tokens[N]) ++N;
    for (int t = 1; t < N; ++t)
        if (tr.parent[t] != t - 1) return N;
    return 0;   // a chain of nodes is a plain window (with whatever follows it)
}

void Session::lay_tree(const bk::DraftTree* tr, int n, int64_t pos, int row0, int32_t* positions) {
    int32_t* depth = tree_h_ + row0;
    int32_t* row = tree_h_ + kBatchRows + (size_t) row0 * kTreeSlots;
    for (int t = 0; t < n; ++t, row += kTreeSlots) {
        depth[t] = tr ? tr->depth[t] : t;
        positions[t] = (int32_t) (pos + depth[t]);
        row[0] = tr ? (int32_t) pos : kNoTree;
        for (int u = tr ? t : -1; u >= 0; u = tr->parent[u]) row[1 + tr->depth[u]] = (int32_t) (pos + u);
    }
}

// On a split every card holds its own layers' cells, in tensor mode its half of every layer's: each card moves its own, the
// main card's on the window's stream, a later card's on that card's, before anything else runs there (a split's are done when
// the call returns: the later cards are idle between the windows, which kv_back, a prompt chunk and the next window count on).
int Session::keep_path(const model::DecodeRequest& r, int n, int32_t* p, int32_t* path, cudaStream_t st) {
    const bk::DraftTree& tr = *ds_->tree_h;
    TreeCompact tc;
    int L = 0;
    for (int cur = 0; cur >= 0;) {
        path[L++] = cur;
        int next = -1;
        for (int c = cur + 1; c < n && next < 0; ++c)
            if (tr.parent[c] == cur && tr.tokens[c] == p[cur]) next = c;
        cur = next;
    }
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int k = 0; k < L; ++k) {
        hist_.push_back(tr.tokens[path[k]]);
        p[k] = p[path[k]];
        tc.path[k] = path[k];
    }
    *r.tree_accepted = L - 1;
    if (path[L - 1] == L - 1) return L;
    tc.len = L;
    tc.w0 = r.pos;
    const auto compact = [&](const std::vector<SegKv>& caches, int l0, int l1, int n_kv, cudaStream_t on) {
        tc.n = 0;
        for (int l = l0; l < l1; ++l, ++tc.n) {
            tc.c[tc.n] = caches[(size_t) l];
            tc.cell_bytes[tc.n] = (int32_t) kv_cell_bytes(m_.layer_kv_type(l), n_kv, g_.hd);
        }
        tree_compact(tc, on);
    };
    if (m_.tensor()) {
        {
            const core::OnDevice on(sh_->tensor->devs[1]);
            compact(tensor_caches_, 0, g_.n_layers, g_.n_kv / 2, sh_->tensor->stream1);
        }
        compact(caches_, 0, g_.n_layers, g_.n_kv / 2, st);
    } else {
        for (int card = 0; card < m_.cut().cards(); ++card) {
            const core::OnDevice on(m_.device_of(card));
            compact(caches_, m_.cut().begin(card), m_.cut().end(card), g_.n_kv, card == 0 ? st : sh_->split->cards[(size_t) card].stream);
        }
        if (m_.cut().split() && !split_sync()) return 0;
    }
    const int64_t V = g_.n_vocab;
    for (int k = 1; k < L; ++k) {
        if (path[k] == k) continue;
        row1_[k] = path[k];
        cudaMemcpyAsync(logits_ + (size_t) k * V, logits_ + (size_t) path[k] * V, (size_t) V * 4, cudaMemcpyDeviceToDevice, st);
    }
    return L;
}

// A solo window over the tree. Rows after the tree's (a lookup's tokens the engine appended) are left out: the kept path is
// shorter, never wrong. The later cards of a split send their taps back with the rows as in any window (split_main_body), so
// the tap sums, the logits and the draws stay on the main card.
bool Session::tree_window(const model::DecodeRequest& r, model::Result& res) {
    const int N = view_ ? 0 : take_tree(r);
    if (N == 0) return false;
    const auto failed = [&](const std::string& what) {
        res = {model::Status::Error, "museglimmer: " + what};
        return true;
    };
    const int E = g_.n_embd;
    int32_t pos[kTreeNodes], path[kTreeNodes];
    lay_tree(ds_->tree_h, N, r.pos, 0, pos);
    std::string err;
    window_words(words_needed(r), N);
    cells_valid_ = std::min(cells_valid_, r.pos);
    if (!forward(ds_->tree_h->tokens, N, r.pos, N, err, pos, true)) return failed(err);
    head_rows_ = N;
    head_logits_ = logits_;
    head_logits1_ = logits1_;
    head_gen_ = 0;
    const auto no_pick = [&](const char* step, const std::string& why, const char* card = nullptr) {
        res = {model::Status::Error, model::pick_failure_message("museglimmer", step, why, card)};
        return true;
    };
    err.clear();
    if (!draw(r, 0, N, err, stream_, x_->tree)) return no_pick("tree", err);
    if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess) return no_pick("tree host sync", {}, cudaGetErrorString(se));
    if (!cards_met()) return no_pick("the cards' exchange", {});
    const int L = keep_path(r, N, pick_h_, path, stream_);
    if (L == 0) return failed("a card's stream failed");
    cells_valid_ = r.pos + L;
    float* dacc = x_->draft.dacc;
    for (int k = 1; k < L; ++k)
        if (path[k] != k)
            cudaMemcpyAsync(dacc + (size_t) k * E, dacc + (size_t) path[k] * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
    draft_commit(dacc, L, r.pos, stream_);
    std::copy(pick_h_, pick_h_ + L, r.row_tokens);
    if (r.next_token) *r.next_token = pick_h_[L - 1];
    if (r.logits && core::device_copy(r.logits, logits_ + (size_t) (L - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return failed("copying the logits failed");
    if (!alone() && !settled()) return failed("the window failed");
    res = {};
    return true;
}

// The batch window's trees, on the leader: each tree's kept path into place, then the drafter's context of the rows every
// segment keeps (a path's all, as batch_forward's commit takes them), their tap sums side by side first.
bool Session::settle_trees(const model::BatchView& v) {
    const int E = g_.n_embd;
    float* dacc = x_->draft.dacc;
    int row0[bk::kWindowSegsMax + 1] = {};
    int n = 0;
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        int32_t path[kTreeNodes];
        int L = sg.rows;
        if (s.seg_nodes_ > 0) {
            if ((L = s.keep_path(v.reqs[i], s.seg_nodes_, s.seg_picks_, path, v.stream)) == 0) return false;
            s.cells_valid_ = v.reqs[i].pos + L;
        }
        for (int k = 0; k < L; ++k, ++n) {
            const int from = sg.row0 + (s.seg_nodes_ > 0 ? path[k] : k);
            if (from != n)
                cudaMemcpyAsync(dacc + (size_t) n * E, dacc + (size_t) from * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, v.stream);
            int32_t* at = ds_->cpos_h + (size_t) n * 3;
            at[0] = at[1] = at[2] = (int32_t) (v.reqs[i].pos + k);
        }
        note_commit(*s.ds_, v.reqs[i].pos, L);
        row0[i + 1] = n;
    }
    cudaMemcpyAsync(x_->draft.cpos, ds_->cpos_h, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, v.stream);
    batch_commit(v.ss, v.n, row0, v.stream);
    return settled();
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    keep_before(0);
    if (stale_) {
        err = stale().message;
        return false;
    }
    const int head = r.row_tokens ? r.n_tokens : (r.next_token || r.logits) ? 1 : 0;
    // (a slot's own logits hold kRows rows; a wider lone window's go through Shared::blog, never through a batch)
    const int most = session_logit_rows(m_.sessions(), m_.verify_rows());
    if (head > most) {
        err = "window head rows (" + std::to_string(head) + ") exceed session capacity (" + std::to_string(most) + ")";
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    cells_valid_ = std::min(cells_valid_, r.pos);
    return true;
}

bool Session::batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) {
    if (adapter_ >= 0 || adapted_) {
        err = "split pipeline does not support runtime adapters";
        return false;
    }
    const core::OnDevice on0(m_.device_of(0));
    if (!batch_reserve(r, err)) return false;
    if (pipe_ev_ && sh_->split && sh_->split->pipe_on) {
        if (cudaEventRecord(pipe_ev_, stream_) != cudaSuccess ||
            cudaStreamWaitEvent(sh_->split->stage0_stream, pipe_ev_, 0) != cudaSuccess) {
            err = "split stage 0 session wait failed";
            return false;
        }
    }
    return true;
}

bool Session::batch_reserve_stage1(const model::DecodeRequest&, std::string&) {
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    trees_ = nullptr;
    if (sh_->split && sh_->split->pipe_on && v.stream == sh_->split->stage0_stream) {
        SplitShared& sp = *sh_->split;
        if (sp.pipe_broken.load(std::memory_order_acquire)) {
            err = "split pipeline disabled after an earlier error";
            return false;
        }
        for (int i = 0; i < v.n; ++i) {   // every segment is a path here: a lone draft's tree runs as one
            Session& s = *static_cast<Session*>(v.ss[i]);
            s.seg_nodes_ = 0;
            if (s.ds_) s.ds_->tree_ready = false;
        }
        const core::OnDevice on0(m_.device_of(0));
        const int ch = sp.chain_cursor;
        sp.chain_cursor ^= 1;
        pipe_chain_ = ch;
        SplitShared::PipeChain& pc = sp.pipe[ch];
        if (core::window_sync::host_sync(pc.chain_free) != cudaSuccess) {
            err = "split pipeline chain wait failed";
            return false;
        }
        const int R = x_->R;
        for (int r = 0; r < v.w.rows; ++r) {
            pc.io_h[r] = v.w.tokens[(size_t) r];
            pc.io_h[R + r] = v.w.positions[(size_t) r];
        }
        pc.rows = v.w.rows;
        pc.any_head = std::any_of(v.head, v.head + v.n, [](int h) { return h > 0; });
        pc.head = pc.any_head ? v.w.rows : 0;
        pc.commit = ds_ && !no_context(v);
        if (pc.commit)
            for (int r = 0; r < v.w.rows; ++r)
                pc.cpos_h[r * 3] = pc.cpos_h[r * 3 + 1] = pc.cpos_h[r * 3 + 2] = v.w.positions[(size_t) r];
        if (cudaStreamWaitEvent(sp.stage0_stream, pc.chain_free, 0) != cudaSuccess ||
            cudaMemcpyAsync(pc.io0, pc.io_h, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, sp.stage0_stream) != cudaSuccess) {
            err = "split stage 0 input staging failed";
            return false;
        }
        return true;
    }
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        s.seg_nodes_ = s.take_tree(v.reqs[i]);
        if (s.seg_nodes_ != v.reqs[i].n_tokens) s.seg_nodes_ = 0;   // (rows after a tree's: the window is a path)
        if (s.seg_nodes_ > 0) trees_ = &v;
    }
    int32_t at[kBatchRows];
    for (int i = 0; trees_ && i < v.n; ++i) {
        const Session& s = *static_cast<const Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        lay_tree(s.seg_nodes_ > 0 ? s.ds_->tree_h : nullptr, sg.rows, sg.pos0, sg.row0, at + sg.row0);
    }
    stage(v.w.tokens.data(), v.w.rows, 0, trees_ ? at : v.w.positions.data(), &v);
    key.push_back((uint64_t) (trees_ != nullptr) << 62);
    if (adapted_) key.push_back(1);
    if (m_.kv_host_vmm()) {
        for (int i = 0; i < v.n; ++i) {
            key.push_back((uint64_t) host_dma_prefix(v.reqs[i].pos));
            key.push_back((uint64_t) host_stage_bucket(v.reqs[i].pos + v.reqs[i].n_tokens, m_.context()));
        }
    }
    if (trees_) {
        cudaMemcpyAsync(x_->tree, tree_h_, Shared::tree_bytes(v.w.rows), cudaMemcpyHostToDevice, stream_);
    } else if (ds_ && !no_context(v)) {   // the drafter context's positions (batch_commit, in the graph)
        int32_t* h = ds_->cpos_h;
        for (int r = 0; r < v.w.rows; ++r) h[r * 3] = h[r * 3 + 1] = h[r * 3 + 2] = v.w.positions[(size_t) r];
        cudaMemcpyAsync(sh_->draft.cpos, h, (size_t) v.w.rows * 3 * 4, cudaMemcpyHostToDevice, stream_);
    }
    return true;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    const model::BatchView* tree = std::exchange(trees_, nullptr);   // (never one in the pipeline)
    bool ok = synced == cudaSuccess;
    if (pipe_active_) {
        pipe_active_ = false;
        active_blog_ = nullptr;
        if (sh_ && sh_->split && sh_->split->pipe_on) {
            SplitShared& sp = *sh_->split;
            SplitShared::PipeChain& pc = sp.pipe[pipe_chain_];
            bool drained = true;
            if (!ok) {
                {
                    const core::OnDevice on0(sp.cards[0].dev);
                    if (pc.stage0_done && cudaEventSynchronize(pc.stage0_done) != cudaSuccess) drained = false;
                }
                if (sp.cards.size() > 1 && sp.cards[1].stream) {
                    const core::OnDevice on1(sp.cards[1].dev);
                    if (cudaStreamSynchronize(sp.cards[1].stream) != cudaSuccess) drained = false;
                }
                {
                    const core::OnDevice on0(sp.cards[0].dev);
                    if (sp.head_stream && cudaStreamSynchronize(sp.head_stream) != cudaSuccess) drained = false;
                }
                (void) cudaGetLastError();
            }
            const core::OnDevice on0(sp.cards[0].dev);
            if (!drained || cudaEventRecord(pc.chain_free, sp.head_stream) != cudaSuccess) {
                sp.pipe_broken.store(true, std::memory_order_release);
                ok = false;
            }
        }
        return ok;
    }
    return ok && cards_met() && (!tree || settle_trees(*tree));
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    mirrored_ = 0;
    view_ = &v;
    ++sh_->blog_gen;
    bool ok = true;
    if (m_.tensor()) {   // the most words a slot's draw needs; whole rows once one needs those
        int& words = sh_->tensor->window.words;
        words = 1;
        for (int i = 0; i < v.n && words > 0; ++i) {
            const int n = static_cast<Session*>(v.ss[i])->words_needed(v.reqs[i]);
            words = n == 0 ? 0 : std::max(words, n);
        }
    }
    const bool tree = trees_ != nullptr;
    if (m_.tensor()) ok = tensor_window(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog, 0, err, tree);
    else if (m_.cut().split()) ok = split_window(v.w.rows, v.w.rows, sh_->blog, 0, err, tree);
    else body(v.w.rows, v.w.rows, sh_->blog, tree);
    if (ok && ds_ && !no_context(v) && !tree) {   // every segment's rows into its session's rings (a tree's: settle_trees)
        int row0[bk::kWindowSegsMax + 1] = {};
        for (int i = 0; i < v.n; ++i) row0[i + 1] = v.w.segs[(size_t) i].row0 + v.w.segs[(size_t) i].rows;
        batch_commit(v.ss, v.n, row0, v.stream);
    }
    view_ = nullptr;
    return ok;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const core::OnDevice on0(m_.device_of(0));
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const Session* lead = static_cast<const Session*>(v.ss[0]);
    const float* blog = lead->active_blog_ ? lead->active_blog_ : sh_->blog;
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    if (seg_nodes_ == 0) {   // (a tree's kept path: settle_trees)
        hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
        hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
        cells_valid_ = r.pos + r.n_tokens;
    }
    if (ds_) {
        if (no_context(v)) draft_reset(r.pos + r.n_tokens);   // a rewind can put these missing rows inside the old ring
        else if (!static_cast<Session*>(v.ss[0])->trees_) note_commit(*ds_, r.pos, r.n_tokens);   // batch_commit wrote them
    }
    head_rows_ = h;
    head_logits_ = logits_;
    head_logits1_ = logits1_;
    head_gen_ = 0;
    window_words(m_.tensor() ? sh_->tensor->window.words : 0, h);
    if (h == 0) return;
    if (words_ > 0) {
        const WindowHead& w = sh_->tensor->window;
        const core::OnDevice on(sh_->tensor->devs[1]);
        cudaMemcpyAsync(logits1_, w.blog1 + (size_t) (sg.row0 + sg.rows - h) * w.n1, (size_t) h * w.n1 * 4, cudaMemcpyDeviceToDevice,
                        sh_->tensor->stream1);
    }
    cudaMemcpyAsync(logits_, blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    const core::OnDevice on0(m_.device_of(0));
    const int32_t* depths = seg_nodes_ > 0 ? static_cast<Session*>(v.ss[0])->x_->tree + v.w.segs[(size_t) i].row0 : nullptr;
    seg_picks_ = pick_h_;
    return draw(v.reqs[i], 0, v.head[i], err, v.stream, depths);
}

// Plain greedy draws have no per-slot inputs. When every row needs a pick, read the contiguous batch head once.
// batch_take still saves each slot's logits for grammar redraws, logprobs and copy_logits.
// Batched draw for a multi-slot window: all-greedy (one argmax launch) or all-sampled with top_k <= 64
// (one sample_rows_sorted launch over sh_->blog, matching per-slot sample_tokens bit-for-bit).
bool Session::batch_draw_together(const model::BatchView& v) {
    sh_->batch_draw_sampled = false;
    if (v.n < 2 || v.w.rows > kBatchRows) return false;
    bool all_greedy = true;
    for (int i = 0; i < v.n; ++i) {
        const auto& r = v.reqs[i];
        const auto* sp = r.sampling;
        if (v.head[i] != v.w.segs[(size_t) i].rows || (r.history && r.history_len > 0) ||
            static_cast<Session*>(v.ss[i])->draws_.bias())
            return false;
        if (sp && (!(sp->greedy || sp->temperature <= 0.f) || sp->allow_mask || sp->penalty_last_n > 0))
            all_greedy = false;
    }
    if (all_greedy) return true;
    for (int i = 0; i < v.n; ++i) {
        const auto& r = v.reqs[i];
        const auto& sg = v.w.segs[(size_t) i];
        const auto* sp = r.sampling;
        if (!sp || !bk::sampler_rows_batchable(*sp)) return false;
        for (int j = 0; j < sg.rows; ++j) {
            bk::SamplerParams rp = *sp;
            rp.counter = sp->counter + (uint64_t) (trees_ ? tree_h_[sg.row0 + j] : j);   // a word is drawn by its index: a tree's row by its depth
            sh_->batch_row_p[sg.row0 + j] = rp;
        }
    }
    if (!bk::sample_rows_supported(sh_->batch_row_p, v.w.rows, g_.n_vocab, v.stream)) return false;
    sh_->batch_draw_sampled = true;
    return true;
}

bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    const core::OnDevice on0(m_.device_of(0));
    const float* blog = active_blog_ ? active_blog_ : sh_->blog;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    if (sh_->batch_draw_sampled) {
        bk::sample_rows_sorted(blog, v.w.rows, g_.n_vocab, nullptr, 0, sh_->batch_row_p, pick_, v.stream);
    } else {
        bk::sample_tokens(blog, v.w.rows, g_.n_vocab, nullptr, 0, greedy, pick_, v.stream);
    }
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the batch pick failed";
        return false;
    }
    for (int i = 0; i < v.n; ++i) {
        auto& slot = *static_cast<Session*>(v.ss[i]);
        slot.history_len_ = 0;
        slot.sampling_ = v.reqs[i].sampling ? *v.reqs[i].sampling : greedy;
        slot.sampling_.logit_bias = nullptr;
        picks[i] = slot.seg_picks_ = pick_h_ + v.w.segs[(size_t) i].row0;
    }
    return true;
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "museglimmer: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_ || !head_valid()) return {model::Status::Error, "museglimmer: the row is not in the last window"};
    if (!whole_rows(row, 1)) return {model::Status::Error, "museglimmer: the second card's words of the row did not come"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_, &t, e))
        return {model::Status::Error, "museglimmer: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_ || !head_valid())
        return {model::Status::Error, "museglimmer: the session keeps the last window's logits only"};
    if (!whole_rows(row0, n)) return {model::Status::Error, "museglimmer: the second card's words of the rows did not come"};
    whole_for_ = kWholeWindows;
    float* lp = m_.sessions() > 1 && n > kRows ? sh_->blp : lp_;
    float* d_out = lp + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp, d_out, pick_, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "museglimmer: the log probabilities failed"};
    return {};
}

// the KV format and the weights' placement (a community row reads both)
std::string Session::info_words() const {
    return std::string("kv=") + kv_name(m_.kv_type()) + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) +
           " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.host_embedding_bytes()) + " " +
           program::spill_words({});
}

// The weights as the server's map: each layer's projection bytes, all on the one card.
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver.
model::Result Session::set_low_memory(bool, int64_t&) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_ || !head_valid()) return {model::Status::Error, "museglimmer: no logits for that row"};
    if (!whole_rows(row, 1)) return {model::Status::Error, "museglimmer: the second card's words of the row did not come"};
    if (core::device_copy(out, head_logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "museglimmer: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    keep_before(n);
    hist_.assign(tokens, tokens + n);
    return {};
}

}  // namespace basalt::models::museglimmer
