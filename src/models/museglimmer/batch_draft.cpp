// src/models/museglimmer/batch_draft.cpp - the DFlash 2 drafter for several sessions at once: their blocks side by side in
// passes of as many blocks as the shared scratch's rows hold (the slots of a batch round), each block reading its own
// session's rings. A block's rows come out as they would alone (every product and the attention are row-independent,
// the attention's split set by the rings' cells alone), so its drafts are its solo drafts: the best-first tree over its
// candidates, which a solo window and a batch window's segment verify alike. A pass of one block is draft_begin; a lone
// session's on one card replays from a CUDA graph (draft_solo).
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

// A pass of S blocks (tokens `tok`, positions `bpos`, R rows in all) through the embedding and the drafter's layers into the
// scratch's x.
void Session::draft_layers(const int32_t* tok, const int32_t* bpos, const spec::dflash2::Seg* seg, int S, const int* r0, int R,
                           cudaStream_t s) {
    const DraftWeights& w = m_.drafter();
    const DraftScratch& d = sh_->draft;
    embed_tokens(m_, tok, R, d.x, s, false);
    spec::dflash2::Scratch<float> sc;
    sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
    sc.battn = d.battn, sc.tmp = d.tmp, sc.bpos = bpos;
    DraftPeer peer;
    if (w.layers[0].down1.w) {   // [tensor] card 1 runs half of every MLP
        TensorShared& ts = *sh_->tensor;
        peer = {ts.devs[1], ts.stream1, {ts.decode_link[0], ts.decode_link[1]}, ts.sh1->act, ts.sh1->act_h, ts.sh1->mlp, &ts.sh1->ws};
    }
    DraftOps ops{w, g_, d.act, d.xn, sh_->ws, s, d.act_h, &sh_->stq, nullptr, &peer, m_.fp16_rows()};
    spec::dflash2::block_layers(ops, w.g.layers, draft_shape(g_), sc, seg, S, r0, R, d.att_cells, s);
}

// Normed rows through the model's head (`to_head`, in the format its product reads) and the selector's projection (`packed`, bf16).
void Session::draft_head(const void* to_head, const void* packed, int rows, cudaStream_t s) {
    const DraftWeights& w = m_.drafter();
    const Shared& sh = *sh_;
    const Mat& hm = m_.head();
    if (m_.draft_head1().rows > 0) tensor_draft_head(to_head, rows, sh.hraw, s);   // [tensor] the other card scores half of the vocabulary
    else product(sh, hm, sh.hraw, hm.rows, rows, to_head, m_.fp16_rows(), s);
    // the head's plain rows score the candidates, as the release's drafter was trained (its candidate logits are
    // the head's output before the model's multiplier and softcap; those leave the model's argmax as it is, but
    // the selector's walk weighs the logprobs' spread: more drafts from the plain rows are kept); the logprobs
    // read them in place, their first n_vocab of each row
    if (w.stq_sel_h.blob) {
        stq_dense_gemm(dense_of(w.stq_sel_h), packed, true, sh.draft.sel, w.g.rank, rows, sh.stq, s);
        return;
    }
    wg::Call cs;
    cs.fmt = wg::Format::Bf16;
    cs.K = g_.n_embd;
    cs.m[0] = {(const uint8_t*) w.sel_h, w.g.rank, nullptr, sh.draft.sel, w.g.rank};
    wg::gemm(cs, packed, rows, sh.ws, s);
}

// The best candidates of the head's rows row .. row + depth - 1 into the scratch's lp. `tok`: a pass's tokens; every block has the
// same mask ids after its anchor, so the first block's stand for all.
void Session::draft_scores(const int32_t* tok, int row, int depth, cudaStream_t s) {
    const DraftScratch& d = sh_->draft;
    const int V = (int) g_.n_vocab, top_k = m_.drafter().g.top_k;
    if (m_.draft_head1().rows > 0)
        bk::row_logprobs_from_parts(sh_->tensor->head.parts + (size_t) row * bk::row_logprobs_chunks(V) * bk::logprob_part_floats(top_k), depth, V,
                                    top_k, d.lp, s);
    else
        bk::row_logprobs(sh_->hraw + (size_t) row * m_.head().rows, depth, V, tok + 1, top_k, d.lp, d.lp_scratch, s, m_.head().rows);
}

// A block's best-first tree of `nodes` nodes over the head's rows row .. row + depth - 1 (`anchor`: its first token).
void Session::draft_tree(DraftState& ds, const int32_t* tok, const int32_t* anchor, int row, int depth, int nodes, cudaStream_t s) {
    const DraftWeights& w = m_.drafter();
    const DraftScratch& d = sh_->draft;
    draft_scores(tok, row, depth, s);
    bk::candidate_tree(d.lp, bk::kLogprobStride, w.g.top_k, d.sel + (size_t) row * w.g.rank, w.pred, w.succ, w.g.rank, anchor, depth, nodes,
                       ds.tree, s, ds.tree_scale, ds.tree_scale + kTreeNodes, d.pairs);
}

// A lone session's block. Its tokens and positions go to the card in one copy and its kernels read them there, so while the
// rings hold the block's whole window the pass replays from a graph; else their lowest position is an argument of a direct one.
void Session::draft_solo(int32_t anchor, int64_t pos, int B) {
    const DraftWeights& w = m_.drafter();
    const DraftScratch& d = sh_->draft;
    DraftState& ds = *ds_;
    ds.blk_h[0] = anchor;
    std::fill(ds.blk_h + 1, ds.blk_h + B, w.g.mask_id);
    fill_positions(ds.blk_h + B, B, pos);
    cudaMemcpyAsync(ds.blk, ds.blk_h, (size_t) B * 4 * 4, cudaMemcpyHostToDevice, stream_);
    const int32_t *tok = ds.blk, *bpos = ds.blk + B;
    const bool dev = can_graph_draft(ds.from, pos, w.g.window);
    const auto pass = [&] {
        const spec::dflash2::Seg seg{ds.dk.data(), ds.dv.data(), pos, B, ds.cells, dev ? 0 : ds.from, dev ? bpos : nullptr};
        const int r0[2] = {0, B};
        {
            bk::PdlScope pdl(true, true);
            draft_layers(tok, bpos, &seg, 1, r0, B, stream_);
            wg::norm_pack(d.x + g_.n_embd, w.norm, w.g.eps, g_.n_embd, B - 1, d.act, nullptr, stream_);
            const bool fp16 = m_.fp16_rows();
            if (fp16) wg::norm_pack(d.x + g_.n_embd, w.norm, w.g.eps, g_.n_embd, B - 1, d.hact, nullptr, stream_, true);
            draft_head(fp16 ? d.hact : d.act, d.act, B - 1, stream_);
        }
        draft_tree(ds, tok, tok, 0, B - 1, std::min(B, kTreeNodes), stream_);
    };
    if (dev) run_solo(block_graph_, d, B, B - 1, pass);
    else pass();
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (count <= 0) return {};
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return {model::Status::Error, "museglimmer: a draft batch of sessions of another model"};
    }
    return draft_blocks(ss.data(), anchors, pos, n, count);
}

// Session i's block after anchors[i], the token at pos[i]; no block (and no drafts) when n[i] < 1, its rings lack the row
// before pos[i] or the context has no room for a block. A block offers a tree of a window's rows, as deep as its ask (the
// round picks how many of its nodes run from their chances). A request with penalties takes the path through the candidates
// instead: a row's penalties follow the tokens before it, which the engine lays out for a path. So does a batch on the split
// pipeline, whose windows run every segment as a path.
model::Result Session::draft_blocks(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (!m_.has_drafter()) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int E = g_.n_embd;
    const bool lone = count == 1, trees = lone || !batch_stage0_capable();
    // A batch's blocks have the rows its longest ask needs, an even number: eight slots that verify 4 drafts each take one pass
    // of 48 rows, not two of 64. The drafter keeps nearly all of its accepted length at a shorter block than it was trained on
    // (DFlash, arXiv 2602.06036, table 8; 6 rows gave 8 rows' tokens here); the drafts change, never the output.
    constexpr int kBlockStep = 2;
    const int ask = lone ? dg.block - 1 : *std::max_element(n, n + count);
    const int B = std::min(dg.block, (std::max(ask, 1) + kBlockStep) / kBlockStep * kBlockStep);
    struct Block {
        int slot, drafts, row, nodes;   // its scored places from row `row` on; a tree's nodes, 0: a path
    };
    std::vector<Block> act;
    int total = 0;
    for (int i = 0; i < count; ++i) ss[i]->ds_->clear_offer();
    for (int i = 0; i < count; ++i) {
        Session& x = *ss[i];
        DraftState& ds = *x.ds_;
        if (n[i] < 1 || pos[i] < 1 || pos[i] - 1 < ds.from || pos[i] > ds.end || m_.context() - pos[i] < B) continue;
        const int room = (int) std::min<int64_t>(std::min(x.max_window(), kTreeNodes), m_.context() - pos[i]);
        const int nodes = trees && x.history_len_ == 0 ? room : 0;
        if (model::Result b = x.kv_back(pos[i] + std::max(room, B)); !b.ok()) {
            if (b.status == model::Status::Refused) continue;
            return b;
        }
        // A batch needs only the requested places. A solo block scores all of them.
        const int drafts = std::min({B - 1, room - 1, lone ? B - 1 : n[i]});
        act.push_back({i, drafts, total, nodes});
        note_written(ds, pos[i] + B);   // the block's own keys go into the ring
        total += drafts;
    }
    if (act.empty()) return {};
    // the passes run on the first block's session's stream, after every other session's own work; the main scratch's
    // drafter buffers take one pass at a time
    Shared& sh = *sh_;
    DraftScratch& d = sh.draft;
    const cudaStream_t s = ss[act[0].slot]->stream_;
    for (size_t a = 1; a < act.size(); ++a)
        if (cudaStreamSynchronize(ss[act[a].slot]->stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: a session's stream failed"};
    cudaStreamWaitEvent(s, sh.draft_done, 0);
    if (sh.split && sh.split->stage0_idle) cudaStreamWaitEvent(s, sh.split->stage0_idle, 0);
    Session& first = *ss[act[0].slot];
    const bool solo = lone && act[0].nodes == std::min(B, kTreeNodes) && first.graphs_drafts();   // (a graph's tree is a whole one)
    if (solo) {
        first.draft_solo(anchors[act[0].slot], pos[act[0].slot], B);
        cudaMemcpyAsync(first.ds_->tree_h, first.ds_->tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, s);
    }
    const int per = std::max(1, std::min(sh.R / B, kernels::kWindowSegsMax));
    // The layers need B rows per block, but the head and selector only need the chosen prefixes.
    // Keep them in the context projection's idle BF16 buffer across passes when they fit one window.
    const bool fp16 = m_.fp16_rows();
    const bool combine = act.size() > (size_t) per && total <= sh.R && total <= wg::kRows;
    for (size_t a0 = 0; !solo && a0 < act.size(); a0 += (size_t) per) {
        const int S = (int) std::min<size_t>((size_t) per, act.size() - a0), R = S * B;
        spec::dflash2::Seg seg[kernels::kWindowSegsMax];
        int r0[kernels::kWindowSegsMax + 1] = {};
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k].slot;
            DraftState& ds = *ss[i]->ds_;
            r0[k + 1] = r0[k] + B;
            ds.tok_h[0] = anchors[i];
            for (int t = 1; t < B; ++t) ds.tok_h[t] = dg.mask_id;
            cudaMemcpyAsync(d.tok + r0[k], ds.tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(ds.anchor, ds.tok_h, 4, cudaMemcpyHostToDevice, s);
            upload_positions(ds.pos_h, d.bpos + (size_t) r0[k] * 3, B, pos[i], s);
            seg[k] = {ds.dk.data(), ds.dv.data(), pos[i], B, ds.cells, ds.from, nullptr};
        }
        const size_t end = a0 + (size_t) S;
        const int start = act[a0].row;
        const int limit = end == act.size() ? total : act[end].row;
        const int base = combine ? 0 : start;
        const int Rh = limit - base;
        {
            bk::PdlScope pdl(true, true);
            draft_layers(d.tok, d.bpos, seg, S, r0, R, s);
            // the drafts' rows: normed, the model's head (its logits as the model draws from them), the selector's projection
            const float* rows = d.x + E;
            if (S > 1) {
                for (int k = 0; k < S; ++k) {
                    const Block& b = act[a0 + (size_t) k];
                    cudaMemcpyAsync(d.tmp + (size_t) (b.row - start) * E, d.x + (size_t) (r0[k] + 1) * E,
                                    (size_t) b.drafts * E * 4, cudaMemcpyDeviceToDevice, s);
                }
                rows = d.tmp;
            }
            auto* packed = static_cast<uint16_t*>(combine ? d.dact : d.act);
            wg::norm_pack(rows, w.norm, dg.eps, E, limit - start, packed + (size_t) (start - base) * E, nullptr, s);
            void* const to_head = fp16 ? d.hact : packed;   // (the selector's BF16 matrix reads bf16 rows)
            if (fp16) wg::norm_pack(rows, w.norm, dg.eps, E, limit - start, static_cast<uint16_t*>(d.hact) + (size_t) (start - base) * E, nullptr, s, true);
            if (combine && end < act.size()) continue;
            draft_head(to_head, packed, Rh, s);
        }
        for (size_t a = combine ? 0 : a0; a < end; ++a) {
            const Block& b = act[a];
            DraftState& ds = *ss[b.slot]->ds_;
            const int row = b.row - base, depth = b.drafts;
            if (b.nodes > 0) {
                draft_tree(ds, d.tok, ds.anchor, row, depth, b.nodes, s);
                cudaMemcpyAsync(ds.tree_h, ds.tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, s);
                continue;
            }
            draft_scores(d.tok, row, depth, s);
            bk::candidate_path(d.lp, bk::kLogprobStride, dg.top_k, d.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                               ds.anchor, depth, ds.ids, ds.conf, bk::CandidateDraw{}, s, nullptr, nullptr, d.pairs);
            cudaMemcpyAsync(ds.ids_h, ds.ids, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(ds.conf_h, ds.conf, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
        }
    }
    cudaEventRecord(sh.draft_done, s);
    // each session's draft_end syncs its own stream: it waits for the passes
    for (size_t a = 1; a < act.size(); ++a) cudaStreamWaitEvent(ss[act[a].slot]->stream_, sh.draft_done, 0);
    std::string err;
    if (!check(err)) return {model::Status::Error, "museglimmer: the drafter: " + err};
    for (const Block& b : act) {
        DraftState& ds = *ss[b.slot]->ds_;
        ds.pending = b.nodes > 0 ? b.nodes - 1 : b.drafts;
        ds.tree_ready = b.nodes > 0;
    }
    return {};
}

// The drafter's context of a batch window: every row's tap sum normed and through each drafter layer's k and v products
// once, then the keys and values prepared into each segment's session's rings in one launch a layer, a segment's cells from
// its first row's position on the card. A product's row does not depend on the rows beside it and the launch is bitwise one a
// segment, so each ring holds what its session's own commit of the segment writes. A window of paths commits inside its
// graph (batch_stage staged its rows' positions), one with a tree once the kept paths are known (settle_trees). The split
// pipeline's second half brings its own scratch: the first half of the next window runs beside it.
void Session::batch_commit(model::BatchSession* const* ss, int n, const int* row0, cudaStream_t s, const CommitScratch* own) {
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const DraftScratch& d = sh_->draft;
    const CommitScratch c = own ? *own : CommitScratch{d.dacc, d.dact, d.dk, d.dv, d.cpos, &sh_->ws, &sh_->stq};
    const int R = row0[n], E = g_.n_embd;
    bk::PdlScope pdl(w.has_stq, true);
    wg::norm_pack(c.dacc, w.hidden_norm, dg.eps, E, R, c.dact, nullptr, s, m_.fp16_rows());
    DraftOps ops{w, g_, c.dact, nullptr, *c.ws, s, nullptr, c.stq, nullptr, nullptr, m_.fp16_rows()};
    const spec::dflash2::Shape sh = draft_shape(g_);
    kernels::PrepSegs ps{};
    ps.n = n;
    std::copy(row0, row0 + n + 1, ps.row0);
    for (int i = 0; i < n; ++i) ps.cell0[i] = c.cpos + (size_t) row0[i] * 3;   // the segment's first position
    for (int l = 0; l < dg.layers; ++l) {
        ops.kv(l, c.dact, c.dk, c.dv, R);
        for (int i = 0; i < n; ++i) {
            DraftState& ds = *static_cast<Session*>(ss[i])->ds_;
            ps.kc[i] = ds.dk[(size_t) l];
            ps.vc[i] = ds.dv[(size_t) l];
        }
        kernels::attn_qk_prepare_segs(nullptr, c.dk, c.dv, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope, c.cpos, 0, sh.n_kv, nullptr, ps, s,
                                      sh.head_dim, false, ds_->cells);
    }
}

}  // namespace basalt::models::museglimmer
