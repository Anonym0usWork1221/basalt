// src/models/museglimmer/batch_draft.cpp - the DFlash 2 drafter for several sessions at once: their blocks side by side in
// passes of as many blocks as the shared scratch's rows hold (the slots of a batch round), each block reading its own
// session's rings. A block's rows come out as they would alone (every product and the attention are row-independent,
// the attention's split set by the rings' cells alone), so its drafts are its solo drafts: the best-first tree over its
// candidates, which a solo window and a batch window's segment verify alike. A pass of one block is draft_begin.
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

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
// instead: a row's penalties follow the tokens before it, which the engine lays out for a path.
model::Result Session::draft_blocks(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (!m_.has_drafter()) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    const bool lone = count == 1;
    const bool both = m_.draft_head1().rows > 0;   // [tensor] the other card scores half of the vocabulary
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
        const int nodes = x.history_len_ == 0 ? room : 0;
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
    const int per = std::max(1, std::min(sh.R / B, kernels::kWindowSegsMax));
    // The layers need B rows per block, but the head and selector only need the chosen prefixes.
    // Keep them in the context projection's idle BF16 buffer across passes when they fit one window.
    const bool fp16 = m_.fp16_rows();
    const bool combine = act.size() > (size_t) per && total <= sh.R && total <= wg::kRows;
    for (size_t a0 = 0; a0 < act.size(); a0 += (size_t) per) {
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
            embed_tokens(m_, d.tok, R, d.x, s, false);
            spec::dflash2::Scratch<float> sc;
            sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
            sc.battn = d.battn, sc.tmp = d.tmp, sc.bpos = d.bpos;
            DraftPeer peer;
            if (w.layers[0].down1.w) {
                TensorShared& ts = *sh.tensor;
                peer = {ts.devs[1], ts.stream1, {ts.decode_link[0], ts.decode_link[1]}, ts.sh1->act, ts.sh1->act_h, ts.sh1->mlp, &ts.sh1->ws};
            }
            DraftOps ops{w, g_, d.act, d.xn, sh.ws, s, d.act_h, &peer, fp16};
            spec::dflash2::block_layers(ops, dg.layers, draft_shape(g_), sc, seg, S, r0, R, d.att_cells, s);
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
            const Mat& hm = m_.head();
            if (both) tensor_draft_head(to_head, Rh, sh.hraw, s);
            else product(sh, hm, sh.hraw, hm.rows, Rh, to_head, fp16, s);
            // the head's plain rows score the candidates, as the release's drafter was trained (its candidate logits are
            // the head's output before the model's multiplier and softcap; those leave the model's argmax as it is, but
            // the selector's walk weighs the logprobs' spread: the plain rows accept about a third more drafts); the
            // logprobs read them in place, their first n_vocab of each row
            wg::Call cs;
            cs.fmt = wg::Format::Bf16;
            cs.K = E;
            cs.m[0] = {(const uint8_t*) w.sel_h, dg.rank, nullptr, d.sel, dg.rank};
            wg::gemm(cs, packed, Rh, sh.ws, s);
        }
        for (size_t a = combine ? 0 : a0; a < end; ++a) {
            const Block& b = act[a];
            DraftState& ds = *ss[b.slot]->ds_;
            const int row = b.row - base, depth = b.drafts;
            // Every block has the same B - 1 mask ids after its anchor, including the last pass's first block.
            if (both)
                bk::row_logprobs_from_parts(sh.tensor->head.parts + (size_t) row * bk::row_logprobs_chunks((int) V) * bk::logprob_part_floats(dg.top_k),
                                            depth, (int) V, dg.top_k, d.lp, s);
            else
                bk::row_logprobs(sh.hraw + (size_t) row * m_.head().rows, depth, (int) V, d.tok + 1, dg.top_k, d.lp,
                                 d.lp_scratch, s, m_.head().rows);
            if (b.nodes > 0) {
                bk::candidate_tree(d.lp, bk::kLogprobStride, dg.top_k, d.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                                   ds.anchor, depth, b.nodes, ds.tree, s, ds.tree_scale, ds.tree_scale + kTreeNodes, d.pairs);
                cudaMemcpyAsync(ds.tree_h, ds.tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, s);
            } else {
                bk::candidate_path(d.lp, bk::kLogprobStride, dg.top_k, d.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                                   ds.anchor, depth, ds.ids, ds.conf, bk::CandidateDraw{}, s, nullptr, nullptr, d.pairs);
                cudaMemcpyAsync(ds.ids_h, ds.ids, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(ds.conf_h, ds.conf, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
            }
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
// graph (batch_stage staged its rows' positions), one with a tree once the kept paths are known (settle_trees).
void Session::batch_commit(model::BatchSession* const* ss, int n, const int* row0, cudaStream_t s) {
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    DraftScratch& d = sh_->draft;
    const int R = row0[n], E = g_.n_embd;
    wg::norm_pack(d.dacc, w.hidden_norm, dg.eps, E, R, d.dact, nullptr, s, m_.fp16_rows());
    DraftOps ops{w, g_, d.dact, nullptr, sh_->ws, s, nullptr, nullptr, m_.fp16_rows()};
    const spec::dflash2::Shape sh = draft_shape(g_);
    kernels::PrepSegs ps;
    ps.n = n;
    std::copy(row0, row0 + n + 1, ps.row0);
    for (int i = 0; i < n; ++i) ps.cell0[i] = d.cpos + (size_t) row0[i] * 3;   // the segment's first position
    for (int l = 0; l < dg.layers; ++l) {
        ops.kv(l, d.dact, d.dk, d.dv, R);
        for (int i = 0; i < n; ++i) {
            DraftState& ds = *static_cast<Session*>(ss[i])->ds_;
            ps.kc[i] = ds.dk[(size_t) l];
            ps.vc[i] = ds.dv[(size_t) l];
        }
        kernels::attn_qk_prepare_segs(nullptr, d.dk, d.dv, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope, d.cpos, 0, sh.n_kv, nullptr, ps, s,
                                      sh.head_dim, false, ds_->cells);
    }
}

}  // namespace basalt::models::museglimmer
