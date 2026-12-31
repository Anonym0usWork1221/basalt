// tests/models/museglimmer/draft_test.cpp - the DFlash 2 drafter on a pack against a float32 reference of the same
// weights, after "The capital of France is" and its pick (Paris). For requests with penalties a block offers the path through
// its candidates: the reference's 15 draft ids exactly, their confidences within 0.018, and the same block for two sessions
// of one pass bit for bit. Any other block offers the candidates' best-first tree: 15 nodes marked by 2 and their chance, the
// first the path's first draft, and the same tree when drafted again. Two trees verified in one batch window give the words,
// logits and next drafts of plain windows over their kept paths. A lone session's passes, on one card replayed from CUDA graphs,
// draft and write what those of a session beside another do. Needs a Muse Glimmer pack with its drafter (argument or
// BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. The oracle follows PierpaoloPernici's community port (its
// reference's first draft after this anchor).
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/pack.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

// A picture's rows are the next draft's context as text is, so the draft after one may not depend on what an earlier chunk
// left in the scratch: the text in front of the picture, then text that the picture replaces.
void check_picture(model::ModelSession& s, int n_embd) {
    constexpr int kText = 64, kPicture = 64;
    int32_t text[kText], ids[2][16] = {};
    for (int i = 0; i < kText; ++i) text[i] = 1000 + i * 37;
    std::vector<float> picture((size_t) kPicture * n_embd);
    for (size_t i = 0; i < picture.size(); ++i) picture[i] = (float) ((int) (i % 17) - 8) / 4;
    float conf[2][16] = {};
    int n[2] = {};
    for (int k = 0; k < 2; ++k) {
        model::PrefillRequest p;
        p.tokens = text, p.n_tokens = p.total_tokens = kText;
        need(s.prefill_chunk(p), "text before the picture");
        p.pos = kText;
        if (k == 1) need(s.prefill_chunk(p), "text the picture replaces");
        need(s.prefill_embeddings(picture.data(), kPicture, kText, {}, {}), "picture");
        need(s.draft_begin(text[0], kText + kPicture, 15), "draft after the picture");
        need(s.draft_end(ids[k], conf[k], 15, n[k], {}), "draft_end after the picture");
    }
    check(n[0] == 15 && n[1] == 15 && std::memcmp(ids[0], ids[1], sizeof ids[0]) == 0 &&
          std::memcmp(conf[0], conf[1], sizeof conf[0]) == 0, "the draft after a picture comes from the picture's own rows");
}

// With the same causal prefix each row must have exactly the same logits in either width, across the attention groups.
// `widest`: 64 rows on an NVFP4 pack, 32 on an STQ one.
void check_lookup(model::ModelAdapter& adapter, model::LoadRequest req, int widest) {
    req.sessions = 1;
    req.kv = "int8";
    model::Started solo;
    need(adapter.start(req, solo), "start solo");
    model::ModelSession& s = *solo.sessions.front();
    need(s.prepare(), "prepare solo");
    for (int pos = 0; pos < 256; pos += 16) {
        const int limit = s.window_limit(pos);
        need(s.kv_back(pos + 16), "back one neural block");
        check(s.window_limit(pos) == limit, "backing a neural block leaves the lookup decision unchanged");
    }
    check(s.draft_on_admission(), "the solo session can seed its first slot window");
    check(s.max_lookup_window() == widest && s.max_window() == 16, "solo lookup leaves the neural block unchanged");
    check(!s.skip_draft_for_series(16) && !s.skip_draft_for_series(31) && s.skip_draft_for_series(32) &&
          !s.skip_draft_for_series(63) && s.skip_draft_for_series(64) == (widest == 64),
          "only a full wide series can replace a draft pass");
    const int vocab = solo.model->desc().n_vocab;
    std::vector<float> ref((size_t) vocab * 64), row(vocab);
    int32_t tokens[64], picks[64];
    for (int i = 0; i < 64; ++i) tokens[i] = 1 + (i * 3967) % vocab;
    const auto read = [&](int pos, int n) {
        model::DecodeRequest r;
        r.tokens = tokens + pos, r.n_tokens = n, r.pos = pos, r.row_tokens = picks + pos;
        need(s.decode_window(r), "verify lookup");
    };
    for (int pos = 0; pos < 64; pos += 16) {
        read(pos, 16);
        for (int i = 0; i < 16; ++i) need(s.copy_logits(i, ref.data() + (size_t) (pos + i) * vocab), "copy block logits");
    }
    for (int n : {17, 31, 32, 32, 33, 48, 63, 64, 64}) {
        if (n > widest) break;
        read(0, n);
        bool exact = true;
        for (int i = 0; i < n; ++i) {
            need(s.copy_logits(i, row.data()), "copy lookup logits");
            exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
        }
        check(exact, "every logit matches the regular blocks at lookup width " + std::to_string(n));
    }
    check_picture(s, solo.model->desc().n_embd);
}

// Multi-slot starts reuse Shared::blog for lone-slot wide windows, cap concurrent rounds to 16 rows per slot, and keep
// wide logprobs/redraws and interleaved batch rounds bit-exact.
void check_multi_slot_lookup(model::ModelAdapter& adapter, model::LoadRequest req) {
    req.sessions = 2;
    req.kv = "int8";
    model::Started multi;
    need(adapter.start(req, multi), "start multi");
    model::ModelSession* ss[2] = {multi.sessions[0].get(), multi.sessions[1].get()};
    for (int k = 0; k < 2; ++k) {
        need(ss[k]->prepare(), "prepare multi");
        need(ss[k]->kv_back(256), "kv_back multi");
    }
    check(ss[0]->max_lookup_window() == 64 && ss[0]->max_window() == 16, "multi-slot keeps 16-row neural block and 64-row lookup");
    need(ss[0]->round_begin(2), "round_begin(2)");
    check(ss[0]->window_limit(0) == 16 && ss[1]->window_limit(0) == 16, "concurrent round caps lookup width to 16");
    need(ss[0]->round_begin(1), "round_begin(1)");
    check(ss[0]->window_limit(0) == 0, "lone active slot restores wide lookup limit");
    const int vocab = (int) multi.model->desc().n_vocab;
    std::vector<float> ref((size_t) vocab * 64), row(vocab), last_logits(vocab);
    std::vector<float> ref_lp((size_t) 64 * kernels::kLogprobStride), wide_lp((size_t) 64 * kernels::kLogprobStride);
    int32_t tokens[64], ref_picks[64], picks[64];
    for (int i = 0; i < 64; ++i) tokens[i] = 1 + (i * 3967) % vocab;
    const auto read = [&](model::ModelSession& s, int pos, int n, int32_t* out_picks, float* out_last = nullptr) {
        model::DecodeRequest r;
        r.tokens = tokens + pos, r.n_tokens = n, r.pos = pos, r.row_tokens = out_picks, r.logits = out_last;
        need(s.decode_window(r), "multi verify lookup");
    };
    for (int pos = 0; pos < 64; pos += 16) {
        read(*ss[0], pos, 16, ref_picks + pos);
        for (int i = 0; i < 16; ++i) need(ss[0]->copy_logits(i, ref.data() + (size_t) (pos + i) * vocab), "copy multi ref logits");
        need(ss[0]->row_logprobs(0, 16, ref_picks + pos, 0, ref_lp.data() + (size_t) pos * kernels::kLogprobStride), "multi ref logprobs");
    }
    for (int n : {32, 64, 64}) {
        read(*ss[0], 0, n, picks, n == 64 ? last_logits.data() : nullptr);
        bool exact = std::memcmp(picks, ref_picks, (size_t) n * sizeof(int32_t)) == 0;
        if (n == 64) exact &= std::memcmp(last_logits.data(), ref.data() + (size_t) 63 * vocab, last_logits.size() * sizeof(float)) == 0;
        for (int i = 0; i < n; ++i) {
            need(ss[0]->copy_logits(i, row.data()), "copy multi wide logits");
            exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
        }
        check(exact, "multi-slot lone wide window matches regular blocks at width " + std::to_string(n));
    }
    need(ss[0]->row_logprobs(0, 64, picks, 0, wide_lp.data()), "multi wide row_logprobs");
    check(std::memcmp(wide_lp.data(), ref_lp.data(), ref_lp.size() * sizeof(float)) == 0,
          "multi-slot wide row_logprobs match 16-row logprobs bit for bit");
    int32_t redraw = -1;
    need(ss[0]->resample_row(63, nullptr, nullptr, redraw), "multi wide resample_row");
    check(redraw == ref_picks[63], "multi-slot wide resample_row matches greedy pick");
    // Another session overwriting Shared::blog invalidates ss[0]'s stale wide logits (fail closed).
    read(*ss[1], 0, 32, picks);
    check(std::memcmp(picks, ref_picks, 32 * sizeof(int32_t)) == 0, "second slot lone wide window matches regular blocks");
    check(!ss[0]->copy_logits(0, row.data()).ok() && !ss[0]->row_logprobs(0, 64, picks, 0, wide_lp.data()).ok() &&
              !ss[0]->resample_row(63, nullptr, nullptr, redraw).ok(),
          "overwriting Shared::blog invalidates another session's stale wide logits");
    // Concurrent round: wide segments are rejected by decode_batch, while 16-row batch segments (including sampled batch_draw) match.
    need(ss[0]->round_begin(2), "round_begin(2) batch");
    int32_t b_picks[2][64] = {};
    model::DecodeRequest bad[2] = {};
    bad[0].tokens = tokens, bad[0].n_tokens = 32, bad[0].pos = 0, bad[0].row_tokens = b_picks[0];
    bad[1].tokens = tokens, bad[1].n_tokens = 16, bad[1].pos = 0, bad[1].row_tokens = b_picks[1];
    check(!ss[0]->decode_batch(ss, bad, 2).ok(), "decode_batch rejects a >16-row multi-slot segment");
    kernels::SamplerParams sampled;
    sampled.temperature = 0.6f, sampled.seed = 19;
    model::DecodeRequest ok_req[2] = {};
    for (int k = 0; k < 2; ++k) ok_req[k].tokens = tokens, ok_req[k].n_tokens = 16, ok_req[k].pos = 0, ok_req[k].row_tokens = b_picks[k];
    ok_req[1].sampling = &sampled;
    need(ss[0]->decode_batch(ss, ok_req, 2), "decode_batch 16+16 mixed");
    bool batch_exact = std::memcmp(b_picks[0], ref_picks, 16 * sizeof(int32_t)) == 0;
    for (int i = 0; i < 16; ++i) {
        need(ss[0]->copy_logits(i, row.data()), "copy batch logits");
        batch_exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
    }
    check(batch_exact, "interleaved 16-row decode_batch matches regular block logits bit for bit");
    ss[0]->kv_trim(0);
    need(ss[0]->kv_back(256), "kv_back after trim");
    need(ss[0]->round_begin(1), "round_begin(1) resume");
    read(*ss[0], 0, 64, picks);
    bool resume_exact = std::memcmp(picks, ref_picks, 64 * sizeof(int32_t)) == 0;
    for (int i = 0; i < 64; ++i) {
        need(ss[0]->copy_logits(i, row.data()), "copy resumed wide logits");
        resume_exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
    }
    check(resume_exact, "lone wide lookup after decode_batch and kv_trim matches regular blocks bit for bit");
}

// Tensor mode: for a draw that keeps few words both cards score a window's rows, and the main card gets the other one's best words
// alone. Session 0 goes on by its drafts that way; session 1 reads the kept path as a window whose logits are asked for, which
// has whole rows. The picks, a redraw without the window's pick and every logit asked for afterwards are the same bits, for
// greedy and sampled draws, in tree windows, plain ones and a batch.
void check_shared_head(model::ModelAdapter& adapter, model::LoadRequest req) {
    req.sessions = 2;
    model::Started started;
    need(adapter.start(req, started), "start for the head");
    model::ModelSession* ss[2] = {started.sessions[0].get(), started.sessions[1].get()};
    const int vocab = (int) started.model->desc().n_vocab;
    {   // without a cut that keeps the bits one card scores every window, and the checks below would say nothing
        models::museglimmer::Pack pk;
        std::string perr;
        kernels::wgemm::Call head;
        check(models::museglimmer::open_pack(req.paths[0], pk, perr), "the pack opens");
        head.fmt = kernels::wgemm::Format::Nvfp4, head.K = pk.geo.n_embd, head.m[0].rows = pk.geo.vocab_rows();
        const int64_t half = head.m[0].rows / 2, cut = kernels::wgemm::cut_rows(head, half);
        check(cut >= half && cut < vocab, "the head has a cut past its middle that keeps every bit: word " + std::to_string(cut));
    }
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    std::vector<float> row(vocab), whole(vocab), last(vocab);
    std::vector<uint32_t> mask((size_t) (vocab + 31) / 32);
    for (int k = 0; k < 2; ++k) need(ss[k]->prepare(), "prepare for the head");
    for (const int top_k : {0, 20, 64}) {
        kernels::SamplerParams sp;
        sp.greedy = top_k == 0;
        sp.top_k = top_k, sp.top_p = 0.95f, sp.temperature = top_k == 0 ? 0.f : 1.f, sp.seed = 11;
        bool picks = true, logits = true, redraws = true;
        int trees = 0, moved = 0;
        int64_t pos = 5;
        int32_t anchor = -1;
        for (int k = 0; k < 2; ++k) {
            ss[k]->kv_trim(0);
            need(ss[k]->kv_back(512), "kv_back for the head");
            model::DecodeRequest r;
            r.tokens = prompt, r.n_tokens = 5, r.next_token = &anchor, r.sampling = &sp;
            need(ss[k]->decode_window(r), "the head's prompt");
        }
        const auto same = [&](int rows, const int32_t* a, const int32_t* b) {
            picks &= std::memcmp(a, b, (size_t) rows * 4) == 0;
            for (int t = 0; t < rows; ++t) {
                int32_t again[2] = {-1, -2};
                std::fill(mask.begin(), mask.end(), ~0u);
                mask[(size_t) a[t] >> 5] &= ~(1u << (a[t] & 31));
                for (int k = 0; k < 2 && t % 3 == 0; ++k) need(ss[k]->resample_row(t, mask.data(), nullptr, again[k]), "redraw");
                redraws &= t % 3 != 0 || (again[0] == again[1] && again[0] != a[t]);
                need(ss[0]->copy_logits(t, row.data()), "copy a shared row");
                need(ss[1]->copy_logits(t, whole.data()), "copy a whole row");
                logits &= std::memcmp(row.data(), whole.data(), row.size() * 4) == 0;
            }
        };
        for (int step = 0; step < 24; ++step) {
            int32_t win[2][16] = {{anchor}}, out[2][16] = {};
            float conf[16] = {};
            int n = 0, kept = -1;
            if (step % 4 != 3) {   // every fourth window has no drafts
                need(ss[0]->draft_begin(anchor, pos, 15), "draft_begin for the head");
                need(ss[0]->draft_end(win[0] + 1, conf, 15, n, {}), "draft_end for the head");
            }
            sp.counter = (uint64_t) pos;
            model::DecodeRequest r;
            r.tokens = win[0], r.n_tokens = n + 1, r.pos = pos, r.row_tokens = out[0], r.sampling = &sp, r.tree_accepted = &kept;
            need(ss[0]->decode_window(r), "a window of the head");
            if (kept < 0)
                for (kept = 0; kept < n && win[0][kept + 1] == out[0][kept];) ++kept;
            else ++trees, moved += kept > 0 && !std::equal(out[0], out[0] + kept, win[0] + 1);
            win[1][0] = anchor;
            std::copy(out[0], out[0] + kept, win[1] + 1);
            r = {};
            r.tokens = win[1], r.n_tokens = kept + 1, r.pos = pos, r.row_tokens = out[1], r.sampling = &sp, r.logits = last.data();
            need(ss[1]->decode_window(r), "a whole window of the head");
            same(kept + 1, out[0], out[1]);
            pos += kept + 1;
            anchor = out[0][kept];
        }
        const std::string who = top_k == 0 ? "greedy" : "top_k " + std::to_string(top_k);
        check(picks, "the shared head picks what whole rows pick, " + who + " (" + std::to_string(pos - 5) + " words, " +
                         std::to_string(trees) + " trees, " + std::to_string(moved) + " with a moved path)");
        check(redraws, "a redraw without the pick is the whole rows', " + who);
        check(logits, "every logit asked for is the whole rows', " + who);
        // both sessions' next window in one batch, against each one's own with whole rows
        int32_t tokens[16], together[2][16] = {}, alone[16] = {};
        for (int i = 0; i < 16; ++i) tokens[i] = 1 + (i * 3967) % vocab;
        tokens[0] = anchor, sp.counter = (uint64_t) pos;
        kernels::SamplerParams greedy;
        greedy.greedy = true, greedy.temperature = 0.f;
        model::DecodeRequest both[2] = {};
        for (int k = 0; k < 2; ++k) both[k].tokens = tokens, both[k].n_tokens = 16, both[k].pos = pos, both[k].row_tokens = together[k];
        both[0].sampling = &sp, both[1].sampling = &greedy;
        need(ss[0]->round_begin(2), "round_begin for the head");
        need(ss[0]->decode_batch(ss, both, 2), "a batch of the head");
        bool batch = true;
        std::vector<float> rows((size_t) vocab * 2);
        for (int k = 0; k < 2; ++k) need(ss[k]->copy_logits(9, rows.data() + (size_t) k * vocab), "copy a batch row");
        need(ss[0]->round_begin(1), "round_begin after the batch");
        for (int k = 0; k < 2; ++k) {
            model::DecodeRequest r = both[k];
            r.row_tokens = alone, r.logits = last.data();
            need(ss[k]->decode_window(r), "a whole window after the batch");
            need(ss[k]->copy_logits(9, whole.data()), "copy its row");
            batch &= std::memcmp(alone, together[k], sizeof alone) == 0 &&
                     std::memcmp(whole.data(), rows.data() + (size_t) k * vocab, whole.size() * 4) == 0;
        }
        check(batch, "a batch's shared head is each window's whole one, " + who + " beside greedy");
    }
}

// Two conversations in one batch window, each over its drafter's tree (or one over a tree and one over a path): the picks,
// every kept row's logits and the next drafts are those of two more sessions that read each kept path as a window of its own.
void check_batch_trees(model::ModelAdapter& adapter, model::LoadRequest req) {
    req.sessions = 4;
    model::Started started;
    need(adapter.start(req, started), "start for the batch's trees");
    model::ModelSession* ss[4];
    for (int k = 0; k < 4; ++k) ss[k] = started.sessions[(size_t) k].get();
    const int vocab = (int) started.model->desc().n_vocab;
    const int32_t prompt[2][6] = {{954, 7963, 323, 11698, 373, 13796}, {589, 3168, 373, 702, 1574, 954}};
    std::vector<float> row(vocab), whole(vocab);
    for (int k = 0; k < 4; ++k) need(ss[k]->prepare(), "prepare for the batch's trees");
    for (const bool greedy : {true, false}) {
        kernels::SamplerParams sp[2];
        int64_t pos[2] = {5, 6};
        int32_t anchor[2] = {-1, -1};
        for (int k = 0; k < 4; ++k) {
            kernels::SamplerParams& p = sp[k & 1];
            p.greedy = greedy, p.temperature = greedy ? 0.f : 1.f, p.top_k = 64, p.top_p = 0.95f, p.seed = 11 + (uint64_t) (k & 1);
            ss[k]->kv_trim(0);
            need(ss[k]->kv_back(512), "kv_back for the batch's trees");
            model::DecodeRequest r;
            r.tokens = prompt[k & 1], r.n_tokens = (int) pos[k & 1], r.next_token = &anchor[k & 1], r.sampling = &p;
            need(ss[k]->decode_window(r), "a prompt of the batch's trees");
        }
        bool drafts = true, picks = true, logits = true;
        int trees = 0, moved = 0, words = 0;
        // the rows of the two windows: together within one of the attention's groups of 16, across them, and up to the widest
        const int rows[6][2] = {{16, 16}, {9, 16}, {3, 8}, {16, 5}, {12, 12}, {1, 16}};
        for (int step = 0; step < 24; ++step) {
            int32_t win[4][16] = {}, out[4][16] = {};
            float conf[4][16] = {};
            int n[4] = {}, kept[2] = {-1, -1};
            const int ask[2] = {step % 3 == 2 ? 15 : 7, 7};   // blocks of 16 rows and of 8
            for (int a = 0; a < 4; a += 2) {
                need(ss[a]->draft_batch(ss + a, anchor, pos, ask, 2), "draft_batch for the batch's trees");
                for (int k = a; k < a + 2; ++k) {
                    win[k][0] = anchor[k - a];
                    need(ss[k]->draft_end(win[k] + 1, conf[k], 15, n[k], {}), "draft_end for the batch's trees");
                }
            }
            for (int k = 0; k < 2; ++k)
                drafts &= n[k] == 15 && n[k + 2] == 15 && std::memcmp(win[k], win[k + 2], sizeof win[k]) == 0 &&
                          std::memcmp(conf[k], conf[k + 2], sizeof conf[k]) == 0;
            model::DecodeRequest both[2] = {};
            for (int k = 0; k < 2; ++k) {
                sp[k].counter = (uint64_t) pos[k];
                both[k].tokens = win[k], both[k].n_tokens = rows[step % 6][k], both[k].pos = pos[k];
                (both[k].n_tokens > 1 ? both[k].row_tokens : both[k].next_token) = out[k];
                both[k].sampling = &sp[k];
                if (step % 4 != k + 2 && both[k].n_tokens > 1) both[k].tree_accepted = &kept[k];   // some windows read theirs as a path
            }
            need(ss[0]->round_begin(2), "round_begin for the batch's trees");
            need(ss[0]->decode_batch(ss, both, 2), "a batch window of trees");
            for (int k = 0; k < 2; ++k) {
                if (kept[k] < 0) {
                    for (kept[k] = 0; kept[k] + 1 < both[k].n_tokens && win[k][kept[k] + 1] == out[k][kept[k]];) ++kept[k];
                } else {
                    ++trees, moved += !std::equal(out[k], out[k] + kept[k], win[k] + 1);
                }
                std::copy(out[k], out[k] + kept[k], win[k + 2] + 1);
                model::DecodeRequest r = both[k];
                r.tokens = win[k + 2], r.n_tokens = kept[k] + 1, r.row_tokens = out[k + 2], r.next_token = nullptr, r.tree_accepted = nullptr;
                need(ss[k + 2]->round_begin(1), "round_begin for a path");
                need(ss[k + 2]->decode_window(r), "a kept path as a window");
                picks &= std::memcmp(out[k], out[k + 2], (size_t) (kept[k] + 1) * 4) == 0;
                for (int t = 0; t <= kept[k]; ++t) {
                    need(ss[k]->copy_logits(t, row.data()), "copy a tree's row");
                    need(ss[k + 2]->copy_logits(t, whole.data()), "copy a path's row");
                    logits &= std::memcmp(row.data(), whole.data(), row.size() * 4) == 0;
                }
                pos[k] += kept[k] + 1;
                words += kept[k] + 1;
                anchor[k] = out[k][kept[k]];
            }
        }
        const std::string who = std::string(greedy ? "greedy" : "sampled") + " (" + std::to_string(words) + " words, " + std::to_string(trees) +
                                " trees, " + std::to_string(moved) + " with a moved path)";
        check(trees > 20 && moved > 0, "a batch's windows run as trees, " + who);
        check(picks, "a batch's trees pick what their paths pick alone, " + who);
        check(logits, "a batch's trees leave their paths' logits, " + who);
        check(drafts, "a batch's trees leave their paths' drafter context, " + who);
    }
}

// A greedy text by the drafter's windows: every step's offer and the tokens its window kept. The text before it is longer than
// the drafter's window, so its rings have wrapped; then it goes back to where they lack a part of the window, reads on until
// they hold it again, and starts over on an emptied slot.
std::vector<int32_t> drafted_text(model::ModelSession& s) {
    std::vector<int32_t> log;
    int32_t next = -1;
    int64_t pos = 0;
    bool full = true;
    const auto read = [&](int rows) {
        for (int i = 0; i < rows; i += 16, pos += 16) {
            int32_t tok[16];
            for (int j = 0; j < 16; ++j) tok[j] = 1000 + (int32_t) ((pos + j) * 7919 % 100000);
            model::DecodeRequest r;
            r.tokens = tok, r.n_tokens = 16, r.pos = pos, r.next_token = &next;
            need(s.decode_window(r), "read the text");
        }
    };
    const auto draft = [&](int steps) {
        for (int k = 0; k < steps; ++k) {
            int32_t tok[16] = {next}, picks[16] = {};
            float chance[16] = {};
            int n = 0, kept = -1;
            need(s.draft_begin(next, pos, 15), "draft a step");
            need(s.draft_end(tok + 1, chance, 15, n, {}), "take a step's drafts");
            full = full && n == 15;
            model::DecodeRequest r;
            r.tokens = tok, r.n_tokens = n + 1, r.pos = pos, r.row_tokens = picks, r.tree_accepted = &kept;
            need(s.decode_window(r), "verify a step");
            if (kept < 0)   // verified as a path
                for (kept = 0; kept < n && picks[kept] == tok[kept + 1];) ++kept;
            log.insert(log.end(), tok, tok + 16);
            log.insert(log.end(), picks, picks + kept + 1);
            next = picks[kept], pos += kept + 1;
        }
    };
    read(2400);
    draft(40);   // a window keeps 1 to 16 rows: some number of them comes a third time, so its commit replays too
    pos -= 120, next = 323;
    draft(4);
    read(128);
    draft(4);
    s.kv_trim(0);
    pos = 0;
    read(16);
    draft(4);
    check(full, "every step offers a whole block");
    return log;
}

// A lone session replays its drafter's passes from graphs, one beside another session launches them direct.
void check_replay(model::ModelAdapter& adapter, model::LoadRequest req) {
    req.max_context = 4096;
    req.kv = "int8";
    std::vector<int32_t> text[2];
    for (int sessions : {1, 2}) {
        req.sessions = sessions;
        model::Started started;
        need(adapter.start(req, started), "start for the drafted text");
        model::ModelSession& s = *started.sessions.front();
        need(s.prepare(), "prepare for the drafted text");
        text[sessions - 1] = drafted_text(s);
    }
    check(text[0] == text[1], "replayed passes draft and write what direct ones do, after a rewind and on an emptied slot too");
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    bool tensor = false;   // --tensor: the lookup windows and the drafted text alone, on two cards in tensor mode
    std::string pack;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tensor") == 0) tensor = true;
        else pack = argv[i];
    }
    if (pack.empty() && env) pack = env;
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    bool own_rounding = false;   // an STQ or 8-bit pack: its own rounding, not the reference drafts' NVFP4
    int widest = 64;             // the lookup rows of a lone session; an 8-bit pack has only its block's 16
    {
        models::museglimmer::Pack pk;
        std::string perr;
        if (models::museglimmer::open_pack(pack, pk, perr)) {
            own_rounding = pk.has_stq || pk.mx8;
            widest = pk.mx8 ? 16 : pk.stq_trunk() ? 32 : 64;
        }
    }
    {
        program::CommonOptions o;
        o.model = pack;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2;
    req.draft = true;
    req.spec = 16;
    if (tensor) {
        if (devices < 2 || own_rounding) {
            std::printf("skip: --tensor needs two CUDA devices and an NVFP4 pack\n");
            return 77;
        }
        req.gpus.mode = program::GpuMode::Tensor;
        for (int i = 0; i < 2; ++i) {
            model::GpuCards::Card c;
            c.device = c.index = i;
            c.label = "GPU " + std::to_string(i);
            size_t free = 0, total = 0;
            if (cudaSetDevice(i) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess) return 1;
            c.free = free;
            req.gpus.cards.push_back(c);
        }
        if (cudaSetDevice(0) != cudaSuccess) return 1;
    }
    if (widest > 16) check_lookup(*a, req, widest);
    check_replay(*a, req);
    if (widest == 64) {
        check_multi_slot_lookup(*a, req);
        check_batch_trees(*a, req);
    }
    if (tensor) {
        check_shared_head(*a, req);
        std::printf("%s\n", g_failures ? "FAILED" : "all ok");
        return g_failures ? 1 : 0;
    }
    model::Started started;
    need(a->start(req, started), "start");
    check(started.sessions.size() == 2, "two sessions start");
    model::ModelSession* ss[2] = {started.sessions[0].get(), started.sessions[1].get()};
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    int32_t next[2] = {-1, -1};
    const auto read = [&](bool penalties) {   // (penalties that change nothing: the greedy pick stays)
        for (int k = 0; k < 2; ++k) {
            model::DecodeRequest r;
            r.tokens = prompt, r.n_tokens = 5, r.pos = 0, r.next_token = &next[k];
            if (penalties) r.history = prompt + 4, r.history_len = 1;
            need(ss[k]->decode_window(r), "decode");
        }
    };
    for (int k = 0; k < 2; ++k) {
        need(ss[k]->prepare(), "prepare");
        need(ss[k]->kv_back(256), "kv_back");
    }
    read(true);
    check(next[0] == 13796 && next[1] == 13796, "the prompt's last row picks 13796 (Paris)");
    const int32_t want_ids[15] = {26, 589, 3168, 373, 702, 1574, 954, 6996, 323, 290, 6996, 373, 310, 290, 3721};
    const float want_conf[15] = {0.359553f, 0.236964f, 0.736939f, 0.376204f, 0.388987f, 0.524322f, 0.934370f, 0.925524f,
                                 0.533260f, 0.912279f, 0.541244f, 0.341303f, 0.300127f, 0.447202f, 0.380739f};
    // the path, for requests with penalties: both sessions' blocks in one shared pass
    int32_t ids[2][16] = {};
    float conf[2][16] = {};
    int n[2] = {};
    const int64_t pos[2] = {5, 5};
    const int want_n[2] = {15, 15};
    need(ss[0]->draft_batch(ss, next, pos, want_n, 2), "draft_batch");
    for (int k = 0; k < 2; ++k) need(ss[k]->draft_end(ids[k], conf[k], 15, n[k], {}), "draft_end");
    check(n[0] == 15, "the shared pass offers 15 drafts");
    if (!own_rounding) {
        bool ids_ok = n[0] == 15;
        double max_d = 0;
        for (int i = 0; i < n[0]; ++i) {
            ids_ok = ids_ok && ids[0][i] == want_ids[i];
            max_d = std::max(max_d, (double) std::fabs(conf[0][i] - want_conf[i]));
            std::printf("  %2d: %6d %.4f  (reference %6d %.4f)\n", i, ids[0][i], conf[0][i], want_ids[i], want_conf[i]);
        }
        check(ids_ok, "the path's draft ids are the reference's");
        std::printf("confidences: max abs difference %.4g\n", max_d);
        check(max_d < 0.018, "the path's confidences are within 0.018 of the reference's");
    } else {
        bool valid_stq = n[0] == 15;
        for (int i = 0; i < n[0]; ++i)
            valid_stq = valid_stq && ids[0][i] >= 0 && std::isfinite(conf[0][i]) && conf[0][i] >= 0.f && conf[0][i] <= 1.f;
        check(valid_stq, "an STQ or 8-bit pack's drafter offers 15 valid draft ids and finite confidences");
    }
    check(n[1] == n[0] && std::memcmp(ids[0], ids[1], sizeof ids[0]) == 0 && std::memcmp(conf[0], conf[1], sizeof conf[0]) == 0,
          "both sessions' paths are the same bit for bit");
    // the tree, for any other request: one session's block alone, twice
    read(false);
    int32_t tids[2][16] = {};
    float tconf[2][16] = {};
    int tn[2] = {};
    for (int k = 0; k < 2; ++k) {
        need(ss[0]->draft_begin(next[0], 5, 15), "draft_begin");
        need(ss[0]->draft_end(tids[k], tconf[k], 15, tn[k], {}), "draft_end");
    }
    bool marked = tn[0] == 15;
    for (int i = 0; i < tn[0]; ++i) marked = marked && tconf[0][i] > 2.0f && tconf[0][i] <= (i > 0 ? tconf[0][i - 1] : 3.0f);
    std::printf("  tree: %d nodes after the root, first %d, chances %.3f to %.3f\n", tn[0], tids[0][0], tconf[0][0] - 2.0f, tconf[0][14] - 2.0f);
    check(marked, "a lone block offers 15 tree nodes, each marked by 2 and its chance, the likeliest first");
    check(tn[0] > 0 && tids[0][0] == (own_rounding ? ids[0][0] : want_ids[0]), "the tree's first node is the path's first draft");
    check(tn[1] == tn[0] && std::memcmp(tids[0], tids[1], sizeof tids[0]) == 0, "the same anchor drafts the same tree bit for bit");
    // A picture has no logits of its own, but its rows are context for the next draft, just like prompt tokens.
    constexpr int rows = 32;
    std::vector<float> picture((size_t) rows * started.model->desc().n_embd);
    for (size_t i = 0; i < picture.size(); ++i) picture[i] = (float) ((int) (i % 17) - 8) / 4;
    need(ss[0]->prefill_embeddings(picture.data(), rows, 5, {}), "picture");
    need(ss[0]->draft_begin(next[0], 5 + rows, 15), "draft after picture");
    need(ss[0]->draft_end(tids[0], tconf[0], 15, tn[0], {}), "draft_end after picture");
    check(tn[0] == 15, "the drafter can start immediately after a picture");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
