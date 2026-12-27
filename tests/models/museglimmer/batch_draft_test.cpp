// tests/models/museglimmer/batch_draft_test.cpp - the drafter in batch rounds on a pack: four slots decode a window
// together (the drafter's context of every segment committed in one pass) and four others the same windows alone; then
// the first four draft in one shared pass (draft_batch) and their twins in two passes of two. The batch's next tokens,
// and every slot's draft ids and confidences, must be its twin's bit for bit: the rings the batch wrote are the ones each
// slot's own commit writes, and a block's tree does not depend on the blocks beside it in its pass. A twin's block drafted
// alone (draft_begin) offers the same tree: its nodes marked by 2 and the chance that each is kept.
// Needs a Muse Glimmer pack with its drafter (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. Pass --split
// or --tensor after the pack to run it on two cards.
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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

constexpr int kSlots = 4, kDrafts = 15, kWindow = 3;

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    bool split = false, tensor = false;
    std::string pack = env ? env : "";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--split") == 0) split = true;
        else if (std::strcmp(argv[i], "--tensor") == 0) tensor = true;
        else pack = argv[i];
    }
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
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
    req.sessions = 2 * kSlots;
    req.draft = true;
    req.spec = 16;
    if (split || tensor) {
        if (devices < 2) {
            std::printf("skip: --split and --tensor need two CUDA devices\n");
            return 77;
        }
        req.gpus.mode = tensor ? program::GpuMode::Tensor : program::GpuMode::Split;
        if (split) req.gpus.given = {0.5, 0.5};
        for (int i = 0; i < 2; ++i) {
            model::GpuCards::Card c;
            c.device = c.index = i;
            c.label = "GPU " + std::to_string(i);
            size_t free = 0, total = 0;
            cudaSetDevice(i);
            cudaMemGetInfo(&free, &total);
            c.free = free;
            req.gpus.cards.push_back(c);
        }
        cudaSetDevice(0);
    }
    model::Started started;
    need(a->start(req, started), "start");
    check((int) started.sessions.size() == 2 * kSlots, "eight slots start");
    if (g_failures) return 1;
    // slot i and its twin kSlots + i hold the same prompt; the prompts differ in length and in tokens
    const std::vector<std::vector<int32_t>> prompts = {
        {954, 7963, 323, 11698, 373}, {954, 7963, 323, 6996, 373, 310}, {26, 589, 3168, 373}, {702, 1574, 954, 6996, 323, 290, 6996}};
    std::vector<model::ModelSession*> s;
    for (auto& p : started.sessions) s.push_back(p.get());
    int32_t next[2 * kSlots] = {};
    int64_t pos[2 * kSlots] = {};
    for (int i = 0; i < 2 * kSlots; ++i) {
        const std::vector<int32_t>& p = prompts[(size_t) (i % kSlots)];
        need(s[(size_t) i]->prepare(), "prepare");
        check(!s[(size_t) i]->draft_on_admission(), "the batch defers drafting to the shared rounds");
        need(s[(size_t) i]->kv_back(256), "kv_back");
        model::DecodeRequest r;
        r.tokens = p.data(), r.n_tokens = (int) p.size(), r.pos = 0, r.next_token = &next[i];
        if (i >= kSlots && !split && !tensor) {   // (two cards read no prompt beside the windows: prefill_window_rows is 0)
            // The twin reads all but the last token on the side scratch. Its taps must reach the same draft ring.
            model::PrefillRequest prefix;
            prefix.tokens = p.data(), prefix.n_tokens = prefix.total_tokens = r.n_tokens - 1, prefix.pos = 0, prefix.beside = true;
            need(s[(size_t) i]->prefill_chunk(prefix), "side prefill");
            r.tokens = p.data() + prefix.n_tokens, r.pos = prefix.n_tokens, r.n_tokens = 1;
        }
        need(s[(size_t) i]->decode_window(r), "prompt");
        if (i >= kSlots) check(next[i] == next[i - kSlots], "the twins pick the same token after the prompt");
        pos[i] = (int64_t) p.size();
    }
    // a window of three rows each: the pick and two fixed tokens; the first four together, their twins alone
    int32_t win[2 * kSlots][kWindow];
    model::DecodeRequest w[2 * kSlots];
    for (int i = 0; i < 2 * kSlots; ++i) {
        win[i][0] = next[i], win[i][1] = 323, win[i][2] = 290;
        w[i].tokens = win[i], w[i].n_tokens = kWindow, w[i].pos = pos[i], w[i].next_token = &next[i];
    }
    need(s[0]->decode_batch(s.data(), w, kSlots), "decode_batch");
    for (int i = kSlots; i < 2 * kSlots; ++i) need(s[(size_t) i]->decode_window(w[i]), "decode_window");
    bool same_next = true;
    for (int i = 0; i < kSlots; ++i) same_next = same_next && next[i] == next[kSlots + i];
    check(same_next, "the batch window's picks are the lone windows'");
    for (int i = 0; i < 2 * kSlots; ++i) pos[i] += kWindow;
    // the first four draft in one pass, their twins in two passes of two
    int n_want[2 * kSlots];
    for (int i = 0; i < 2 * kSlots; ++i) n_want[i] = kDrafts;
    int32_t ids[2 * kSlots][16] = {};
    float conf[2 * kSlots][16] = {};
    int n[2 * kSlots] = {};
    need(s[0]->draft_batch(s.data(), next, pos, n_want, kSlots), "draft_batch");
    for (int i = 0; i < kSlots; ++i) need(s[(size_t) i]->draft_end(ids[i], conf[i], kDrafts, n[i], {}), "draft_end");
    for (int i = kSlots; i < 2 * kSlots; i += 2) {
        need(s[(size_t) i]->draft_batch(s.data() + i, next + i, pos + i, n_want + i, 2), "draft_batch");
        for (int k = i; k < i + 2; ++k) need(s[(size_t) k]->draft_end(ids[k], conf[k], kDrafts, n[k], {}), "draft_end");
    }
    for (int i = 0; i < kSlots; ++i) {
        const int t = kSlots + i;
        std::printf("  slot %d: %d drafts, first %d %.4f (twin: %d drafts, first %d %.4f)\n", i, n[i], ids[i][0], conf[i][0], n[t],
                    ids[t][0], conf[t][0]);
        check(n[i] == kDrafts && n[t] == kDrafts && std::memcmp(ids[i], ids[t], sizeof ids[i]) == 0 &&
                  std::memcmp(conf[i], conf[t], sizeof conf[i]) == 0,
              "slot " + std::to_string(i) + "'s drafts in the pass of four are its twin's in a pass of two, bit for bit");
    }
    // each twin alone: the same tree, every node marked by its chance
    for (int i = kSlots; i < 2 * kSlots; ++i) {
        int32_t tids[16] = {};
        float tconf[16] = {};
        int tn = 0;
        need(s[(size_t) i]->draft_begin(next[i], pos[i], kDrafts), "draft_begin");
        need(s[(size_t) i]->draft_end(tids, tconf, kDrafts, tn, {}), "draft_end");
        const bool marked = std::all_of(tconf, tconf + tn, [](float c) { return c > 2.0f && c <= 3.0f; });
        check(marked && tn == n[i] && std::memcmp(tids, ids[i], (size_t) tn * 4) == 0 && std::memcmp(tconf, conf[i], (size_t) tn * 4) == 0,
              "slot " + std::to_string(i) + " alone offers the tree of its shared pass, " + std::to_string(tn) + " marked nodes");
    }
    // Two passes whose slots ask for unequal depths. Compare one full head window and one row over its capacity
    // with the same blocks scored a pass at a time. (A call's longest ask sets its blocks' rows: both passes' is the same.)
    for (int extra : {0, 1}) {
        int want[] = {1, 9, 7, 15, 3, 9 + extra, 5, 15};
        for (int i = 0; i < 2 * kSlots; i += kSlots) {
            need(s[i]->draft_batch(s.data() + i, next + i, pos + i, want + i, kSlots), "reference pass");
            for (int j = i; j < i + kSlots; ++j)
                need(s[j]->draft_end(ids[j], conf[j], kDrafts, n[j], {}), "reference drafts");
        }
        need(s[0]->draft_batch(s.data(), next, pos, want, 2 * kSlots), "two draft passes");
        for (int i = 0; i < 2 * kSlots; ++i) {
            int32_t got[16] = {};
            float prob[16] = {};
            int len = 0;
            need(s[i]->draft_end(got, prob, kDrafts, len, {}), "two-pass drafts");
            check(len >= want[i] && n[i] == len && std::memcmp(got, ids[i], len * sizeof(*got)) == 0 &&
                      std::memcmp(prob, conf[i], len * sizeof(*prob)) == 0,
                  "two-pass draft ids and confidences match for slot " + std::to_string(i));
        }
    }
    // Fill all 64 rows, then vary the offsets, mix in a sampled request, run an all-sampled mixed top_k (20/64)
    // batch through sample_rows_sorted, and transition back to greedy. Every slot must match its lone twin bit-for-bit.
    kernels::SamplerParams sampled;
    sampled.temperature = 0.6f;
    sampled.seed = 37;
    kernels::SamplerParams sampled_k[2];
    sampled_k[0].temperature = 0.8f; sampled_k[0].top_k = 64; sampled_k[0].top_p = 0.95f; sampled_k[0].seed = 101;
    sampled_k[1].temperature = 0.7f; sampled_k[1].top_k = 20; sampled_k[1].top_p = 0.95f; sampled_k[1].seed = 202;
    for (int pass = 0; pass < 5; ++pass) {
        int32_t rows[2 * kSlots][16] = {};
        for (int i = 0; i < 2 * kSlots; ++i) {
            w[i] = {};
            ids[i][15] = 323;
            w[i].tokens = ids[i % kSlots];
            w[i].n_tokens = pass == 0 ? 16 : 1 + i % kSlots;
            w[i].pos = pos[i];
            w[i].row_tokens = rows[i];
            if (pass == 2 && i % kSlots == 1) w[i].sampling = &sampled;
            if (pass == 3) w[i].sampling = &sampled_k[i % 2];
            pos[i] += w[i].n_tokens;
        }
        need(s[0]->decode_batch(s.data(), w, kSlots), "draw batch");
        for (int i = 0; i < kSlots; ++i) {
            const int j = kSlots + i;
            need(s[(size_t) j]->decode_window(w[j]), "draw alone");
            const int last = w[i].n_tokens - 1;
            check(std::memcmp(rows[i], rows[j], (size_t) w[i].n_tokens * sizeof(int32_t)) == 0,
                  "slot " + std::to_string(i) + " has the same picks in the batch and alone");
            float lp[2][kernels::kLogprobStride] = {};
            for (int k = 0; k < 2; ++k) {
                const int t = k == 0 ? i : j;
                need(s[(size_t) t]->row_logprobs(last, 1, rows[t] + last, 0, lp[k]), "last logprob");
            }
            check(lp[0][0] == lp[1][0], "slot keeps the last pick's logprob");
            int32_t redraw = -1;
            need(s[(size_t) i]->resample_row(last, nullptr, nullptr, redraw), "redraw");
            check(redraw == rows[i][last], "slot redraws the same last pick");
        }
    }
    // Sampled trees: a node is drawn by its depth, not by its row, in the batch as alone.
    {
        int32_t anchor[2 * kSlots], tree[2 * kSlots][16] = {}, rows[2 * kSlots][16] = {};
        int accepted[2 * kSlots];
        std::fill(std::begin(anchor), std::end(anchor), 323);
        std::fill(std::begin(accepted), std::end(accepted), -1);
        for (int g = 0; g < 2 * kSlots; g += kSlots) {
            need(s[(size_t) g]->draft_batch(s.data() + g, anchor + g, pos + g, n_want + g, kSlots), "draft sampled trees");
            for (int i = g; i < g + kSlots; ++i) need(s[(size_t) i]->draft_end(ids[i], conf[i], kDrafts, n[i], {}), "take sampled trees");
        }
        for (int i = 0; i < 2 * kSlots; ++i) {
            tree[i][0] = anchor[i];
            std::copy(ids[i], ids[i] + n[i], tree[i] + 1);
            w[i] = {};
            w[i].tokens = tree[i], w[i].n_tokens = n[i] + 1, w[i].pos = pos[i];
            w[i].sampling = &sampled_k[i % 2], w[i].row_tokens = rows[i], w[i].tree_accepted = &accepted[i];
        }
        need(s[0]->decode_batch(s.data(), w, kSlots), "draw sampled trees together");
        for (int i = 0; i < kSlots; ++i) {
            const int j = kSlots + i;
            need(s[(size_t) j]->decode_window(w[j]), "draw a sampled tree alone");
            check(accepted[i] >= 0 && accepted[i] == accepted[j] && n[i] == n[j] &&   // (the rows behind the kept path hold nothing)
                      std::memcmp(rows[i], rows[j], (size_t) (accepted[i] + 1) * sizeof(int32_t)) == 0,
                  "slot " + std::to_string(i) + " draws the same words over its tree in the batch and alone, " +
                      std::to_string(accepted[i]) + " and " + std::to_string(accepted[j]) + " kept");
        }
    }
    // Test a partial trim even on a card without space for the larger batch.
    int32_t offer[16] = {323}, picks[16] = {};
    int offered = 0;
    auto make_offer = [&] {
        model::DecodeRequest prefix;
        prefix.tokens = prompts[0].data(), prefix.n_tokens = (int) prompts[0].size();
        need(s[1]->decode_window(prefix), "prefix before a solo offer");
        need(s[1]->draft_begin(offer[0], prefix.n_tokens, kDrafts), "solo offer");
        need(s[1]->draft_end(offer + 1, conf[1], kDrafts, offered, {}), "take the solo offer");
        check(offered == kDrafts, "the solo offer fills a window");
    };
    auto no_tree = [&](int64_t at, const char* label) {
        int accepted = -1;
        model::DecodeRequest old;
        old.tokens = offer, old.n_tokens = offered + 1, old.pos = at;
        old.tree_accepted = &accepted, old.row_tokens = picks;
        need(s[1]->decode_window(old), "reuse the previously offered tokens");
        check(accepted == -1, label);
    };
    {
        const int64_t cut = (int64_t) prompts[0].size() - 1;
        make_offer();
        s[1]->kv_trim(cut);
        no_tree(cut, "a partial trim invalidates a later tree");
        make_offer();
        model::PrefillRequest q;
        q.tokens = prompts[0].data(), q.n_tokens = q.total_tokens = (int) prompts[0].size();
        q.stop = [] { return true; };
        need(s[1]->prefill_chunk(q), "interrupt a replacement prompt before its first row");
        no_tree(0, "an interrupted replacement invalidates the previous tree");
    }

    // Keep the additional one-row test on one card, separate from the eight-slot split's memory budget.
    if (split) return g_failures ? 1 : 0;
    s.clear();
    started.sessions.clear();
    started.model.reset();
    req.sessions = 16;
    const auto large = a->start(req, started);
    if (!large.ok() && (large.status == model::Status::Refused || core::settings_refused().load())) {
        std::printf("skip: one-row round refused: %s\n", large.message.c_str());
        return g_failures ? 1 : 0;
    }
    need(large, "start for the one-row round");
    for (auto& session : started.sessions) s.push_back(session.get());
    bool enough = (int) s.size() == req.sessions;
    for (int i = 0; enough && i < req.sessions; ++i) {
        const auto result = s[i]->kv_back(32);
        if (result.status == model::Status::Refused) enough = false;
        else need(result, "back the other anchors");
    }
    if (!enough) {
        std::printf("skip: insufficient KV space for the one-row round\n");
        return g_failures ? 1 : 0;
    }
    // A round with no draft context replaces rows without projecting them.
    model::DecodeRequest text;
    text.tokens = prompts[0].data(), text.n_tokens = (int) prompts[0].size();
    need(s[0]->decode_window(text), "seed the ring before the skipped row");
    make_offer();
    std::vector<model::DecodeRequest> anchors((size_t) req.sessions);
    for (auto& r : anchors) r.tokens = prompts[1].data(), r.n_tokens = 1;
    need(s[0]->decode_batch(s.data(), anchors.data(), req.sessions), "rewind with one anchor per slot");
    int after = -1;
    need(s[0]->draft_begin(323, 1, kDrafts), "draft after a skipped row");
    need(s[0]->draft_end(ids[0], conf[0], kDrafts, after, {}), "finish after a skipped row");
    check(after == 0, "a skipped row invalidates the previous ring");
    no_tree(1, "a skipped row invalidates the previous tree");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
