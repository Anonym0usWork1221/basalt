// src/models/museglimmer/tensor_forward.cpp - two-card tensor-parallel execution (tensor.hpp): shared mapped-memory slab,
// decode and batch windows launched on both cards in step, and concurrent sharded prompt chunks.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/tp_rows10.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

constexpr int kHalvedRows = 512;   // a prompt chunk of these rows on goes as two halves when no other chunk is beside it

constexpr size_t align128(size_t n) { return (n + 127) & ~(size_t) 127; }

/// One card's inbox: the flags it waits on, then the partial sums and the embedded rows the other card sends it.
struct InboxLayout {
    size_t flags = 0, sums = 0;
    size_t bcast_x = 0, bcast_act = 0;
    size_t total = 0;
};

InboxLayout inbox_layout(int tile_rows, int E) {
    InboxLayout L;
    size_t at = 0;
    const auto take = [&at](size_t bytes) {
        const size_t p = at;
        at += align128(bytes);
        return p;
    };
    const size_t rows = 2 * (size_t) tile_rows * (size_t) E;   // two generations of every row slot
    L.flags = take(2 * (size_t) tile_rows * sizeof(TpFlag));
    L.sums = take(rows * sizeof(float));
    L.bcast_x = take(rows * sizeof(float));
    L.bcast_act = take(rows * sizeof(uint16_t));
    L.total = at;
    return L;
}

}  // namespace

TensorShared::~TensorShared() {
    sync();
    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(devs[r]);
        ahead[r].reset();
        for (PromptLane& a : lanes) {
            for (cudaEvent_t e : {a.packed[r], a.mlp[r], r == 0 ? a.committed : nullptr})
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : a.read[r]) cudaEventDestroy(e);
            for (cudaEvent_t e : a.sent[p2p ? r : 1 - r])
                if (e) cudaEventDestroy(e);
            for (auto& part : a.left[r])
                for (cudaEvent_t e : part)
                    if (e) cudaEventDestroy(e);
            for (cudaStream_t s : {a.copy[r], a.recv[r]})
                if (s) cudaStreamDestroy(s);
            if (a.stage[r]) cudaFreeHost(a.stage[r]);
        }
        if (ahead_stream[r]) cudaStreamDestroy(ahead_stream[r]);
        for (cudaEvent_t e : r == 0 ? std::array{head.packed, head.left, head.merged, window.placed}
                                    : std::array{head.taken, head.done, window.listed, cudaEvent_t{}})
            if (e) cudaEventDestroy(e);
        for (float* p : r == 0 ? std::array{head.parts, (float*) nullptr, (float*) nullptr, (float*) nullptr}
                               : std::array{head.logits1, head.parts1, window.norm1, window.blog1})
            if (p) cudaFree(p);
        if (r == 0 && head.out) cudaStreamDestroy(head.out);
    }
    if (head.rows_h) cudaFreeHost(head.rows_h);
    if (head.parts_h) cudaFreeHost(head.parts_h);
    if (window.words_h) cudaFreeHost(window.words_h);
    if (window.row_h) cudaFreeHost(window.row_h);
    {
        const core::OnDevice on(devs[0]);
        if (gen_dev[0]) cudaFree(gen_dev[0]);
        if (inbox[0]) cudaFree(inbox[0]);
    }
    {
        const core::OnDevice on(devs[1]);
        sh1.reset();
        if (stream1) cudaStreamDestroy(stream1);
        if (gen_dev[1]) cudaFree(gen_dev[1]);
        if (inbox[1]) cudaFree(inbox[1]);
    }
    if (host_slab) cudaFreeHost(host_slab);
}

bool TensorShared::sync() const {
    if (!stream1) return true;
    bool ok = true;
    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(devs[r]);
        if (ahead_stream[r]) ok &= cudaStreamSynchronize(ahead_stream[r]) == cudaSuccess;
        if (r == 1) ok &= cudaStreamSynchronize(stream1) == cudaSuccess;
        if (r == 0 && head.out) ok &= cudaStreamSynchronize(head.out) == cudaSuccess;
    }
    return ok;
}

bool TensorShared::init_lanes(const MuseGlimmerModel& m, std::string& err) {
    bool ok = true;
    const auto event = [&](cudaEvent_t& e) { ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
    for (int r = 0; r < kTensorCards && ok; ++r) {
        const core::OnDevice on(devs[r]);
        ahead[r] = std::make_unique<PromptPath>();
        if (!ahead[r]->init(m, err)) {
            err = "CUDA" + std::to_string(devs[r]) + ": " + err;
            return false;
        }
        ok = ok && cudaStreamCreateWithFlags(&ahead_stream[r], cudaStreamNonBlocking) == cudaSuccess;
        for (PromptLane& a : lanes) {
            ok = ok && cudaStreamCreateWithFlags(&a.copy[r], cudaStreamNonBlocking) == cudaSuccess;
            event(a.packed[r]);
            for (cudaEvent_t& e : a.sent[p2p ? r : 1 - r]) event(e);   // on the card whose copy brings them in
            if (!p2p) {   // the main card also sends the embedded rows
                const size_t row = r == 0 ? (size_t) m.geo().n_embd * sizeof(float) : bk::tp_row10_bytes(m.geo().n_embd);
                ok = ok && cudaStreamCreateWithFlags(&a.recv[r], cudaStreamNonBlocking) == cudaSuccess &&
                     cudaHostAlloc(&a.stage[r], (size_t) m.geo().chunk * row, cudaHostAllocPortable) == cudaSuccess;
                for (auto& part : a.left[r])
                    for (cudaEvent_t& e : part) event(e);
            }
            a.read[r].assign((size_t) m.geo().n_layers, nullptr);
            for (cudaEvent_t& e : a.read[r]) event(e);
            event(a.mlp[r]);
            if (r == 0) event(a.committed);
        }
        lanes[1].path[r] = ahead[r].get();
        lanes[1].stream[r] = ahead_stream[r];
    }
    if (!ok) {
        cudaGetLastError();
        err = "cannot create the prompt lanes' streams, events and page-locked memory";
        return false;
    }
    lanes[0].path[1] = &sh1->prompt;
    lanes[0].stream[1] = stream1;   // (the main card's: the reading session's)
    return true;
}

bool TensorShared::init_head(const MuseGlimmerModel& m, int rows, std::string& err) {
    const Geometry& g = m.geo();
    const int64_t r1 = m.draft_head1().rows;
    if (!m.has_drafter() || r1 == 0) return true;
    const int nc = bk::row_logprobs_chunks(g.n_vocab), c1 = nc - (int) ((m.head().rows - r1) / bk::kLogprobChunk);
    const size_t R = (size_t) std::max(rows, kBatchRows), part = (size_t) bk::logprob_part_floats(g.draft.top_k) * 4;
    {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0].rows = m.head().rows;
        const core::OnDevice on(devs[0]);
        window.first1 = wg::cut_rows(c, m.head().rows - r1);
        window.n1 = window.first1 > 0 ? std::max<int64_t>(g.n_vocab - window.first1, 0) : 0;
    }
    const size_t norm = (size_t) g.n_embd * 4;
    std::vector<float> w(norm / 4);
    bool ok = true;
    const auto event = [&](cudaEvent_t& e) { ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
    const auto dev = [&](float*& p, size_t bytes) { ok = ok && cudaMalloc((void**) &p, bytes) == cudaSuccess; };
    {
        const core::OnDevice on(devs[0]);
        event(window.placed);
        ok = ok && cudaMemcpy(w.data(), m.output_norm(), norm, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    {
        const core::OnDevice on(devs[1]);
        event(head.taken), event(head.done), event(window.listed);
        dev(head.logits1, R * (size_t) r1 * 4), dev(head.parts1, R * (size_t) c1 * part), dev(window.norm1, norm);
        if (m.sessions() > 1 && window.n1 > 0) dev(window.blog1, (size_t) kBatchRows * (size_t) window.n1 * 4);
        ok = ok && cudaMemcpy(window.norm1, w.data(), norm, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    const core::OnDevice on(devs[0]);
    event(head.packed), event(head.left), event(head.merged);
    dev(head.parts, R * (size_t) nc * part);
    ok = ok && cudaStreamCreateWithFlags(&head.out, cudaStreamNonBlocking) == cudaSuccess &&
         cudaHostAlloc((void**) &head.rows_h, R * (size_t) g.n_embd * 2, cudaHostAllocPortable) == cudaSuccess &&
         cudaHostAlloc((void**) &head.parts_h, R * (size_t) c1 * part, cudaHostAllocPortable) == cudaSuccess &&
         cudaHostAlloc((void**) &window.words_h, (size_t) kBatchRows * bk::kSamplerNarrowMax * sizeof(bk::RowWord),
                       cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
         cudaHostAlloc((void**) &window.row_h, (size_t) std::max<int64_t>(window.n1, 1) * 4, cudaHostAllocPortable) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        err = "out of memory for the head on two cards";
    } else if (window.n1 > 0) {
        basalt::log::info("basalt museglimmer", "gpu-mode tensor: CUDA%d scores a window's words from %lld on", devs[1], (long long) window.first1);
    }
    return ok;
}

// Each card's link, for the pace of the rows that cross beside a running product (TpEarly): the card copies out and in at once, as
// an exchange does. A few ms.
bool TensorShared::time_links(std::string& err) {
    constexpr size_t kBytes = 8u << 20;
    bool ok = true;
    for (int r = 0; r < kTensorCards && ok; ++r) {
        const core::OnDevice on(devs[r]);
        void *dev = nullptr, *host = nullptr;
        cudaStream_t st[2] = {};
        ok = cudaMalloc(&dev, 2 * kBytes) == cudaSuccess && cudaMallocHost(&host, 2 * kBytes) == cudaSuccess;
        for (cudaStream_t& s : st) ok = ok && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
        double best = 1e9;
        for (int i = 0; i < 4 && ok; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(host, dev, kBytes, cudaMemcpyDeviceToHost, st[0]) == cudaSuccess &&
                 cudaMemcpyAsync((char*) dev + kBytes, (char*) host + kBytes, kBytes, cudaMemcpyHostToDevice, st[1]) == cudaSuccess &&
                 cudaStreamSynchronize(st[0]) == cudaSuccess && cudaStreamSynchronize(st[1]) == cudaSuccess;
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        int khz = 0;
        ok = ok && cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, devs[r]) == cudaSuccess;
        if (ok) link_clocks[r] = best * khz * 1e3 / (double) kBytes;
        for (cudaStream_t s : st)
            if (s) cudaStreamDestroy(s);
        if (host) cudaFreeHost(host);
        if (dev) cudaFree(dev);
    }
    if (!ok) {
        cudaGetLastError();
        err = "cannot time the cards' links";
    }
    return ok;
}

bool TensorShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    devs[0] = m.device_of(0);
    devs[1] = m.device_of(1);
    const int E = m.geo().n_embd;
    const int tile = std::max(rows, kBatchRows);

    {
        const core::OnDevice on(devs[1]);
        if (cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(devs[1]);
            return false;
        }
        sh1 = std::make_unique<Shared>();
        if (!sh1->init(m, rows, Shared::Role::Later, err) || !sh1->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(devs[1]) + ": " + err;
            return false;
        }
    }

    const InboxLayout L = inbox_layout(tile, E);
    // open both ways and through the data check (tensor_open ran it); the driver alone would still say yes to a closed pair
    p2p = core::can_access_peer(devs[0], devs[1]) && core::can_access_peer(devs[1], devs[0]);
    constexpr size_t kErrBytes = 128;
    if (cudaHostAlloc(&host_slab, kErrBytes + (p2p ? 0 : 2 * L.total), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for tensor-parallel exchange";
        return false;
    }
    std::memset(host_slab, 0, kErrBytes + (p2p ? 0 : 2 * L.total));
    err_host = static_cast<uint32_t*>(host_slab);
    if (p2p) {
        for (int r = 0; r < kTensorCards; ++r) {
            const core::OnDevice on(devs[r]);
            if (cudaMalloc(&inbox[r], L.total) != cudaSuccess || cudaMemset(inbox[r], 0, L.total) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for tensor-parallel exchange on CUDA" + std::to_string(devs[r]);
                return false;
            }
        }
    }

    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(devs[r]);
        void* d_base_v = nullptr;
        if (cudaHostGetDevicePointer(&d_base_v, host_slab, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "tensor-parallel slab is not mapped on CUDA" + std::to_string(devs[r]);
            return false;
        }
        const size_t counters = (size_t) tile * sizeof(uint64_t) + (size_t) ((E + 127) / 128 + tile) * sizeof(uint32_t);
        if (cudaMalloc(&gen_dev[r], counters) != cudaSuccess || cudaMemset(gen_dev[r], 0, counters) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for tensor-parallel counters on CUDA" + std::to_string(devs[r]);
            return false;
        }
        uint8_t* db = static_cast<uint8_t*>(d_base_v);
        const auto inbox_of = [&](int c) { return p2p ? static_cast<uint8_t*>(inbox[c]) : db + kErrBytes + (size_t) c * L.total; };
        uint8_t* const mine = inbox_of(r);
        uint8_t* const peer = inbox_of(1 - r);
        TpLink& dl = decode_link[r];
        dl.tx = reinterpret_cast<float*>(peer + L.sums);
        dl.rx = reinterpret_cast<const float*>(mine + L.sums);
        dl.bcast_x = reinterpret_cast<float*>(inbox_of(1) + L.bcast_x);
        dl.bcast_act = reinterpret_cast<uint16_t*>(inbox_of(1) + L.bcast_act);
        dl.my_flags = reinterpret_cast<TpFlag*>(peer + L.flags);
        dl.peer_flags = reinterpret_cast<const TpFlag*>(mine + L.flags);
        dl.gen = gen_dev[r];
        ready[r] = reinterpret_cast<uint32_t*>(gen_dev[r] + tile);
        dl.err_flag = reinterpret_cast<uint32_t*>(db);
        dl.tile_rows = tile;
        int khz = 0;
        const double bytes = core::device_mem_bytes(devs[r]);
        if (cudaDeviceGetAttribute(&dl.callers, cudaDevAttrMultiProcessorCount, devs[r]) != cudaSuccess ||
            cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, devs[r]) != cudaSuccess || bytes <= 0.0) {
            cudaGetLastError();
            dl.callers = 0;   // (nothing is called ahead)
        } else {
            dl.call_clocks = (int) (dl.callers * 4096.0 * khz * 1e3 / bytes);   // together as fast as the memory reads
        }
    }
    if (!p2p && !time_links(err)) return false;
    basalt::log::info("basalt museglimmer", "gpu-mode tensor: CUDA%d and CUDA%d link over %s", devs[0], devs[1],
                      p2p ? "P2P" : "host memory");
    return init_head(m, tile, err) && init_lanes(m, err);
}

void TensorShared::send(PromptLane& a, int r, int part, void* dst, const void* src, size_t at, size_t bytes) const {
    const auto ck = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("the cards' exchange: ") + cudaGetErrorString(e));
    };
    const core::OnDevice on(devs[r]);
    if (p2p) {
        for (cudaEvent_t e : a.packed) ck(cudaStreamWaitEvent(a.copy[r], e, 0));
        ck(cudaMemcpyPeerAsync(dst, devs[1 - r], src, devs[r], bytes, a.copy[r]));
        ck(cudaEventRecord(a.sent[r][part], a.copy[r]));
        return;
    }
    const size_t piece = std::max(PromptLane::kPieceBytes, align128((bytes + PromptLane::kPieces - 1) / PromptLane::kPieces));
    ck(cudaStreamWaitEvent(a.copy[r], a.sent[r][part], 0));   // the part before has been read out of the page-locked memory
    ck(cudaStreamWaitEvent(a.copy[r], a.packed[r], 0));
    const core::OnDevice other(devs[1 - r]);
    ck(cudaStreamWaitEvent(a.recv[1 - r], a.packed[1 - r], 0));
    uint8_t* const host = static_cast<uint8_t*>(a.stage[r]) + at;
    for (size_t b = 0, i = 0; b < bytes; b += piece, ++i) {
        const size_t n = std::min(piece, bytes - b);
        const cudaEvent_t left = a.left[r][part][b + n < bytes ? i : PromptLane::kPieces - 1];   // the last piece's: wait_left's
        {
            const core::OnDevice out(devs[r]);
            ck(cudaMemcpyAsync(host + b, static_cast<const uint8_t*>(src) + b, n, cudaMemcpyDeviceToHost, a.copy[r]));
            ck(cudaEventRecord(left, a.copy[r]));
        }
        ck(cudaStreamWaitEvent(a.recv[1 - r], left, 0));
        ck(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + b, host + b, n, cudaMemcpyHostToDevice, a.recv[1 - r]));
    }
    ck(cudaEventRecord(a.sent[r][part], a.recv[1 - r]));
}

void TensorShared::wait_left(PromptLane& a, int r, int part) const {
    cudaStreamWaitEvent(a.stream[r], p2p ? a.sent[r][part] : a.left[r][part][PromptLane::kPieces - 1], 0);
}

void TensorShared::arrive(PromptLane& a, int part) const {
    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(devs[r]);
        wait_left(a, r, part);
        cudaStreamWaitEvent(a.stream[r], a.sent[1 - r][part], 0);
    }
}

bool Session::tensor_init(std::string& err) {
    if (!sh_->tensor) {
        auto ts = std::make_unique<TensorShared>();
        if (!ts->init(m_, sh_->R, err)) return false;
        sh_->tensor = std::move(ts);
    }
    const WindowHead& w = sh_->tensor->window;
    if (w.n1 == 0) return true;
    const core::OnDevice on(sh_->tensor->devs[1]);
    const size_t rows = (size_t) session_logit_rows(m_.sessions(), m_.verify_rows());
    if (cudaMalloc((void**) &logits1_, rows * (size_t) w.n1 * 4) == cudaSuccess) return true;
    cudaGetLastError();
    err = "out of memory for the window's logits on the second card";
    return false;
}

bool Session::tensor_sync() const { return !sh_ || !sh_->tensor || sh_->tensor->sync(); }

bool Session::cards_met() const {
    if (!sh_ || !sh_->tensor || *sh_->tensor->err_host == 0) return true;
    basalt::log::error("basalt museglimmer", "tensor: a card waited in vain for the other one's half: the window's rows are dropped");
    return false;
}

bool Session::settled() { return core::window_sync::host_sync(stream_) == cudaSuccess && cards_met(); }

KvSegs Session::kv_segs_rank(int l, int rank) const {
    if (rank == 0) return kv_segs(l);
    KvSegs s;
    if (!view_) {
        s.c[0] = tensor_caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->tensor_caches_[(size_t) l];
    return s;
}

void Session::tensor_begin(int rank, int rows) {
    TensorShared& ts = *sh_->tensor;
    const int E = g_.n_embd;
    if (rank != 0) return tp_broadcast_recv(ts.sh1->x, ts.sh1->act, rows, E, ts.decode_link[1], ts.stream1);
    Shared& x = *x_;
    const Mat& em = m_.embedding();
    embed_rows(em.w, em.scale, em.rows, x.io, rows, E, g_.rms_eps, x.x, stream_);
    wg::norm_pack(x.x, m_.layer(0, 0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_, m_.fp16_rows());
    tp_broadcast_send(x.x, x.act, rows, E, ts.decode_link[0], stream_);
}

void Session::tensor_layer(int l, int rank, int rows, int64_t full_keys, bool tree, bool norm1) {
    TensorShared& ts = *sh_->tensor;
    Shared& x = rank == 0 ? *x_ : *ts.sh1;
    const cudaStream_t st = rank == 0 ? stream_ : ts.stream1;
    const TpLink& link = ts.decode_link[rank];
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) (g_.n_head / 2) * g_.hd;
    const int64_t kd = (int64_t) (g_.n_kv / 2) * g_.hd;
    const int64_t QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    constexpr int64_t kWarmKeys = 8192;
    constexpr double kTurn = 0.8;   // of the time two copies take for a row's bytes: kernels' accesses pass a link a little faster

    // a sublayer's last product, whose partial sums start to cross while it runs
    const auto last = [&](const Mat& m, float* y, const void* act) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = m.K;
        c.m[0] = {m.w, m.rows, m.scale, y, E};
        c.ready = ts.ready[rank], c.ready_seq = ++ts.ready_seq[rank];
        c.fp16 = m_.fp16_rows();
        wg::gemm(c, act, rows, x.ws, st);
        const int values = (int) (wg::early_rows(c) / 512 * 512);
        // a row's turn on the link: the early ones cross beside the product, no faster than the slower card takes them
        const auto turn = [](double clocks, int n) { return (int) (kTurn * clocks * (double) bk::tp_row10_bytes(n)); };
        return TpEarly{c.ready, c.ready_seq, values, turn(std::max(ts.link_clocks[0], ts.link_clocks[1]), values), turn(ts.link_clocks[rank], E - values)};
    };

    const LayerWeights& w = m_.layer(l, rank);
    const LayerShape& s = w.sh;
    product(x, w.qgkv, x.qg, QG, rows, x.act, m_.fp16_rows(), st);
    Prep p;
    p.q = x.qg, p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
    p.pos = pos;
    p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
    p.sh = s;
    p.kv_type = m_.layer_kv_type(l);
    p.q_out = x.qp;
    p.kv = kv_segs_rank(l, rank);
    p.tree = tree ? x.tree_keys() : nullptr;
    p.warm_keys = kWarmKeys;
    attn_prep(p, rows, st);

    Attn a;
    a.q = x.qp, a.pos = pos, a.gate = x.qg + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m_.layer_kv_type(l);
    a.kv = p.kv;
    a.max_keys = s.window > 0 ? s.window : full_keys;
    a.scratch = x.attn_scr;
    a.act = x.act, a.act_fp16 = m_.fp16_rows();
    a.tree = p.tree;
    // The memory idles through the attention and the exchanges: they call part of the weights to come (wgemm::Ahead). Most of
    // it is for gate and up, the longest wait for memory; the products before it hardly run faster from the L2. The attention of
    // several chats needs the L2 for its own outputs and calls little.
    const int kAttnPicks = rows <= 16 ? 8 : 2;
    wg::Call mlp;
    mlp.fmt = wg::Format::Nvfp4;
    mlp.K = E;
    mlp.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, w.gate.rows};
    mlp.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, w.up.rows};
    mlp.n = 2;
    mlp.epi = wg::Epilogue::SwiGLU;
    mlp.act_out = x.act_h;
    mlp.fp16 = m_.fp16_rows();
    a.ahead = wg::ahead(mlp, rows, 0, kAttnPicks);
    attn_rows(a, qd, rows, st);

    const TpEarly o = last(w.o, x.tmp, x.act);
    tp_allreduce_add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, link, st, o,
                               wg::ahead(mlp, rows, kAttnPicks), m_.fp16_rows());

    wg::gemm(mlp, x.act, rows, x.ws, st);
    const TpEarly down = last(w.down, x.mlp, x.act_h);

    FfnEnd fe;
    fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
    wg::Ahead next;
    if (l + 1 < g_.n_layers) {
        const Mat& m = m_.layer(l + 1, rank).qgkv;
        wg::Call c;
        c.fmt = wg::Format::Nvfp4, c.K = m.K, c.m[0] = {m.w, m.rows, m.scale, nullptr, m.rows}, c.fp16 = m_.fp16_rows();
        next = wg::ahead(c, rows);
        fe.next_w = m_.layer(l + 1, rank).attn_norm;
        fe.act = x.act, fe.act_fp16 = m_.fp16_rows();
    } else if (rank == 0 || norm1) {
        fe.next_w = rank == 0 ? m_.output_norm() : ts.window.norm1;
        fe.xn = x.xn;
    }
    tp_allreduce_ffn_end(fe, rows, E, link, st, down, next);

    for (int j = 0; rank == 0 && j < kTaps; ++j)
        if (kTapLayers[j] == l) drafter_tap(j, x.x, rows);
}

void Session::tensor_head(int rows, int head, float* logits) {
    if (head <= 0) return;
    Shared& x = *x_;
    const int E = g_.n_embd;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_, m_.fp16_rows());
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, m_.fp16_rows(), stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// A card's words of the head over the last `head` rows, bit for bit as one card scores them all (WindowHead's cut).
void Session::tensor_head_part(int rank, int rows, int head, float* logits) {
    TensorShared& ts = *sh_->tensor;
    Shared& x = rank == 0 ? *x_ : *ts.sh1;
    const cudaStream_t st = rank == 0 ? stream_ : ts.stream1;
    const Mat &hm = m_.head(), &h1 = m_.draft_head1();
    const int E = g_.n_embd;
    const int64_t r0 = ts.window.first1, skip = r0 - (hm.rows - h1.rows), ld = rank == 0 ? r0 : h1.rows - skip;   // card 1's rows before the cut
    float* raw = rank == 0 ? x.hraw : ts.head.logits1;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, st, m_.fp16_rows());
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = E;
    c.fp16 = m_.fp16_rows();
    if (rank == 0) c.m[0] = {hm.w, r0, hm.scale, raw, ld, hm.w + bk::nvfp4p::scale_offset(hm.rows, hm.K)};
    else c.m[0] = {h1.w + bk::nvfp4p::scale_offset(skip, h1.K), ld, h1.scale, raw, ld,
                   h1.w + bk::nvfp4p::scale_offset(h1.rows, h1.K) + bk::nvfp4p::scale_index(skip, 0, h1.K)};
    c.n = 1;
    wg::gemm(c, x.act, head, x.ws, st);
    softcap_rows(raw, ld, head, rank == 0 ? r0 : ts.window.n1, g_.out_mult, g_.softcap, logits, st, rank == 0 ? g_.n_vocab : 0);
}

int Session::words_needed(const model::DecodeRequest& r) const {
    if (!m_.tensor() || !logits1_ || whole_for_ > 0 || r.logits || (r.history && r.history_len > 0) || draws_.bias()) return 0;
    const bk::SamplerParams* p = r.sampling;
    if (p && p->allow_mask) return 0;
    if (!p || p->greedy || p->temperature <= 0.f) return 1;
    return p->top_k >= 1 && p->top_k <= bk::kSamplerNarrowMax ? p->top_k : 0;
}

float* Session::window_logits1(int head) const {
    return window_logits(head) == logits_ ? logits1_ : sh_->tensor->window.blog1;
}

bool Session::whole_rows(int row0, int n) {
    if (words_ == 0) return true;
    const WindowHead& w = sh_->tensor->window;
    const size_t bytes = (size_t) w.n1 * 4;
    for (int t = row0; t < row0 + n; ++t) {
        if (whole_[t]) continue;
        {
            const core::OnDevice on(sh_->tensor->devs[1]);
            const cudaStream_t s1 = sh_->tensor->stream1;
            if (cudaMemcpyAsync(w.row_h, head_logits1_ + (size_t) row1_[t] * w.n1, bytes, cudaMemcpyDeviceToHost, s1) != cudaSuccess ||
                cudaStreamSynchronize(s1) != cudaSuccess)
                return false;
        }
        if (cudaMemcpyAsync(head_logits_ + (size_t) t * g_.n_vocab + w.first1, w.row_h, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return false;
        whole_[t] = true;
    }
    return true;
}

// The drafts' head over `rows` packed rows (fp16 ones with fp16_rows()) on both cards, into ts.head.parts: each card's product and its rows' chunks,
// card 1's crossing through page-locked memory while card 0 runs its own. The rows' logits are read nowhere else.
void Session::tensor_draft_head(const void* packed, int rows, float* logits, cudaStream_t s) {
    TensorShared& ts = *sh_->tensor;
    DraftHead& h = ts.head;
    const Mat &hm = m_.head(), &h1 = m_.draft_head1();
    const int V = g_.n_vocab, top = m_.drafter().g.top_k, nc = bk::row_logprobs_chunks(V), pf = bk::logprob_part_floats(top);
    const int64_t r0 = hm.rows - h1.rows;
    const int c0 = (int) (r0 / bk::kLogprobChunk), c1 = nc - c0;
    const size_t in = (size_t) rows * g_.n_embd * 2, back = (size_t) c1 * pf * 4;
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = g_.n_embd;
    c.fp16 = m_.fp16_rows();
    cudaEventRecord(h.packed, s);
    cudaStreamWaitEvent(h.out, h.packed, 0);
    cudaStreamWaitEvent(h.out, h.taken, 0);   // (a pass before this one has read the page-locked rows)
    cudaMemcpyAsync(h.rows_h, packed, in, cudaMemcpyDeviceToHost, h.out);
    cudaEventRecord(h.left, h.out);
    {
        const core::OnDevice on(ts.devs[1]);
        const cudaStream_t s1 = ts.stream1;
        cudaStreamWaitEvent(s1, h.left, 0);
        cudaMemcpyAsync(ts.sh1->act, h.rows_h, in, cudaMemcpyHostToDevice, s1);
        cudaEventRecord(h.taken, s1);
        c.m[0] = {h1.w, h1.rows, h1.scale, h.logits1, h1.rows};
        {
            const bk::PdlScope pdl(true, true);
            wg::gemm(c, ts.sh1->act, rows, ts.sh1->ws, s1);
        }
        bk::row_logprob_parts(h.logits1, rows, V, c0, c1, top, h.parts1, c1, s1, h1.rows);
        cudaStreamWaitEvent(s1, h.merged, 0);
        cudaMemcpyAsync(h.parts_h, h.parts1, (size_t) rows * back, cudaMemcpyDeviceToHost, s1);
        cudaEventRecord(h.done, s1);
    }
    c.m[0] = {hm.w, r0, hm.scale, logits, r0, hm.w + bk::nvfp4p::scale_offset(hm.rows, hm.K)};
    wg::gemm(c, packed, rows, sh_->ws, s);
    bk::row_logprob_parts(logits, rows, V, 0, c0, top, h.parts, nc, s, r0);
    cudaStreamWaitEvent(s, h.done, 0);
    cudaMemcpy2DAsync(h.parts + (size_t) c0 * pf, (size_t) nc * pf * 4, h.parts_h, back, back, (size_t) rows, cudaMemcpyHostToDevice, s);
    cudaEventRecord(h.merged, s);
}

// What names the kernels of the batch window in view_: its rows (the products') and the attention's groups of them (attn_rows
// cuts it every kRows rows). `tree`: the window's rows come with key tables.
uint64_t Session::batch_kernels(int64_t full_keys, bool tree) const {
    uint64_t k = (uint64_t) view_->w.rows;
    for (int r0 = 0; r0 < view_->w.rows; r0 += kRows) {
        int most = 0;
        for (const model::BatchWindow::Seg& s : view_->w.segs)
            most = std::max(most, std::min(s.row0 + s.rows, r0 + kRows) - std::max(s.row0, r0));
        const bool one = !tree && view_->w.rows - r0 == 1;   // the last call's only row (a window layer's cells are always fp16)
        k |= (uint64_t) attn_group_rows(most, g_.window, one) << 16 |
             (uint64_t) attn_group_rows(most, full_keys, one && m_.kv_type() == KvType::F16) << 32;
    }
    return k;
}

// A window on both cards, launched a layer on each at a time: the cards start while the rest goes out, where a graph holds a
// window up for its launch (1.4 ms here) and a batch's new composition for its capture (6 ms). A kernel's first launch may
// wait for its card, and the card for the other one's kernel, which is not out yet: the first window of a set of kernels is
// captured once and the graph dropped, which loads them with both cards idle. `shape` names a solo window's kernels.
// `tree`: a window with a tree, whose depths and key tables are staged in tree_h_ and on the main card; the other card gets
// its own copy.
bool Session::tensor_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err, bool tree) {
    TensorShared& ts = *sh_->tensor;
    const int words = head > 0 ? view_ ? ts.window.words : words_ : 0;
    float* logits1 = words > 0 ? view_ ? ts.window.blog1 : window_logits1(head) : nullptr;
    if (words > 0) shape |= 1ull << 61;
    if (*ts.err_host != 0) {
        err = "tensor-parallel peer synchronization timed out";
        return false;
    }
    {
        const core::OnDevice on(ts.devs[1]);
        cudaMemcpyAsync(ts.sh1->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, ts.stream1);
        if (tree)
            cudaMemcpyAsync(ts.sh1->tree, tree_h_, Shared::tree_bytes(rows), cudaMemcpyHostToDevice, ts.stream1);
    }
    const auto run = [&](int r, bool first, auto&& f) {
        const core::OnDevice on(ts.devs[r]);
        const bk::PdlScope pdl(true, first);
        f(r);
    };
    if (view_) shape |= 1ull << 63 | (uint64_t) tree << 62 | batch_kernels(full_keys, tree);
    if (ts.loaded.insert(shape).second) {   // kernels no window has run
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !ts.sync()) {
            err = "a card's stream failed before a window of new kernels";
            return false;
        }
        for (int r = kTensorCards - 1; r >= 0; --r) {
            const core::OnDevice on(ts.devs[r]);
            const cudaStream_t st = r == 0 ? stream_ : ts.stream1;
            core::CapturedGraph load;
            if (!load.begin(st, err)) return false;
            run(r, true, [&](int) { tensor_begin(r, rows); });
            run(r, false, [&](int) {
                for (int l = 0; l < g_.n_layers; ++l) tensor_layer(l, r, rows, full_keys, tree, words > 0);
                if (words > 0) tensor_head_part(r, rows, head, r == 0 ? logits : logits1);
                else if (r == 0) tensor_head(rows, head, logits);
            });
            if (!load.end(st, err)) return false;
        }
    }
    for (int r = kTensorCards - 1; r >= 0; --r) run(r, true, [&](int) { tensor_begin(r, rows); });
    for (int l = 0; l < g_.n_layers; ++l)
        for (int r = kTensorCards - 1; r >= 0; --r) run(r, false, [&](int) { tensor_layer(l, r, rows, full_keys, tree, words > 0); });
    if (words == 0) {
        run(0, false, [&](int) { tensor_head(rows, head, logits); });
        return check(err);
    }
    WindowHead& w = ts.window;
    run(1, false, [&](int) { tensor_head_part(1, rows, head, logits1); });
    {
        const core::OnDevice on(ts.devs[1]);
        cudaStreamWaitEvent(ts.stream1, w.placed, 0);   // (the window before this one has read its words)
        bk::first_words(logits1, head, (int) w.n1, (int) w.first1, words, w.words_h, ts.stream1);
        cudaEventRecord(w.listed, ts.stream1);
    }
    run(0, false, [&](int) { tensor_head_part(0, rows, head, logits); });
    cudaStreamWaitEvent(stream_, w.listed, 0);
    bk::place_words(w.words_h, head, words, (int) w.first1, g_.n_vocab, logits, stream_);
    cudaEventRecord(w.placed, stream_);
    return check(err);
}

// What a piece on lane `k` starts with, queued: its rows on both cards and the first layer's input.
void Session::tensor_enter(int k, const PromptPiece& piece) {
    TensorShared& ts = *sh_->tensor;
    if (*ts.err_host != 0) throw std::runtime_error("tensor-parallel peer synchronization timed out");
    PromptLane& a = ts.lanes[k];
    PromptPiece& p = a.piece = piece;
    p.layer = 0;
    p.drafted = p.drafted && ds_;   // a picture's rows are the drafter's context too
    if (k == 0) a.path[0] = &sh_->prompt, a.stream[0] = stream_;
    {
        const core::OnDevice on(ts.devs[0]);
        p.pos[0] = p.tokens ? a.path[0]->tensor_embed(p.tokens, p.rows, p.pos0, a.stream[0])
                            : a.path[0]->tensor_picture(p.picture, p.rows, p.pos0, a.stream[0]);
        cudaEventRecord(a.packed[0], a.stream[0]);
        a.path[0]->tensor_attn_input(0, 0, p.rows, a.stream[0]);
    }
    {
        const core::OnDevice on(ts.devs[1]);
        p.pos[1] = a.path[1]->positions(p.rows, p.pos0, a.stream[1]);
        cudaEventRecord(a.packed[1], a.stream[1]);
    }
    ts.send(a, 0, 0, a.path[1]->x_rows(), a.path[0]->x_rows(), 0, (size_t) p.rows * g_.n_embd * 4);
    {
        const core::OnDevice on(ts.devs[1]);
        cudaStreamWaitEvent(a.stream[1], a.sent[0][0], 0);
        a.path[1]->tensor_attn_input(0, 1, p.rows, a.stream[1]);
    }
    ts.wait_left(a, 0, 0);   // the main card's rows change from the first sum on
}

// The next layer of lane `k`'s piece, queued: both cards run every sublayer on their half. The attention's output crosses as the
// NVFP4 rows its last product reads, a sixth of a partial sum's bytes, and both cards run that product over all the heads; the
// MLP's partial sums cross packed, a part while the next one computes. The piece before it on the other lane has written and read
// a layer's cells before this one writes them (PromptLane::read). The other lane's last MLP is through before this one's starts:
// the lanes' callers queue them a layer at a time in turn, so one lane's rows cross, and its next attention runs, while the other
// one's MLP has the card. (Both MLPs at once would leave the cards waiting for eight parts on the link and nothing else to do.)
void Session::tensor_piece_layer(int k) {
    TensorShared& ts = *sh_->tensor;
    PromptLane& a = ts.lanes[k];
    const PromptLane& other = ts.lanes[1 - k];
    PromptPiece& p = a.piece;
    const int n = p.rows, l = p.layer++;
    const bool last = l + 1 == g_.n_layers, ends = last && p.kv_only && !(p.drafted && tap_after(l));   // the layer's rows have no reader
    const auto each = [&](auto&& f) {
        for (int r = 0; r < kTensorCards; ++r) {
            const core::OnDevice on(ts.devs[r]);
            f(r, *a.path[r], a.stream[r]);
        }
    };
    // A part of both cards' rows for each other, `at` bytes into their outboxes, once both have computed it.
    const auto cross = [&](bool attn, int part, size_t at, size_t bytes) {
        each([&](int r, PromptPath&, cudaStream_t st) { cudaEventRecord(a.packed[r], st); });
        for (int r = 0; r < kTensorCards; ++r)
            ts.send(a, r, part, a.path[1 - r]->inbox(attn) + at, a.path[r]->outbox(attn) + at, at, bytes);
    };
    each([&](int r, PromptPath& path, cudaStream_t st) {
        path.tensor_attn(l, r, n, p.pos0, p.pos[r], (r == 0 ? caches_ : tensor_caches_)[(size_t) l], other.read[r][(size_t) l],
                         a.read[r][(size_t) l], ends, st);
    });
    if (!ends) {
        cross(true, 0, 0, a.path[0]->outbox_bytes(true, n));
        ts.arrive(a, 0);
        each([&](int r, PromptPath& path, cudaStream_t st) {
            path.tensor_attn_sum(l, r, n, st);
            cudaStreamWaitEvent(st, other.mlp[r], 0);
        });
        constexpr int kTile = 256;   // tokens of a product's tile
        const int part = (n + PromptLane::kParts * kTile - 1) / (PromptLane::kParts * kTile) * kTile;
        const size_t row = bk::tp_row10_bytes(g_.n_embd);
        for (int r0 = 0, i = 0; r0 < n; r0 += part, ++i) {
            const int m = std::min(part, n - r0);
            each([&](int r, PromptPath& path, cudaStream_t st) { path.tensor_mlp(l, r, r0, m, st); });
            cross(false, i, (size_t) r0 * row, (size_t) m * row);
        }
        each([&](int r, PromptPath&, cudaStream_t st) { cudaEventRecord(a.mlp[r], st); });
        for (int r0 = 0, i = 0; r0 < n; r0 += part, ++i) {
            ts.arrive(a, i);
            each([&](int r, PromptPath& path, cudaStream_t st) { path.tensor_mlp_sum(l, r, r0, std::min(part, n - r0), st); });
        }
        if (!last) each([&](int r, PromptPath& path, cudaStream_t st) { path.tensor_attn_input(l + 1, r, n, st); });
        const core::OnDevice on(ts.devs[0]);
        for (int j = 0; p.drafted && j < kTaps; ++j)
            if (kTapLayers[j] == l) a.path[0]->drafter_tap(j, a.path[0]->x_rows(), n, a.stream[0]);
    }
    if (!last) return;
    if (p.drafted) {
        const core::OnDevice on(ts.devs[0]);
        cudaStreamWaitEvent(a.stream[0], other.committed, 0);
        a.path[0]->draft_commit(*ds_, n, p.pos0, a.stream[0]);
        cudaEventRecord(a.committed, a.stream[0]);
    }
    p.rows = 0;
}

// Reads the pieces, two in flight, their layers queued in turn. in(piece) hears of each one once its rows are in, in order; a
// piece is taken when its lane's last one is in, and none after `stop` says so.
template <class Stop, class In>
void Session::tensor_pieces(const std::vector<PromptPiece>& pieces, const Stop& stop, const In& in) {
    TensorShared& ts = *sh_->tensor;
    const PromptPiece* flying[2] = {};
    size_t at = 0;
    const auto land = [&](int k) {
        if (!flying[k]) return;
        for (int c = 0; c < kTensorCards; ++c) {
            const core::OnDevice on(ts.devs[c]);
            if (cudaStreamSynchronize(ts.lanes[k].stream[c]) != cudaSuccess) throw std::runtime_error("a card's stream failed");
        }
        in(*flying[k]);
        flying[k] = nullptr;
    };
    try {
        int k = 0;
        for (;; k ^= 1) {
            PromptPiece& p = ts.lanes[k].piece;
            if (p.rows == 0 && at < pieces.size()) {
                land(k);
                if (at > 0 && stop()) at = pieces.size();
                else {
                    flying[k] = &pieces[at];
                    if (ds_ && pieces[at].tokens && !pieces[at].drafted) note_skip(*ds_, pieces[at].pos0, pieces[at].rows);
                    tensor_enter(k, pieces[at++]);
                }
            }
            if (p.rows > 0) tensor_piece_layer(k);
            else if (ts.lanes[1 - k].piece.rows == 0) break;
        }
        land(k);   // the older one first
        land(1 - k);
    } catch (...) {
        for (PromptLane& a : ts.lanes) a.piece.rows = 0;
        cudaStreamSynchronize(stream_);
        ts.sync();
        throw;
    }
}

// The prompt-path chunks of a read from row t0 on. A chunk with no other one beside it (decode windows run beside or between them,
// or it is a long read's odd last one) goes as two halves. Returns the rows read: fewer after a stop, which starts no further piece.
int Session::tensor_read(const model::PrefillRequest& r, int t0) {
    TensorShared& ts = *sh_->tensor;
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !ts.sync()) throw std::runtime_error("a card's stream failed before the prompt");
    const bool alone = r.beside || r.between;
    const int grid = prompt_grid(m_.pack(), m_.cut(), m_.flags().prompt_cache_every);
    const int64_t end = r.pos + r.n_tokens + std::max<int64_t>(r.rows_after, 0);
    std::vector<PromptPiece> pieces;
    const auto add = [&](int t, int n) {
        PromptPiece p;
        p.tokens = r.tokens + t, p.rows = n, p.pos0 = r.pos + t;
        p.drafted = ds_ && draft_reaches(*ds_, p.pos0, n, end), p.kv_only = p.pos0 + n < end;
        pieces.push_back(p);
    };
    int done = t0, chunks = 0;
    const auto run = [&] {
        tensor_pieces(pieces, [&] { return read_ends(r, done); }, [&](const PromptPiece& p) {
            hist_.insert(hist_.end(), p.tokens, p.tokens + p.rows);
            done += p.rows;
            if (r.progress) r.progress(done);
        });
        pieces.clear();
    };
    for (int t = t0; t < r.n_tokens;) {
        const auto rows_at = [&](int from) {   // of the chunk from there on; 0: decode windows read it, or there is none
            const int64_t at = r.pos + from;
            const int n = (int) std::min<int64_t>(r.n_tokens - from, (at / grid + 1) * grid - at);
            return n > 0 && (at + n - 1) % grid >= kRows ? n : 0;
        };
        const int n = rows_at(t);
        if (n == 0) break;
        const bool halves = n >= kHalvedRows && (alone || (chunks % 2 == 0 && rows_at(t + n) == 0));
        const int first = halves ? (n / 2 + 128) / 256 * 256 : n;   // whole tiles of the products
        add(t, first);
        if (first < n) add(t + first, n - first);
        t += n, ++chunks;
        if (!alone) continue;
        const int before = done;
        run();
        if (done < before + n || read_ends(r, done)) return done - t0;
    }
    run();
    return done - t0;
}

// A picture's rows, at most a chunk of them, read as a prompt's are.
void Session::tensor_picture(const float* rows, int n, int64_t pos0) {
    std::vector<PromptPiece> pieces(1);
    pieces[0].picture = rows, pieces[0].rows = n, pieces[0].pos0 = pos0, pieces[0].drafted = ds_ != nullptr;
    tensor_pieces(pieces, [] { return false; }, [](const PromptPiece&) {});
}

}  // namespace basalt::models::museglimmer
