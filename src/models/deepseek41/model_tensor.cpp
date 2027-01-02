// src/models/deepseek41/model_tensor.cpp - lab: LAB_TENSOR: two models of one card each: what of a tensor each card loads, the halves of the output table, each card's own workers.
#include "models/deepseek41/model.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/one_room.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/deepseek41/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>

namespace basalt::models::deepseek41 {

void lab_mem(const char* what) {
    static const bool on = std::getenv("LAB_MEM") != nullptr;
    if (!on) return;
    static uint64_t last[8] = {};
    int dev = 0;
    uint64_t free_b = 0, total = 0;
    std::string why;
    cudaGetDevice(&dev);
    if (dev > 7 || !core::device_memory(-1, free_b, total, why)) return;
    basalt::log::info("basalt deepseek41", "lab memory: card %d, %s: %.0f MiB free, %.0f taken", dev, what, (double) free_b / 1048576.0, last[dev] ? ((double) last[dev] - (double) free_b) / 1048576.0 : 0.0);
    last[dev] = free_b;
}

// lab: LAB_TENSOR: the heads' matrix, the first output matrix and the shared expert's gate and up by rows, the second output matrix and the shared expert's down by columns
bool DsModel::load_part(const std::string& name, const TensorRef& t, DevTensor& d, std::string& err) {
    const auto ends = [&](const char* s) { const std::string_view v(s); return name.size() > v.size() && name.compare(name.size() - v.size(), v.size(), v) == 0; };
    const bool rows = ends(".attn_q_b.weight") || ends(".attn_output_a.weight") || ends(".ffn_gate_shexp.weight") || ends(".ffn_up_shexp.weight");
    const bool columns = ends(".attn_output_b.weight") || ends(".ffn_down_shexp.weight");
    if (name.find("indexer.") != std::string::npos || (!rows && !columns)) return false;
    const uint64_t n_in = t.shape[0], n_out = t.shape[1], row = t.bytes / n_out;   // a row of the file is one output's values
    const uint64_t blocks = n_in / TensorPart::kBlock, block = blocks > 0 ? row / blocks : 0;
    if (t.shape.size() != 2 || t.bytes != row * n_out || n_in % TensorPart::kBlock != 0 || row != blocks * block) {
        err = "lab tensor: " + name + " cannot be divided";
        return false;
    }
    std::vector<uint8_t> all((size_t) t.bytes);
    if (!platform::pread_all(embd_fd_, all.data(), t.bytes, t.offset)) {
        err = "cannot read " + name;
        return false;
    }
    d.device = card_device(0);
    core::OnDevice here(d.device);
    const auto place = [&](const uint8_t* from, uint64_t bytes) {
        d.bytes = bytes;
        if (core::one_room::take(&d.ptr, bytes) == cudaSuccess && cudaMemcpy(d.ptr, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess) return true;
        err = "out of device memory loading " + name;
        return false;
    };
    if (rows) {   // (the heads and the groups: halves; the shared expert's width: TensorPart)
        const bool half = ends(".attn_q_b.weight") || ends(".attn_output_a.weight");
        const uint64_t from = half ? (uint64_t) part_.rank * n_out / part_.of : (uint64_t) part_.from((int) n_out), n = half ? n_out / part_.of : (uint64_t) part_.width((int) n_out);
        d.shape = {n_in, n};
        return place(all.data() + from * row, n * row);
    }
    const bool half = ends(".attn_output_b.weight");
    const uint64_t from = half ? (uint64_t) part_.rank * n_in / part_.of : (uint64_t) part_.from((int) n_in), n = half ? n_in / part_.of : (uint64_t) part_.width((int) n_in);
    const uint64_t skip = from / TensorPart::kBlock * block, keep = n / TensorPart::kBlock * block;
    for (uint64_t r = 0; r < n_out; ++r) std::memmove(all.data() + r * keep, all.data() + r * row + skip, keep);
    d.shape = {n, n_out};
    return place(all.data(), keep * n_out);
}

// lab: LAB_TENSOR_HEAD: the second half of the output table on this card as its 2-bit copy
bool DsModel::half_head_proxy(const TensorRef& t, std::string& err) {
    const int V = pack_.geo.n_vocab, n_in = (int) pack_.geo.n_embd, half = V / 2;
    if (t.type != 14 || V % 32 != 0 || !kernels::q6k_vhead_supported(n_in, half, 1)) {
        err = "lab: LAB_TENSOR_HEAD: the output table is not of the kind that two cards can divide";
        return false;
    }
    const uint64_t bytes = t.bytes / 2;
    std::vector<uint8_t> rows((size_t) bytes);
    if (!platform::pread_all(embd_fd_, rows.data(), bytes, t.offset + bytes)) {
        err = "cannot read output.weight";
        return false;
    }
    core::OnDevice here(card_device(0));
    void* whole = nullptr;
    const size_t wsb = kernels::q6k_vhead_scratch_bytes();
    bool ok = cudaMalloc(&whole, bytes) == cudaSuccess && cudaMemcpy(whole, rows.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              core::one_room::take(&vhead_proxy_, kernels::q6k_vproxy_bytes(n_in, half)) == cudaSuccess && core::one_room::take(&vhead_ws_, wsb) == cudaSuccess && cudaMemset(vhead_ws_, 0, wsb) == cudaSuccess;
    if (ok) {
        kernels::q6k_vproxy_pack(whole, n_in, half, vhead_proxy_, nullptr);
        ok = cudaDeviceSynchronize() == cudaSuccess;
    }
    if (whole) cudaFree(whole);
    if (!ok) err = "out of device memory: the second card's half of the output table";
    return ok;
}

void DsModel::divided_head(const void* x, float* y, int n, int place, void* scratch, void* stream) const {
    const TensorLink& l = pair()->link(part_.rank);
    const int width = (int) pack_.geo.n_embd, V = pack_.geo.n_vocab;
    for (int r = 0; r < n; r += kScanCols, ++place) {
        const int cols = std::min(n - r, kScanCols);
        const void* const in = (const uint8_t*) x + (size_t) r * kernels::native_q8_1_bytes(width, 1);
        if (part_.rank != 0) {
            kernels::q6k_vscan(vhead_proxy_, in, nullptr, tensor_scan_logits(l, place), width, l.scan_rows, cols, l.scan_rows, scratch, stream);
            kernels::q6k_vjoin(scratch, cols, nullptr, tensor_scan_maxima(l, place), stream);
            tensor_scan_give(l, place, stream);
            continue;
        }
        float* const out = y + (size_t) r * (size_t) V;
        kernels::q6k_vscan(vhead_proxy_, in, out, nullptr, width, l.scan_rows, cols, V, scratch, stream);
        tensor_scan_take(l, place, out, cols, V, stream);
        kernels::q6k_vjoin(scratch, cols, tensor_scan_maxima(l, place), nullptr, stream);
        kernels::q6k_vrescore(tensor("output.weight")->ptr, in, out, width, V, cols, scratch, stream);
    }
}

// A hint of what layer il + LAB_EARLY will choose, from il's rows: that layer's gate under this layer's norm, in 8 bits.
bool DsModel::open_names8(int il, const std::vector<float>& own, const std::vector<float>& later, const std::vector<float>& gate, std::string& err, uint64_t& total) {
    const size_t n = own.size();
    std::vector<float> w(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) w[i] = own[i % n] != 0.0f ? gate[i] * later[i % n] / own[i % n] : 0.0f;
    core::OnDevice there(card_device(card_of(il)));
    names8_.push_back(std::make_unique<Names8>());
    if (!names8_.back()->open(w.data(), nullptr, pack_.geo.n_expert, (int) n)) {
        err = "lab: no room for the look ahead";
        return false;
    }
    total += w.size();
    return true;
}

// LAB_NAMES: the fitted names of the experts one or two layers ahead, a file each.
bool DsModel::load_names(std::string& err, uint64_t& total) {
    for (const char* p = Names8::files(); *p != 0;) {
        const char* const end = std::strchr(p, ':');
        const std::string path = end != nullptr ? std::string(p, end) : std::string(p);
        p = end != nullptr ? end + 1 : p + path.size();
        std::ifstream f(path, std::ios::binary);
        int32_t head[6] = {};
        const int E = pack_.geo.n_expert, n = (int) pack_.geo.n_embd;
        if (!f.read((char*) head, sizeof head) || head[0] != 0x464d414e || (head[1] != 1 && head[1] != 2) || head[2] != pack_.geo.n_layers - head[1] || head[3] != E || head[4] != n || n != 5120) {
            err = "LAB_NAMES: not made for this model: " + path;
            return false;
        }
        auto& to = head[1] == 1 ? names8_ : names_far_;
        std::vector<int8_t> q((size_t) E * n);
        std::vector<float> sc((size_t) E), add((size_t) E);
        for (int il = 0; il < head[2]; ++il) {
            core::OnDevice here(card_device(card_of(il)));
            to.push_back(std::make_unique<Names8>());
            if (!f.read((char*) q.data(), (std::streamsize) q.size()) || !f.read((char*) sc.data(), E * 4) || !f.read((char*) add.data(), E * 4) || !to.back()->take(q.data(), sc.data(), add.data(), E, n)) {
                err = "LAB_NAMES: " + path + " could not be read, or no room for it";
                return false;
            }
            total += q.size();
        }
        basalt::log::info("basalt deepseek41", "lab: fitted names of the experts %d layer%s ahead", head[1], head[1] == 1 ? "" : "s");
    }
    return true;
}

// Both cards have work for the processor at the same moment: each has its own workers, on the cores of one cache, the first core there for its host's thread.
void DsModel::open_own_pool() const {
    if (split_pool_) return;
    const std::vector<std::vector<int>> groups = platform::cpu_l3_groups(/*respect_affinity=*/true);
    const std::vector<int> all = kernels::cpu::physical_cores(/*skip_first=*/false, kernels::cpu::PoolAffinity::All);
    const auto here = [&](size_t i) {
        if (groups.size() < 2) return (int) (i * 2 / all.size()) == part_.rank;
        const std::vector<int>& g = groups[(size_t) part_.rank % groups.size()];
        return std::find(g.begin(), g.end(), all[i]) != g.end();
    };
    std::vector<int> mine;
    for (size_t i = 0; i < all.size(); ++i)
        if (here(i)) mine.push_back(all[i]);
    if (mine.size() > 1) mine.erase(mine.begin());
    split_pool_ = std::make_shared<kernels::cpu::ExpertPool>((int) std::max<size_t>(mine.size(), 1), kernels::cpu::PoolAffinity::All);
    split_pool_->stand_on(mine);
    static const bool halves = [] { const char* v = std::getenv("LAB_TENSOR_HALVES"); return v != nullptr && v[0] == '1'; }();   // ... each cache computes and reads ahead its half of both cards' experts
    if (halves && groups.size() > 1) split_pool_->halves(part_.rank);
    if (core::ExpertTier::lab_warm() > 0) split_pool_->read_ahead();
    basalt::log::info("basalt deepseek41", "lab tensor: card %d has %d workers of its own", part_.rank, (int) mine.size());
    if (std::shared_ptr<kernels::cpu::ExpertPool>& first = pair_->pool; !first) first = split_pool_;
    else first->help(split_pool_), split_pool_->help(first);   // ... which help the other card's while they have no work
}

// lab: LAB_TENSOR=1: two models of one card each, every one with its part of the weights, one expert store and one session for each of the other's; their stores divide the RAM between them
model::Result DsModel::plan_pair(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (!req.adapters.empty()) return {model::Status::Error, "deepseek41: lab: LAB_TENSOR takes no adapter"};
    pair_ = std::make_shared<TensorPair>();
    const int dev[2] = {req.gpus.cards[0].device, req.gpus.cards[1].device};
    if (!pair_->open(dev[0], dev[1], kMaxT * kAttnEmbd, err)) return {model::Status::Error, "deepseek41: " + err};
    mate_ = std::make_unique<DsModel>();
    mate_->pair_ = pair_;
    DsModel* const model[2] = {this, mate_.get()};
    std::vector<std::unique_ptr<model::ModelSession>>* const made[2] = {&sessions, &mate_sessions_};
    model::LoadRequest part[2] = {req, req};
    model::Result r;
    for (int c = 0; r.ok() && c < 2; ++c) {
        part[c].gpus = {};
        part[c].gpus.cards = {req.gpus.cards[(size_t) c]};
        model[c]->part_ = {c, 2};
        const core::OnDevice here(dev[c]);
        r = model[c]->plan_begin(part[c], reads, *made[c]);
    }
    if (r.ok() && tensor_head_wanted() && !pair_->open_scan(pack_.geo.n_vocab / 2, err)) r = {model::Status::Error, "deepseek41: " + err};   // (the pack is read by now)
    if (r.ok()) r = prepare_pair(*sessions.front(), *mate_sessions_.front());
    for (int c = 0; r.ok() && c < 2; ++c) {
        const core::OnDevice here(dev[c]);
        r = model[c]->plan_end(part[c], *made[c]);
    }
    for (DsModel* m : model) m->planning_ = nullptr;
    for (size_t i = 0; r.ok() && i < sessions.size(); ++i) pair_sessions(*sessions[i], *mate_sessions_[i]);
    return r;
}

}  // namespace basalt::models::deepseek41
