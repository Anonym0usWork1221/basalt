// src/core/cells_copy.cu - a pooled cache's cells to and from host memory (pooled_kv.hpp: cells_move, cells_copy).
//
// A conversation's cells lie a stride apart, one layer's few dozen bytes in each, so moving a layer's cache is a strided copy
// of very many short rows. The driver's 2D copy towards a card takes some 150 ns a row, whatever its length. Here the card
// copies the rows itself, between its cells and page-locked memory where they lie end to end, at the link's speed. Two pieces
// of that memory take turns: the host fills or empties one while the card has the other.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/pooled_kv.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace basalt::core {
namespace {

constexpr size_t kPiece = 4u << 20;   // bytes of page-locked memory a piece has
constexpr int64_t kFewRows = 64;      // rows the driver's own copy moves as fast
constexpr int kThreads = 256;

// Rows of `words` words end to end at `run` and in cells `cs` bytes apart: a thread a word.
template <class W, bool kOut>
__global__ void __launch_bounds__(kThreads) cells_kernel(uint8_t* cells, int64_t cs, W* run, unsigned words, unsigned rows) {
    for (unsigned i = blockIdx.x * kThreads + threadIdx.x; i < rows * words; i += gridDim.x * kThreads) {
        const unsigned r = i / words;
        W* const c = reinterpret_cast<W*>(cells + (int64_t) r * cs) + (i - r * words);
        if constexpr (kOut) run[i] = *c;
        else *c = run[i];
    }
}

// A card's two pieces, kept while the process runs.
struct Bounce {
    std::mutex mu;
    bool tried = false;
    uint8_t* piece[2] = {};
    cudaEvent_t done[2] = {};
    cudaStream_t stream = nullptr;

    bool ready() {
        if (!tried) {
            tried = true;
            void* p = nullptr;
            if (cudaHostAlloc(&p, 2 * kPiece, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming) == cudaSuccess)
                piece[0] = static_cast<uint8_t*>(p), piece[1] = piece[0] + kPiece;
            else (void) cudaGetLastError();
        }
        return piece[0] != nullptr;
    }
};

Bounce& bounce_of(int device) {
    static std::mutex mu;
    static auto& all = *new std::map<int, std::unique_ptr<Bounce>>;   // never freed: the driver may be gone before a static is
    const std::lock_guard<std::mutex> lock(mu);
    std::unique_ptr<Bounce>& b = all[device];
    if (!b) b = std::make_unique<Bounce>();
    return *b;
}

template <class W>
bool launch(uint8_t* cells, int64_t cs, uint8_t* run, size_t row, int64_t rows, bool out, cudaStream_t st) {
    const unsigned words = (unsigned) (row / sizeof(W)), n = (unsigned) rows;
    const unsigned blocks = std::min<unsigned>((words * n + kThreads - 1) / kThreads, 256);
    if (out) cells_kernel<W, true><<<blocks, kThreads, 0, st>>>(cells, cs, reinterpret_cast<W*>(run), words, n);
    else cells_kernel<W, false><<<blocks, kThreads, 0, st>>>(cells, cs, reinterpret_cast<W*>(run), words, n);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool cells_move(uint8_t* dev, size_t row, int64_t cs, int64_t rows, bool to_host, const CellsHost& host) {
    if (rows <= 0) return true;
    int device = 0;
    if (row == 0 || row > kPiece || cudaGetDevice(&device) != cudaSuccess) return false;
    const auto aligned = [&](size_t w) { return ((uintptr_t) dev | (uintptr_t) cs | row) % w == 0; };
    Bounce& b = bounce_of(device);
    const std::lock_guard<std::mutex> lock(b.mu);
    if (rows <= kFewRows || !aligned(4) || !b.ready()) {   // the driver's copy, through ordinary memory
        const int64_t most = std::max<int64_t>(1, (int64_t) (kPiece / row));
        std::vector<uint8_t> buf((size_t) std::min(rows, most) * row);
        for (int64_t at = 0; at < rows; at += most) {
            const int64_t n = std::min(rows - at, most);
            if (!to_host) host(buf.data(), at, n);
            const cudaError_t e = to_host ? cudaMemcpy2D(buf.data(), row, dev + at * cs, (size_t) cs, row, (size_t) n, cudaMemcpyDeviceToHost)
                                          : cudaMemcpy2D(dev + at * cs, (size_t) cs, buf.data(), row, row, (size_t) n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) return false;
            if (to_host) host(buf.data(), at, n);
        }
        return to_host || !any_integrated_device() || cudaStreamSynchronize(nullptr) == cudaSuccess;
    }
    const int64_t most = (int64_t) (kPiece / row), pieces = (rows + most - 1) / most;
    const auto rows_of = [&](int64_t i) { return std::min(rows - i * most, most); };
    const auto queue = [&](int64_t i) {
        uint8_t* const cells = dev + i * most * cs;
        const bool ok = aligned(8) ? launch<uint64_t>(cells, cs, b.piece[i & 1], row, rows_of(i), to_host, b.stream)
                                   : launch<uint32_t>(cells, cs, b.piece[i & 1], row, rows_of(i), to_host, b.stream);
        return ok && cudaEventRecord(b.done[i & 1], b.stream) == cudaSuccess;
    };
    const auto wait = [&](int64_t i) { return cudaEventSynchronize(b.done[i & 1]) == cudaSuccess; };
    bool ok = true;
    if (to_host) {
        for (int64_t i = 0; ok && i < std::min<int64_t>(pieces, 2); ++i) ok = queue(i);
        for (int64_t i = 0; ok && i < pieces; ++i) {
            ok = wait(i);
            if (ok) host(b.piece[i & 1], i * most, rows_of(i));
            if (ok && i + 2 < pieces) ok = queue(i + 2);
        }
    } else {
        for (int64_t i = 0; ok && i < pieces; ++i) {
            if (i >= 2) ok = wait(i);   // the piece's last use
            if (!ok) break;
            host(b.piece[i & 1], i * most, rows_of(i));
            ok = queue(i);
        }
    }
    return cudaStreamSynchronize(b.stream) == cudaSuccess && ok;   // no launch outlives the call, whatever failed
}

bool cells_copy(uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host) {
    if (to_host) map_copy_target(host, n);
    const auto one = [&](uint8_t* h, uint8_t* d, size_t k) {
        return device_copy(to_host ? h : d, to_host ? d : h, k, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (cs == 0 || (size_t) cs == row) return one(host, dev + at, n);
    const auto addr = [&](size_t x) { return dev + (x / row) * (size_t) cs + x % row; };
    if (at % row != 0) {   // the rest of a cell
        const size_t k = std::min(n, row - at % row);
        if (!one(host, addr(at), k)) return false;
        host += k, at += k, n -= k;
    }
    if (const size_t rows = n / row; rows > 0) {
        const auto side = [&](uint8_t* p, int64_t r, int64_t k) {
            uint8_t* const h = host + (size_t) r * row;
            std::memcpy(to_host ? h : p, to_host ? p : h, (size_t) k * row);
        };
        if (!cells_move(addr(at), row, cs, (int64_t) rows, to_host, side)) return false;
        host += rows * row, at += rows * row, n -= rows * row;
    }
    return n == 0 || one(host, addr(at), n);
}

}  // namespace basalt::core
