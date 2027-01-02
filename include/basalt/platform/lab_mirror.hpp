// include/basalt/platform/lab_mirror.hpp - lab: LAB_MIRROR=FILE[,FILE]: the same pack once more, on other drives. Each read goes to the copy that should be done with it first, by what is on its way to
// each drive and how fast that drive was of late (join the shortest weighted queue, as jesdga95/basalt#4531 does it for one reader). The count is one for the whole process: all readers share the drives.
#pragma once
#if defined(_WIN32)
#include <cstdint>
#include <string>

namespace basalt::platform {
struct LabMirror {   // not there: one drive
    static LabMirror& get() { static LabMirror m; return m; }
    uint32_t piece() const { return UINT32_MAX; }   // no smaller pieces than the reader's own
    int scale(int pieces) const { return pieces; }
    std::string line() { return {}; }
};
}  // namespace basalt::platform
#else

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace basalt::platform {

class LabMirror {
public:
    static constexpr int kMost = 4;              ///< the pack itself (0) and up to three copies
    static constexpr double kEach = 20 << 10;    ///< what a read costs besides its bytes, in bytes: a drive answers about 140,000 small ones a second

    static LabMirror& get() {
        static LabMirror m;
        return m;
    }
    LabMirror() {
        if (const char* v = std::getenv("LAB_MIRROR")) use(v);
    }
    /// Takes these files as copies (nothing: none). The next pack that is opened has to match them.
    void use(const std::string& list) {
        const std::lock_guard<std::mutex> g(mu_);
        for (int d = 1; d < kMost; ++d)
            if (at_[d].fd >= 0) ::close(at_[d].fd);
        for (Drive& v : at_) v = Drive{};
        names_.clear(), n_ = 1, looked_ = false, why_.clear();
        for (size_t from = 0; from < list.size();) {
            const size_t to = std::min(list.find(',', from), list.size());
            if (to > from) names_.push_back(list.substr(from, to - from));
            from = to + 1;
        }
    }
    /// Whether the file open as `fd` has copies here. The first file of a copy's size is compared with it (head, tail and 256 places between) and is the pack from then on.
    bool covers(int fd) {
        const std::lock_guard<std::mutex> g(mu_);
        struct stat s;
        if (names_.empty() || ::fstat(fd, &s) != 0) return false;
        if (looked_) return n_ > 1 && s.st_dev == dev_ && s.st_ino == ino_;
        for (const std::string& name : names_) {
            struct stat c;
            if (n_ == kMost || ::stat(name.c_str(), &c) != 0) { why_ += name + " cannot be read; "; continue; }
            if (c.st_size != s.st_size) continue;   // of another pack, which may still be opened
            looked_ = true, dev_ = s.st_dev, ino_ = s.st_ino;
            int copy = ::open(name.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (copy < 0) copy = ::open(name.c_str(), O_RDONLY | O_CLOEXEC);
            if (copy < 0 || !same(fd, copy, (uint64_t) s.st_size)) {
                why_ += name + " does not hold the same bytes; ";
                if (copy >= 0) ::close(copy);
                continue;
            }
            at_[n_++].fd = copy;
        }
        return n_ > 1;
    }
    int drives() const { return n_; }
    /// How large a piece of an expert should be: seven of 1 MB do not divide well by two drives (LAB_PIECE_KB: another size).
    uint32_t piece() const {
        static const int kb = [] { const char* v = std::getenv("LAB_PIECE_KB"); return v != nullptr ? std::clamp(std::atoi(v) / 4 * 4, 64, 1024) : 0; }();
        return kb > 0 ? (uint32_t) kb << 10 : n_ > 1 ? 512u << 10 : 1u << 20;
    }
    /// What a limit on pieces of 1 MB in flight at one drive becomes with these drives and pieces.
    int scale(int pieces) const { return pieces * n_ * (int) ((1u << 20) / piece()); }
    int fd(int d) const { return at_[d].fd; }

    /// The drive that should have `length` bytes first; they count as on their way to it until `done`.
    int pick(uint32_t length) {
        const std::lock_guard<std::mutex> g(mu_);
        const int64_t now = clock();
        const double w = length + kEach;
        int best = 0;
        double least = 1e300;
        for (int d = 0; d < n_; ++d) {
            Drive& v = at_[d];
            if (v.failed > 8) continue;
            if (v.out <= 0 && now - v.seen > 300'000'000) v.speed = std::max(v.speed, 0.5 * v.best);   // not asked for a while: a slow spell may be over
            const double t = (v.out + w) / v.speed;
            if (t < least) least = t, best = d;
        }
        Drive& v = at_[best];
        if (v.out <= 0) v.out = 0, v.mark = now;   // its idle time does not count
        v.out += w;
        return best;
    }
    void done(int d, uint32_t length, bool ok = true) {
        const std::lock_guard<std::mutex> g(mu_);
        Drive& v = at_[d];
        const int64_t now = clock();
        const double w = length + kEach;
        v.out -= w, v.time += (double) (now - v.mark), v.bytes += w, v.mark = v.seen = now;
        if (!ok) { ++v.failed; return; }
        v.total += length, ++v.reads;
        static const char* const log = std::getenv("LAB_MIRROR_LOG");   // =FILE: the line below, written anew every two seconds (a server shows no such lines)
        if (log != nullptr && now - written_ > 2'000'000'000) {
            written_ = now;
            if (std::FILE* f = std::fopen(log, "w")) std::fprintf(f, "%s\n", words().c_str()), std::fclose(f);
        }
        if (v.time < 1e6 || v.bytes < 2e6) return;   // a sample: a millisecond of work and two pieces at least
        v.speed += 0.35 * (v.bytes / v.time - v.speed);
        v.best = std::max(0.9995 * v.best, v.speed);
        v.time = v.bytes = 0;
    }
    /// What each drive gave, for the log; empty without copies.
    std::string line() {
        const std::lock_guard<std::mutex> g(mu_);
        return words();
    }
    int64_t (*clock)() = [] { return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };   ///< a test puts its own here

private:
    std::string words() const {   // under the lock
        std::string s = why_;
        if (n_ < 2) return s;
        for (int d = 0; d < n_; ++d) {
            char b[160];
            std::snprintf(b, sizeof b, "%s%s %.1f GB in %llu reads, %.1f GB/s of late%s", d > 0 ? ", " : "", d > 0 ? "a copy" : "the pack", (double) at_[d].total / 1e9, (unsigned long long) at_[d].reads,
                          at_[d].speed, at_[d].failed > 0 ? " (with failures)" : "");
            s += b;
        }
        return s;
    }
    struct Drive {
        int fd = -1;
        double out = 0, speed = 3.0, best = 3.0;   ///< bytes on their way; bytes a nanosecond, of late and at best
        double time = 0, bytes = 0;                ///< the sample that is being taken: busy time and what came in it
        int64_t mark = 0, seen = 0;
        uint64_t total = 0, reads = 0;
        int failed = 0;
    };
    static bool same(int a, int b, uint64_t size) {
        constexpr uint64_t kPage = 4096, kEnd = 1u << 20;
        void* mem = nullptr;
        if (::posix_memalign(&mem, kPage, 2 * kEnd) != 0) return false;
        uint8_t* const x = (uint8_t*) mem;
        const auto equal = [&](uint64_t at, uint64_t n) {
            const ssize_t p = ::pread(a, x, n, (off_t) at), q = ::pread(b, x + kEnd, n, (off_t) at);
            return p > 0 && p == q && std::memcmp(x, x + kEnd, (size_t) p) == 0;
        };
        bool ok = equal(0, kEnd) && (size <= kEnd || equal((size - 1) / kPage * kPage + kPage - std::min(kEnd, (size - 1) / kPage * kPage + kPage), kEnd));
        for (uint64_t i = 0, r = 88172645463325252ull; ok && i < 256; ++i) {
            r ^= r << 13, r ^= r >> 7, r ^= r << 17;
            ok = equal(r % (size / kPage + (size % kPage != 0)) * kPage, kPage);
        }
        std::free(mem);
        return ok;
    }
    std::mutex mu_;
    std::vector<std::string> names_;
    std::string why_;
    Drive at_[kMost];
    int n_ = 1;
    bool looked_ = false;
    int64_t written_ = 0;
    dev_t dev_ = 0;
    ino_t ino_ = 0;
};

}  // namespace basalt::platform
#endif
