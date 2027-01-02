// tests/platform/lab_mirror_test.cpp - lab: LAB_MIRROR: reads that go to the pack or to a copy of it on another drive. Every byte right, also with a copy that is wrong, too short or ends in the middle of
// the run; and the choice: drives of made-up speeds on a clock of the test's own get their share. lab_mirror_test DIR [DIR of the copy] [MB]
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/lab_mirror.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <thread>
#include <vector>

using basalt::platform::Completion;
using basalt::platform::DirectFile;
using basalt::platform::LabMirror;

static int g_failed = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    g_failed += !ok;
}

/// Every page says where it lies, so a read from the wrong place shows.
static void fill(std::vector<uint64_t>& v, uint64_t from) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = (from + i) * 0x9E3779B97F4A7C15ull ^ (from + i) >> 7;
}
static bool write_file(const std::string& path, uint64_t bytes, uint64_t wrong_at = ~0ull) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::vector<uint64_t> v((1u << 20) / 8);
    bool ok = true;
    for (uint64_t at = 0; at < bytes; at += 1u << 20) {
        fill(v, at / 8);
        if (wrong_at >= at && wrong_at < at + (1u << 20)) v[(wrong_at - at) / 8] ^= 1;
        ok = ok && std::fwrite(v.data(), 1, (size_t) std::min<uint64_t>(1u << 20, bytes - at), f) == std::min<uint64_t>(1u << 20, bytes - at);
    }
    return std::fclose(f) == 0 && ok;
}

/// `reads` reads of 4 KB to 1 MB at random places by `threads` readers with files of their own; returns how many came back wrong or not at all.
static int read_all(const std::string& path, uint64_t bytes, int reads, int threads, const std::string& cut = "") {
    std::atomic<int> bad{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            DirectFile f;
            std::string err;
            if (!f.open(path, err)) { bad += reads; return; }
            constexpr int kDepth = 16;
            struct At { uint64_t off; uint32_t len; };
            std::vector<At> at(kDepth);
            std::vector<uint64_t*> buf(kDepth);
            for (auto& b : buf) b = (uint64_t*) DirectFile::alloc_aligned(1u << 20);
            std::mt19937_64 rng(7 + t);
            int sent = 0, out = 0;
            const auto send = [&](int b) {
                const uint32_t len = rng() % 3 == 0 ? 4096u : (uint32_t) (1 + rng() % 256) * 4096u;
                const uint64_t off = rng() % ((bytes - len) / 4096 + 1) * 4096;
                at[b] = {off, len};
                std::memset(buf[b], 0xEE, len);
                if (!f.submit(off, buf[b], len, (uint64_t) b, err)) { ++bad; return; }
                ++sent, ++out;
            };
            for (int b = 0; b < kDepth; ++b) send(b);
            Completion done[kDepth];
            while (out > 0) {
                const int n = f.wait(done, kDepth, 5000);
                if (n <= 0) { bad += out; break; }
                for (int c = 0; c < n; ++c) {
                    const int b = (int) done[c].tag;
                    --out;
                    bool ok = done[c].ok && done[c].bytes == at[b].len;
                    for (uint64_t i = 0, k = at[b].off / 8; ok && i < at[b].len / 8; ++i, ++k) ok = buf[b][i] == (k * 0x9E3779B97F4A7C15ull ^ k >> 7);
                    bad += !ok;
                    if (t == 0 && sent == reads / 2 && !cut.empty() && ::truncate(cut.c_str(), 8192) != 0) ++bad;   // the copy ends all of a sudden
                    if (sent < reads) send(b);
                }
            }
            f.close();
            for (auto& b : buf) DirectFile::free_aligned(b);
        });
    for (auto& t : pool) t.join();
    return bad;
}

/// Drives of the given speeds (GB/s) that serve their reads one after another; experts of 7 MB in so many pieces, the next one when the last has landed whole. Returns ms an expert and the first drive's share.
struct Played { double ms = 0, share = 0; };
static int64_t g_now = 0;
static Played play(LabMirror& m, const std::vector<double>& speed, int experts, int at_once, double slow_from, double slow_to, double slow, int pieces) {
    struct Out { int64_t end; int drive; int expert; };
    std::vector<int64_t> free_at(speed.size(), 0);
    std::vector<Out> out;
    std::vector<int> left;
    g_now = 1'000'000'000;
    const int64_t begin = g_now;
    uint64_t first = 0, all = 0;
    int sent = 0, landed = 0;
    const uint32_t size = (7u << 20) / (uint32_t) pieces;
    const auto send = [&] {
        left.push_back(pieces);
        for (int p = 0; p < pieces; ++p) {
            const int d = m.pick(size);
            const double done = (double) sent / experts, v = speed[(size_t) d] * (d == 0 && done >= slow_from && done < slow_to ? slow : 1);
            const int64_t start = std::max(free_at[(size_t) d], g_now);
            free_at[(size_t) d] = start + (int64_t) (size / v);
            out.push_back({free_at[(size_t) d] + 80'000, d, sent});
            first += d == 0, ++all;
        }
        ++sent;
    };
    for (int i = 0; i < at_once; ++i) send();
    while (landed < experts) {
        size_t k = 0;
        for (size_t i = 1; i < out.size(); ++i)
            if (out[i].end < out[k].end) k = i;
        const Out o = out[k];
        out.erase(out.begin() + (long) k);
        g_now = o.end;
        m.done(o.drive, size);
        if (--left[(size_t) o.expert] == 0) {
            ++landed;
            if (sent < experts) send();
        }
    }
    return {(double) (g_now - begin) / 1e6 / experts, (double) first / (double) all};
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".", other = argc > 2 ? argv[2] : dir;
    const uint64_t bytes = (uint64_t) (argc > 3 ? std::atoi(argv[3]) : 64) << 20;
    const std::string pack = dir + "/lab_mirror_pack.bin", copy = other + "/lab_mirror_copy.bin";
    LabMirror& m = LabMirror::get();
    if (!write_file(pack, bytes) || !write_file(copy, bytes)) { std::printf("cannot write the files\n"); return 1; }

    const auto run = [&](const std::string& copies, int drives, int reads, int threads, const char* what, const std::string& cut = "") {
        m.use(copies);
        const int bad = read_all(pack, bytes, reads, threads, cut);
        check(bad == 0 && m.drives() == drives, std::string(what) + ": " + std::to_string(reads * threads) + " reads, " + std::to_string(bad) + " wrong. " + m.line());
    };
    run("", 1, 200, 1, "without a copy");
    run(copy, 2, 700, 3, "with a copy, three readers at once");
    run(copy, 2, 900, 2, "the copy ends in the middle of the run", copy);
    write_file(copy, bytes, bytes - 4096);
    run(copy, 1, 100, 1, "a copy with one wrong bit in its tail is not taken");
    write_file(copy, bytes - 4096);
    run(copy, 1, 100, 1, "a file of another size is not taken");
    run(other + "/not-there.bin", 1, 100, 1, "a copy that is not there");

    // the choice, on a clock of its own
    write_file(copy, bytes);
    const auto clock = m.clock;
    const auto fresh = [&] {
        m.use(copy);
        DirectFile f;
        std::string err;
        const bool ok = f.open(pack, err) && m.drives() == 2;
        m.clock = [] { return g_now; };
        return ok;
    };
    struct Case { const char* what; double a, b; int at_once; double from, to, slow; double at_most, lo, hi; };   // at most: times the best two such drives could do
    for (const Case& c : {Case{"two equal drives", 2.7, 2.7, 1, 1, 1, 1, 1.25, 0.40, 0.60}, Case{"... with four experts at once", 2.7, 2.7, 4, 1, 1, 1, 1.10, 0.45, 0.55},
                          Case{"the copy four times as fast", 2.7, 10.8, 1, 1, 1, 1, 1.35, 0.05, 0.30}, Case{"... with four experts at once", 2.7, 10.8, 4, 1, 1, 1, 1.12, 0.14, 0.26},
                          Case{"the pack's drive at a fifth in the middle third", 2.7, 2.7, 1, 0.33, 0.67, 0.2, 1.45, 0.2, 0.5}}) {
        check(fresh(), std::string("the copy is taken for: ") + c.what);
        const Played p = play(m, {c.a, c.b}, 3000, c.at_once, c.from, c.to, c.slow, 7);
        const double part = c.to - c.from, best = 7 * 1.048576 * ((1 - part) / (c.a + c.b) + part / (c.a * c.slow + c.b)), alone = 7 * 1.048576 * ((1 - part) / c.a + part / (c.a * c.slow));
        char s[260];
        std::snprintf(s, sizeof s, "%s: %.2f ms an expert, the best possible %.2f, the pack's drive alone %.2f; its share %.0f%%", c.what, p.ms, best, alone, 100 * p.share);
        check(p.ms <= best * c.at_most + 0.1 && p.share >= c.lo && p.share <= c.hi, s);
        m.clock = clock;
        if (!fresh()) { check(false, "the copy is taken again"); continue; }
        const Played h = play(m, {c.a, c.b}, 3000, c.at_once, c.from, c.to, c.slow, 14);
        std::printf("     in 14 pieces of 512 KB: %.2f ms\n", h.ms);
        m.clock = clock;
    }
    std::remove(pack.c_str());
    std::remove(copy.c_str());
    std::printf("%s\n", g_failed == 0 ? "all right" : "FAILED");
    return g_failed != 0;
}
