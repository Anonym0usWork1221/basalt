// include/basalt/program/grammar/loop_watch.hpp - sees a reply that writes the same passage over and over.
//
// A model can fall into a passage that it repeats word for word and back to back, in a list of words inside a call's
// argument say. After a few dozen repeats it is as good as certain of the next token, so no draw leads out of it, and the
// reply runs to its token cap or to the end of the context. The watch counts such repeats and says how a run of kTokens
// would go on. The guard refuses that text at the next end of a word, and the redraw takes the next best.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace basalt::program::grammar {

class LoopWatch {
public:
    static constexpr int kPeriod = 128;    ///< the longest passage, in tokens, whose repeats count
    static constexpr int kTokens = 2048;   ///< a run of this many tokens ends. A table of 256 bytes written as 0x00 has 1,300

    /// One more token of the reply.
    void note(int32_t token) {
        const int seen = std::min(kPeriod, n_);
        period_ = 0;
        let_ = false;
        for (int p = seen; p >= 1; --p) {
            int& same = same_[(size_t) p];
            same = back(p) == token ? same + 1 : 0;
            if (same > 0 && same + p >= kTokens) period_ = p;   // the shortest passage that fits
        }
        last_[(size_t) n_ & (size_t) (kPeriod - 1)] = token;
        if (++n_ == 2 * kPeriod) n_ = kPeriod;   // the ring is full, and the next place in it is the first
    }
    /// The run is long enough.
    bool looping() const { return period_ > 0 && !let_; }
    int period() const { return period_; }
    int times() const { return period_ > 0 ? same_[(size_t) period_] / period_ + 1 : 0; }
    /// The run is two passages past its limit: a better place to end it does not come.
    bool late() const { return period_ > 0 && same_[(size_t) period_] >= kTokens + period_; }
    /// The i-th token from here on, if the run went on.
    int32_t ahead(int i) const { return back(period_ - i % period_); }
    /// The next token may go on with the run. The one behind it is asked again.
    void let() { let_ = true; }

private:
    static_assert((kPeriod & (kPeriod - 1)) == 0);
    int32_t back(int p) const { return last_[(size_t) (n_ - p) & (size_t) (kPeriod - 1)]; }
    std::array<int32_t, (size_t) kPeriod> last_{};      // the reply's last tokens, a ring
    std::array<int, (size_t) kPeriod + 1> same_{};      // [p]: how many tokens in a row equal the one p places before them
    int n_ = 0, period_ = 0;
    bool let_ = false;
};

}  // namespace basalt::program::grammar
