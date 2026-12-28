// src/program/grammar/loop_guard.cpp - the guard's part against a reply that writes the same passage over and over.
#include "basalt/program/grammar/guard.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::program::grammar {

std::string Guard::loop_text() const {
    std::string text;
    constexpr size_t kLongest = 256;   // enough for any token of a pack
    for (int i = 0; i < 2 * LoopWatch::kPeriod && text.size() < kLongest; ++i) {
        const int32_t t = loop_.ahead(i);
        if (t >= 0 && (size_t) t < pv_.vocab->size()) text += pv_.vocab->bytes(t);
    }
    return text;
}

// The place to lead a reply out of its loop is the end of a word, if the passage has one: in the middle of a word the model
// spells it another way and goes on with the list, at its end it can close the list. A thinking block is left alone: the
// grammar does not hold it, and the server ends a loop there (thinking-loop-tokens).
bool Guard::leaves_loop() const {
    if (!loop_.looping() || state_.thinking) return false;
    const auto in_word = [&](int i) {
        const int32_t t = loop_.ahead(i);
        if (t < 0 || (size_t) t >= pv_.vocab->size() || pv_.vocab->bytes(t).empty()) return false;
        const unsigned char c = (unsigned char) pv_.vocab->bytes(t)[0];
        return c >= 0x80 || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    };
    if (!in_word(0)) return true;
    for (int i = 1; i < loop_.period(); ++i)
        if (!in_word(i)) return false;   // it comes
    return true;
}

bool Guard::goes_on(int32_t token) const {
    if (!leaves_loop()) return false;
    if (token == loop_.ahead(0)) return true;
    if (token < 0 || (size_t) token >= pv_.vocab->size()) return false;
    const std::string& b = pv_.vocab->bytes(token);   // the same text can be split into other tokens
    return !b.empty() && loop_text().starts_with(b);
}

// Takes the tokens goes_on() names out of a mask.
void Guard::forbid_loop(size_t n_words, const uint32_t*& bits) {
    if (bits != mask_bits_.data()) mask_bits_.assign(bits, bits + n_words);
    std::vector<int32_t> same;
    pv_.vocab->prefix_matches(loop_text(), same);
    same.push_back(loop_.ahead(0));
    for (int32_t t : same)
        if (t >= 0 && (size_t) t < pv_.vocab->size()) mask_bits_[(size_t) t >> 5] &= ~(1u << ((uint32_t) t & 31u));
    bits = mask_bits_.data();
}

bool Guard::feed(int32_t token) {
    if (goes_on(token) || !(watch_only_ || feed_state(state_, token))) return false;   // no grammar: the reply may end anywhere
    loop_.note(token);
    if (watch_only_) on_ = loop_.looping();
    return true;
}

void Guard::begin_watch() {
    on_ = has_grammar_ = ban_think_ = hold_calls_ = unique_keys_ = false;
    windows_ = misses_ = fallbacks_ = drafts_pruned_ = drafts_proposed_ = ns_ = 0;
    call_names_.clear();
    state_ = {};
    loop_ = {};
    watch_only_ = true;
}

void Guard::follow(const int32_t* out, int rows, int first) {
    if (!watch_only_ || on_) return;
    for (int i = first; i < rows; ++i) loop_.note(out[i]);
    on_ = loop_.looping();
}

bool Guard::reread(const int32_t* tokens, int n) {
    for (int i = 0; i < n; ++i) {
        if (!feed_state(state_, tokens[i])) return false;
        loop_.note(tokens[i]);
    }
    return true;
}

}  // namespace basalt::program::grammar
