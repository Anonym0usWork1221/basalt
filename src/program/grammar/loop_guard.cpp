// src/program/grammar/loop_guard.cpp - the guard's part against a reply that writes the same passage over and over.
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/grammar/tool_form.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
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

// Where a reply is led out of its loop. If whole calls repeat, behind one of them: where the reply may end, or the block that
// holds them. Else at the end of a word, if the passage has one: in the middle of a word the model spells it another way and
// goes on with the list, at its end it can close the list. Never in the middle of a character, in a message's header, or where
// the grammar has written the next text already. If two more passages bring no such place, any that the grammar leaves free will
// do. Under a grammar a thinking block is left alone: the grammar does not hold it, and the server ends a loop there
// (thinking-loop-tokens).
bool Guard::leaves_loop() const {
    if (!loop_.looping() || state_.thinking || (hold_calls_ && state_.header && !loop_.late())) return false;
    if (has_grammar_ && state_.st.active() && !state_.st.forced_prefix(1).empty()) return false;
    const int p = loop_.period();
    const int since = since_end_ < p ? since_end_ : since_call_ < p ? since_call_ : 0;   // such a place of this passage
    if (since > 0) return false;
    const auto first = [&](int i) {   // of the i-th token from here: its first byte, 0 for none
        const int32_t t = loop_.ahead(i);
        const bool text = t >= 0 && (size_t) t < pv_.vocab->size() && !pv_.vocab->bytes(t).empty();
        return text ? (unsigned char) pv_.vocab->bytes(t)[0] : (unsigned char) 0;
    };
    const auto in_word = [&](unsigned char c) {
        return c >= 0x80 || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    };
    if (!in_word(first(0))) return true;
    for (int i = 1; i < p && !loop_.late(); ++i)
        if (!in_word(first(i))) return false;   // it comes
    return (first(0) & 0xC0) != 0x80;
}

bool Guard::goes_on(int32_t token) const {
    if (!leaves_loop()) return false;
    if (token == loop_.ahead(0)) return true;
    if (token < 0 || (size_t) token >= pv_.vocab->size()) return false;
    const std::string& b = pv_.vocab->bytes(token);   // the same text can be split into other tokens
    return !b.empty() && !is_end(token) && loop_text().starts_with(b);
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
    note(token);
    if (watch_only_) on_ = loop_.looping();
    return true;
}

void Guard::note(int32_t token) {
    loop_.note(token);
    const auto since = [](bool now, int before) { return now ? 0 : std::min(before + 1, LoopWatch::kPeriod); };
    const bool end = has_grammar_ && (!state_.st.active() || state_.st.accepting());
    since_end_ = since(end, since_end_);
    since_call_ = since(has_grammar_ && behind_call(), since_call_);
}

// In a block of several calls, behind one of them: the block's closing tag may come, and it is a tag there, not text.
bool Guard::behind_call() const {
    const ToolForm& form = tool_form();
    if (!form.calls_share_block || call_names_.empty() || !state_.st.active()) return false;
    std::string_view close = form.call_close;
    close.remove_prefix(std::min(close.find_first_not_of(" \n"), close.size()));
    return !close.empty() && state_.st.allows(close) && !state_.st.allows("q");
}

void Guard::begin_watch() {
    on_ = has_grammar_ = ban_think_ = hold_calls_ = unique_keys_ = false;
    windows_ = misses_ = fallbacks_ = drafts_pruned_ = drafts_proposed_ = ns_ = 0;
    call_names_.clear();
    state_ = {};
    loop_ = {};
    since_end_ = since_call_ = LoopWatch::kPeriod;
    watch_only_ = true;
}

int Guard::last_free(const int32_t* out, int rows, int first) const {
    if (!watch_only_ || on_) return rows - 1;
    LoopWatch watch = loop_;
    for (int i = first; i < rows; ++i) {
        watch.note(out[i]);
        if (watch.looping()) return i;
    }
    return rows - 1;
}

void Guard::follow(const int32_t* out, int rows, int first) {
    if (!watch_only_ || on_) return;
    for (int i = first; i < rows; ++i) loop_.note(out[i]);
    on_ = loop_.looping();
}

bool Guard::reread(const int32_t* tokens, int n) {
    for (int i = 0; i < n; ++i) {
        if (!feed_state(state_, tokens[i])) return false;
        note(tokens[i]);
    }
    return true;
}

}  // namespace basalt::program::grammar
