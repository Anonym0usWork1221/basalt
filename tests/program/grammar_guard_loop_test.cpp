// tests/program/grammar_guard_loop_test.cpp - grammar_guard_test cases: a reply that writes the same passage over and over is
// led out of it, and one that only looks like it is left alone (CPU only).
#include "grammar_guard_fixture.hpp"

namespace grammar_guard_test {
namespace {

using Text = std::vector<std::string>;   // a reply as its tokens' texts

const Text kPieces = {"a", "b", "ab", "|", "b|", "x", "|a", "\n", "<tool_call>", "<function=f>", "<parameter=text>", "</parameter>", "</function>",
                      "</tool_call>", "<|im_end|>", "\xC3\x83", "\xC2\xA9"};   // the last two: the bytes C3 and A9, a pack's spelling of them
const Text kOpen = {"<tool_call>", "\n", "<function=f>", "\n", "<parameter=text>", "\n"};
const Text kClose = {"\n", "</parameter>", "\n", "</function>", "\n", "</tool_call>", "<|im_end|>"};
constexpr const char* kTextTool = R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
                                  R"("properties":{"text":{"type":"string"}},"required":["text"]}}}],"tool_choice":"auto"})";
constexpr int kMost = LoopWatch::kTokens;

int32_t id(const std::string& p) { return (int32_t) (std::find(kPieces.begin(), kPieces.end(), p) - kPieces.begin()); }

std::vector<int32_t> ids(const Text& t) {
    std::vector<int32_t> out;
    for (const std::string& p : t) out.push_back(id(p));
    return out;
}

// The first n tokens of a passage that repeats itself.
std::vector<int32_t> loop(const Text& passage, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) out.push_back(id(passage[(size_t) i % passage.size()]));
    return out;
}

// n tokens without a pattern
Text noise(int n) {
    Text out;
    uint32_t x = 7;
    for (int i = 0; i < n; ++i) {
        x = x * 1103515245u + 12345u;
        out.push_back(kPieces[(x >> 16) % 6]);
    }
    return out;
}

PackVocab load_pieces() {
    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < kPieces.size(); ++i) {
        const std::string key = kPieces[i] == "\n" ? "\xC4\x8A" : kPieces[i];
        vocab += (i ? ", \"" : "\"") + key + "\": " + std::to_string(i);
        types += std::string(i ? ", " : "") + (kPieces[i] == "<tool_call>" || kPieces[i] == "</tool_call>" ? "4" : kPieces[i] == "<|im_end|>" ? "3" : "1");
    }
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(vocab + "}", types + "]", kPieces.size(), {id("<|im_end|>")}, pv, err));
    return pv;
}

int scan(Guard& g, const std::vector<int32_t>& t) { return g.scan(t.data(), (int) t.size(), 0); }

}  // namespace

void guard_loop_cases() {
    const PackVocab pv = load_pieces();
    std::string err;
    const auto guard = [&](const Text& start) {
        Guard g(pv);
        CHECK(g.begin(kTextTool, nullptr, 0, err) && g.on());
        CHECK(scan(g, ids(start)) == -1);
        return g;
    };
    // where a run of kMost tokens ends: at the first word's end from there on, if the passage has one
    const auto end_of = [](const Text& passage) {
        const int n = (int) passage.size();
        for (int i = kMost; i < kMost + n; ++i)
            if (const std::string& p = passage[(size_t) (i % n)]; p == "|" || p == "\n") return i;
        return kMost;
    };
    CHECK(end_of({"ab", "|"}) == kMost + 1 && end_of({"a", "b"}) == kMost);
    // in a call's argument and in the reply's text: passages of one token up to the longest that counts
    for (const Text& start : {kOpen, Text{"x"}}) {
        for (const Text& passage : {Text{"a"}, Text{"ab", "|"}, Text{"a", "x", "b|", "x", "|", "a", "b"}, noise(LoopWatch::kPeriod)}) {
            Guard g = guard(start);
            CHECK(scan(g, loop(passage, 2 * kMost)) == end_of(passage));
            CHECK(g.misses() == 1 && g.on());
        }
        Guard g = guard(start);
        CHECK(scan(g, loop(noise(LoopWatch::kPeriod + 1), 6 * kMost)) == -1);   // a longer passage is not counted
        Guard h = guard(start);
        CHECK(scan(h, ids(noise(6 * kMost))) == -1);
    }
    {   // the watch names the shortest passage
        LoopWatch w;
        for (int32_t t : loop({"ab", "|"}, kMost - 1)) w.note(t);
        CHECK(!w.looping() && w.times() == 0);
        w.note(id("|"));
        CHECK(w.looping() && w.period() == 2 && w.times() == kMost / 2 && w.ahead(0) == id("ab") && w.ahead(3) == id("|"));
    }
    {   // the window's borders do not matter
        for (const int rows : {1, 7, 16}) {
            Guard g = guard(kOpen);
            const std::vector<int32_t> t = loop({"|", "ab"}, kMost + 40);
            int at = 0, miss = -1;
            for (; miss < 0 && at < (int) t.size(); at += rows) miss = g.scan(t.data() + at, std::min(rows, (int) t.size() - at), 0);
            CHECK(miss >= 0 && at - rows + miss == kMost);
        }
    }
    {   // the redraw may not say the same text in other tokens; what it says instead ends the run, and the call can close
        Guard g = guard(kOpen);
        CHECK(scan(g, loop({"|", "ab"}, kMost)) == -1);
        for (const char* same : {"|", "|a"}) CHECK(scan(g, ids({same})) == 0);
        Draws d{{id("x")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("x"));
        CHECK(!d.allows(id("|")) && !d.allows(id("|a")) && d.allows(id("b|")) && d.allows(id("a")) && d.allows(id("\n")));
        CHECK(scan(g, loop({"|", "ab"}, kMost - 1)) == -1);   // counted anew
        CHECK(scan(g, ids(kClose)) == -1);
    }
    {   // one other token in every kMost - 1: a long table, not a loop
        Guard g = guard(kOpen);
        for (int i = 0; i < 4; ++i) CHECK(scan(g, loop({"a", "|"}, kMost - 1)) == -1 && scan(g, ids({"x"})) == -1);
    }
    {   // a reply that goes on: what stands there already is not refused, the next repeat is
        Guard g = guard(kOpen);
        const std::vector<int32_t> done = loop({"|", "ab"}, 3 * kMost);
        CHECK(g.reread(done.data(), (int) done.size()));
        CHECK(scan(g, ids({"|"})) == 0);
        CHECK(scan(g, ids({"b"})) == -1);
        Guard h(pv);   // the grammar holds there as well
        CHECK(h.begin(R"({"kind":"gbnf","bnf":"root ::= \"a\" \"b\""})", nullptr, 0, err));
        const std::vector<int32_t> wrong = ids({"a", "x"});
        CHECK(!h.reread(wrong.data(), (int) wrong.size()));
    }
    {   // whole calls repeat: the reply is stopped behind one of them, not inside
        Text call = kOpen;
        for (const char* p : {"a", "x"}) call.push_back(p);
        call.insert(call.end(), kClose.begin(), kClose.end() - 1);
        const int n = (int) call.size();
        Guard g = guard({"x"});
        const int miss = scan(g, loop(call, 2 * kMost));
        CHECK(miss >= kMost && miss < kMost + n && miss % n == 0);
        Draws d{{id("<|im_end|>")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("<|im_end|>") && !d.allows(id("<tool_call>")));
    }
    {   // a call that ended long ago is none of the passage: a loop in the next call's argument is left there
        Text start = kOpen;
        start.insert(start.end(), kClose.begin(), kClose.end() - 1);
        start.push_back("\n");
        start.insert(start.end(), kOpen.begin(), kOpen.end());
        Guard g = guard(start);
        CHECK(scan(g, loop({"|", "ab"}, kMost + 40)) == kMost);
    }
    {   // several calls in one block: the reply is stopped behind one, where the block may close
        const ToolForm saved = tool_form();
        ToolForm form = saved;
        form.calls_share_block = true;
        set_tool_form(form);
        Text call(kOpen.begin() + 2, kOpen.end());
        for (const char* p : {"a", "x"}) call.push_back(p);
        call.insert(call.end(), kClose.begin(), kClose.begin() + 5);   // ... </function>\n
        const int n = (int) call.size();
        Guard g = guard({"x", "<tool_call>", "\n"});
        const int miss = scan(g, loop(call, 2 * kMost));
        CHECK(miss >= kMost && miss < kMost + n && miss % n == 0);
        Draws d{{id("</tool_call>")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("</tool_call>") && !d.allows(id("<function=f>")));
        CHECK(scan(g, ids({"<|im_end|>"})) == -1);
        // whole blocks repeat: behind one of them, not where its closing tag comes next
        Text block = {"<tool_call>", "\n"};
        block.insert(block.end(), call.begin(), call.end());
        block.push_back("</tool_call>");
        const int m = (int) block.size();
        Guard h = guard({"x"});
        const int at = scan(h, loop(block, 2 * kMost));
        CHECK(at >= kMost && at < kMost + m && at % m == 0);
        set_tool_form(saved);
    }
    {   // a thinking block is not the grammar's: nothing is refused there. The call behind it is watched
        PackVocab blocks = pv;
        blocks.think_open = id("x");
        blocks.think_close = id("b");
        Guard g(blocks);
        const int64_t prompt[] = {id("x")};
        CHECK(g.begin(kTextTool, prompt, 1, err) && g.on());
        CHECK(scan(g, loop({"|", "ab"}, 3 * kMost)) == -1);
        CHECK(scan(g, ids({"b"})) == -1 && scan(g, ids(kOpen)) == -1 && scan(g, loop({"|", "ab"}, kMost + 40)) == kMost);
    }
    {   // a grammar whose text may end anywhere: at a word's end as well
        const auto text = [&](const Text& passage) {
            Guard g(pv);
            CHECK(g.begin(R"({"kind":"gbnf","bnf":"root ::= [ab|]*"})", nullptr, 0, err));
            return scan(g, loop(passage, kMost + 40));
        };
        CHECK(text({"|", "ab"}) == kMost && text({"ab", "|"}) == kMost + 1);
    }
    {   // not where the grammar has written the next text: a blank of the list, but the last choice before it
        const auto list = [&](const char* bnf) {
            Guard g(pv);
            CHECK(g.begin(std::string(R"({"kind":"gbnf","bnf":")") + bnf + "\"}", nullptr, 0, err));
            return scan(g, loop({"ab", "|", "a", "|"}, 2 * kMost));
        };
        const int free = list(R"(root ::= (\"ab|\" [ab] [|\\n])+ \"x\")");   // the second | is free, the first is not
        CHECK(free >= kMost && free < kMost + 4 && free % 4 == 3);
        const int none = list(R"(root ::= (\"ab|\" [ab] \"|\")+ \"x\")");     // neither is: later, at any free place
        CHECK(none >= kMost + 4 && none < kMost + 16 && none % 2 == 0);
    }
    {   // a passage without a word's end is not left inside a character
        const Text byte = {"\xC3\x83", "\xC2\xA9"};
        Guard g = guard({"x"});
        CHECK(scan(g, loop(byte, kMost + 8)) == kMost);
        Guard h = guard({"x"});
        CHECK(scan(h, loop({byte[1], byte[0]}, kMost + 8)) == kMost + 1);
    }
    {   // nothing else is allowed: by the grammar, which nobody asks then, or by the request's bias. The token passes there, and
        // the next one is asked again
        Guard g(pv);
        CHECK(g.begin(R"({"kind":"gbnf","bnf":"root ::= \"a\" root"})", nullptr, 0, err));
        CHECK(scan(g, loop({"a"}, 3 * kMost)) == -1 && g.on());
        Guard h = guard(kOpen);
        CHECK(scan(h, loop({"|"}, kMost)) == -1 && scan(h, ids({"|"})) == 0);
        std::vector<float> only(pv.vocab->size(), -INFINITY);
        only[(size_t) id("|")] = 0.0f;
        int32_t tok = -1;
        for (int i = 0; i < 3; ++i) {
            Draws e{{id("|")}, {}, {}};
            CHECK(h.redraw(only, e.draw(), e.read(), tok) == Redraw::drawn && tok == id("|") && h.on());
            CHECK(scan(h, ids({"|"})) == 0);
        }
    }
    {   // without a grammar: off, and only counting, until a passage has to end; off again behind it
        Guard g(pv);
        g.begin_watch();
        const std::vector<int32_t> t = loop({"|", "ab"}, kMost + 1);
        for (int at = 0; at < kMost; at += 16) {
            CHECK(!g.on());
            CHECK(g.last_free(t.data() + at, 16, 0) == 15);
            g.follow(t.data() + at, 16, 0);
        }
        CHECK(g.on() && g.windows() == 0);
        CHECK(g.last_free(t.data(), 1, 0) == 0);   // a window of the guard's now: not counted here
        g.follow(t.data(), 1, 0);
        CHECK(g.scan(t.data() + kMost, 1, 0) == 0);
        Draws d{{id("\n")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("\n") && !g.on());
        CHECK(!d.allows(id("|")) && !d.allows(id("|a")) && d.allows(id("ab")) && d.allows(id("<|im_end|>")) && d.allows(id("</tool_call>")));
        g.follow(t.data(), kMost, 0);   // the reply may end there as well
        Draws e{{id("<|im_end|>")}, {}, {}};
        CHECK(g.on() && g.redraw({}, e.draw(), e.read(), tok) == Redraw::drawn && tok == id("<|im_end|>") && e.masks.size() == 1 && !g.on());
        g.follow(t.data(), kMost, 0);
        CHECK(g.on());
        g.begin_watch();
        CHECK(!g.on());
        g.follow(t.data(), kMost - 1, 0);
        CHECK(!g.on());
        for (const int rows : {1, 7, 64, 4 * kMost}) {   // the window ends with the token that makes the run long enough
            const std::vector<int32_t> v = loop({"|", "ab"}, 4 * kMost);
            g.begin_watch();
            int at = 0, last = rows - 1;
            for (; !g.on(); at += rows) {
                last = g.last_free(v.data() + at, rows, 0);
                g.follow(v.data() + at, last + 1, 0);
            }
            CHECK(at - rows + last == kMost - 1);
        }
        // the places where the request before could end do not count for this one
        CHECK(g.begin(R"({"kind":"gbnf","bnf":"root ::= \"a\" (\"b\" \"x\")*"})", nullptr, 0, err) && scan(g, ids({"a", "b"})) == -1);
        g.begin_watch();
        g.follow(t.data(), kMost, 0);
        CHECK(g.on() && g.scan(t.data() + kMost, 1, 0) == 0);
        // a pass that waits for a word's end; the first rows of a window are the prompt's
        const std::vector<int32_t> u = loop({"ab", "|"}, kMost + 1);
        g.begin_watch();
        g.follow(u.data(), kMost, 0);
        CHECK(g.on() && g.scan(u.data() + kMost, 1, 0) == -1 && g.on() && g.scan(u.data() + 1, 1, 0) == 0);
        g.begin_watch();
        g.follow(u.data(), kMost, 1);
        CHECK(!g.on());
        CHECK(g.begin(kTextTool, nullptr, 0, err) && g.on());   // a grammar's guard does not follow, and stays on
        g.follow(u.data(), kMost, 0);
        CHECK(scan(g, loop({"|", "ab"}, kMost - 1)) == -1 && g.on());
        CHECK(g.begin(R"({"kind":"tools","tools":[],"tool_choice":"none"})", nullptr, 0, err) && !g.on());   // nor does one that is off
        g.follow(u.data(), kMost, 0);
        CHECK(!g.on());
    }
    {   // the next request begins with nothing counted
        Guard g = guard(kOpen);
        CHECK(scan(g, loop({"a"}, kMost)) == -1);
        CHECK(g.begin(kTextTool, nullptr, 0, err) && scan(g, loop({"a"}, kMost)) == -1);
    }
}

}  // namespace grammar_guard_test
