"""Muse Glimmer 1.5's dialect: replies whose framing or call tags the model got wrong, read as what they mean. Text only: no engine, no pack."""
import json
import unittest

from serve.models.museglimmer import CALLS, CALLS_END, EOM, EOT, GlimmerParser, MESSAGE, MuseGlimmer, START
from serve.tests.support import merged
from serve.tests import test_museglimmer_dialect as dialect
from serve.tests.test_museglimmer_dialect import TEMPLATE, WEATHER, parse, written


class Slips(unittest.TestCase):
    """Calls the model writes with a part of the framing missing: a message without an address, a tag without its colon,
    the message token in place of a tag's rest, a lost invoke line. Each is read the same whole, streamed and cut anywhere."""
    TOOLS = [{"name": "run", "parameters": {"type": "object", "properties": {
                 "command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}},
             {"name": "read", "parameters": {"type": "object", "properties": {
                 "path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}]
    INVOKE = '<atem:invoke name="run">\n'
    PARAM = '<atem:parameter name="command">ls -la</atem:parameter>\n'
    END = "</atem:invoke>\n" + CALLS_END
    CALL = [("run", {"command": "ls -la"})]

    def read(self, reply, tools=None):
        """(calls, text) of the reply, asserted equal for every way it can arrive."""
        seen = []
        for stream in (True, False):
            for step in (1, 2, 3, 7, 1000):
                p = GlimmerParser(True, self.TOOLS if tools is None else tools, stream_tools=stream)
                text, events = written(reply + EOT), []
                for i in range(0, len(text), step):
                    events += p.feed(text[i:i + step])
                events += p.finish()
                calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
                seen.append((calls, "".join(e.text for e in events if e.kind == "content")))
        for other in seen[1:]:
            self.assertEqual(other, seen[0], reply)
        return seen[0]

    def test_a_call_without_an_address(self):
        whole = CALLS + "\n" + self.INVOKE + self.PARAM + self.END
        for lead in (MESSAGE, MESSAGE + "run" + MESSAGE, MESSAGE + "\n", " to=run" + MESSAGE):
            self.assertEqual(self.read(lead + whole), (self.CALL, ""), lead)
        self.assertEqual(self.read(MESSAGE + "I will look." + MESSAGE + whole), (self.CALL, "I will look."))

    def test_tags_without_their_colon(self):
        whole = (CALLS + "\n" + self.INVOKE + self.PARAM + self.END).replace("atem:", "atem")
        for lead in (MESSAGE, " to=run" + MESSAGE):
            self.assertEqual(self.read(lead + whole), (self.CALL, ""), lead)

    def test_the_message_token_in_place_of_a_tag(self):
        self.assertEqual(self.read(MESSAGE + "<atem" + MESSAGE + "\n<atem" + MESSAGE + "\n" + self.PARAM + self.END), (self.CALL, ""))
        self.assertEqual(self.read(MESSAGE + "<atem" + MESSAGE + "run" + MESSAGE + self.PARAM + self.END), (self.CALL, ""))
        self.assertEqual(self.read(MESSAGE + "<atem" + MESSAGE + ' name="run">\n' + self.PARAM + self.END), (self.CALL, ""))

    def test_a_lost_invoke_line(self):
        self.assertEqual(self.read(" to=run" + MESSAGE + self.PARAM + self.END), (self.CALL, ""))
        read = '<atem:parameter name="path">a.txt</atem:parameter>\n<atem:parameter name="limit">5</atem:parameter>\n'
        self.assertEqual(self.read(MESSAGE + CALLS + "\n" + read + self.END), ([("read", {"path": "a.txt", "limit": 5})], ""))

    def value(self, text, end="</atem:parameter>", close=END):
        """The one call whose command is `text`, read back."""
        calls, said = self.read(MESSAGE + CALLS + "\n" + self.INVOKE + '<atem:parameter name="command">' + text + end + "\n" + close)
        self.assertEqual((len(calls), said), (1, ""), text)
        return calls[0][1].get("command")

    def test_a_value_is_what_the_model_wrote(self):
        """Tags inside a value, whole or without their colon, are its text: only its own end tag ends it."""
        for text in ("grep '<ateminvoke' a.py", "x = '<atemparameter name=\"q\">'", "a </ateminvoke> b", "a </atem:invoke>\n b",
                     "</atem:function_calls>", "<atem:invoke name=\"read\">", "<atem:parameter name=\"timeout\">5", "<atem",
                     "say </atemparameter> twice", "</atemparameter>x</atemparameter>y", "END = \"</atemparameter>\"\n"):
            self.assertEqual(self.value(text), text, text)

    def test_a_values_end_without_its_colon(self):
        """It is the value's end where the call goes on after it: at a parameter, the invoke's end, the block's, the message's."""
        self.assertEqual(self.value("ls -la", "</atemparameter>"), "ls -la")
        self.assertEqual(self.value("ls -la", "</atemparameter>", "</ateminvoke>\n</atemfunction_calls>"), "ls -la")
        two = '<atem:parameter name="command">ls</atemparameter>\n<atem:parameter name="timeout">5</atem:parameter>\n'
        self.assertEqual(self.read(MESSAGE + CALLS + "\n" + self.INVOKE + two + self.END), ([("run", {"command": "ls", "timeout": 5})], ""))
        text = "a </atemparameter> b </atemparameter>\n"      # the first is text, the last the end
        self.assertEqual(self.value(text[:-len("</atemparameter>\n")], "</atemparameter>"), "a </atemparameter> b ")

    def test_a_lost_invoke_line_is_no_guess(self):
        """Two tools take these parameters: the call is not given to either."""
        both = self.TOOLS + [{"name": "sh", "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                           "required": ["command"]}}]
        self.assertEqual(self.read(MESSAGE + CALLS + "\n" + self.PARAM + self.END, both)[0], [])
        self.assertEqual(self.read(" to=sh" + MESSAGE + self.PARAM + self.END, both), ([("sh", {"command": "ls -la"})], ""))

    def test_lost_end_tags(self):
        """A call whose parameters are closed is whole at the next invoke, at the block's end and at the message's."""
        start = MESSAGE + CALLS + "\n" + self.INVOKE
        read = '<atem:invoke name="read">\n<atem:parameter name="path">a</atem:parameter>\n'
        self.assertEqual(self.read(start + self.PARAM), (self.CALL, ""))
        self.assertEqual(self.read(start + self.PARAM + CALLS_END), (self.CALL, ""))
        self.assertEqual(self.read(start + self.PARAM + read + self.END), (self.CALL + [("read", {"path": "a"})], ""))
        self.assertEqual(self.read(start + self.INVOKE + self.PARAM + self.END), (self.CALL, ""))    # the line came twice

    def test_text_beside_the_parameters_is_left_out(self):
        start = MESSAGE + CALLS + "\n" + self.INVOKE
        self.assertEqual(self.read(start + "first\n" + self.PARAM + "second\n" + self.END), (self.CALL, ""))
        self.assertEqual(self.read(start + self.PARAM + "</atem:invoke>\nthen\n" + self.INVOKE + self.PARAM + self.END), (self.CALL * 2, ""))

    def test_a_value_that_may_be_cut_short_is_no_call(self):
        """The value held its own end tag: the rest of it follows, and then the real end tag."""
        start = MESSAGE + CALLS + "\n" + self.INVOKE + '<atem:parameter name="command">rm -r build</atem:parameter>'
        for rest in ("-old</atem:parameter>", "\nsecond line</atem:parameter>", " </atemparameter>", "-old", "</atem:parameter>"):
            self.assertEqual(self.read(start + rest + "\n" + self.END), ([], ""), rest)
        self.assertEqual(self.read(start + "\nDone.\n" + self.END), ([("run", {"command": "rm -r build"})], ""))

    def test_white_space_before_a_quoted_tag_stays(self):
        for text in ("a call opens with <atem:function_calls> and ends", "one\n\n <atem:invoke"):
            self.assertEqual(self.read(MESSAGE + text), ([], text), text)

    def test_the_message_after_a_broken_call_is_read(self):
        """An invoke with junk and no parameter is dropped; the answer after its message is not."""
        broken = " to=run" + MESSAGE + CALLS + "\n" + self.INVOKE + "junk" + EOM + START + "assistant to=user" + MESSAGE + "Done."
        self.assertEqual([text for _, text in (self.read_streamed(broken, step) for step in (1, 3, 1000))], ["Done."] * 3)

    def read_streamed(self, reply, step):
        p, text, events = GlimmerParser(True, self.TOOLS), written(reply + EOT), []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        return ([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                "".join(e.text for e in events if e.kind == "content"))

    def test_text_stays_text(self):
        for text in ("Hello there, all done.", "if a < b and c<d: x <atem y", "The tag `<atem:function_calls>` opens a block."):
            self.assertEqual(self.read(" to=user" + MESSAGE + text), ([], text), text)
        self.assertEqual(self.read(MESSAGE + "Hello there, all done."), ([], "Hello there, all done."))

    def test_a_framing_token_in_a_streamed_value_is_its_characters(self):
        reply = MESSAGE + CALLS + "\n" + self.INVOKE + '<atem:parameter name="command">echo a' + MESSAGE + "b" + EOM + "c</atem:parameter>\n" + self.END
        for step in (1, 3, 1000):
            text, p, events = written(reply + EOT), GlimmerParser(True, self.TOOLS), []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            want = "echo a" + MESSAGE + "b" + EOM + "c"
            self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"command": want}], step)
            self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"command": want}, step)

    def test_a_stray_message_token_is_not_text(self):
        for lead in (" to=user" + MESSAGE, " to=run" + MESSAGE):
            self.assertEqual(self.read(lead + "one" + MESSAGE + "two"), ([], "onetwo"), lead)
        body = CALLS + "one" + MESSAGE + "two" + CALLS_END
        self.assertEqual(self.read(" to=run" + MESSAGE + body), ([], body.replace(MESSAGE, "")))
        thought = GlimmerParser(True, self.TOOLS)
        events = thought.feed(written(" to=self" + MESSAGE + "one" + MESSAGE + "two" + EOT)) + thought.finish()
        self.assertEqual(merged(events), [("reasoning", "one" + MESSAGE + "two")])


class BareZeroArgToolCall(unittest.TestCase):
    """An empty message addressed to a known tool without required parameters emits a `{}` call unless generation hit
    the token cap before any body arrived."""

    ZERO_ARG = [{"name": "get_trending", "description": "t",
                 "parameters": {"type": "object", "properties": {}, "required": []}}]
    OPTIONAL_ARG = [{"name": "clock", "description": "c",
                     "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}]

    def test_empty_and_whitespace_message_emits_bare_call(self):
        for body in ("", " \n "):
            for suffix in (EOT, EOM, ""):
                reply = " to=get_trending" + MESSAGE + body + suffix
                for stream_tools in (True, False):
                    for chunk in (None, 1, 3, 7):
                        events = parse(reply, chunk, self.ZERO_ARG, stream_tools=stream_tools)
                        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
                        self.assertEqual(calls, [("get_trending", {})], (body, suffix, stream_tools, chunk))
                        self.assertFalse([e for e in events if e.kind == "content"])
                        if stream_tools:
                            self.assertEqual("".join(e.text for e in events if e.kind == "tool_args"), "{}")
                        else:
                            self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_args")])

    def test_parallel_bare_calls_and_required_or_unknown_ignored(self):
        tools = self.ZERO_ARG + self.OPTIONAL_ARG + WEATHER
        reply = (" to=get_trending" + MESSAGE + EOM + START + "assistant to=clock" + MESSAGE + EOT)
        for stream_tools in (True, False):
            events = parse(reply, 3, tools, stream_tools=stream_tools)
            self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                             [("get_trending", {}), ("clock", {})])
        # Tools with required parameters and unknown recipients do not become bare calls.
        for recipient in ("get_weather", "no_such_tool"):
            for suffix in (EOT, ""):
                for stream_tools in (True, False):
                    events = parse(" to=" + recipient + MESSAGE + suffix, None, tools, stream_tools=stream_tools)
                    self.assertEqual(events, [], (recipient, suffix, stream_tools))

    def test_capped_finish_drops_truncated_recipient_header(self):
        import threading
        from serve.api.openai import openai_chunks
        from serve.service import Service
        for stream_tools in (True, False):
            p = GlimmerParser(True, self.OPTIONAL_ARG, stream_tools=stream_tools)
            ev = p.feed(written(" to=clock" + MESSAGE)) + p.finish(capped=True)
            self.assertEqual(ev, [], stream_tools)

        tok = dialect.RequiredMultiTool.GlimmerByteTok()
        d = MuseGlimmer()
        header = " to=clock" + MESSAGE
        header_len = len(tok.encode(header, parse_special=True))
        prompt = d.template(TEMPLATE).render(
            [{"role": "user", "content": "what time is it?"}], tools=self.OPTIONAL_ARG,
            add_generation_prompt=True, current_date="2026-01-02", reasoning_effort="low")
        ids = tok.encode(prompt, parse_special=True)
        full_reply = (header + '<atem:function_calls>\n<atem:invoke name="clock">\n'
                      '<atem:parameter name="tz">UTC</atem:parameter>\n</atem:invoke>\n</atem:function_calls>' + EOT)

        for stream in (True, False):
            # Token cap right after the recipient header: finish_reason="length", no fabricated clock({}).
            eng = dialect.RequiredMultiTool.RecordingEngine(tok, [full_reply])
            svc = Service(eng, tok, d.template(TEMPLATE), dialect=d)
            svc.answer_room = 0
            chunks = list(openai_chunks(svc, {"stream": stream}, ids, True, self.OPTIONAL_ARG,
                                        header_len, threading.Event()))
            self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length", stream)
            self.assertFalse(any(c["choices"][0]["delta"].get("tool_calls") for c in chunks), stream)

            # Explicit EOT after the empty header still emits clock({}).
            eng2 = dialect.RequiredMultiTool.RecordingEngine(tok, [header + EOT])
            svc2 = Service(eng2, tok, d.template(TEMPLATE), dialect=d)
            svc2.answer_room = 0
            chunks2 = list(openai_chunks(svc2, {"stream": stream}, ids, True, self.OPTIONAL_ARG,
                                         64, threading.Event()))
            self.assertEqual(chunks2[-1]["choices"][0]["finish_reason"], "tool_calls", stream)
            tcs = [tc for c in chunks2 for tc in (c["choices"][0]["delta"].get("tool_calls") or [])]
            self.assertTrue(any((tc.get("function") or {}).get("name") == "clock" for tc in tcs), stream)
            args_str = "".join((tc.get("function") or {}).get("arguments", "") for tc in tcs)
            self.assertEqual(json.loads(args_str), {}, stream)


if __name__ == "__main__":
    unittest.main()
