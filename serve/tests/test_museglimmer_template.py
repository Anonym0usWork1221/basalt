"""Muse Glimmer's render against transformers' apply_chat_template: the date line, fixed or the day's, and the schema of a
JSON response format."""
from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from serve.models import Dialect
from serve.models.museglimmer import MuseGlimmer

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
# transformers' apply_chat_template(messages, add_generation_prompt=True, current_date="2026-01-02")
HF = '<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-01-02.\n\nReasoning strength: 512.\n\nUse the appropriate recipient for each message:\n\n- "self": private reasoning and tool planning.\n- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>hi<|eot|><|start|>assistant'


class DateLine(unittest.TestCase):
    def render(self, **kwargs):
        return MuseGlimmer().template(TEMPLATE).render([{"role": "user", "content": "hi"}], **kwargs)

    def test_openai_date_is_per_request_and_independent_of_effort(self):
        d = MuseGlimmer()
        template = d.template(TEMPLATE)

        def render(**options):
            req = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": options}
            messages, tools, kwargs = d.openai_to_messages(req)
            return template.render(messages, tools=tools, **d.template_kwargs(kwargs))

        with patch("serve.models.museglimmer.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 2)
            self.assertEqual(render(), HF)
            clock.now.return_value = datetime(2026, 1, 3)
            self.assertEqual(render(current_date="2026-01-02", reasoning_effort="high"),
                             HF.replace("strength: 512", "strength: 256"))
            for options in ({}, {"current_date": None}):
                self.assertEqual(render(**options), HF.replace("2026-01-02", "2026-01-03"))

    def test_only_glimmer_reads_the_date_and_only_as_a_date(self):
        for value in ("2026-02-29", "20260102", "2026-01-02\nother", "", True, 1, [], {}):
            req = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"current_date": value}}
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "current_date"):
                    MuseGlimmer().openai_to_messages(req)
                self.assertNotIn("current_date", Dialect().openai_to_messages(req)[2])

    def test_a_named_date_renders_as_transformers_does(self):
        self.assertEqual(self.render(current_date="2026-01-02"), HF)

    def test_without_one_the_day_is_written(self):
        self.assertEqual(self.render(), HF.replace("2026-01-02", datetime.now().strftime("%Y-%m-%d")))


class RepeatedResults(unittest.TestCase):
    """The same call with the same result, again and again: the prompt ends with a line that says so, from the second time on when
    nothing lies between, else from the third."""

    LINE = "Repeating it does not help."
    SECOND = "Making this call once more will not change that."

    def chat(self, *turns, start="go"):
        out = [{"role": "user", "content": start}]
        for i, (command, result) in enumerate(turns):
            out.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "%s"}' % command}}]})
            out.append({"role": "tool", "content": result})
        return out

    def render(self, messages, **kwargs):
        return MuseGlimmer().template(TEMPLATE).render(messages, current_date="2026-01-02", **kwargs)

    def test_one_line_stands_at_the_end_from_the_third_equal_result_on(self):
        for n in range(1, 9):
            text = self.render(self.chat(*[("make", "error 2")] * n))
            self.assertEqual(text.count(self.LINE), int(n >= 3))
            if n >= 3:
                self.assertIn(f"The last call of Bash was made {n} times and gave the same result", text)
                self.assertGreater(text.index(self.LINE), text.rindex("error 2"))

    def test_a_gentler_line_stands_behind_the_second_of_two_in_a_row(self):
        for n in range(1, 6):
            text = self.render(self.chat(("ls", "a"), *[("make", "error 2")] * n))
            self.assertEqual(text.count(self.SECOND), int(n == 2))
        self.assertGreater(self.render(self.chat(*[("make", "error 2")] * 2)).index(self.SECOND), 0)
        self.assertNotIn(self.SECOND, self.render(self.chat(*[("make", "error 2")] * 2, ("ls", "a"))))

    def test_a_second_run_after_a_change_or_a_wait_is_no_loop(self):
        for turns in ([("make", "error 2"), ("sed -i s/a/b/ x.c", ""), ("make", "error 2")],
                      [("sleep 30; cat log", "running")] * 2, [("make", "error 2"), ("make", "ok")]):
            text = self.render(self.chat(*turns))
            self.assertNotIn(self.SECOND, text)
            self.assertNotIn(self.LINE, text)

    def test_tests_that_fail_less_and_less_are_no_loop(self):
        for n in range(1, 5):
            text = self.render(self.chat(*[("pytest", f"{9 - i} failed, {i} passed") for i in range(n)]))
            self.assertNotIn("failed in the same way", text)

    def test_other_calls_in_between_do_not_hide_the_loop(self):
        text = self.render(self.chat(("make", "error 2"), ("ls", "a"), ("make", "error 2"), ("ls", "b"), ("make", "error 2")))
        self.assertEqual(text.count(self.LINE), 1)

    def test_the_line_goes_when_the_model_moves_on(self):
        self.assertNotIn(self.LINE, self.render(self.chat(*[("make", "error 2")] * 5, ("ls", "a"))))

    def test_another_result_another_command_or_two_repeats_stay_as_they_are(self):
        for turns in ([("make", "error 2")] * 2, [("poll", f"{i} %") for i in range(4)], [(f"ls {i}", "") for i in range(5)]):
            self.assertNotIn(self.LINE, self.render(self.chat(*turns)))
        for turns in ([("poll", f"{i} %") for i in range(4)], [(f"ls {i}", "") for i in range(5)]):
            self.assertNotIn(self.SECOND, self.render(self.chat(*turns)))

    def test_results_that_differ_in_their_numbers_only_count_from_the_fifth_on(self):
        for n in range(1, 8):
            text = self.render(self.chat(*[("test", f"1 failed in 0.{i}s") for i in range(n)]))
            self.assertEqual(text.count("nearly the same result"), int(n >= 5))

    def test_a_message_in_between_does_not_hide_the_loop(self):
        messages = self.chat(*[("make", "error 2")] * 2) + self.chat(("make", "error 2"), start="[reminder]")
        self.assertIn("made 3 times", self.render(messages))
        self.assertNotIn(self.LINE, self.render(messages + [{"role": "user", "content": "Try again."}]))

    def test_one_tool_that_fails_in_the_same_way_with_other_arguments_is_noted(self):
        guesses = [(f"cat src/{w}/login.ts", f"Error: ENOENT: no such file, open '/srv/{w}/login.ts'") for w in ("a", "bb", "app", "lib")]
        for n in range(1, 5):
            text = self.render(self.chat(*guesses[:n]))
            self.assertEqual(text.count("all failed in the same way"), int(n >= 3))
            self.assertEqual(text.count("The last two calls of Bash failed in the same way"), int(n == 2))
        self.assertIn("The last 4 calls of Bash", text)

    def test_what_works_or_fails_in_another_way_ends_the_row(self):
        fail = lambda w: (f"cat {w}", f"cat: {w}: No such file or directory")
        for turns in ([fail("a"), fail("b"), ("ls", "c d"), fail("e")],
                      [fail("a"), fail("b"), ("cat c", "cat: c: Permission denied")],
                      [(f"edit f{w}.py", f"The file /srv/f{w}.py has been updated.") for w in "abcde"]):
            self.assertNotIn("failed in the same way", self.render(self.chat(*turns)))

    def test_the_chat_itself_is_written_as_without_the_line(self):
        messages = self.chat(*[("make", "error 2")] * 6)
        self.assertTrue(self.render(messages).startswith(self.render(messages, add_generation_prompt=False)))
        self.assertNotIn(self.LINE, self.render(messages, add_generation_prompt=False))
        self.assertEqual(len(messages), 13)


class SessionDate(unittest.TestCase):
    def test_only_glimmer_reports_a_session_date(self):
        self.assertIsNone(Dialect().session_date())
        with patch("serve.models.museglimmer.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 2, 23, 59)
            self.assertEqual(MuseGlimmer().session_date(), ("current_date", "2026-01-02"))
            clock.now.return_value = datetime(2026, 1, 3, 0, 1)
            self.assertEqual(MuseGlimmer().session_date(), ("current_date", "2026-01-03"))


class JsonFormat(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"z": {"type": "string", "description": "upper case, é <b>"}, "a": {"type": "integer"}},
              "required": ["z", "a"], "additionalProperties": False}
    # what transformers' apply_chat_template(..., response_format={"type": "json_schema", "json_schema": {...}}) adds
    LINE = ("In your final response to the user's latest message the output must adhere to the following json schema: "
            '{"type": "object", "properties": {"z": {"type": "string", "description": "upper case, é <b>"}, "a": {"type": "integer"}}, '
            '"required": ["z", "a"], "additionalProperties": false}')

    def test_the_system_message_states_the_schema(self):
        d, user = MuseGlimmer(), [{"role": "user", "content": "hi"}]
        named = {"type": "json_schema", "json_schema": {"name": "w", "schema": self.SCHEMA}}
        for effort, strength in ((None, "512"), ("low", "8")):
            kw = d.template_kwargs({"current_date": "2026-01-02", **({"reasoning_effort": effort} if effort else {}), **d.format_kwargs(named)})
            want = HF.replace("Reasoning strength: 512.", f"{self.LINE}\n\nReasoning strength: {strength}.")
            self.assertEqual(d.template(TEMPLATE).render(user, **kw), want)
        for other in (None, {"type": "text"}, {"type": "json_object"}):      # the template has words for a schema alone
            self.assertEqual(d.format_kwargs(other), {})


if __name__ == "__main__":
    unittest.main()
