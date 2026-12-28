"""An agent is back when its tool has run: its slot waits a moment for that next turn, though others wait for a slot."""
import json
import threading
import time
import types
import unittest
import urllib.request
from collections import deque
from unittest import mock

from serve.engine.process_slots import EngineSlots
from serve.engine.slots import AdmissionQueue
from serve.prompt import PromptText
from serve.tests import test_parallel, test_second_pass_slot
from serve.tests._fake_batch import FAKE_BATCH

# the fake engine, but a prompt with CALLS gets a tool call (0.6 s), and a long reply is longer (1 s, with HUGE 6 s)
REPLY = test_second_pass_slot.REPLY
SAYS = 'b"%s" in bytes(i for i in ids if i < 256)'
CALL = 'b"<tool_call>\\n<function=Read>\\n<parameter=path>\\na.py\\n</parameter>\\n</function>\\n</tool_call>" if ' + SAYS % "CALLS" + " else "
CALLS = FAKE_BATCH.replace(REPLY, REPLY.replace("list(", "list(" + CALL, 1).replace("* 15", f"* (300 if {SAYS % 'HUGE'} else 45)", 1), 1)
TOOLS = [{"type": "function", "function": {"name": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


class NextTurnSlot(test_parallel.ParallelCase):
    """The real engine process, service and HTTP on the fake engine: two slots."""

    runs = test_second_pass_slot.KeptSlot.runs

    def serve(self, wait=5.0, turns=60.0, **options):
        with mock.patch.object(test_parallel, "FAKE_BATCH", CALLS):
            self.start(2, continuous=True, **options)
        self.engine.NEXT_TURN_S, self.engine.TURNS_S = wait, turns

    def ask(self, messages, max_tokens=1200):
        body = {"model": "basalt", "messages": messages, "tools": TOOLS, "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["choices"][0]["message"]

    def beside(self, text, **kw):
        """A request on a thread of its own: `.end` is when it was answered."""
        def run():
            t.reply = self.ask([{"role": "user", "content": text}], **kw)
            t.end = time.monotonic()
        t = threading.Thread(target=run, daemon=True)
        t.end = None
        t.start()
        return t

    def two_turns(self, tool_s=0.1, text="CALLS", waits=1):
        """A chat's two turns, a tool run between them, while a long reply holds the other slot and `waits` requests wait for one:
        the engine's runs, and when the second turn was answered."""
        chat = [{"role": "user", "content": text}]
        first = threading.Thread(target=lambda: chat.append(self.ask(chat)), daemon=True)
        first.start()
        others = [self.beside("LONGREPLY HUGE " + "x" * 40)]
        self.until(lambda: len(self.runs()) == 2)
        others += [self.beside(f"LONGREPLY two {i} " + "y" * 80) for i in range(waits)]
        self.until(lambda: len(self.engine.admission) == waits)
        first.join(20)
        self.assertEqual(bool(chat[1].get("tool_calls")), "CALLS" in text, chat[1])
        time.sleep(tool_s)
        back = time.monotonic()
        chat += [{"role": "tool", "tool_call_id": "a", "content": "x = 1"}] if "CALLS" in text else [{"role": "user", "content": "more"}]
        self.ask(chat)
        end = time.monotonic()
        came = {called: list(turns) for called, turns in getattr(self.engine, "turns_came", {}).items()}
        self.stays = [since < back for _, since in sorted(self.engine.slot_since.items())]      # slots whose chat is still the first one
        for t in others:
            t.join(20)
            self.assertIsNotNone(t.end)
        self.assert_all_free()
        return self.runs(), end, others, came

    def until(self, done, seconds=10):
        end = time.monotonic() + seconds
        while not done():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.005)

    def assert_all_free(self):
        e = self.engine
        self.until(lambda: not any(e.slot_busy) and not e.prompt_permits, 5)
        with e.slot_cv:
            self.assertEqual((e.slot_kept, [w for w in e.wait_lens], len(e.admission)), ({}, [], 0))

    def test_a_chat_keeps_its_slot_while_its_tool_runs(self):
        self.serve()
        runs, end, others, came = self.two_turns(waits=2)
        chat = min(runs[:2], key=lambda r: r[1])
        self.assertEqual(runs[2][0], chat[0], runs)         # the next run is the chat's second turn, in its slot
        self.assertGreater(runs[2][1], chat[1], runs)
        self.assertTrue(all(end < t.end for t in others[1:]))
        self.assertEqual((came, self.stays), ({True: [True]}, [True, True]))

    def test_a_chat_that_changed_its_last_message_is_known_by_the_engine(self):
        """Its prompt does not begin with the last one's text, but the engine finds the slot's latest turn in it."""
        self.serve()
        meet = self.engine._meet

        def turns(*a):
            covered = meet(*a)[0]
            return covered, {b for b, n in enumerate(covered) if n > 0}
        self.engine.next_turn, self.engine._meet = lambda *a: False, turns
        runs, end, others, came = self.two_turns(waits=2)
        self.assertTrue(all(end < t.end for t in others[1:]), runs)
        self.assertEqual((came, self.stays), ({True: [True]}, [True, True]))

    def test_a_chat_that_does_not_come_back_in_time_loses_its_slot(self):
        self.serve(wait=0.3)
        runs, end, others, came = self.two_turns(tool_s=0.8)
        self.assertGreater(end, others[1].end, runs)
        self.assertEqual(came[True], [False])

    def test_an_agent_that_writes_its_calls_as_text_keeps_its_slot_too(self):
        self.serve()
        self.engine.turns_asked = 3                         # one reply in four is waited for, to see
        runs, end, others, came = self.two_turns(text="LONGREPLY")
        self.assertLess(end, others[1].end, runs)
        self.assertEqual((came, self.stays), ({False: [True]}, [True, True]))

    def test_replies_without_a_call_are_counted_by_themselves(self):
        self.serve(wait=30.0)
        self.engine.turns_came = {False: deque([False] * 16, maxlen=16)}        # persons, who read before they write
        runs, end, others, came = self.two_turns(text="LONGREPLY")
        self.assertGreater(end, others[1].end, runs)
        self.assertNotIn(True, came)

    def test_a_chat_gives_its_slot_up_when_it_had_it_for_long_and_others_wait(self):
        self.serve(wait=30.0, turns=0.0)
        runs, end, others, came = self.two_turns()
        self.assertGreater(end, others[1].end, runs)
        self.assertFalse(any(came.values()), came)          # it was not waited for

    def test_a_next_turn_waits_for_no_other_prompt_that_begins_like_it(self):
        """The other one, which came first, waits for a slot: perhaps for this one."""
        self.serve(prefix=True, ready=16384)
        start = "CALLS " + "p" * 2500
        real = self.beside
        self.beside = lambda text, **kw: real(text.replace("LONGREPLY two 0 ", start), **kw)
        runs, end, others, came = self.two_turns(text=start)
        self.assertLess(end, min(t.end for t in others), runs)
        self.assertEqual(came, {True: [True]})

    def test_a_cancelled_reply_leaves_its_slot_free_for_all(self):
        self.serve()
        long = self.beside("LONGREPLY HUGE")
        self.until(lambda: any(self.engine.slot_busy))
        cancel = threading.Event()
        gen = self.engine.generate(PromptText(self.svc.tok, "LONGREPLY"), 200, {}, cancel, stamps={"turn": ("LONGREPLY", True)})
        for n, t in enumerate(x for x in gen if x is not None):
            if n == 5:
                cancel.set()
        with self.engine.slot_cv:
            self.assertEqual(self.engine.slot_turn, {})
        long.join(20)
        self.assert_all_free()

    def test_a_request_that_leaves_before_it_takes_the_slot_frees_it(self):
        self.serve()
        chat = [{"role": "user", "content": "CALLS"}]
        long = self.beside("LONGREPLY HUGE")
        self.until(lambda: any(self.engine.slot_busy))
        chat += [self.ask(chat), {"role": "tool", "tool_call_id": "a", "content": "x = 1"}]
        e, seen = self.engine, []
        e.ctl.acquire()                                     # as while a long prompt is read
        try:
            (before, *_), = e.slot_turn.values()
            text = PromptText(self.svc.tok, before + "ok<|im_end|>\n")
            cancel, stamps = threading.Event(), {}
            gen = e.generate(text, 8, {}, cancel, stamps=stamps)
            for x in gen:                                   # it waits for the control lines with the slot in its name
                seen.append(dict(e.slot_kept))
                break
            self.assertEqual([v[0] is stamps for v in seen[0].values()], [True])
            gen.close()
            with e.slot_cv:
                self.assertEqual((e.slot_kept, e.slot_turn), ({}, {}))
        finally:
            e.ctl.release()
        long.join(20)
        self.assert_all_free()


class Awaited(unittest.TestCase):
    """The rules alone."""

    def slots(self, held=(50, 0, 80), busy=(False, True, False)):
        e = EngineSlots()
        e.slot_cv, e.batch = threading.Condition(), len(held)
        e.slot_order, e.slot_held, e.slot_busy = list(range(len(held))), list(held), list(busy)
        e.slot_used, e.slot_owner, e.slot_kept, e.slot_turn, e.slot_since, e.admission = [1.0, 2.0, 3.0], {}, {}, {}, {}, AdmissionQueue()
        e.slot_thread = [None] * len(held)
        return e

    def test_only_its_chat_takes_a_slot_that_waits(self):
        e = self.slots()
        e.slot_since[0] = time.monotonic()
        with e.slot_cv:
            e.leave_slot(0, None, ("the chat so far", True))
            self.assertEqual(e.pick_slot([10, 0, 0], 60), 2)                # another prompt with the same beginning
            self.assertEqual(e.pick_slot([50, 0, 0], 60), 0)                # one that goes on where the slot ends
            self.assertEqual(e.pick_slot([40, 0, 0], 60, turns={0}), 0)     # ... or at its last turn
            e.slot_busy[2] = True
            self.assertIsNone(e.pick_slot([10, 0, 0], 60))
            self.assertLess(e.kept_wait(10.0), e.NEXT_TURN_S + 0.01)
            e.slot_owner[0] = "s"
            self.assertEqual(e.pick_slot([0, 0, 0], 60, session="s", pin_session=True), 0)
            e.slot_owner.clear()
            e.slot_busy, e.slot_held[1] = [False] * 3, 9                    # nothing runs: nobody waits for it
            self.assertEqual(e.pick_slot([0, 0, 0], 60), 0)

    def test_the_next_turn_is_known_by_its_text(self):
        e = self.slots()
        text = lambda s: types.SimpleNamespace(text=s)
        with e.slot_cv:
            e.leave_slot(0, None, ("abc", True))
            stamps = {}
            for ids in (text("abd and more"), text("abc"), [1, 2, 3]):      # another, the same prompt again, a prompt of ids
                self.assertFalse(e.next_turn(ids, stamps))
            self.assertFalse(e.next_turn(text("abc and more"), None))
            self.assertTrue(e.next_turn(text("abc and more"), stamps))
            self.assertEqual((e.slot_busy[0], e.kept_slot(stamps), e.slot_turn), (True, 0, {}))
            self.assertFalse(e.next_turn(text("abc and more"), {}))         # taken

    def test_a_read_gives_way_to_a_shorter_one_only_for_a_slot_it_may_take(self):
        e = self.slots(busy=(False, True, True))
        e.wait_lens = [[10, 0, None, 10, 0, False]]
        with e.slot_cv:
            self.assertEqual(e._shorter_waiting(5000), 10)
            e.leave_slot(0, None, ("abc", True))
            self.assertEqual(e._shorter_waiting(5000), 0)
            self.assertTrue(e.next_turn(types.SimpleNamespace(text="abc and more"), {}))
            self.assertEqual(e._shorter_waiting(5000), 10)

    def test_slow_tools_are_waited_for_one_time_in_four(self):
        e = self.slots()
        with e.slot_cv:
            e.turns_came = {True: deque([False] * 9 + [True] * 7, maxlen=16)}
            waits = []
            for _ in range(8):
                e.leave_slot(0, None, ("abc", True))
                waits.append(0 in e.slot_turn)
                e.slot_turn.clear()
            self.assertEqual(sum(waits), 2)
            e.turns_came[True].append(True)                                 # one more came back in time: half of them
            e.leave_slot(0, None, ("abc", True))
            self.assertIn(0, e.slot_turn)

    def test_a_reply_without_a_call_is_waited_for_once_such_chats_came_back(self):
        e = self.slots()
        with e.slot_cv:
            waits = []
            for came in (None, None, None, True, None, None, False, None, None):    # what became of each wait
                e.leave_slot(0, None, ("abc", False))
                waits.append(0 in e.slot_turn)
                if waits[-1]:
                    e._turn_over(0, bool(came))
            self.assertEqual(waits, [False, False, False, True, True, True, False, True, False])

    def test_others_waiting_end_a_long_stay(self):
        e = self.slots()
        with e.slot_cv:
            for since, line, waits in ((5, None, True), (5, "slot", True), (100, None, True), (100, "slot", False), (100, "room", False)):
                e.slot_turn.clear()
                e.slot_since[0], e.admission = time.monotonic() - since, AdmissionQueue()
                if line == "slot":
                    e.admission.join()
                elif line == "room":
                    e.admission.room_refused(e.admission.arrive(), 0)
                e.leave_slot(0, None, ("abc", True))
                self.assertEqual(0 in e.slot_turn, waits, (since, line))

    def test_nobody_wakes_for_a_wait_that_is_over(self):
        e = self.slots()
        e.slot_owner[1] = "s"                               # the slot of its session is busy: it takes no other
        with e.slot_cv:
            e.leave_slot(0, None, ("abc", True))
            e.slot_turn[0] = ("abc", True, time.monotonic() - 1)
            self.assertIsNone(e.pick_slot([0, 0, 0], 60, session="s", pin_session=True))
            self.assertEqual(e.kept_wait(10.0), 10.0)

    def test_a_slot_taken_by_anybody_waits_no_more(self):
        e = self.slots()
        with e.slot_cv:
            e.leave_slot(0, None, ("abc", True))
            e.claim_slot(0, None)
            self.assertEqual(e.slot_turn, {})
            self.assertGreater(e.slot_since[0], time.monotonic() - 1)
            since = e.slot_since[0]
            e.claim_slot(0, None, goes_on=True)
            self.assertEqual(e.slot_since[0], since)


if __name__ == "__main__":
    unittest.main()
