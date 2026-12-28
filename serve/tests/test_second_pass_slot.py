"""A reply of several passes (its thinking was closed, then the answer is written) keeps its slot between them."""
import json
import threading
import time
import unittest
import urllib.request
from unittest import mock

from serve.tests import test_parallel
from serve.tests._fake_batch import FAKE_BATCH

# the fake engine, but a prompt with THINKS gets a reply that closes its own thinking
REPLY = 'R = list(b"ok, " + b"la " * 15 + b"done." if long_one else b"ok, done.") + [257]'
THINKS = FAKE_BATCH.replace(REPLY, REPLY.replace('b"ok, " + b"la " * 15', 'b"hmm " * 8 + b"</think>\\n\\nok, done." '
                                                 'if b"THINKS" in bytes(i for i in ids if i < 256) else b"ok, " + b"la " * 15', 1))


class KeptSlot(test_parallel.ParallelCase):
    """The real engine process, service and HTTP on the fake engine."""

    def stream(self, i, out, text="LONGREPLY ", headers=None, **fields):
        """Request `i`, whose prompt is `i` characters longer than request 0's: its reply's text."""
        body = {"model": "basalt", "messages": [{"role": "user", "content": text + "x" * i}], "max_tokens": 400,
                "stream": True, **fields}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        text = ""
        with urllib.request.urlopen(req, timeout=60) as r:
            for line in r:
                if line.startswith(b"data: {"):
                    for choice in json.loads(line[6:]).get("choices", []):
                        text += choice.get("delta", {}).get("content") or ""
        out[i] = text

    def together(self, n, seconds=20, wait=0.01, meanwhile=None, texts=("LONGREPLY ",), each=lambda i: {}):
        """`n` requests at once: the replies of those that end in time, by their number."""
        out = {}
        for i in range(n):
            threading.Thread(target=self.stream, args=(i, out, texts[i % len(texts)]), kwargs=each(i), daemon=True).start()
            time.sleep(wait)
        if meanwhile is not None:
            meanwhile()
        end = time.monotonic() + seconds
        while len(out) < n and time.monotonic() < end:
            time.sleep(0.02)
        return out

    def assert_passes_in_pairs(self, n):
        """In every slot each prompt is followed by its own second pass, and no slot is left behind."""
        runs = self.runs()
        self.assertEqual(len(runs), 2 * n, runs)
        grown = set()                       # a second pass reads the first one's prompt, its thinking and what closes that
        for slot in {b for b, _ in runs}:
            sizes = [size for b, size in runs if b == slot]
            grown |= {second - first for first, second in zip(sizes[::2], sizes[1::2])}
        self.assertEqual(len(grown), 1, runs)
        self.assertGreater(min(grown), 20)
        self.assert_all_free()

    def assert_all_free(self):
        end = time.monotonic() + 5
        while (any(self.engine.slot_busy) or self.engine.prompt_permits) and time.monotonic() < end:
            time.sleep(0.01)
        e = self.engine
        self.assertEqual((any(e.slot_busy), e.slot_kept, e.prompt_permits), (False, {}, {}))

    def limit(self, seconds=15):
        """A request's cancel event that sets itself: a pass that would wait for ever fails its test and does not hang it."""
        cancel = threading.Event()
        timer = threading.Timer(seconds, cancel.set)
        timer.daemon = True
        timer.start()
        self.addCleanup(timer.cancel)
        return cancel

    def runs(self):
        """The engine's batch runs in order: (slot, prompt tokens)."""
        return [(int(f[1]), int(f[2])) for f in map(str.split, self.log.read_text().splitlines()) if f[0] == "BGEN"]

    def test_no_waiting_request_comes_between_the_passes_of_a_reply(self):
        for name, fields in (("the thinking's cap", {"reasoning_budget_tokens": 20}), ("the turn ended inside the thinking", {})):
            with self.subTest(name):
                self.start(2, continuous=True)
                out = self.together(6, each=lambda i, f=fields: f)
                self.assertEqual([out[i].count("done.") for i in range(6)], [1] * 6)
                self.assert_passes_in_pairs(6)
                self.tearDown()
                self.httpd = self.engine = self.tmp = None

    def test_a_thinking_ended_by_a_soft_stop_keeps_its_slot(self):
        def answer_now():                                        # the first reply thinks for a second
            req = urllib.request.Request(self.base + "/v1/answer_now", data=b'{"request_id": "req-a"}', headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()

        for name, text, fields, meanwhile in (
                ("answer now", "LONGREPLY ", {"headers": {"x-client-request-id": "req-a"}}, answer_now),
                ("its own temperature", "LONGREPLY THINKS ", {"temperature": 1.0, "thinking_temperature": 0.6}, None)):
            with self.subTest(name):
                with mock.patch.object(test_parallel, "FAKE_BATCH", THINKS):
                    self.start(2, continuous=True, multi=1)
                rest = {"reasoning_effort": "none"}              # the others: one pass each, one runs beside, three wait
                out = self.together(5, wait=0.05, meanwhile=meanwhile, texts=(text, *["LONGREPLY "] * 4), each=lambda i, f=fields: rest if i else f)
                self.assertEqual(len(out), 5)
                runs = self.runs()
                slot, size = runs[0]
                self.assertEqual(len(runs), 6, runs)
                second = [s for b, s in runs if b == slot][1]
                self.assertGreater(second, size, runs)           # the first reply's own second pass: the prompts that wait are shorter
                self.assert_all_free()
                self.tearDown()
                self.httpd = self.engine = self.tmp = None

    def test_replies_of_two_passes_past_the_prompt_permits_all_end(self):
        """A second pass waits for no permit: the requests ahead of it in that line may be waiting for its slot."""
        self.start(2, continuous=True)
        taken = [object() for _ in range(64 + 4 * 2 - 3)]        # three are left for seven requests
        self.engine.prompt_permits = dict.fromkeys(taken, self.engine.gen)
        out = self.together(7, each=lambda i: {"reasoning_budget_tokens": 20})
        self.assertEqual(sorted(out), list(range(7)), self.runs())
        for permit in taken:
            self.engine._release_prompt(permit)
        self.assert_passes_in_pairs(7)

    def test_a_second_pass_waits_for_no_other_prompt_that_begins_like_its_own(self):
        """Three equal long prompts. The first reply's second pass has lost its slot and waits for one: its read may not hold
        back the passes whose slots it waits for."""
        self.start(2, continuous=True, prefix=True, left=True, multi=1, ready=16384)
        real = self.engine.leave_slot
        lost = []

        def leave_slot(slot, stamps=None, turn=None):
            if stamps is not None and not lost:
                lost.append(slot)
                stamps = None
            real(slot, stamps)
        self.engine.leave_slot = leave_slot
        out = [{}, {}, {}]
        for o in out:
            threading.Thread(target=self.stream, args=(0, o, "LONGREPLY " + "p" * 2500),
                             kwargs={"reasoning_budget_tokens": 20, "temperature": 0, "max_tokens": 1200}, daemon=True).start()
            time.sleep(0.15)
        end = time.monotonic() + 15
        while not all(out) and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(([len(o) for o in out], len(lost)), ([1, 1, 1], 1), self.runs())
        self.assert_all_free()

    def test_a_reply_that_ends_after_all_frees_its_slot_at_once(self):
        self.start(2, continuous=True)
        self.engine.KEEP_S = 30.0
        t0 = time.monotonic()                                    # no room for an answer behind the thinking: the reply is over
        out = self.together(6, each=lambda i: {"reasoning_budget_tokens": 20, "max_tokens": 30})
        self.assertEqual((sorted(out), len(self.runs())), (list(range(6)), 6))
        self.assertLess(time.monotonic() - t0, 15)
        self.assert_all_free()

    def test_a_waiting_request_gets_the_slot_of_a_reply_that_did_not_come_back(self):
        self.start(2, continuous=True)
        self.engine.KEEP_S = 0.3
        for text in (b"LONGREPLY a", b"LONGREPLY b"):
            sum(1 for _ in self.engine.generate(list(text), 5, {}, self.limit(), stamps={"goes_on": "length"}))
        self.assertEqual(sum(self.engine.slot_busy), 2)
        t0 = time.monotonic()
        self.assertEqual(sum(t is not None for t in self.engine.generate(list(b"hello"), 5, {}, self.limit(), stamps={})), 5)
        self.assertLess(time.monotonic() - t0, 3)                # not the ten seconds a waiting request sleeps

    def test_the_slot_waits_only_when_the_pass_ends_as_announced(self):
        prompt = list(b"LONGREPLY")                              # the fake engine answers 55 tokens
        for engine in ({"continuous": True}, {"slot0_solo": True, "solo_any": True, "slot_cache": True}):     # a lone request is a solo run there
            self.start(2, **engine)
            for goes_on, most, kept in (("length", 5, True), ("length", 200, False), (None, 5, False), (True, 200, True)):
                with self.subTest(goes_on=goes_on, most=most, engine=next(iter(engine))):
                    stamps = {"goes_on": goes_on}
                    n = sum(t is not None for t in self.engine.generate(prompt, most, {}, self.limit(), stamps=stamps))
                    self.assertEqual(n, min(most, 55))
                    self.assertEqual((sum(self.engine.slot_busy), len(self.engine.prompt_permits)), (int(kept), int(kept)))
                    self.engine.drop_kept(stamps)
                    self.assert_all_free()
            self.tearDown()
            self.httpd = self.engine = self.tmp = None

    def test_a_solo_run_that_is_left_to_go_on_keeps_its_slot(self):
        self.start(2, slot0_solo=True, solo_any=True, slot_cache=True)
        for goes_on in (True, "length"):
            stamps = {}
            gen = self.engine.generate(list(b"LONGREPLY"), 200, {}, self.limit(), stamps=stamps)
            [t for t, _ in zip((t for t in gen if t is not None), range(6))]
            stamps["goes_on"] = goes_on
            gen.close()                                          # "length": it did not end on its cap, the client is gone
            self.assertEqual((sum(self.engine.slot_busy), len(self.engine.prompt_permits)), (int(goes_on is True),) * 2)
            self.engine.drop_kept(stamps)
            self.assert_all_free()

    def test_a_consumer_that_leaves_to_go_on_finds_its_slot(self):
        self.start(2, continuous=True)
        stamps = {}
        gen = self.engine.generate(list(b"LONGREPLY"), 200, {}, self.limit(), stamps=stamps)
        [t for t, _ in zip((t for t in gen if t is not None), range(6))]       # past its admission: it decodes in its slot
        stamps["goes_on"] = True
        gen.close()
        with self.engine.slot_cv:
            slot = self.engine.kept_slot(stamps)
        self.assertIsNotNone(slot)
        other = self.engine.generate(list(b"LONGREPLY y"), 200, {}, self.limit(), stamps={})
        taken = [t for t, _ in zip((t for t in other if t is not None), range(6))]     # past its admission: it decodes in the other slot
        self.assertEqual((len(taken), sum(self.engine.slot_busy)), (6, 2))
        second = self.engine.generate(list(b"LONGREPLY ok"), 200, {}, self.limit(), stamps=stamps)
        next(t for t in second if t is not None)
        self.assertEqual([b for b, _ in self.runs()], [slot, 1 - slot, slot])
        self.assertEqual(self.engine.slot_kept, {})
        for g in (other, second):
            g.close()


    def test_a_second_pass_keeps_its_slot_while_other_prompts_are_handed_over(self):
        old = "    if len(pids) > 3000: time.sleep(0.6)\n"
        head = "def hold(pids):         # the input thread answers a prompt as soon as it is in, as the engine does\n    global hseq\n"
        self.assertIn(head, FAKE_BATCH)
        with mock.patch.object(test_parallel, "FAKE_BATCH", FAKE_BATCH.replace(head, head + old)):
            self.start(2, continuous=True, ready=16384)
        self.engine.KEEP_S = 0.2
        stamps, ran = {"goes_on": "length"}, []

        def ask(prompt, most=5, stamps=None):
            return sum(t is not None for t in self.engine.generate(prompt, most, {}, self.limit(), stamps={} if stamps is None else stamps))
        first = self.engine.generate(list(b"LONGREPLY"), 20, {}, self.limit(), stamps=stamps)
        next(t for t in first if t is not None)                  # it decodes in its slot
        self.engine.slot_busy[1 - self.runs()[0][0]] = True      # no other slot is free in this test
        others = [threading.Thread(target=lambda p=p: ran.append(ask(p)), daemon=True) for p in (list(b"w" * 40), list(b"y" * 4000))]
        for t in others:                                         # one waits for a slot, a long prompt is being handed over
            t.start()
            time.sleep(0.1)
        sum(1 for _ in first)
        self.assertEqual(ask(list(b"LONGREPLY ok, "), stamps=stamps), 5)
        self.assertEqual([size for _, size in self.runs()][:2], [len("LONGREPLY"), len("LONGREPLY ok, ")])
        self.engine.drop_kept(stamps)
        for t in others:
            t.join(20)
        self.assertEqual(ran, [5, 5])

    def test_a_long_read_gives_way_to_a_second_pass(self):
        self.start(2, continuous=True, ready=16384)
        stamps, done = {"goes_on": "length"}, []
        head = list(b"LONGREPLY" + b"h" * 3000)                  # a long chat: the slot holds all but the end of its next prompt
        first = self.engine.generate(head, 30, {}, self.limit(), stamps=stamps)
        [t for t, _ in zip((t for t in first if t is not None), range(4))]     # it decodes in its slot
        long_read = threading.Thread(target=lambda: done.append(sum(
            t is not None for t in self.engine.generate(list(b"y" * 6000), 5, {}, self.limit(), stamps={}))))
        long_read.start()
        deadline = time.monotonic() + 10
        while len(self.runs()) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        sum(1 for _ in first)                                    # its cap comes while the long prompt is read
        waiting = threading.Thread(target=lambda: done.append(sum(
            t is not None for t in self.engine.generate(list(b"z" * 40), 5, {}, self.limit(), stamps={}))))
        waiting.start()                                          # and a third request waits for a slot
        second = self.engine.generate(head + list(b"ok, la "), 5, {}, self.limit(), stamps=stamps)
        self.assertEqual(sum(t is not None for t in second), 5)
        long_read.join(30)
        waiting.join(30)
        kinds = [(f[0], int(f[1]), int(f[2])) for f in map(str.split, self.log.read_text().splitlines()) if f[0] in ("BGEN", "YIELD")]
        slot = kinds[0][1]
        self.assertEqual([k[:2] for k in kinds[:4]], [("BGEN", slot), ("BGEN", 1 - slot), ("YIELD", 1 - slot), ("BGEN", slot)], kinds)
        self.assertEqual(kinds[3][2], len(head) + 7, kinds)      # the second pass, not the request that waits
        self.engine.drop_kept(stamps)
        self.assertEqual(done, [5, 5])
        self.assert_all_free()


class KeptSlotBook(unittest.TestCase):
    def engine(self, n):
        e = test_parallel.PickSlot().engine(n)
        e.slot_cv, e.slot_kept = threading.Condition(), {}
        return e

    def test_a_slot_nobody_comes_back_to_is_free_after_a_while(self):
        e = self.engine(2)
        e.slot_busy = [True, True]
        gone, other = {}, {}
        with e.slot_cv:
            e.leave_slot(0, gone)
            self.assertEqual((e.slot_busy, e.kept_slot(other)), ([True, True], None))
            self.assertLessEqual(e.kept_wait(10.0), e.KEEP_S)    # a waiting request looks again when the time is over
            e.slot_kept[0] = (gone, time.monotonic() - 1)
            self.assertIsNone(e.kept_slot(other))
            self.assertEqual((e.slot_busy, e.slot_kept, e.kept_wait(10.0)), ([False, True], {}, 10.0))

    def test_a_slot_waits_for_a_pass_that_is_here_as_long_as_it_takes(self):
        e = self.engine(2)
        e.slot_busy = [True, True]
        back, other = {}, {}
        with e.slot_cv:
            e.leave_slot(0, back)
            e.slot_kept[0] = (back, time.monotonic() - 1)        # late, but nobody wanted the slot
            self.assertEqual(e.kept_slot(back), 0)
            self.assertEqual((e.kept_slot(other), e.kept_wait(10.0), e.kept_slot(back)), (None, 10.0, 0))
        e.wait_lens = [[10, 0, None, 10, 0, True]]
        self.assertEqual(e._shorter_waiting(100), 10)            # a long read gives way: that slot is free for the pass
        self.assertEqual(e._shorter_waiting(100, free=2), 0)
        self.assertEqual(e._shorter_waiting(100, 0), 10)         # however many have passed it already
        e.wait_lens[0][5] = False
        self.assertEqual(e._shorter_waiting(100, 0), 0)
        e.drop_kept(back)
        e.slot_busy = [True, True]
        self.assertEqual(e._shorter_waiting(100), 0)

    def test_a_pass_that_is_alone_runs_solo_on_its_kept_slot(self):
        """An engine with a solo path: with nobody to keep the slot from, the pass is a solo run on that slot's state."""
        case = test_parallel.GiveWayCancel()
        e = case.engine([False, True], None, None)
        del e.pick_slot
        e.info = {"slot0_solo": 1, "solo_any_slot": 1}
        e.wait_lens, e.slot_held = [], [0, 20]
        e._meet = lambda handle, born: ([0, 20], set())
        stamps = {}
        e.slot_kept = {1: (stamps, time.monotonic() + 1)}
        list(e._generate_batched(list(range(24)), {"handle": 1, "gen": 1}, 24, 4, {}, threading.Event(), None, None, None, stamps=stamps))
        self.assertEqual([x.split()[:2] for x in case.sent if x.startswith(("SGEN", "BGEN"))], [["SGEN", "1"]])
        self.assertEqual((e.slot_busy, e.slot_kept), ([False, False], {}))

    def test_a_reply_that_is_over_leaves_no_slot_behind(self):
        e = self.engine(2)
        e.slot_busy = [True, True]
        stamps = {}
        with e.slot_cv:
            e.leave_slot(0, stamps)
        e.drop_kept(stamps)
        self.assertEqual((e.slot_busy, e.slot_kept), ([False, True], {}))
        with e.slot_cv:
            e.leave_slot(1, stamps)                              # its BDONE came after the reply had ended
        self.assertEqual((e.slot_busy, e.slot_kept), ([False, False], {}))


if __name__ == "__main__":
    unittest.main()
