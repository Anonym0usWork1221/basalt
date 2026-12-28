"""A reply of several passes (its thinking was closed, then the answer is written) keeps its slot between them."""
import json
import threading
import time
import unittest
import urllib.request

from serve.tests import test_parallel


class KeptSlot(test_parallel.ParallelCase):
    """The real engine process, service and HTTP on the fake engine."""

    def stream(self, i, out, **fields):
        """Request `i`, whose prompt is `i` characters longer than request 0's: its reply's text and its longest silence."""
        body = {"model": "basalt", "messages": [{"role": "user", "content": "LONGREPLY " + "x" * i}], "max_tokens": 400,
                "stream": True, **fields}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        text = ""
        with urllib.request.urlopen(req, timeout=60) as r:
            for line in r:
                if line.startswith(b"data: {"):
                    for choice in json.loads(line[6:]).get("choices", []):
                        text += choice.get("delta", {}).get("content") or ""
        out[i] = text

    def runs(self):
        """The engine's batch runs in order: (slot, prompt tokens)."""
        return [(int(f[1]), int(f[2])) for f in map(str.split, self.log.read_text().splitlines()) if f[0] == "BGEN"]

    def test_no_waiting_request_comes_between_the_passes_of_a_reply(self):
        self.start(2, continuous=True)
        texts, n = {}, 6
        threads = [threading.Thread(target=self.stream, args=(i, texts), kwargs={"reasoning_budget_tokens": 20}) for i in range(n)]
        for t in threads:
            t.start()
            time.sleep(0.01)
        for t in threads:
            t.join(60)
        self.assertEqual([texts[i].count("done.") for i in range(n)], [1] * n)
        runs = self.runs()
        self.assertEqual(len(runs), 2 * n)
        grown = set()                       # a second pass reads the first one's prompt, its thinking and what closes that
        for slot in (0, 1):
            sizes = [size for b, size in runs if b == slot]
            grown |= {second - first for first, second in zip(sizes[::2], sizes[1::2])}
        self.assertEqual(len(grown), 1, runs)       # in every slot each prompt is followed by its own second pass
        self.assertGreater(min(grown), 20)
        self.assertEqual((self.engine.slot_busy, self.engine.slot_kept), ([False, False], {}))

    def test_the_slot_waits_only_when_the_pass_ends_as_announced(self):
        self.start(2, continuous=True)
        prompt = list(b"LONGREPLY")                              # the fake engine answers 55 tokens
        for goes_on, most, kept in (("length", 5, True), ("length", 200, False), (None, 5, False), (True, 200, True)):
            with self.subTest(goes_on=goes_on, most=most):
                stamps = {"goes_on": goes_on}
                n = sum(t is not None for t in self.engine.generate(prompt, most, {}, threading.Event(), stamps=stamps))
                self.assertEqual(n, min(most, 55))
                self.assertEqual(sum(self.engine.slot_busy), int(kept))
                self.assertNotIn("goes_on", stamps)              # it was said of that pass alone
                self.engine.drop_kept(stamps)
                self.assertEqual((self.engine.slot_busy, self.engine.slot_kept), ([False, False], {}))

    def test_a_consumer_that_leaves_to_go_on_finds_its_slot(self):
        self.start(2, continuous=True)
        stamps = {}
        gen = self.engine.generate(list(b"LONGREPLY"), 200, {}, threading.Event(), stamps=stamps)
        for t in gen:
            if t is not None:
                break
        stamps["goes_on"] = True
        gen.close()
        with self.engine.slot_cv:
            slot = self.engine.kept_slot(stamps)
        self.assertIsNotNone(slot)
        other = self.engine.generate(list(b"LONGREPLY y"), 200, {}, threading.Event(), stamps={})
        taken = [t for t, _ in zip((t for t in other if t is not None), range(6))]     # past its admission: it decodes in the other slot
        self.assertEqual((len(taken), sum(self.engine.slot_busy)), (6, 2))
        second = self.engine.generate(list(b"LONGREPLY ok"), 200, {}, threading.Event(), stamps=stamps)
        next(t for t in second if t is not None)
        self.assertEqual([b for b, _ in self.runs()], [slot, 1 - slot, slot])
        self.assertEqual(self.engine.slot_kept, {})
        for g in (other, second):
            g.close()


    def test_a_long_read_gives_way_to_a_second_pass(self):
        self.start(2, continuous=True, ready=16384)
        self.engine.KEEP_S = 0.05                                # the slot waits longer than that once its pass is here
        stamps, done = {"goes_on": "length"}, []
        first = self.engine.generate(list(b"LONGREPLY"), 30, {}, threading.Event(), stamps=stamps)
        [t for t, _ in zip((t for t in first if t is not None), range(4))]     # it decodes in its slot
        long_read = threading.Thread(target=lambda: done.append(sum(
            t is not None for t in self.engine.generate(list(b"y" * 6000), 5, {}, threading.Event(), stamps={}))))
        long_read.start()
        deadline = time.monotonic() + 10
        while len(self.runs()) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        sum(1 for _ in first)                                    # its cap comes while the long prompt is read
        waiting = threading.Thread(target=lambda: done.append(sum(
            t is not None for t in self.engine.generate(list(b"z" * 40), 5, {}, threading.Event(), stamps={}))))
        waiting.start()                                          # and a third request waits for a slot
        time.sleep(0.2)
        second = self.engine.generate(list(b"LONGREPLY ok"), 5, {}, threading.Event(), stamps=stamps)
        self.assertEqual(sum(t is not None for t in second), 5)
        long_read.join(30)
        waiting.join(30)
        kinds = [(f[0], int(f[1]), int(f[2])) for f in map(str.split, self.log.read_text().splitlines()) if f[0] in ("BGEN", "YIELD")]
        slot = kinds[0][1]
        self.assertEqual([k[:2] for k in kinds[:4]], [("BGEN", slot), ("BGEN", 1 - slot), ("YIELD", 1 - slot), ("BGEN", slot)], kinds)
        self.assertEqual(kinds[3][2], len(b"LONGREPLY ok"), kinds)       # the second pass, not the request that waits
        self.assertEqual((done, self.engine.slot_busy, self.engine.slot_kept), ([5, 5], [False, False], {}))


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
        e.wait_lens = [[10, 0, None, 10]]
        self.assertEqual(e._shorter_waiting(100), 10)            # a long read gives way: that slot is free for the pass
        self.assertEqual(e._shorter_waiting(100, free=2), 0)
        e.drop_kept(back)
        e.slot_busy = [True, True]
        self.assertEqual(e._shorter_waiting(100), 0)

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
