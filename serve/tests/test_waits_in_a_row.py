"""A request may wait several times before it reads: for the control lines, for a slot, for KV room. It keeps its place and
what passed it, and is weighed by what it has left to read each time."""
import threading
import time
import unittest

from serve.engine.slots import AdmissionQueue
from serve.tests import test_parallel


class WaitsInARow(unittest.TestCase):
    engine = test_parallel.GiveWayCancel.engine

    def run_request(self, e, runs, take=None, seconds=5):
        """One request of 3,000 tokens through the engine wrapper; `runs`: what the engine answers to each admission."""
        runs, handles, cancel = iter(runs), iter(range(1, 9)), threading.Event()
        e.info.update(continuous=1, left=1)
        e._hold_prompt = lambda ids, emb, expected_gen=None: (next(handles), len(ids), e.gen)

        def send(line, **_kw):
            self.sent.append(line)
            if line.startswith("LEFT "):                    # all but 100 tokens are in RAM
                e._note_left(e.gen, f"LEFT {line.split()[1]} 2900")

        def take_control(cancel, plen, after_epoch=None, asked=None):
            weighed.append(plen - (e.held_tokens.get(asked) or 0 if asked else 0))
            if take is not None:
                take()
            e.ctl.acquire()
            return True
            yield None

        def control(cancel, on_tok, **kw):
            e._ctl_result = next(runs)()
            if e._ctl_result[0] == "cancel":
                cancel.set()
            return iter(())
        weighed = []
        e._send, e._take_control, e._control = send, take_control, control
        stop = threading.Timer(seconds, cancel.set)
        stop.start()
        t0 = time.monotonic()
        list(e.generate_batched(list(range(3000)), 4, {}, cancel))
        stop.cancel()
        return weighed, time.monotonic() - t0

    def test_a_prompt_that_found_no_slot_keeps_its_place_and_what_passed_it(self):
        e, seen = self.engine([True, True], 1, None), []
        del e.pick_slot                                     # the real one: both slots are taken

        def take():
            seen.append((e._tl.place, e._tl.passed))
            e._tl.passed += 2048                            # somebody passed it in this wait

        def slot_ends():
            with e.slot_cv:
                e.slot_busy[0] = False
                e.slot_cv.notify_all()
        threading.Timer(0.1, slot_ends).start()
        self.run_request(e, [lambda: ("cancel", False)], take)
        (place, first), (again, second) = seen
        self.assertEqual((first, second), (0, 2048))
        self.assertEqual(place, again)
        self.assertEqual((e._tl.place, e._tl.passed), (None, 0), "nothing is left for this thread's next request")

    def test_the_lines_are_in_the_order_the_requests_came(self):
        e = self.engine([False, False], 1, None)
        del e._take_control                                 # the real one
        e.wait_lens = []
        e.ctl.acquire()
        threads, over = [], threading.Event()

        def wait(place):
            e._tl.place = place
            for _ in e._take_control(over, 1000 * place):
                pass
        for place in (2, 5, 3, 1):
            threads.append(threading.Thread(target=wait, args=(place,), daemon=True))
            threads[-1].start()
            end = time.monotonic() + 5
            while len(e.wait_lens) < len(threads) and time.monotonic() < end:
                time.sleep(0.005)
        self.assertEqual([x[0] for x in e.wait_lens], [1000, 2000, 3000, 5000])
        over.set()
        for t in threads:
            t.join(5)
        q = AdmissionQueue()
        late, early = q.join(None, None, 7), q.join(None, None, 4)
        self.assertEqual((q.may_go(late), q.may_go(early)), (False, True))

    def test_after_no_kv_room_it_is_weighed_by_what_is_left(self):
        """Its prompt is held again under a new handle: the engine is asked about that one too."""
        e = self.engine([True, False], 1, None)

        def no_room():
            threading.Timer(0.1, lambda: setattr(e, "slot_ends", e.slot_ends + 1)).start()     # the other slot ends later
            return ("wait",)
        weighed, _ = self.run_request(e, [no_room, lambda: ("cancel", False)])
        self.assertEqual(weighed, [100, 100])

    def test_a_slot_that_ended_before_the_refusal_was_read_counts(self):
        """The slot whose end makes the room ends between the engine's refusal and the server's look at it. The other slot goes
        on for long: nobody may wait for that one."""
        e = self.engine([True, False], 1, None)

        def no_room():
            e.slot_ends += 1
            return ("wait",)
        _, took = self.run_request(e, [no_room, lambda: ("cancel", False)])
        self.assertLess(took, 3)


if __name__ == "__main__":
    unittest.main()
