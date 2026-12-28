"""The line for KV room: a request the engine had no room for asks again when a slot ends, the oldest first."""
import threading
import time
import unittest

from serve.tests import test_parallel


class RoomLine(unittest.TestCase):
    engine = test_parallel.GiveWayCancel.engine

    def run_request(self, e, answers, seconds=5):
        """One request of 3,000 tokens through the engine wrapper; `answers`: what the engine says to each admission. The
        tokens it was weighed by each time it waited for the control lines, and how long it all took."""
        answers, handles, cancel, weighed = iter(answers), iter(range(1, 9)), threading.Event(), []
        e.info.update(continuous=1, left=1)
        e._hold_prompt = lambda ids, emb, expected_gen=None: (next(handles), len(ids), e.gen)

        def send(line, **_kw):
            self.sent.append(line)
            if line.startswith("LEFT "):                    # all but 100 tokens are in RAM
                e._note_left(e.gen, f"LEFT {line.split()[1]} 2900")

        def take_control(cancel, plen, after_epoch=None, asked=None):
            weighed.append(plen - (e.held_tokens.get(asked) or 0 if asked else 0))
            e.ctl.acquire()
            return True
            yield None

        def control(cancel, on_tok, **kw):
            e._ctl_result = next(answers)()
            if e._ctl_result[0] == "cancel":
                cancel.set()
            return iter(())
        e._send, e._take_control, e._control = send, take_control, control
        stop = threading.Timer(seconds, cancel.set)
        stop.start()
        t0 = time.monotonic()
        list(e.generate_batched(list(range(3000)), 4, {}, cancel))
        stop.cancel()
        return weighed, time.monotonic() - t0

    def test_after_no_room_it_is_weighed_by_what_is_left(self):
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

    def test_a_request_that_waits_for_its_sessions_slot_holds_nobody_up(self):
        """It is the oldest and pinned to a slot that is busy. Another one had no room: that one asks when a slot ends."""
        e, over = self.engine([True, False], 1, None), threading.Event()
        del e.pick_slot                                     # the real one
        e.slot_owner = {0: "s"}
        pinned = threading.Thread(target=lambda: list(e.generate_batched(list(range(50)), 4, {}, over, session="s", pin_session=True)))
        pinned.start()
        time.sleep(0.2)
        other = e.admission.arrive()
        with e.slot_cv:
            e.admission.room_refused(other, e.slot_ends)
            e.slot_cv.notify_all()
        time.sleep(0.2)
        with e.slot_cv:
            e.slot_ends += 1
            may_ask = e.admission.room_may_ask(other, e.slot_ends, False)
        over.set()
        with e.slot_cv:
            e.slot_cv.notify_all()
        pinned.join(5)
        self.assertTrue(may_ask)


if __name__ == "__main__":
    unittest.main()
