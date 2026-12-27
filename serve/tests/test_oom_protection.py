"""The engine of a server that was started protected from the out-of-memory killer is protected too."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from serve.engine.process import share_oom_protection


class SharedProtection(unittest.TestCase):
    def after(self, server, engine="1000"):
        with tempfile.TemporaryDirectory() as d:
            for name, value in (("self", server), ("77", engine)):
                Path(d, name).mkdir()
                Path(d, name, "oom_score_adj").write_text(value)
            return share_oom_protection(77, d), Path(d, "77", "oom_score_adj").read_text()

    def test_a_protected_servers_engine_gets_its_value(self):
        self.assertEqual(self.after("-300\n"), (True, "-300"))

    def test_any_other_servers_engine_stays_the_first_victim(self):
        self.assertEqual(self.after("0\n"), (False, "1000"))
        self.assertEqual(self.after("200\n"), (False, "1000"))

    def test_a_system_without_the_file_is_left_alone(self):
        self.assertFalse(share_oom_protection(77, "/nowhere"))
