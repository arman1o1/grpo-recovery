"""CLI and database guards that the process-crash benchmark does not cover."""
from contextlib import closing, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import train


class RunGuards(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "run.db"

    def invoke(self, *args):
        with patch("sys.argv", ["train.py", "--db", str(self.db), *args]):
            with redirect_stdout(io.StringIO()):
                train.main()

    def expect_error(self, code, message, *args):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            self.invoke(*args)
        self.assertEqual(error.exception.code, code)
        self.assertIn(message, stderr.getvalue())

    def test_invalid_target_creates_no_database(self):
        for target in ["0:slots:5", "0:slot:8", "3:before-commit"]:
            with self.subTest(target=target):
                self.expect_error(2, "--crash", "--crash", target)
                self.assertFalse(self.db.exists())

    def test_lock_contention_creates_no_database(self):
        with closing(sqlite3.connect(str(self.db) + ".lock")) as lock:
            lock.execute("BEGIN IMMEDIATE")
            self.expect_error(1, "holds the run lock")
        self.assertFalse(self.db.exists())

    def test_committed_state_survives_rejected_and_noop_restarts(self):
        self.invoke("--steps", "1")
        before = self.db.read_bytes()
        self.expect_error(2, "already committed", "--crash", "0:before-commit")
        self.expect_error(2, "configuration changed", "--seed", "99")
        self.invoke("--steps", "1")
        self.assertEqual(self.db.read_bytes(), before)

    def test_reusing_a_durable_slot_as_crash_target_is_rejected(self):
        with patch.object(train.os, "_exit", side_effect=SystemExit(86)):
            with self.assertRaises(SystemExit) as fault:
                self.invoke("--crash", "0:slot:3")
        self.assertEqual(fault.exception.code, 86)
        before = self.db.read_bytes()
        self.expect_error(2, "already durable", "--crash", "0:slot:2")
        self.assertEqual(self.db.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
