"""Bad-input and edge-case tests for the engine executables (Phase 5).

Every case runs mm_serial or mm_engine on a bad file or bad argument and checks
the exit code (1 bad arguments, 2 bad input data) and that the error message
says what is wrong. Run from the repository root after building:
    python -m unittest tests.test_cli -v
On Linux set MM_MPIEXEC="mpirun --oversubscribe" first.
"""
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
SERIAL = str(ROOT / "build" / f"mm_serial{EXE}")
ENGINE = str(ROOT / "build" / f"mm_engine{EXE}")
MPIEXEC = shlex.split(os.environ.get("MM_MPIEXEC", "mpiexec"), posix=os.name != "nt")
SAMPLE = str(ROOT / "data" / "sample" / "ratings.csv")


def run(*cmd):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=120)


class CliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="mm_cli_test_"))
        cls.model = cls.tmp / "model"
        r = run(SERIAL, "train", "--data", SAMPLE, "--iters", "3", "--quiet", "--out", cls.model)
        assert r.returncode == 0, r.stderr

    def write(self, name, text):
        p = self.tmp / name
        p.write_text(text)
        return p

    def assertFails(self, r, code, words):
        self.assertEqual(r.returncode, code, r.stdout + r.stderr)
        self.assertIn(words, r.stderr)

    # --- bad data files -----------------------------------------------------

    def test_missing_file(self):
        self.assertFails(run(SERIAL, "train", "--data", self.tmp / "nope.csv"), 2, "cannot open ratings file")

    def test_empty_file(self):
        self.assertFails(run(SERIAL, "train", "--data", self.write("empty.csv", "")), 2, "no ratings found")

    def test_header_only(self):
        p = self.write("header.csv", "userId,movieId,rating,timestamp\n")
        self.assertFails(run(SERIAL, "train", "--data", p), 2, "no ratings found")

    def test_rating_out_of_range_names_the_line(self):
        p = self.write("range.csv", "1,10,4.0,0\n2,10,9.5,0\n")
        self.assertFails(run(SERIAL, "train", "--data", p), 2, "range.csv:2: rating outside 0.5-5")

    def test_text_where_a_number_belongs(self):
        p = self.write("text.csv", "1,10,4.0,0\n2,ten,3.0,0\n")
        self.assertFails(run(SERIAL, "train", "--data", p), 2, "text.csv:2: could not read")

    def test_too_few_fields(self):
        p = self.write("short.dat", "1::10::4::0\n2::11\n")
        self.assertFails(run(SERIAL, "train", "--data", p), 2, "expected at least 3 fields")

    def test_unknown_separator(self):
        p = self.write("semi.txt", "1;10;4;0\n")
        self.assertFails(run(SERIAL, "train", "--data", p), 2, "unknown format")

    def test_windows_line_endings_are_fine(self):
        p = self.write("crlf.dat", "".join(f"{u}::{m}::{(u + m) % 5 + 1}::0\r\n" for u in range(1, 30)
                                           for m in range(1, 30) if (u * m) % 3))
        r = run(SERIAL, "train", "--data", p, "--iters", "2", "--quiet", "--out", self.tmp / "crlf_model")
        self.assertEqual(r.returncode, 0, r.stderr)

    # --- bad arguments ------------------------------------------------------

    def test_bad_numbers_and_ranges(self):
        for args, words in ((["--k", "abc"], "--k must be an integer"), (["--k", "0"], "--k must be between"),
                            (["--lambda", "-1"], "--lambda must be positive"),
                            (["--iters", "0"], "--iters must be between"), (["--test", "0.95"], "--test must be")):
            with self.subTest(args=args):
                self.assertFails(run(SERIAL, "train", "--data", SAMPLE, *args), 1, words)

    def test_unknown_command_and_missing_data(self):
        self.assertFails(run(SERIAL, "fly"), 1, "unknown command")
        self.assertFails(run(SERIAL, "train"), 1, "--data is required")

    def test_engine_bad_options_under_mpi(self):
        self.assertFails(run(*MPIEXEC, "-n", "2", ENGINE, "train", "--data", SAMPLE, "--partition", "random"), 1,
                         "--partition must be")
        self.assertFails(run(*MPIEXEC, "-n", "2", ENGINE, "train", "--data", SAMPLE, "--threads", "0"), 1,
                         "--threads must be between")

    def test_engine_missing_file_stops_every_process(self):
        r = run(*MPIEXEC, "-n", "2", ENGINE, "train", "--data", self.tmp / "nope.csv")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("cannot open ratings file", r.stderr)

    # --- queries ------------------------------------------------------------

    def test_unknown_user_needs_fold_in(self):
        self.assertFails(run(ENGINE, "recommend", "--model", self.model, "--user", "999999"), 2,
                         "is not in this model")

    def test_fold_in_errors(self):
        self.assertFails(run(ENGINE, "recommend", "--model", self.model, "--fold-in", "1:9"), 1,
                         "stars must be between")
        self.assertFails(run(ENGINE, "recommend", "--model", self.model, "--fold-in", "abc"), 1,
                         "MOVIE_ID:STARS")
        self.assertFails(run(ENGINE, "recommend", "--model", self.model, "--fold-in", "999999:4"), 2,
                         "none of the fold-in movies")
        self.assertFails(run(ENGINE, "recommend", "--model", self.model, "--fold-in-file", self.tmp / "none.txt"), 2,
                         "cannot open fold-in file")

    def test_fold_in_file_with_many_ratings(self):
        # Longer than a Windows command line allows (32,767 characters).
        lines = "\n".join(f"{m}:{(m % 5) + 1}" for _ in range(10) for m in range(1, 601))
        p = self.write("many.txt", lines)
        self.assertGreater(len(lines), 32767)
        r = run(ENGINE, "recommend", "--model", self.model, "--fold-in-file", p, "--top", "5")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(json.loads(r.stdout)["items"]), 5)

    def test_damaged_model(self):
        bad = self.tmp / "bad_model"
        bad.mkdir()
        for f in ("P.bin", "Q.bin", "users.txt", "items.txt"):
            (bad / f).write_bytes((self.model / f).read_bytes())
        (bad / "Q.bin").write_bytes(b"MMF1" + b"\x00" * 7)
        self.assertFails(run(ENGINE, "recommend", "--model", bad, "--user", "7"), 2, "Q.bin")
        self.assertFails(run(ENGINE, "recommend", "--model", self.tmp / "no_model", "--user", "7"), 2, "cannot open")

    def test_top_limits(self):
        self.assertFails(run(ENGINE, "recommend", "--model", self.model, "--user", "7", "--top", "0"), 1,
                         "--top must be between")
        r = run(ENGINE, "recommend", "--model", self.model, "--user", "7", "--top", "1000")
        self.assertEqual(r.returncode, 0)
        self.assertLessEqual(len(json.loads(r.stdout)["items"]), 1000)


if __name__ == "__main__":
    unittest.main()
