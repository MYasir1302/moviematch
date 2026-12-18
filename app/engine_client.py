"""Talks to the C++ engine: recommendation queries and background training runs.

The web app does no numeric work itself. It writes ratings to files, runs
mm_engine (with mpiexec for training) as a separate process and reads its JSON
output and log.json.
"""
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import db

# Hide the console window that Windows would open for every engine call.
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_ITER_LINE = re.compile(r"iter\s+(\d+)\s+train RMSE ([\d.]+)\s+test RMSE ([\d.]+)")


class EngineError(RuntimeError):
    """The engine could not answer; the message is safe to show to the user."""


class EngineClient:
    def __init__(self, config):
        self.engine = Path(config["ENGINE"])
        self.mpiexec = list(config["MPIEXEC"])
        self.models_dir = Path(config["MODELS_DIR"])
        self.work_dir = Path(config["WORK_DIR"])
        self.threads = int(config["QUERY_THREADS"])
        self.timeout = int(config["ENGINE_TIMEOUT_S"])
        self.work_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- queries

    def _query(self, command, run, user_id, ratings, extra):
        if not self.engine.exists():
            raise EngineError(f"engine not found at {self.engine}; run build_parallel.bat first")
        # The user's current ratings go in a file: a long list would not fit on a Windows command line.
        fd, path = tempfile.mkstemp(prefix="foldin_", suffix=".txt", dir=self.work_dir)
        try:
            with os.fdopen(fd, "w") as f:
                f.write("\n".join(f"{r['movie_id']}:{r['stars']:g}" for r in ratings))
            cmd = [str(self.engine), command, "--model", run["model_dir"], "--user", str(user_id),
                   "--fold-in-file", path, "--threads", str(self.threads), "--lambda", str(run["lambda"]), *extra]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout,
                                   creationflags=_NO_WINDOW)
            except subprocess.TimeoutExpired:
                raise EngineError("the engine took too long to answer")
            if r.returncode != 0:
                raise EngineError((r.stderr or r.stdout).strip().splitlines()[0] if (r.stderr or r.stdout) else
                                  f"engine exited with code {r.returncode}")
            return json.loads(r.stdout)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def recommend(self, run, user_id, ratings, top=10):
        """Top-N movies for the user's current ratings (fold-in with the run's Q)."""
        return self._query("recommend", run, user_id, ratings, ["--top", str(top)])["items"]

    def similar(self, run, user_id, ratings, top=5, neighbours=20):
        """Movies rated 4+ by the users closest to this user in factor space."""
        return self._query("similar", run, user_id, ratings,
                           ["--data", run["data_path"], "--top", str(top), "--neighbours", str(neighbours)])["items"]


def export_ratings(con, path: Path) -> int:
    """Write every rating as 'user,movie,stars' lines for the engine; returns the count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", newline="\n") as f:
        f.write("userId,movieId,rating\n")
        for row in con.execute("SELECT user_id, movie_id, stars FROM ratings ORDER BY user_id"):
            f.write(f"{row[0]},{row[1]},{row[2]:g}\n")
            n += 1
    return n


class TrainingManager:
    """Runs one training job at a time in a background thread and keeps its live status."""

    def __init__(self, config, client: EngineClient):
        self.config = config
        self.client = client
        self.lock = threading.Lock()
        self.status = {"state": "idle"}

    def snapshot(self):
        with self.lock:
            s = dict(self.status)
            s["iterations"] = list(self.status.get("iterations", []))
            if s.get("started"):
                s["elapsed_s"] = round((s.get("ended") or time.time()) - s["started"], 1)
            return s

    def busy(self):
        with self.lock:
            return self.status.get("state") in ("exporting", "training")

    def start(self, processes, threads, k, iters, lam):
        """Start a run; raises EngineError if one is already running or settings are invalid."""
        if processes not in (1, 2, 4, 6, 8, 10) or threads not in (1, 2, 4):
            raise EngineError("choose 1, 2, 4, 6, 8 or 10 processes and 1, 2 or 4 threads")
        if not (2 <= k <= 100 and 1 <= iters <= 50 and 0 < lam <= 10):
            raise EngineError("k must be 2-100, iterations 1-50 and lambda between 0 and 10")
        if not self.client.engine.exists():
            raise EngineError(f"engine not found at {self.client.engine}; run build_parallel.bat first")
        with self.lock:
            if self.status.get("state") in ("exporting", "training"):
                raise EngineError("a training run is already in progress")
            con = db.connect(self.config["DB_PATH"])
            cur = con.execute(
                "INSERT INTO training_runs(processes, threads, k, iters, lambda, status, started_at) "
                "VALUES(?, ?, ?, ?, ?, 'running', ?)", (processes, threads, k, iters, lam, db.now()))
            run_id = cur.lastrowid
            con.commit()
            con.close()
            self.status = {"state": "exporting", "run_id": run_id, "processes": processes, "threads": threads,
                           "k": k, "iters": iters, "iterations": [], "started": time.time(), "message": ""}
        threading.Thread(target=self._run, args=(run_id, processes, threads, k, iters, lam), daemon=True).start()
        return run_id

    def _set(self, **kw):
        with self.lock:
            self.status.update(kw)

    def _run(self, run_id, processes, threads, k, iters, lam):
        con = db.connect(self.config["DB_PATH"])
        run_dir = Path(self.config["MODELS_DIR"]) / f"run_{run_id:03d}"
        data_path = run_dir / "ratings.csv"
        try:
            n = export_ratings(con, data_path)
            con.execute("UPDATE training_runs SET ratings = ?, model_dir = ?, data_path = ? WHERE id = ?",
                        (n, str(run_dir), str(data_path), run_id))
            con.commit()
            self._set(state="training", ratings=n)

            cmd = [*self.client.mpiexec, "-n", str(processes), str(self.client.engine), "train",
                   "--data", str(data_path), "--threads", str(threads), "--k", str(k), "--iters", str(iters),
                   "--lambda", str(lam), "--out", str(run_dir)]
            tail = []
            # "with" closes the pipe when the engine exits.
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  creationflags=_NO_WINDOW) as proc:
                for line in proc.stdout:
                    tail = (tail + [line.rstrip()])[-15:]
                    m = _ITER_LINE.search(line)
                    if m:
                        with self.lock:
                            self.status["iterations"].append(
                                {"iter": int(m.group(1)), "train_rmse": float(m.group(2)),
                                 "test_rmse": float(m.group(3))})
                rc = proc.wait()
            log_path = run_dir / "log.json"
            if rc != 0 or not log_path.exists():
                raise EngineError(f"training failed (exit code {rc}): " + " | ".join(t for t in tail if t)[-400:])

            log = json.loads(log_path.read_text())
            con.execute(
                "UPDATE training_runs SET status = 'done', total_s = ?, comm_s = ?, user_s = ?, item_s = ?, "
                "test_rmse = ?, finished_at = ? WHERE id = ?",
                (log["total_s"], log["comm_s"], log["user_step_s"], log["item_step_s"], log["final_test_rmse"],
                 db.now(), run_id))
            con.commit()
            # Only a finished run replaces the active model (NFR-5).
            db.set_setting(con, "active_run", run_id)
            self._set(state="done", ended=time.time(), test_rmse=log["final_test_rmse"], total_s=log["total_s"])
        except Exception as e:  # noqa: BLE001 - every failure must be recorded, never crash the thread
            msg = str(e) if isinstance(e, EngineError) else f"{type(e).__name__}: {e}"
            con.execute("UPDATE training_runs SET status = 'failed', message = ?, finished_at = ? WHERE id = ?",
                        (msg[:1000], db.now(), run_id))
            con.commit()
            self._set(state="failed", ended=time.time(), message=msg)
        finally:
            con.close()
