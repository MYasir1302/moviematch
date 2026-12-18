"""Phase 6 benchmark: time the engine on 1, 2, 4 and 8 processes or threads for three input sizes.

For every dataset it runs the serial prototype and each processes x threads
setting several times, reads each run's log.json, and appends one row per run
to a CSV file. Rows are written as they finish, so an interrupted run keeps
what it measured. Speedup is taken against the 1x1 parallel run (and serial).

Usage (from the repository root, laptop plugged in, Best performance mode,
other programs closed):
    python scripts/benchmark.py --out results/bench.csv
    python scripts/benchmark.py --datasets data/movielens/ml-1m/ratings.dat --repeats 3 --out results/ml1m.csv
Then:
    python scripts/benchmark.py --summary results/bench.csv
"""
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

EXE = ".exe" if os.name == "nt" else ""
DEFAULT_DATASETS = ["data/movielens/ml-100k/u.data", "data/movielens/ml-1m/ratings.dat",
                    "data/movielens/ml-10M100K/ratings.dat"]
# MPI scaling (threads = 1), OpenMP scaling (processes = 1) and two hybrids.
DEFAULT_CONFIGS = "1x1,2x1,4x1,8x1,1x2,1x4,1x8,2x2,4x2"
FIELDS = ["dataset", "ratings", "engine", "processes", "threads", "cores", "repeat", "k", "iters", "total_s",
          "user_s", "movie_s", "comm_s", "setup_s", "load_s", "compute_max_s", "compute_min_s", "test_rmse",
          "wall_s"]


def dataset_name(path):
    p = Path(path)
    return p.parent.name if p.stem in ("ratings", "u") else p.stem


def run(cmd):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout}{r.stderr}")
    return time.time() - t


def measure(args):
    build = Path(args.build)
    serial, engine = build / f"mm_serial{EXE}", build / f"mm_engine{EXE}"
    for exe in (serial, engine):
        if not exe.exists():
            raise SystemExit(f"missing {exe}: run build_serial.bat and build_parallel.bat first")
    configs = [tuple(int(x) for x in c.lower().split("x")) for c in args.configs.split(",")]
    work = Path(tempfile.mkdtemp(prefix="mm_bench_"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    total_runs = len(args.datasets) * args.repeats * (len(configs) + 1)
    done = 0
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for data in args.datasets:
            if not Path(data).exists():
                print(f"skipping {data}: file not found")
                continue
            name = dataset_name(data)
            common = ["--data", data, "--k", str(args.k), "--iters", str(args.iters), "--seed", "42", "--quiet"]
            # Repeats are interleaved (all settings once, then again) so a slow spell of the
            # machine does not hit every repeat of one setting.
            for rep in range(1, args.repeats + 1):
                jobs = [("serial", 1, 1)] + [("parallel", p, t) for p, t in configs]
                for kind, p, t in jobs:
                    d = work / f"{name}_{kind}_{p}x{t}_{rep}"
                    if kind == "serial":
                        cmd = [str(serial), "train", *common, "--out", str(d)]
                    else:
                        cmd = [*args.mpiexec.split(), "-n", str(p), str(engine), "train", *common,
                               "--threads", str(t), "--out", str(d)]
                    wall = run(cmd)
                    log = json.loads((d / "log.json").read_text())
                    row = {
                        "dataset": name, "ratings": log["train_ratings"] + log["test_ratings"], "engine": kind,
                        "processes": p, "threads": t, "cores": p * t, "repeat": rep, "k": args.k,
                        "iters": args.iters, "total_s": log["total_s"], "user_s": log["user_step_s"],
                        "movie_s": log["item_step_s"], "comm_s": log["comm_s"], "setup_s": log.get("setup_s", 0),
                        "load_s": log.get("load_s", ""), "compute_max_s": log.get("rank_compute_max_s", ""),
                        "compute_min_s": log.get("rank_compute_min_s", ""), "test_rmse": log["final_test_rmse"],
                        "wall_s": round(wall, 3)}
                    w.writerow(row)
                    f.flush()
                    shutil.rmtree(d, ignore_errors=True)
                    done += 1
                    print(f"[{done}/{total_runs}] {name:10s} {kind:8s} {p}x{t}  rep {rep}  "
                          f"train {row['total_s']:.3f}s  comm {row['comm_s']:.3f}s  RMSE {row['test_rmse']:.4f}")
    shutil.rmtree(work, ignore_errors=True)
    print(f"\nresults in {out}")
    summary(out)


def summary(path):
    rows = list(csv.DictReader(open(path)))
    groups = {}
    for r in rows:
        key = (r["dataset"], int(r["ratings"]), r["engine"], int(r["processes"]), int(r["threads"]))
        groups.setdefault(key, []).append(r)
    datasets = sorted({(k[1], k[0]) for k in groups})
    for ratings, name in datasets:
        print(f"\n{name} ({ratings:,} ratings), median of repeats")
        print("setting   cores  train s  speedup  efficiency  user s  movie s  comm s  test RMSE")
        base = groups.get((name, ratings, "parallel", 1, 1))
        base_t = statistics.median(float(r["total_s"]) for r in base) if base else None
        keys = sorted((k for k in groups if k[0] == name), key=lambda k: (k[2] != "serial", k[3] * k[4], k[3]))
        for k in keys:
            g = groups[k]
            med = {f: statistics.median(float(r[f]) for r in g) for f in ("total_s", "user_s", "movie_s", "comm_s",
                                                                        "test_rmse")}
            cores = k[3] * k[4]
            label = "serial" if k[2] == "serial" else f"{k[3]}x{k[4]}"
            sp = base_t / med["total_s"] if base_t else float("nan")
            eff = f"{sp / cores:9.0%}" if k[2] != "serial" else f"{'-':>9s}"
            print(f"{label:8s}  {cores:5d}  {med['total_s']:7.3f}  {sp:6.2f}x  {eff}  {med['user_s']:6.3f}  "
                  f"{med['movie_s']:7.3f}  {med['comm_s']:6.3f}  {med['test_rmse']:.6f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--configs", default=DEFAULT_CONFIGS, help="processes x threads, comma separated")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--build", default="build")
    ap.add_argument("--mpiexec", default="mpiexec", help='e.g. "mpirun --oversubscribe" on Linux')
    ap.add_argument("--out", default="results/bench.csv")
    ap.add_argument("--summary", help="only print the summary of an existing CSV")
    args = ap.parse_args()
    if args.summary:
        summary(Path(args.summary))
    else:
        measure(args)


if __name__ == "__main__":
    sys.exit(main())
