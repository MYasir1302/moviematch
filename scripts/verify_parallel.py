"""Check that the parallel engine gives the same model as the serial prototype (FR-13).

Trains with mm_serial once and with mm_engine for several processes x threads
settings on the same data and seed, then compares the final test RMSE and the
largest difference in the movie factors Q. Sums run in a different order in
parallel, so tiny floating-point differences are expected; the check allows
1e-4 on RMSE.

Usage (from the repository root):
    python scripts/verify_parallel.py --data data/sample/ratings.csv
    python scripts/verify_parallel.py --data data/movielens/ml-1m/ratings.dat --configs 1x1,2x2,4x1
Exit code 0 when every setting matches, 1 otherwise.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

EXE = ".exe" if os.name == "nt" else ""


def read_matrix(path):
    with open(path, "rb") as f:
        if f.read(4) != b"MMF1":
            raise ValueError(f"not a MovieMatch matrix file: {path}")
        rows, cols = struct.unpack("<qq", f.read(16))
        data = struct.unpack(f"<{rows * cols}d", f.read(8 * rows * cols))
    return rows, cols, data


def run(cmd):
    print("  $ " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout + r.stderr)
        raise SystemExit(f"command failed with exit code {r.returncode}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--configs", default="1x1,2x1,1x2,2x2,4x1", help="processes x threads, comma separated")
    ap.add_argument("--iters", default="10")
    ap.add_argument("--k", default="20")
    ap.add_argument("--build", default="build", help="folder with mm_serial and mm_engine")
    ap.add_argument("--mpiexec", default="mpiexec")
    ap.add_argument("--mpi-args", default="", help="extra mpiexec options, written as --mpi-args=\"--oversubscribe\"")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--movie-solve", default="split", choices=["split", "all"])
    args = ap.parse_args()

    serial = os.path.join(args.build, "mm_serial" + EXE)
    engine = os.path.join(args.build, "mm_engine" + EXE)
    for exe in (serial, engine):
        if not os.path.exists(exe):
            raise SystemExit(f"missing {exe}: build it first")
    if shutil.which(args.mpiexec) is None:
        raise SystemExit(f"{args.mpiexec} not found on PATH")

    work = tempfile.mkdtemp(prefix="mm_verify_")
    common = ["--data", args.data, "--k", args.k, "--iters", args.iters, "--seed", "42", "--quiet"]
    print("serial reference")
    ref_dir = os.path.join(work, "serial")
    run([serial, "train", *common, "--out", ref_dir])
    ref_log = json.load(open(os.path.join(ref_dir, "log.json")))
    _, _, ref_q = read_matrix(os.path.join(ref_dir, "Q.bin"))
    ref_rmse = ref_log["final_test_rmse"]
    print(f"  test RMSE {ref_rmse:.6f}, training {ref_log['total_s']:.3f}s\n")

    rows = []
    ok = True
    for cfg in args.configs.split(","):
        procs, threads = cfg.lower().split("x")
        out = os.path.join(work, f"p{procs}_t{threads}")
        print(f"{procs} processes x {threads} threads")
        run([args.mpiexec, *args.mpi_args.split(), "-n", procs, engine, "train", *common, "--threads", threads,
             "--movie-solve", args.movie_solve, "--out", out])
        log = json.load(open(os.path.join(out, "log.json")))
        _, _, q = read_matrix(os.path.join(out, "Q.bin"))
        d_rmse = abs(log["final_test_rmse"] - ref_rmse)
        d_q = max(abs(a - b) for a, b in zip(q, ref_q))
        good = d_rmse <= args.tol
        ok = ok and good
        rows.append((cfg, log["final_test_rmse"], d_rmse, d_q, log["total_s"], log["user_step_s"],
                     log["item_step_s"], log["comm_s"], good))

    base = ref_log["total_s"]
    print("\nsetting   test RMSE   |diff|     max |dQ|   train s  speedup   user s  movie s   comm s   result")
    for cfg, rmse, dr, dq, t, us, ms, c, good in rows:
        print(f"{cfg:<8}  {rmse:.6f}  {dr:.2e}  {dq:.2e}  {t:7.3f}  {base / t:6.2f}x  {us:7.3f}  {ms:7.3f}  {c:7.3f}   "
              f"{'OK' if good else 'MISMATCH'}")
    print(f"serial    {ref_rmse:.6f}                         {base:7.3f}   1.00x  {ref_log['user_step_s']:7.3f}  "
          f"{ref_log['item_step_s']:7.3f}")
    shutil.rmtree(work, ignore_errors=True)
    print("\nall settings match the serial engine" if ok else "\nSOME SETTINGS DIFFER FROM THE SERIAL ENGINE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
