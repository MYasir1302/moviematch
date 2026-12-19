# MovieMatch

A movie recommendation web app with a parallel C++ engine (OpenMP + MPI).
Semester project #24, Parallel and Distributed Computing, Class 2, Group 4:
Safa Fatima (ITF11231) and Muhammad Yasir (ITF11204).

The engine learns user and movie factors from star ratings with alternating
least squares (ALS) and recommends movies with the matrix–vector product
`s = Q · p`. Data: [MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens.

## Status

| Phase | Deliverable | State |
| --- | --- | --- |
| 1. Requirements and design | SRS, architecture diagram, UI mockups | Done |
| 2. Serial prototype | `mm_serial`, unit tests, results on ml-100k/1m/10m | Done |
| 3. Parallel engine | `mm_engine` with OpenMP and MS-MPI, checked against serial | Done |
| 4. Application | Flask web app around the engine | Done |
| 5. Testing | 77 automated tests, test report | Done |
| 6. Performance | 90 timed runs, graphs and analysis | Done |
| 7. Release | final report, user manual, release package | Done |

## Repository layout

```
engine/
  include/mm/   headers: types, CSR, linear algebra, I/O, ALS, recommend
  src/          core library (mmcore), shared by the serial and parallel engines
  serial/       mm_serial.cpp  (Phase 2 prototype)
  parallel/     mm_engine.cpp + OpenMP kernels (Phase 3)
  tests/        test_engine.cpp (unit tests, no framework needed)
  CMakeLists.txt
scripts/
  gen_synthetic.py   makes MovieLens-format test data
  verify_parallel.py checks the parallel engine against the serial one
data/sample/         60k-rating synthetic dataset for quick runs and tests
app/                 Flask web app (Phase 4): routes, SQLite, engine client, pages
tests/               end-to-end app tests
docs/                phase notes
build_serial.bat     one-step Windows build with MinGW g++
build_parallel.bat   Windows build of the parallel engine (MinGW + MS-MPI)
```

## Build on Windows

**Option A: MinGW-w64 g++ (simplest).** Install MinGW-w64 (for example from
MSYS2: `pacman -S mingw-w64-ucrt-x86_64-gcc`), make sure `g++` is on PATH, then
from the repository root:

```
build_serial.bat
```

This builds `build\mm_serial.exe` and `build\test_engine.exe` and runs the tests.

**Option B: CMake** (MinGW or Visual Studio 2022):

```
cmake -S engine -B build -G "MinGW Makefiles"      (or: -G "Visual Studio 17 2022")
cmake --build build --config Release
build\test_engine.exe        (Visual Studio puts it in build\Release\)
```

Linux/WSL: `cmake -S engine -B build && cmake --build build -j`.

## Run the prototype

```
build\mm_serial.exe info  --data data\sample\ratings.csv
build\mm_serial.exe train --data data\sample\ratings.csv --out models\sample
build\mm_serial.exe recommend --model models\sample --user 7 --data data\sample\ratings.csv --movies data\sample\movies.csv
build\mm_serial.exe recommend --model models\sample --fold-in "1:5,2:4.5,10:5" --movies data\sample\movies.csv
```

`train` options: `--k 20 --lambda 0.05 --iters 10 --test 0.1 --seed 42 --out DIR --quiet`.
It writes `P.bin`, `Q.bin`, `users.txt`, `items.txt` and `log.json` (RMSE and
time per iteration) into the output folder. `recommend` prints JSON for the
web app. Exit codes: 0 ok, 1 bad arguments, 2 bad input data, 3 internal error.

## Parallel engine (Phase 3)

Needs the MS-MPI runtime and SDK (`mpiexec` on PATH, `MSMPI_INC` and `MSMPI_LIB64` set).

```
build_parallel.bat
mpiexec -n 4 build\mm_engine.exe train --data data\movielens\ml-1m\ratings.dat --threads 2 --out models\ml1m_p4t2
build\mm_engine.exe recommend --model models\ml1m_p4t2 --user 1 --data data\movielens\ml-1m\ratings.dat --movies data\movielens\ml-1m\movies.dat --threads 4
build\mm_engine.exe similar   --model models\ml1m_p4t2 --user 1 --data data\movielens\ml-1m\ratings.dat --movies data\movielens\ml-1m\movies.dat
python scripts\verify_parallel.py --data data\movielens\ml-1m\ratings.dat --configs 1x1,2x1,4x1,8x1,2x2,4x2
```

`train` also takes `--partition ratings|users` (how users are split across
processes). Design notes: `docs/phase3_parallel_engine.md`.

## Web app (Phase 4)

Needs Python 3.10+ and the built `build\mm_engine.exe`.

```
pip install -r requirements.txt
python scripts\setup_app.py --ratings data\movielens\ml-1m\ratings.dat --movies data\movielens\ml-1m\movies.dat --admin-password CHOOSE_ONE --train 4x2
python run.py
```

Open http://127.0.0.1:5000. Log in as `admin` to train from the Admin page, or
sign up as a viewer. `--reset` rebuilds the database. Tests:
`python -m unittest tests.test_app -v`. Notes: `docs/phase4_application.md`.

## One-click demo and release (Phase 7)

```
start_demo.bat      first run: imports ml-1m (or the sample), asks for an admin password, trains; then starts the app
make_release.bat    builds and packs release\MovieMatch_release.zip for another PC (needs only MS-MPI runtime + Python)
```

## Tests and benchmarks (Phases 5 and 6)

```
run_tests.bat                                   all 77 tests + parallel-vs-serial check
python scripts\benchmark.py --out results\bench.csv          1/2/4/8 processes and threads, 3 datasets
python scripts\benchmark.py --summary results\bench.csv      speedup and efficiency table
python scripts\plot_benchmark.py results\bench.csv           speedup.png, efficiency.png, breakdown.png
```

Test report: `docs/phase5_test_report.md`.

## Real MovieLens data

Download and unzip into `data\movielens\` (ignored by Git):

| Size | Zip | Ratings file to pass to `--data` |
| --- | --- | --- |
| Small | `ml-100k.zip` | `data\movielens\ml-100k\u.data` |
| Medium | `ml-1m.zip` | `data\movielens\ml-1m\ratings.dat` |
| Large | `ml-10m.zip` | `data\movielens\ml-10M100K\ratings.dat` |

The loader detects the format (`::`, tab or comma) by itself. Titles come from
`movies.dat` / `u.item` / `movies.csv` via `--movies`.

## Make more synthetic data

```
python scripts\gen_synthetic.py --users 6000 --movies 3700 --ratings 1000000 --out data\synthetic_1m
```
