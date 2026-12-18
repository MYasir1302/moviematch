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
| 3. Parallel engine | `mm_engine` with OpenMP and MS-MPI | Next |
| 4. Application | Flask web app | To do |
| 5–7. Tests, performance, release | Test report, speedup graphs, manual | To do |

## Repository layout

```
engine/
  include/mm/   headers: types, CSR, linear algebra, I/O, ALS, recommend
  src/          core library (mmcore), shared by the serial and parallel engines
  serial/       mm_serial.cpp  (Phase 2 prototype)
  tests/        test_engine.cpp (unit tests, no framework needed)
  CMakeLists.txt
scripts/
  gen_synthetic.py   makes MovieLens-format test data
data/sample/         60k-rating synthetic dataset for quick runs and tests
docs/                phase notes
build_serial.bat     one-step Windows build with MinGW g++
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
