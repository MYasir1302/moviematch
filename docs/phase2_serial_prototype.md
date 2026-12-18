# Phase 2: serial prototype

**Deliverable:** a running single-threaded version of the core feature with
test data. `mm_serial` trains the ALS model, saves it, and returns top-N
recommendations as JSON. It is also the reference that the Phase 3 parallel
engine must match (FR-13).

## What was built

| Part | File | Notes |
| --- | --- | --- |
| Data types | `engine/include/mm/types.h` | Rating, Dataset, Model, AlsOptions, IterStats |
| Loader | `engine/src/io.cpp` | ml-1m/ml-10m `::`, ml-100k tab, CSV; errors give file and line number |
| Train/test split | `engine/src/io.cpp` | 90/10, seeded; every test user and movie keeps a train rating |
| Sparse storage | `engine/src/csr.cpp` | CSR by user, built with a counting sort |
| Linear algebra | `engine/src/linalg.cpp` | Cholesky solve of the k × k systems |
| ALS | `engine/src/als.cpp` | user step, movie-sum step, movie solve, RMSE |
| Recommend | `engine/src/recommend.cpp` | mat-vec `s = Q·p`, top-N, fold-in for new users |
| Model files | `engine/src/io.cpp` | `P.bin`, `Q.bin`, id lists, `log.json` |
| CLI | `engine/serial/mm_serial.cpp` | `info`, `train`, `recommend` |
| Tests | `engine/tests/test_engine.cpp` | 42 checks |
| Test data | `scripts/gen_synthetic.py`, `data/sample/` | low-rank ratings with noise and skewed popularity |

## Algorithm (one iteration)

1. **User step:** for each user u, solve `(Q_uᵀQ_u + λ·n_u·I) p_u = Q_uᵀ r_u`.
2. **Movie sums:** for each rating (u, i, r) add `p_u p_uᵀ` (lower triangle) and
   `r·p_u` to movie i's buffer, 230 doubles per movie at k = 20.
3. **Movie solve:** for each movie, solve `(G_i + λ·n_i·I) q_i = b_i`.
4. **RMSE** on train and test with predictions clamped to 0.5–5.

Step 2 is written so it can run on any block of users and the blocks' buffers
simply add up. A unit test checks this ("movie sums add up across user
blocks"). It is exactly what the Phase 3 `MPI_Allreduce` relies on.

## Design choices that matter for Phase 3

- **Portable randomness.** `mm::Rng` uses only the raw `mt19937_64` output and its
  own shuffle, because `std::shuffle` and `std::uniform_real_distribution`
  differ between g++ and MSVC. Same seed means the same split and the same
  result on Windows and Linux.
- **Block-based functions.** `solve_user_rows`, `accumulate_item_sums` and
  `solve_items_from_sums` take row or item ranges, so MPI ranks and OpenMP
  threads can call them on their own share without changing the maths.
- **Ranking uses raw scores.** Displayed scores are clamped to 5, but the
  ranking uses the unclamped dot product. Otherwise many new-user suggestions
  would tie at 5.0.

## Results on this machine (synthetic data)

Measured in the build environment (Linux, 2 cores, g++ 13, Release). Settings:
k = 20, λ = 0.05, 10 iterations, seed 42.

| Dataset | Ratings | Users × movies | Train time | Final test RMSE |
| --- | --- | --- | --- | --- |
| `data/sample` | 56,408 | 600 × 1,200 | 0.11 s | 0.511 |
| synthetic 1M | 898,862 | 6,000 × 3,700 | 1.61 s | 0.451 |

The synthetic data has noise of 0.4 stars plus half-star rounding. A test RMSE
near 0.45 means the engine recovers almost all of the hidden structure.

## Results on MovieLens (team laptop, Windows, MinGW g++ -O2)

Settings: k = 20, λ = 0.05, 10 iterations, 90/10 split, seed 42. Times are
for training only; loading the file is listed separately.

| Dataset | Ratings | Users × movies | Load | Train | Per iteration (user / movie step) | Final test RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| ml-100k | 100,000 | 943 × 1,682 | 0.04 s | 0.19 s | 0.006 / 0.010 s | 0.9553 |
| ml-1m | 1,000,209 | 6,040 × 3,706 | 0.32 s | 1.62 s | 0.055 / 0.095 s | **0.8516** |
| ml-10m | 10,000,054 | 69,878 × 10,677 | 3.97 s | 16.69 s | 0.56 / 0.98 s | 0.7833 |

- **NFR-3 met:** ml-1m test RMSE is 0.8516, below the 0.95 target.
- **ml-100k overfits** (train RMSE 0.59 vs test 0.955): 100k ratings are too few
  for 20 factors. A larger λ or smaller k helps; the demo app uses ml-1m.
- **The movie step costs about 1.7× the user step** on every dataset. Both do
  similar arithmetic per rating, but the movie step scatters its writes across
  a large buffer (10,677 movies × 230 doubles, about 19.6 MB for ml-10m) and
  clears it every iteration, so it misses the cache more often.
- **Training time grows linearly with ratings:** 10× more ratings take about
  10× the time (1.62 s to 16.69 s). These times are the serial baseline for
  the Phase 6 speedup graphs.

## Note for Phase 6

At k = 20 one million ratings train in under two seconds serially. With 8
processes, each run would take a fraction of a second and the communication
would dominate. For the scaling graphs, use ml-10m and also run k = 50. The
movie step's cost grows with k² per rating, so the effect of parallelism is
easier to see.

## Reproduce

```
build_serial.bat
build\mm_serial.exe info  --data data\sample\ratings.csv
build\mm_serial.exe train --data data\sample\ratings.csv --out models\sample
build\mm_serial.exe recommend --model models\sample --user 7 --data data\sample\ratings.csv --movies data\sample\movies.csv --top 5
```
