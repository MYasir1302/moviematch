# Phase 3: parallel engine

**Deliverable:** the parallel engine `mm_engine` (OpenMP + MPI) as a separate
module, with design notes on decomposition and communication. It produces the
same model as the serial prototype on any number of processes and threads.

## Files

| File | What it does |
| --- | --- |
| `engine/parallel/mm_engine.cpp` | `train` (MPI driver), `recommend`, `similar` |
| `engine/parallel/omp_als.cpp` | OpenMP user step, thread-private movie sums, movie solve, RMSE |
| `engine/parallel/omp_recommend.cpp` | OpenMP mat-vec top-N, nearest users, "users like you also liked" |
| `engine/src/partition.cpp` | splitting users across processes by ratings or by users |
| `scripts/verify_parallel.py` | runs serial and parallel and compares the models (FR-13) |
| `build_parallel.bat` | MinGW + MS-MPI build |

The ALS maths itself is not duplicated. The parallel code calls the same
block functions as `mm_serial` (`solve_user_rows`, `accumulate_item_sums`,
`solve_items_from_sums`) on its own share of the rows.

## Decomposition

**Between processes (MPI): users are split into contiguous blocks.** Rank 0
reads the file, makes the same 90/10 split as the serial engine, builds the
user × movie CSR matrix and cuts it into N blocks. By default the cuts balance
the number of **ratings** per block, not the number of users, because a user's
cost grows with their ratings and a few users have far more than the rest
(`--partition users` gives equal user counts, for comparison). A user's
factors p_u never leave their process during training.

**Inside a process (OpenMP):**

| Step | How threads share it | Why |
| --- | --- | --- |
| User step | chunks of 64 users, `schedule(dynamic)` | users have 20 to 2,000+ ratings, so equal static shares would leave threads idle |
| Movie sums | chunks of 64 **movies**, `schedule(dynamic)`; each movie's sums are built by one thread in a small accumulator and written once | no two threads ever write the same movie, so no locks, atomics or private buffers; popular movies vary in cost, hence dynamic |
| Movie solve | chunks of 64 movies, `schedule(dynamic)` | movies with no ratings are skipped, so chunk costs vary |
| RMSE | `reduction(+)` over users | plain sum |

## Communication pattern (one training run)

Setup, once:

1. `MPI_Bcast`: load status, matrix sizes, partition boundaries, ratings per movie.
2. `MPI_Scatterv` × 3 per matrix (row lengths, movie indices, ratings), for the
   train matrix and for the test matrix. Each process receives only its user block.

Every iteration, default mode (`--movie-solve split`):

1. **User step:** no communication. Every process holds all of Q.
2. **Movie sums:** each process builds the sums from its own users, movie by
   movie (see "Memory bandwidth" below), then one
   `MPI_Reduce_scatter(MPI_SUM)` over n_movies × 230 doubles (at k = 20: the
   lower triangle of G_i, 210 values, plus b_i, 20 values). Each process
   receives the summed rows of **its own 1/N of the movies** only.
3. **Movie solve:** each process solves its own movies.
4. **Share Q:** `MPI_Allgatherv` of the new movie factors, 20 doubles per movie.
5. **Error check:** one `MPI_Allreduce` of 4 doubles (train and test squared
   error and counts).

Alternative mode (`--movie-solve all`): step 2 is one `MPI_Allreduce`, every
process solves **every** movie, and step 4 is not needed. This was the first
version; see "Why two modes" below.

At the end, `MPI_Gatherv` brings every block of P to rank 0, which saves the model.

| Dataset | Movies | Movie-sum buffer (k = 20) | Q (k = 20) |
| --- | --- | --- | --- |
| ml-100k | 1,682 | 3.1 MB | 0.27 MB |
| ml-1m | 3,706 | 6.8 MB | 0.59 MB |
| ml-10m | 10,677 | 19.6 MB | 1.7 MB |

The message size depends only on the number of movies and k, not on the
number of ratings or processes. So each process's compute shrinks as 1/N while
the reduction stays the same size. That sets the limit on speedup for Phase 6
and links back to the matrix–vector product: each process multiplies its block
of rows (Rᵀ·P on its users), and a reduction adds the partial results.

### Why two modes

The first version used one Allreduce and had every process solve all movies.
On ml-1m it was correct but scaled poorly:

| Setting | Train (s) | Speedup | Comm (s) | Train minus comm (s) |
| --- | --- | --- | --- | --- |
| serial | 1.588 | 1.00× | — | — |
| 2×1 | 0.933 | 1.70× | 0.061 | 0.87 |
| 2×2 | 0.874 | 1.82× | 0.072 | 0.80 |
| 4×1 | 0.972 | 1.63× | 0.193 | 0.78 |
| 4×2 | 1.409 | 1.13× | 0.145 | 1.26 |
| 8×1 | 1.635 | 0.97× | 0.299 | 1.34 |

Even without communication, 8 processes were slower than 2. Part of each
iteration did not shrink with N: every process cleared the full movie buffer
and solved all 3,706 movies, so adding processes repeated that work instead of
sharing it. Plain Allreduce also hands every process a sum it mostly does not
need.

The split mode fixes this. An Allreduce is itself a reduce-scatter followed
by an allgather of the same large buffer. Split mode keeps the reduce-scatter,
solves only the local movies, and allgathers the much smaller Q (20 instead of
230 doubles per movie). Both modes give the same model; `--movie-solve all`
stays in the code for the comparison in the final report.

### Memory bandwidth: the step that did not scale

Both modes above were still slow on ml-10m on the team laptop (Intel i5-1235U:
2 performance + 8 efficient cores, 12 threads, dual-channel DDR4-2667):

| Setting | `--movie-solve all` (s) | `--movie-solve split` (s) | Comm, split (s) |
| --- | --- | --- | --- |
| serial | 18.34 | 16.23 | — |
| 1×1 | 16.45 | 16.34 | 0.04 |
| 2×1 | 11.51 | 9.92 | 0.18 |
| 4×1 | 11.84 | 11.59 | 0.66 |
| 6×1 | 17.30 | 13.36 | 0.60 |
| 8×1 | 18.19 | 15.06 | 1.08 |
| 10×1 | 19.06 | 16.68 | 1.33 |
| 2×2 | 12.02 | 12.02 | 0.16 |
| 4×2 | 15.28 | 15.30 | 0.77 |

Communication was at most 1.6 s, so it did not explain why 8 processes were
slower than 2. The cause was the way the movie sums were built: rating by
rating, each one adding 230 doubles (1.8 KB) into its movie's row of a 19.6 MB
buffer, larger than the CPU cache. That is about 9 million × 1.8 KB ≈ 16 GB of
memory traffic per iteration. More processes add compute, but they all share
one memory bus, so they waited on memory instead of computing.

**Fix:** each process keeps a movie-major copy of its user block (the
transpose, built once at setup). The movie step now loops over movies: it
builds one movie's 230 sums in a small accumulator that stays in L1 cache and
writes the result once. Memory traffic drops from about 16 GB to about 20 MB
per iteration, and the step becomes limited by arithmetic, which does scale.
The serial engine uses the same code, so the serial baseline got faster too.

Measured in the build environment on a synthetic set the size of ml-10m
(70,000 users, 10,700 movies, 10 million ratings, 5 iterations, 2 cores):

| Version | Serial movie step per iteration |
| --- | --- |
| rating by rating (old) | 1.17–1.36 s |
| movie by movie (new) | 0.66–0.67 s |

| Setting (new code) | Train (s) | Speedup | User step (s) | Movie step (s) | Comm (s) |
| --- | --- | --- | --- | --- | --- |
| serial | 8.37 | 1.00× | 3.41 | 4.27 | — |
| 1×1 | 7.70 | 1.09× | 3.19 | 3.97 | 0.02 |
| 1×2 | 4.28 | 1.95× | 1.76 | 2.21 | 0.02 |
| 2×1 | 3.81 | 2.20× | 1.56 | 1.87 | 0.12 |

On 2 cores, both compute steps now halve with 2 processes or 2 threads.

**After the fix, on the team laptop** (ml-10m, k = 20, 10 iterations,
`--movie-solve split`, plugged in, Best performance mode):

| Setting | Train (s) | vs serial | vs 1×1 | Efficiency vs 1×1 | User step (s) | Movie step (s) | Comm (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| serial | 15.52 | 1.00× | — | — | 6.49 | 7.88 | — |
| 1×1 | 12.68 | 1.22× | 1.00× | 100% | 5.62 | 6.19 | 0.03 |
| 2×1 | 6.59 | 2.35× | 1.92× | 96% | 2.93 | 3.03 | 0.17 |
| 4×1 | 5.14 | 3.02× | 2.47× | 62% | 2.25 | 2.05 | 0.51 |
| 6×1 | 4.46 | 3.48× | 2.84× | 47% | 1.78 | 1.70 | 0.71 |
| 8×1 | 4.48 | 3.46× | 2.83× | 35% | 1.67 | 1.77 | 0.71 |
| 10×1 | 4.08 | 3.80× | 3.11× | 31% | 1.44 | 1.57 | 0.78 |
| 2×2 | 6.14 | 2.53× | 2.07× | 52% | 2.51 | 2.51 | 0.74 |
| 4×2 | 4.76 | 3.26× | 2.66× | 33% | 2.01 | 1.88 | 0.56 |

All 8 settings give test RMSE 0.783299, the same as serial (largest difference
in Q: 3.4 × 10⁻¹²). Efficiency = speedup vs 1×1 ÷ cores used (processes × threads).

- **Before the fix, 10 processes took 16.7 s; after, 4.1 s.** Communication
  barely changed (1.3 s to 0.8 s). The gain came from the compute steps
  becoming limited by arithmetic instead of memory.
- **Use 1×1 as the baseline for speedup.** The 1×1 run is faster than
  `mm_serial` (12.7 s vs 15.5 s) because its error check walks the CSR
  matrices instead of a list of ratings. That difference has nothing to do
  with parallelism.
- **2 processes scale almost perfectly (96%)**; they most likely run on the two
  P-cores. Beyond 4, the extra processes run on E-cores and the chip lowers its
  clock under load, so efficiency falls to 31% at 10 processes even though
  communication stays under 0.8 s.
- **Processes did better than threads at the same core count:** 4×1 at 2.47×
  vs 2×2 at 2.07×, and 8×1 at 2.83× vs 4×2 at 2.66×. A likely cause is the
  OpenMP fork and join in every step; checking this (for example 1×2 and 1×4
  runs) is a Phase 6 task.

**Hybrid CPU note.** The laptop's P-cores run up to 4.4 GHz and its E-cores up
to 3.3 GHz. Windows places processes on both kinds, and each iteration waits
for the slowest process, so equal shares of ratings do not mean equal finish
times. `rank_compute_max_s` and `rank_compute_min_s` in `log.json` show the
gap. The chip is also a 15 W part that lowers its clock when many cores are
busy, so speedup is expected to level off before 10 processes.

## Timing recorded in `log.json`

| Field | Meaning |
| --- | --- |
| `total_s` | training wall time on rank 0, from a barrier after setup to the last iteration |
| `iterations[].user_step_s`, `item_step_s`, `comm_s` | rank 0's time per part of each iteration |
| `setup_s`, `load_s` | data distribution; file reading and CSR building on rank 0 |
| `rank_compute_max_s`, `rank_compute_min_s` | compute time of the slowest and fastest process; the gap is time lost to load imbalance |
| `rank_ratings` | ratings held by each process |

`comm_s` includes waiting for slower processes inside the Allreduce, so poor
load balance shows up as communication time.

## Correctness (FR-13)

`scripts/verify_parallel.py` trains once with `mm_serial` and then with
`mm_engine` for several processes × threads settings (same data, same seed),
and compares the final test RMSE and every value of Q.

Results in the build environment (Linux, 2 cores, OpenMPI). Timings on 2
cores with up to 4 processes are not meaningful for speedup; they are here
only to show the check ran:

| Data | Settings checked | Test RMSE (all settings) | Largest difference in Q |
| --- | --- | --- | --- |
| `data/sample` (56k ratings) | 1×1, 2×1, 3×1, 4×1, 2×2, 8×1 (both modes) | 0.511200 | 1.9 × 10⁻¹³ |
| synthetic 1M (899k ratings) | 1×1, 2×1, 1×2 | 0.450756 | 6.0 × 10⁻¹³ |

On the team laptop (Windows, MS-MPI 10.1, MinGW g++), ml-1m, `--movie-solve all`:

| Setting | Test RMSE | Largest difference in Q | Result |
| --- | --- | --- | --- |
| 1×1, 2×1, 4×1, 8×1, 2×2, 4×2 | 0.851573 (same as serial) | 8.6 × 10⁻¹³ | all match |

The tiny differences come from adding numbers in a different order. They are
eight to nine orders of magnitude below the 1e-4 limit in FR-13.

## Queries

`recommend` and `similar` run as one process with `--threads T`; they need no
`mpiexec`.

- `recommend`: the mat-vec s = Q·p split across threads. Each thread keeps
  its own best N, and the lists are merged (FR-5). A user who was not in the
  last training run is folded in with `--fold-in "ID:STARS,..."` (FR-6).
- `similar`: cosine similarity of p against every row of P (also a mat-vec),
  the 20 nearest users, then the movies they rated 4+ that this user has not
  rated, ranked by fans × average rating (FR-11).
