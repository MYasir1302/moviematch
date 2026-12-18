# Phase 6: performance evaluation

**Result:** on the largest dataset (ml-10m, 10 million ratings) training is
**2.83× faster with 8 MPI processes** than with one (13.17 s to 4.66 s), and
every one of the 90 timed runs produced the same model. Speedup grows with
data size: 1.97× at best on ml-100k, 2.49× on ml-1m, 2.83× on ml-10m.
Efficiency at 8 cores is 31–35%, limited mainly by the laptop's mix of fast
and slow cores and by communication. The ml-1m speedup target in the SRS
(NFR-1) is missed; see the last section.

## Setup

| Item | Value |
| --- | --- |
| Machine | Dell Vostro 3520 laptop, Intel Core i5-1235U (2 performance + 8 efficient cores, 12 threads, 15 W), 16 GB RAM at 2667 MT/s, plugged in, Best performance mode |
| Software | Windows 11, MS-MPI 10.1, MinGW-w64 g++ `-O2 -fopenmp` |
| Model | ALS, k = 20 factors, λ = 0.05, 10 iterations, 90/10 split, seed 42, `--movie-solve split` |
| Datasets | ml-100k (100,000 ratings), ml-1m (1,000,209), ml-10m (10,000,054) |
| Settings | 1, 2, 4, 8 MPI processes × 1 thread; 1 process × 2, 4, 8 threads; 2×2 and 4×2 hybrids; plus the serial prototype |
| Repeats | 3 per setting, interleaved (every setting once, then again), median reported |
| Timing | `MPI_Wtime` on rank 0 from a barrier after data distribution to the end of the last iteration; file loading excluded |
| Baseline | the parallel engine on 1 process × 1 thread (`1x1`); the serial prototype is within 2% of it on all three datasets |
| Raw data | `results/bench.csv` (90 runs); medians in `docs/phase6/bench_medians.csv` |

Reproduce: `python scripts\benchmark.py --out results\bench.csv`, then
`python scripts\plot_benchmark.py results\bench.csv`.

## Speedup and efficiency

![Training speedup on three dataset sizes](phase6/speedup.png)

![Parallel efficiency on three dataset sizes](phase6/efficiency.png)

Speedup = time of `1x1` ÷ time of the setting; efficiency = speedup ÷ cores used.

| Setting | Cores | ml-100k time (s) | Speedup | ml-1m time (s) | Speedup | ml-10m time (s) | Speedup | ml-10m efficiency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serial | 1 | 0.143 | 1.02× | 1.240 | 1.00× | 13.452 | 0.98× | — |
| 1×1 | 1 | 0.146 | 1.00× | 1.234 | 1.00× | 13.167 | 1.00× | 100% |
| 2×1 | 2 | 0.105 | 1.39× | 0.684 | 1.80× | 7.693 | 1.71× | 86% |
| 1×2 | 2 | 0.107 | 1.37× | 0.755 | 1.64× | 8.145 | 1.62× | 81% |
| 4×1 | 4 | 0.119 | 1.23× | 0.630 | 1.96× | 5.982 | 2.20× | 55% |
| 2×2 | 4 | 0.096 | 1.53× | 0.602 | 2.05× | 6.635 | 1.98× | 50% |
| 1×4 | 4 | 0.089 | 1.65× | 0.661 | 1.87× | 6.596 | 2.00× | 50% |
| 8×1 | 8 | 0.152 | 0.96× | 0.504 | 2.45× | 4.657 | **2.83×** | 35% |
| 4×2 | 8 | 0.108 | 1.35× | 0.503 | 2.46× | 4.993 | 2.64× | 33% |
| 1×8 | 8 | 0.074 | **1.98×** | 0.495 | **2.49×** | 5.154 | 2.55× | 32% |

Test RMSE was identical in all 30 runs of each dataset: 0.955335 (ml-100k),
0.851573 (ml-1m) and 0.783299 (ml-10m), the same as the serial prototype.

## Where the time goes

![Training time split into user step, movie step and communication, ml-10m](phase6/breakdown.png)

On ml-10m, going from 1×1 to 8×1 cuts the user step from 5.88 s to 1.75 s
(3.4×) and the movie step from 6.34 s to 2.01 s (3.2×). Communication rises
from 0.04 s to 0.63 s, 14% of the 8-process time. Both compute steps scale
alike, so neither is a bottleneck on its own.

## Findings

**1. Bigger data scales better.** At 8 cores the best speedup is 1.98× on
ml-100k, 2.49× on ml-1m and 2.83× on ml-10m. The Allreduce/Reduce_scatter
message depends only on the number of movies and k, not on the number of
ratings. So as the data grows, compute grows and the communication share
shrinks (Gustafson's view of scaling).

**2. On small data, threads beat processes; on large data, processes win.**

| Dataset | 8 MPI processes (8×1) | 8 OpenMP threads (1×8) | Communication share at 8×1 |
| --- | --- | --- | --- |
| ml-100k | 0.96× (slower than 1 process) | 1.98× | 0.090 of 0.152 s = 59% |
| ml-1m | 2.45× | 2.49× | 0.158 of 0.504 s = 31% |
| ml-10m | 2.83× | 2.55× | 0.633 of 4.657 s = 14% |

Threads share one address space and never send messages, so on ml-100k they
avoid communication costs that cancel out all of the gain from 8 processes.
On ml-10m, the 1×8 movie step takes 2.95 s against 2.01 s for 8×1. A likely
reason is locality: each MPI process reads only its own block of user factors
(about 1.4 MB at 8 processes), while 8 threads in one process share the full
11 MB block and compete for the same cache.

**3. Overhead grows with core count; it is not a fixed serial part.** The
Karp–Flatt metric e = (1/S − 1/p) / (1 − 1/p) estimates the serial fraction
from a measured speedup S on p cores. If the code had a fixed serial part, e
would stay constant as p grows:

| ml-10m | p = 2 | p = 4 | p = 8 |
| --- | --- | --- | --- |
| MPI processes (p×1) | 0.17 | 0.27 | 0.26 |
| OpenMP threads (1×p) | 0.24 | 0.34 | 0.30 |

e jumps between 2 and 4 cores and then levels off. That fits a cost that
appears once more than two cores are busy. The cause is the hardware: the
i5-1235U has 2 performance cores (up to 4.4 GHz) and 8 efficient cores (up to
3.3 GHz). With 1 or 2 processes Windows can use the fast cores; from 4 on, it
must also use slow ones, and each iteration waits for the slowest process.
The chip is also a 15 W part that lowers its clock when many cores are busy.
So 8 cores of this laptop do not give 8 times the work of the core that ran
the 1×1 baseline, and an efficiency near 35% is close to what the hardware allows.

**4. Hybrid settings land between the two.** 4×2 (2.64×) and 2×2 (1.98×) sit
between pure MPI and pure OpenMP on ml-10m. They cut communication against
the same number of processes, but inherit the threads' cache contention.

**5. Measurements vary by about 5–10% run to run.** The three ml-10m 2×1 runs
took 6.70, 7.69 and 7.79 s. Medians of three interleaved repeats keep a slow
spell of the laptop (heat, background tasks) from favouring one setting.
Earlier single runs during Phase 3 were somewhat faster (for example 10×1 at
4.08 s); the medians here are the figures for the report.

## Requirements check

| Requirement | Target | Measured | Status |
| --- | --- | --- | --- |
| NFR-1 | ml-1m, 4 processes, at least 2.5× vs 1×1 | 1.96× (4×1), 2.05× (2×2); 2.45–2.49× at 8 cores | **Not met** |
| NFR-2 | 1, 2, 4, 8 processes or threads on 3 sizes, graphs | 9 settings × 3 sizes × 3 repeats, 3 graphs | Met |
| NFR-3 | ml-1m test RMSE below 0.95 | 0.8516 | Met |
| FR-13 | parallel matches serial within 1e-4 RMSE | identical to 6 decimals in all 90 runs | Met |

**Why NFR-1 is missed, and what it shows.** ml-1m trains in 1.23 s on one
core, so each process gets well under a second of work. At 4×1 the
communication (0.145 s) alone is 23% of the run, and from 4 processes on the
slow efficient cores join in (finding 3). The target was set in Phase 1
before any measurement. The same 4 processes reach 2.20× on ml-10m, where the
work is ten times larger, and 2.83× at 8 processes. The lesson for the report
is that a speedup target must name a problem size large enough to amortise
communication, and must allow for the hardware's real core mix.
