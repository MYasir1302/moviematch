# Phase 5: test report

**Result:** 77 automated tests plus the serial vs parallel comparison all pass.
The parallel engine gives the same model as the serial prototype on every
dataset and every processes × threads setting tried (largest difference in Q:
3.4 × 10⁻¹²). Testing found 9 defects, all fixed; they are listed at the end.

Run everything with one command from the repository root, after building both engines:

```
run_tests.bat
```

## Test levels

| Level | File | Tests | What it checks |
| --- | --- | --- | --- |
| Unit | `engine/tests/test_engine.cpp` | 51 checks in 8 groups | Cholesky, CSR and transpose, the three file formats, train/test split, partitioning, the movie step, ALS convergence, recommend, fold-in, model files |
| Equivalence | `scripts/verify_parallel.py` | 1 serial + any number of settings | parallel model = serial model (FR-13) |
| Bad input and edge cases | `tests/test_cli.py` | 17 | engine executables on bad files, bad arguments, damaged models, very long input |
| Integration (end to end) | `tests/test_app.py` | 9 | web app with the real engine: accounts, security, ratings, training, picks, search |

## Unit tests (engine)

| Group | Checks | Examples |
| --- | --- | --- |
| Cholesky | 5 | solves a known 3 × 3 system to 1e-12; rejects a matrix that is not positive definite |
| CSR | 5 | row pointers and columns; ratings per movie; out-of-range index rejected |
| Loader | 15 | the same data in `::`, tab and CSV formats gives the same result; CSV header skipped; quoted titles with commas; bad rating, bad line, header-only and missing files rejected |
| Split | 4 | test users and movies always keep a train rating; the same seed gives the same split |
| Partition | 6 | the heaviest user cannot be split, so the best largest part is chosen; more parts than users; balancing by ratings beats balancing by users on skewed data |
| Movie step | 5 | sums over separate user blocks add up to one pass over all users (what the MPI reduction relies on); movie-by-movie sums equal rating-by-rating sums; a block of users gives the same factors as the full run |
| ALS | 6 | train RMSE falls; reaches below 0.15 train and 0.30 test on low-rank data; same seed gives bit-identical results; λ = 0 rejected |
| Recommend and model files | 5 | top-N sorted and skips rated movies; fold-in equals the user step; save/load round trip; damaged file rejected |

Result on the team laptop (Windows, MinGW g++): **51 checks, 0 failed.**

## Parallel results match serial (FR-13)

Same data, same seed, k = 20, 10 iterations. "Largest difference in Q" is the
biggest difference in any movie factor between the parallel and serial models.
Differences come only from adding numbers in a different order.

| Dataset | Settings (processes × threads) | Test RMSE, every setting | Serial test RMSE | Largest difference in Q |
| --- | --- | --- | --- | --- |
| sample (56k) | 1×1, 2×1, 3×1, 4×1, 8×1, 1×2, 2×2 | 0.511200 | 0.511200 | 1.9 × 10⁻¹³ |
| ml-1m (1.0M) | 1×1, 2×1, 4×1, 8×1, 2×2, 4×2 | 0.851573 | 0.851573 | 8.6 × 10⁻¹³ |
| ml-10m (10M) | 1×1, 2×1, 4×1, 6×1, 8×1, 10×1, 2×2, 4×2, both movie-solve modes | 0.783299 | 0.783299 | 3.4 × 10⁻¹² |

The ml-1m and ml-10m rows were measured on the team laptop. The limit in FR-13
is 1e-4 on RMSE; the measured difference is 0 to six decimal places.

## Bad input and edge cases (`tests/test_cli.py`)

| Case | Expected | Result |
| --- | --- | --- |
| Ratings file missing, empty, or header only | exit 2, "cannot open" / "no ratings found" | pass |
| Rating 9.5 on line 2 | exit 2, message names `file:2` | pass |
| Text where a number belongs; too few fields; unknown separator | exit 2, says what is wrong | pass |
| Windows line endings (`\r\n`) | trains normally | pass |
| `--k abc`, `--k 0`, `--lambda -1`, `--iters 0`, `--test 0.95` | exit 1, names the option | pass |
| Unknown command; `--data` missing | exit 1 with usage | pass |
| `mm_engine` under MPI with `--partition random` or `--threads 0` | exit 1 on every process | pass |
| `mm_engine` under MPI with a missing file | every process stops; no hang | pass |
| Recommend for a user not in the model | exit 2, says to use fold-in | pass |
| Fold-in with 9 stars, text, only unknown movies, missing file | exit 1 or 2, clear message | pass |
| Fold-in file longer than a Windows command line (over 32,767 characters) | works | pass |
| Damaged `Q.bin`; model folder missing | exit 2, names the file | pass |
| `--top 0`; `--top 1000` | rejected; capped by the number of unrated movies | pass |

Result in the build environment: **17 tests, all pass** (to be confirmed on the laptop with `run_tests.bat`).

## Web app (`tests/test_app.py`)

| Test | Checks |
| --- | --- |
| Sign-up rules | short username, short password, reserved `ml_` prefix, taken name |
| Login errors | the same message for a wrong password, an unknown user and an imported MovieLens user |
| Form token | a POST without the token is rejected (400) |
| Access | every page sends visitors to login; Admin returns 403 for viewers |
| Rating API | out of range, not a half step, unknown movie, text; update and remove keep the count right |
| New-user flow | 20 popular movies, picks locked below 5 ratings, train from Admin, 10 picks with "because you liked", users like you, 20 picks with "show more", no rated movie in the picks |
| Search | title, empty result, bad year, a literal `%`, all movies with paging |
| My ratings | sorting and remove buttons |
| Failed training | an engine failure is recorded and the previous model stays active (NFR-5) |

Result on the team laptop: **9 tests, all pass.**

## Defects found and fixed

| # | Found by | Defect | Fix |
| --- | --- | --- | --- |
| 1 | Laptop build (GCC 14) | unused variable warning in the movie-title loader | variable removed |
| 2 | Unit test | partition test assumed one cut where two were equally good | test checks the size of the largest part; the code now picks the cut nearer the target |
| 3 | Manual run | new users' picks all showed 5.0 and their order was lost | ranking uses the raw score; only the displayed score is capped |
| 4 | ml-1m benchmark | every process solved all movies, so adding processes repeated work | movie solve split across processes (Reduce_scatter + Allgatherv) |
| 5 | ml-10m benchmark | the movie step was limited by memory bandwidth (about 16 GB per iteration), so speedup stopped at 2 processes | movie-by-movie sums kept in cache; 10 processes went from 16.7 s to 4.1 s |
| 6 | Laptop demo | an obscure movie with a few high ratings ranked first | picks skip movies with fewer than 20 ratings |
| 7 | Laptop demo | starting the app before setup made an empty database, so setup refused to run and login failed | setup fills an empty database; the login page says when no movies are imported |
| 8 | Laptop test run | the training thread left its pipe to the engine open (ResourceWarning) | pipe closed with a `with` block; tests run with the warning as an error |
| 9 | Test writing | the app tests reused the form token from before login | tests read the new token after login, as a browser does |

## Known limitations

- **NFR-1 is narrowly missed on ml-1m:** 4 processes give 2.07× (4×1) and
  2.42× (4×2) against the 2.5× target. ml-1m trains in about 1.3 s, so
  communication and MPI start-up take a large share. On ml-10m, 4 processes
  give 2.47× against 1×1 and 3.02× against serial. See the Phase 6 analysis.
- Ratings in the web app use whole stars; half-star ratings from MovieLens are
  stored and shown, but the star widget sets whole stars only.
- The app runs on Flask's development server, which is enough for a
  single-PC demo but not for many users at once.
