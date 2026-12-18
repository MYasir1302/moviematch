# Phase 4: application

**Deliverable:** a working web application around the parallel engine, under
version control. Viewers sign up, rate movies and get recommendations. The
admin trains the model with a chosen number of MPI processes and OpenMP
threads and watches the run live.

## How the parts connect

| Part | File | Role |
| --- | --- | --- |
| Web app | `app/__init__.py` | Flask routes, login, rating API, admin pages |
| Storage | `app/db.py` | SQLite: users, movies, ratings, training runs, settings |
| Engine client | `app/engine_client.py` | runs `mm_engine` for queries and `mpiexec … mm_engine train` in a background thread |
| Pages | `app/templates/*.html`, `app/static/` | 6 screens from the Phase 1 mockups |
| Setup | `scripts/setup_app.py` | imports a MovieLens dataset, creates the admin, optionally trains a first model |
| Tests | `tests/test_app.py` | 9 end-to-end tests with the real engine |

The app does no numeric work. Every number on the picks page comes from the
C++ engine:

- **My picks.** The app writes the user's current ratings to a temporary file
  and runs `mm_engine recommend --user ID --fold-in-file FILE`. The engine folds
  the user in against the active model's Q, so ratings made a minute ago count
  without retraining (FR-6). It returns the top 10, with predicted stars and the
  user's liked movie whose factors are closest ("because you liked").
- **Users like you also liked.** `mm_engine similar` finds the 20 nearest users
  by cosine similarity and the movies they rated 4+ that this user has not rated (FR-11).
- **Training.** The admin page exports all ratings (MovieLens and app users) to
  CSV and starts `mpiexec -n N mm_engine train --threads T`. The engine prints
  one line per iteration and flushes it, so the page shows test RMSE as each
  iteration ends. A run becomes the active model only if it finishes; a failed
  run is recorded and the old model stays (NFR-5).

## Requirements covered

| Requirement | Where |
| --- | --- |
| FR-1 accounts, salted password hashes | `/login?mode=signup`, Werkzeug `generate_password_hash` |
| FR-2 sessions, admin-only pages | `login_required`, `admin_required` |
| FR-3 20 popular movies, 5 ratings to unlock | `/onboarding` |
| FR-4 save, update, remove ratings | `POST /api/rate`; stars, and Remove on My ratings |
| FR-5, FR-6 top-N with fold-in | `/picks` via `mm_engine recommend` |
| FR-9 background training, old model kept on failure | `TrainingManager`, `/admin` |
| FR-10 search by title, genre, year | `/search` |
| FR-11 users like you | `/picks` via `mm_engine similar` |
| FR-12 run history with speedup vs 1 × 1 | `/admin` |
| NFR-6 security | CSRF token on every POST, parameterised SQL, generic login error, session cleared at login |

## Run it

```
pip install -r requirements.txt
python scripts\setup_app.py --ratings data\movielens\ml-1m\ratings.dat --movies data\movielens\ml-1m\movies.dat --admin-password CHOOSE_ONE --train 4x2
python run.py
```

Then open http://127.0.0.1:5000, log in as `admin` or sign up as a viewer.

Tests: `python -m unittest tests.test_app -v` (builds its own database in a
temporary folder from `data/sample`; needs `build\mm_engine.exe`).

## Checked in the build environment

On the synthetic sample (600 users, 1,200 movies, 56k ratings) with the Linux
build of the engine and OpenMPI:

- All 9 app tests pass: signup rules, generic login error, POST without token
  rejected, access rules, rating validation, full new-user flow (5 ratings,
  training through the admin page, picks with "because you liked" and "users
  like you", no rated movie in the picks), search edge cases (a literal `%`,
  bad year, paging), My ratings, and a failed run keeping the old model.
- A browser session signed up, rated 5 movies, got picks, searched, and
  trained a run from the admin page with live progress. The first model
  trained through the app has test RMSE 0.5112, the same as `mm_serial`.

**To do on the team laptop:** set up with ml-1m and time the picks page (NFR-4: under 2 s).
