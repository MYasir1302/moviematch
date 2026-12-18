"""Create the MovieMatch database from a MovieLens dataset, add an admin, and optionally train a first model.

Usage (from the repository root):
    python scripts/setup_app.py --ratings data/movielens/ml-1m/ratings.dat --movies data/movielens/ml-1m/movies.dat ^
        --admin-password CHOOSE_ONE --train 4x2

MovieLens users are imported as accounts that cannot log in (they have no
password); their ratings train the model. --reset deletes an existing database first.
"""
import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from werkzeug.security import generate_password_hash  # noqa: E402

from app import db  # noqa: E402
from app.config import Config  # noqa: E402

ML100K_GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
                 "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
                 "War", "Western"]
YEAR = re.compile(r"\((\d{4})\)\s*$")


def read_lines(path):
    # MovieLens 1m/100k files are Latin-1; newer CSV files are UTF-8.
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return [line for line in text.splitlines() if line.strip()]


def parse_movies(path):
    import csv
    lines = read_lines(path)
    movies = []
    if "::" in lines[0]:                       # ml-1m / ml-10m movies.dat
        for line in lines:
            mid, title, genres = line.split("::")[:3]
            movies.append((int(mid), title, genres))
    elif "|" in lines[0]:                      # ml-100k u.item
        for line in lines:
            f = line.split("|")
            flags = f[5:24]
            genres = "|".join(g for g, on in zip(ML100K_GENRES, flags) if on == "1")
            movies.append((int(f[0]), f[1], genres))
    else:                                      # movies.csv
        for row in csv.reader(lines):
            if not row[0].isdigit():
                continue
            movies.append((int(row[0]), row[1], row[2] if len(row) > 2 else ""))
    out = []
    for mid, title, genres in movies:
        m = YEAR.search(title)
        out.append((mid, title.strip(), int(m.group(1)) if m else None, genres))
    return out


def parse_ratings(path):
    for n, line in enumerate(read_lines(path), 1):
        if "::" in line:
            f = line.split("::")
        elif "\t" in line:
            f = line.split("\t")
        else:
            f = line.split(",")
        try:
            yield int(f[0]), int(f[1]), float(f[2])
        except (ValueError, IndexError):
            if n == 1:
                continue  # CSV header
            raise SystemExit(f"{path}:{n}: could not read user, movie and rating")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--movies", required=True)
    ap.add_argument("--admin-user", default="admin")
    ap.add_argument("--admin-password", required=True)
    ap.add_argument("--reset", action="store_true", help="delete the existing database first")
    ap.add_argument("--train", default="", help="train a first model, e.g. 4x2 (processes x threads)")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.05)
    args = ap.parse_args()
    if len(args.admin_password) < 8:
        raise SystemExit("--admin-password must have at least 8 characters")

    path = Config.DB_PATH
    if path.exists() and not args.reset:
        # Starting run.py before setup leaves an empty database; that one can be filled without --reset.
        probe = db.connect(path)
        db.init(probe)
        empty = probe.execute("SELECT COUNT(*) FROM movies").fetchone()[0] == 0 and \
            probe.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        probe.close()
        if empty:
            args.reset = True
    if path.exists():
        if not args.reset:
            raise SystemExit(f"{path} already exists; add --reset to rebuild it")
        for suffix in ("", "-wal", "-shm"):
            Path(str(path) + suffix).unlink(missing_ok=True)
    con = db.connect(path)
    db.init(con)

    t = time.time()
    movies = parse_movies(args.movies)
    con.executemany("INSERT INTO movies(id, title, year, genres) VALUES(?, ?, ?, ?)", movies)
    print(f"movies: {len(movies)}")

    known = {m[0] for m in movies}
    stamp = db.now()
    users, batch, n, skipped = set(), [], 0, 0
    for u, m, r in parse_ratings(args.ratings):
        if m not in known or not (0.5 <= r <= 5):
            skipped += 1
            continue
        if u not in users:
            users.add(u)
            con.execute("INSERT INTO users(id, username, password_hash, source, created_at) "
                        "VALUES(?, ?, NULL, 'movielens', ?)", (u, f"ml_{u}", stamp))
        batch.append((u, m, r, stamp))
        if len(batch) >= 50000:
            con.executemany("INSERT INTO ratings(user_id, movie_id, stars, rated_at) VALUES(?, ?, ?, ?)", batch)
            n += len(batch)
            batch = []
    con.executemany("INSERT INTO ratings(user_id, movie_id, stars, rated_at) VALUES(?, ?, ?, ?)", batch)
    n += len(batch)
    con.execute("UPDATE movies SET num_ratings = (SELECT COUNT(*) FROM ratings r WHERE r.movie_id = movies.id), "
                "avg_rating = (SELECT AVG(stars) FROM ratings r WHERE r.movie_id = movies.id)")
    con.execute("INSERT INTO users(username, password_hash, is_admin, source, created_at) VALUES(?, ?, 1, 'app', ?)",
                (args.admin_user, generate_password_hash(args.admin_password), stamp))
    con.commit()
    print(f"ratings: {n} from {len(users)} MovieLens users ({skipped} skipped) in {time.time() - t:.1f}s")
    print(f"admin account: {args.admin_user}")

    if args.train:
        from app.engine_client import EngineClient, TrainingManager
        p, th = (int(x) for x in args.train.lower().split("x"))
        cfg = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
        trainer = TrainingManager(cfg, EngineClient(cfg))
        trainer.start(p, th, args.k, args.iters, args.lam)
        shown = 0
        while trainer.busy():
            s = trainer.snapshot()
            for it in s["iterations"][shown:]:
                print(f"  iter {it['iter']:2d}  test RMSE {it['test_rmse']:.4f}")
            shown = len(s["iterations"])
            time.sleep(0.5)
        s = trainer.snapshot()
        for it in s["iterations"][shown:]:
            print(f"  iter {it['iter']:2d}  test RMSE {it['test_rmse']:.4f}")
        if s["state"] != "done":
            raise SystemExit("training failed: " + s.get("message", ""))
        print(f"first model trained in {s['total_s']:.2f}s on {p} x {th}, test RMSE {s['test_rmse']:.4f}")
    con.close()
    print("\nStart the app with:  python run.py   then open http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
