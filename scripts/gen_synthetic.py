"""Generate a synthetic rating dataset in MovieLens ratings.csv format.

Ratings come from hidden low-rank user and movie factors plus noise, so the
ALS engine should recover them: test RMSE should approach the noise level.
Every user gets at least --min-per-user ratings, like MovieLens, and movie
popularity is skewed so a few movies have many ratings and most have few.

Usage:
    python scripts/gen_synthetic.py --users 600 --movies 1200 --ratings 60000 --out data/sample
Writes ratings.csv and movies.csv into --out. Pure Python, no numpy needed.
"""
import argparse
import csv
import math
import os
import random


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=600)
    ap.add_argument("--movies", type=int, default=1200)
    ap.add_argument("--ratings", type=int, default=60000, help="target number of ratings")
    ap.add_argument("--rank", type=int, default=5, help="rank of the hidden factors")
    ap.add_argument("--noise", type=float, default=0.4, help="std. dev. of rating noise")
    ap.add_argument("--min-per-user", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/sample")
    args = ap.parse_args()

    if args.ratings < args.users * args.min_per_user:
        raise SystemExit("--ratings must be at least users * min-per-user")
    if args.ratings > args.users * args.movies // 2:
        raise SystemExit("--ratings is too large for this many users and movies")

    rng = random.Random(args.seed)
    r = args.rank
    users = [[rng.gauss(0, 1) / math.sqrt(r) for _ in range(r)] for _ in range(args.users)]
    movies = [[rng.gauss(0, 1) / math.sqrt(r) for _ in range(r)] for _ in range(args.movies)]
    movie_bias = [rng.gauss(0, 0.35) for _ in range(args.movies)]

    # Zipf-like popularity: movie j is chosen with weight 1 / (j + 10).
    weights = [1.0 / (j + 10) for j in range(args.movies)]
    cum = []
    acc = 0.0
    for w in weights:
        acc += w
        cum.append(acc)

    def pick_movie():
        x = rng.random() * acc
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    # Heavy-tailed activity: a few users rate many movies, most rate few.
    extra_total = args.ratings - args.users * args.min_per_user
    activity = [rng.paretovariate(1.5) for _ in range(args.users)]
    s = sum(activity)
    per_user = [args.min_per_user + int(extra_total * a / s) for a in activity]
    per_user = [min(n, args.movies // 2) for n in per_user]

    os.makedirs(args.out, exist_ok=True)
    count = 0
    ts = 1_700_000_000
    with open(os.path.join(args.out, "ratings.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        for u in range(args.users):
            seen = set()
            while len(seen) < per_user[u]:
                seen.add(pick_movie())
            for m in sorted(seen):
                score = 3.5 + movie_bias[m] + 1.2 * sum(a * b for a, b in zip(users[u], movies[m]))
                score += rng.gauss(0, args.noise)
                stars = min(5.0, max(0.5, round(score * 2) / 2))
                w.writerow([u + 1, m + 1, f"{stars:.1f}", ts + count])
                count += 1

    genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Thriller", "Animation", "Crime"]
    with open(os.path.join(args.out, "movies.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "title", "genres"])
        for m in range(args.movies):
            year = 1950 + (m * 37) % 70
            w.writerow([m + 1, f"Synthetic Movie {m + 1} ({year})", genres[m % len(genres)]])

    print(f"wrote {count} ratings for {args.users} users and {args.movies} movies to {args.out}")


if __name__ == "__main__":
    main()
