"""SQLite storage for MovieMatch: users, movies, ratings, training runs and settings."""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT,                       -- NULL for imported MovieLens users (cannot log in)
    is_admin      INTEGER NOT NULL DEFAULT 0,
    source        TEXT    NOT NULL DEFAULT 'app',
    created_at    TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS movies (
    id          INTEGER PRIMARY KEY,          -- the MovieLens movie id
    title       TEXT    NOT NULL,
    year        INTEGER,
    genres      TEXT    NOT NULL DEFAULT '',  -- '|' separated, as in MovieLens
    num_ratings INTEGER NOT NULL DEFAULT 0,
    avg_rating  REAL
);
CREATE TABLE IF NOT EXISTS ratings (
    user_id  INTEGER NOT NULL REFERENCES users(id),
    movie_id INTEGER NOT NULL REFERENCES movies(id),
    stars    REAL    NOT NULL CHECK (stars >= 0.5 AND stars <= 5),
    rated_at TEXT    NOT NULL,
    PRIMARY KEY (user_id, movie_id)
);
CREATE INDEX IF NOT EXISTS ratings_movie ON ratings(movie_id);
CREATE TABLE IF NOT EXISTS training_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ratings     INTEGER,
    processes   INTEGER NOT NULL,
    threads     INTEGER NOT NULL,
    k           INTEGER NOT NULL,
    iters       INTEGER NOT NULL,
    lambda      REAL    NOT NULL,
    total_s     REAL,
    comm_s      REAL,
    user_s      REAL,
    item_s      REAL,
    test_rmse   REAL,
    status      TEXT    NOT NULL,             -- running, done or failed
    message     TEXT,
    model_dir   TEXT,
    data_path   TEXT,
    started_at  TEXT    NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")  # the training thread and web requests share the file
    return con


def init(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    con.commit()


def get_setting(con, key, default=None):
    row = con.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(con, key, value) -> None:
    con.execute("INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)))
    con.commit()


def active_run(con):
    """The training run whose model the app uses, or None."""
    run_id = get_setting(con, "active_run")
    if not run_id:
        return None
    return con.execute("SELECT * FROM training_runs WHERE id = ? AND status = 'done'", (int(run_id),)).fetchone()


def user_ratings(con, user_id):
    return con.execute("SELECT movie_id, stars FROM ratings WHERE user_id = ?", (user_id,)).fetchall()
