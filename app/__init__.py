"""MovieMatch web app (Phase 4): Flask front end for the parallel recommendation engine."""
import secrets
from functools import wraps

from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from . import db
from .config import Config
from .engine_client import EngineClient, EngineError, TrainingManager

VALID_STARS = {x / 2 for x in range(1, 11)}  # 0.5, 1.0, ..., 5.0


def create_app(overrides=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)

    con = db.connect(app.config["DB_PATH"])
    db.init(con)
    con.close()
    # A run left 'running' by a stopped server can never finish.
    con = db.connect(app.config["DB_PATH"])
    con.execute("UPDATE training_runs SET status = 'failed', message = 'server stopped during training' "
                "WHERE status = 'running'")
    con.commit()
    con.close()

    client = EngineClient(app.config)
    trainer = TrainingManager(app.config, client)
    app.extensions["mm_client"] = client
    app.extensions["mm_trainer"] = trainer

    # ------------------------------------------------------------ helpers

    def get_db():
        if "db" not in g:
            g.db = db.connect(app.config["DB_PATH"])
        return g.db

    @app.teardown_appcontext
    def close_db(_exc):
        con = g.pop("db", None)
        if con is not None:
            con.close()

    def current_user():
        uid = session.get("user_id")
        if uid is None:
            return None
        if "user" not in g:
            g.user = get_db().execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        return g.user

    def login_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if current_user() is None:
                return redirect(url_for("login", next=request.path))
            return view(*a, **kw)
        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            user = current_user()
            if user is None:
                return redirect(url_for("login", next=request.path))
            if not user["is_admin"]:
                abort(403)
            return view(*a, **kw)
        return wrapped

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    @app.before_request
    def check_csrf():
        # Every state-changing request must carry the session's token (form field or header).
        if request.method == "POST":
            sent = request.form.get("csrf") or request.headers.get("X-CSRF-Token")
            if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
                abort(400, "invalid or missing form token; reload the page and try again")

    @app.context_processor
    def inject():
        return {"user": current_user(), "csrf_token": csrf_token}

    @app.template_filter("genres")
    def genres_filter(s):
        return ", ".join((s or "").split("|"))

    def movie_map(ids):
        if not ids:
            return {}
        q = ",".join("?" * len(ids))
        rows = get_db().execute(f"SELECT * FROM movies WHERE id IN ({q})", list(ids)).fetchall()
        return {r["id"]: r for r in rows}

    def rating_count(uid):
        return get_db().execute("SELECT COUNT(*) FROM ratings WHERE user_id = ?", (uid,)).fetchone()[0]

    def popular(uid, limit, offset=0):
        """Most-rated movies with this user's stars (None if not rated)."""
        return get_db().execute(
            "SELECT m.*, r.stars AS my_stars FROM movies m "
            "LEFT JOIN ratings r ON r.movie_id = m.id AND r.user_id = ? "
            "ORDER BY m.num_ratings DESC, m.id LIMIT ? OFFSET ?", (uid, limit, offset)).fetchall()

    # ---------------------------------------------------------- account

    @app.route("/")
    def index():
        return redirect(url_for("picks") if current_user() else url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        mode = request.args.get("mode", "login")
        error = None
        if request.method == "POST":
            mode = request.form.get("mode", "login")
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            con = get_db()
            if mode == "signup":
                if not (3 <= len(username) <= 30) or not username.replace("_", "").isalnum():
                    error = "Username must be 3-30 letters, digits or underscores."
                elif username.startswith("ml_"):
                    error = "Usernames starting with ml_ are reserved."
                elif len(password) < 8:
                    error = "Password must have at least 8 characters."
                elif con.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                    error = "That username is taken."
                else:
                    cur = con.execute(
                        "INSERT INTO users(username, password_hash, source, created_at) VALUES(?, ?, 'app', ?)",
                        (username, generate_password_hash(password), db.now()))
                    con.commit()
                    session.clear()
                    session["user_id"] = cur.lastrowid
                    return redirect(url_for("onboarding"))
            else:
                row = con.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
                if row is None or not row["password_hash"] or not check_password_hash(row["password_hash"], password):
                    error = "Wrong username or password."  # never say which one was wrong
                else:
                    session.clear()
                    session["user_id"] = row["id"]
                    nxt = request.args.get("next", "")
                    if nxt.startswith("/") and not nxt.startswith("//"):
                        return redirect(nxt)
                    return redirect(url_for("picks"))
        no_data = get_db().execute("SELECT COUNT(*) FROM movies").fetchone()[0] == 0
        return render_template("login.html", mode=mode, error=error, no_data=no_data,
                               username=request.form.get("username", ""))

    def password_problem(new, confirm):
        if len(new) < 8:
            return "The new password must have at least 8 characters."
        if new != confirm:
            return "The two new passwords do not match."
        return None

    @app.route("/account", methods=["GET", "POST"])
    @login_required
    def account():
        user = current_user()
        error = None
        if request.method == "POST":
            current = request.form.get("current", "")
            new, confirm = request.form.get("new", ""), request.form.get("confirm", "")
            if not check_password_hash(user["password_hash"], current):
                error = "Your current password is wrong."
            else:
                error = password_problem(new, confirm)
            if error is None:
                con = get_db()
                con.execute("UPDATE users SET password_hash = ? WHERE id = ?", (generate_password_hash(new), user["id"]))
                con.commit()
                flash("Your password has been changed.", "ok")
                return redirect(url_for("account"))
        return render_template("account.html", error=error, count=rating_count(user["id"]))

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # ------------------------------------------------------------ pages

    @app.route("/onboarding")
    @login_required
    def onboarding():
        uid = current_user()["id"]
        shown = min(max(request.args.get("shown", 20, type=int), 20), 200)
        return render_template("onboarding.html", movies=popular(uid, shown), count=rating_count(uid),
                               need=app.config["MIN_RATINGS"], shown=shown)

    @app.route("/picks")
    @login_required
    def picks():
        uid = current_user()["id"]
        con = get_db()
        ratings = db.user_ratings(con, uid)
        if len(ratings) < app.config["MIN_RATINGS"]:
            return redirect(url_for("onboarding"))
        run = db.active_run(con)
        top, alike, error = [], [], None
        n = min(max(request.args.get("n", 10, type=int), 10), app.config["MAX_PICKS"])
        if run is None:
            error = "The model has not been trained yet. An admin can train it on the Admin page."
        else:
            try:
                # Ask for extra and drop rarely rated movies: with only a few ratings their factors are
                # guesses, and they would crowd the top of the list.
                items = client.recommend(run, uid, ratings, top=n * 4 + 20)
                movies = movie_map({x["movie"] for x in items} | {x["because"] for x in items if x["because"]})
                for x in items:
                    m = movies.get(x["movie"])
                    if m is None or m["num_ratings"] < app.config["MIN_MOVIE_RATINGS"]:
                        continue
                    top.append({"movie": m, "score": x["score"], "because": movies.get(x["because"])})
                    if len(top) == n:
                        break
                liked = client.similar(run, uid, ratings, top=5)
                lm = movie_map({x["movie"] for x in liked})
                alike = [{"movie": lm[x["movie"]], "fans": x["fans"], "avg": x["avg"]} for x in liked
                         if x["movie"] in lm]
            except EngineError as e:
                error = f"Recommendations are unavailable: {e}"
        fallback = []
        if error:
            fallback = [m for m in popular(uid, 40) if m["my_stars"] is None][:10]
        return render_template("picks.html", top=top, alike=alike, error=error, fallback=fallback, run=run,
                               count=len(ratings), n=n, max_picks=app.config["MAX_PICKS"],
                               min_movie_ratings=app.config["MIN_MOVIE_RATINGS"])

    @app.route("/search")
    @login_required
    def search():
        uid = current_user()["id"]
        q = request.args.get("q", "").strip()
        genre = request.args.get("genre", "").strip()
        year = request.args.get("year", "").strip()
        page = max(request.args.get("page", 1, type=int), 1)
        where, params = [], []
        if q:
            where.append("m.title LIKE ? ESCAPE '\\'")
            params.append("%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
        if genre:
            where.append("('|' || m.genres || '|') LIKE ?")
            params.append(f"%|{genre}|%")
        year_error = None
        if year:
            if year.isdigit() and len(year) == 4:
                where.append("m.year = ?")
                params.append(int(year))
            else:
                year_error = "Year must be four digits, like 1994."
        results, total = [], 0
        searched = bool(q or genre or year)
        if not year_error:  # with no filters this lists every movie, most rated first
            con = get_db()
            cond = ("WHERE " + " AND ".join(where)) if where else ""
            total = con.execute(f"SELECT COUNT(*) FROM movies m {cond}", params).fetchone()[0]
            size = app.config["PAGE_SIZE"]
            results = con.execute(
                f"SELECT m.*, r.stars AS my_stars FROM movies m "
                f"LEFT JOIN ratings r ON r.movie_id = m.id AND r.user_id = ? {cond} "
                f"ORDER BY m.num_ratings DESC, m.title LIMIT ? OFFSET ?",
                [uid, *params, size, (page - 1) * size]).fetchall()
        pages = max(1, -(-total // app.config["PAGE_SIZE"]))
        return render_template("search.html", q=q, genre=genre, year=year, page=page, pages=pages, total=total,
                               results=results, searched=searched, year_error=year_error,
                               genres=app.extensions["mm_genres"], size=app.config["PAGE_SIZE"])

    @app.route("/ratings")
    @login_required
    def my_ratings():
        uid = current_user()["id"]
        sort = request.args.get("sort", "stars")
        order = {"stars": "r.stars DESC, m.title", "title": "m.title", "year": "m.year DESC, m.title",
                 "rated": "r.rated_at DESC, m.title"}.get(sort, "r.stars DESC, m.title")
        rows = get_db().execute(
            f"SELECT m.*, r.stars AS my_stars, r.rated_at FROM ratings r JOIN movies m ON m.id = r.movie_id "
            f"WHERE r.user_id = ? ORDER BY {order}", (uid,)).fetchall()
        return render_template("ratings.html", rows=rows, sort=sort)

    # -------------------------------------------------------------- API

    @app.route("/api/rate", methods=["POST"])
    @login_required
    def api_rate():
        data = request.get_json(silent=True) or {}
        try:
            movie_id = int(data.get("movie_id"))
            stars = float(data.get("stars"))
        except (TypeError, ValueError):
            return jsonify(ok=False, error="movie_id and stars must be numbers"), 400
        if stars != 0 and stars not in VALID_STARS:
            return jsonify(ok=False, error="stars must be 0.5 to 5 in half steps, or 0 to remove"), 400
        con = get_db()
        if not con.execute("SELECT 1 FROM movies WHERE id = ?", (movie_id,)).fetchone():
            return jsonify(ok=False, error="unknown movie"), 404
        uid = current_user()["id"]
        if stars == 0:
            con.execute("DELETE FROM ratings WHERE user_id = ? AND movie_id = ?", (uid, movie_id))
        else:
            con.execute("INSERT INTO ratings(user_id, movie_id, stars, rated_at) VALUES(?, ?, ?, ?) "
                        "ON CONFLICT(user_id, movie_id) DO UPDATE SET stars = excluded.stars, "
                        "rated_at = excluded.rated_at", (uid, movie_id, stars, db.now()))
        con.commit()
        return jsonify(ok=True, stars=stars, count=rating_count(uid), need=app.config["MIN_RATINGS"])

    # ------------------------------------------------------------ admin

    def runs_with_speedup(con):
        runs = [dict(r) for r in con.execute("SELECT * FROM training_runs ORDER BY id DESC LIMIT 30")]
        # Speedup against the latest finished 1 x 1 run on the same data size and settings.
        base = {}
        for r in con.execute("SELECT * FROM training_runs WHERE status = 'done' AND processes = 1 AND threads = 1 "
                             "ORDER BY id"):
            base[(r["ratings"], r["k"], r["iters"])] = r["total_s"]
        for r in runs:
            b = base.get((r["ratings"], r["k"], r["iters"]))
            r["speedup"] = (b / r["total_s"]) if (b and r["total_s"]) else None
        return runs

    @app.route("/admin")
    @admin_required
    def admin():
        con = get_db()
        run = db.active_run(con)
        stats = {
            "users": con.execute("SELECT COUNT(*) FROM users").fetchone()[0],
            "movies": con.execute("SELECT COUNT(*) FROM movies").fetchone()[0],
            "ratings": con.execute("SELECT COUNT(*) FROM ratings").fetchone()[0],
        }
        # Accounts made in the app (imported MovieLens users are only counted; there are thousands).
        accounts = con.execute(
            "SELECT u.id, u.username, u.is_admin, u.created_at, COUNT(r.movie_id) AS n_ratings, "
            "MAX(r.rated_at) AS last_rated FROM users u LEFT JOIN ratings r ON r.user_id = u.id "
            "WHERE u.source = 'app' GROUP BY u.id ORDER BY u.created_at DESC").fetchall()
        imported = con.execute("SELECT COUNT(*) FROM users WHERE source != 'app'").fetchone()[0]
        return render_template("admin.html", runs=runs_with_speedup(con), active=run, status=trainer.snapshot(),
                               stats=stats, accounts=accounts, imported=imported)

    @app.route("/admin/users/<int:uid>")
    @admin_required
    def admin_user(uid):
        con = get_db()
        account = con.execute("SELECT id, username, is_admin, source, created_at FROM users WHERE id = ?",
                              (uid,)).fetchone()
        if account is None:
            abort(404)
        rows = con.execute(
            "SELECT m.title, m.year, m.genres, r.stars, r.rated_at FROM ratings r JOIN movies m ON m.id = r.movie_id "
            "WHERE r.user_id = ? ORDER BY r.rated_at DESC, m.title", (uid,)).fetchall()
        return render_template("admin_user.html", account=account, rows=rows, error=None)

    @app.route("/admin/users/<int:uid>/password", methods=["POST"])
    @admin_required
    def admin_reset_password(uid):
        con = get_db()
        account = con.execute("SELECT id, username, is_admin, source, created_at FROM users WHERE id = ?",
                              (uid,)).fetchone()
        if account is None:
            abort(404)
        if account["source"] != "app":
            abort(400, "imported MovieLens users cannot log in, so they have no password to reset")
        if account["id"] == current_user()["id"]:
            return redirect(url_for("account"))
        error = password_problem(request.form.get("new", ""), request.form.get("confirm", ""))
        if error is None:
            con.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                        (generate_password_hash(request.form["new"]), uid))
            con.commit()
            flash(f"Password for {account['username']} has been reset. Tell them the new password.", "ok")
            return redirect(url_for("admin_user", uid=uid))
        rows = con.execute(
            "SELECT m.title, m.year, m.genres, r.stars, r.rated_at FROM ratings r JOIN movies m ON m.id = r.movie_id "
            "WHERE r.user_id = ? ORDER BY r.rated_at DESC, m.title", (uid,)).fetchall()
        return render_template("admin_user.html", account=account, rows=rows, error=error), 400

    @app.route("/admin/train", methods=["POST"])
    @admin_required
    def admin_train():
        try:
            trainer.start(processes=request.form.get("processes", type=int),
                          threads=request.form.get("threads", type=int),
                          k=request.form.get("k", type=int), iters=request.form.get("iters", type=int),
                          lam=request.form.get("lambda", type=float))
            flash("Training started.", "ok")
        except (EngineError, TypeError) as e:
            flash(str(e) if isinstance(e, EngineError) else "Fill in every setting with a number.", "error")
        return redirect(url_for("admin"))

    @app.route("/admin/status")
    @admin_required
    def admin_status():
        return jsonify(trainer.snapshot())

    # Genre list for the search filter, read once.
    con = db.connect(app.config["DB_PATH"])
    genres = set()
    for (g_,) in con.execute("SELECT genres FROM movies"):
        genres.update(x for x in (g_ or "").split("|") if x and x != "(no genres listed)")
    con.close()
    app.extensions["mm_genres"] = sorted(genres)

    return app
