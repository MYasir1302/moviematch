"""End-to-end tests of the MovieMatch web app with the real engine.

Builds a fresh database from data/sample in a temporary folder, trains a model
through the app, and exercises every page and the rating API.
Run from the repository root after building the engines:
    python -m unittest tests.test_app -v
On Linux set MM_MPIEXEC="mpirun --oversubscribe" first.
"""
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = tempfile.mkdtemp(prefix="mm_app_test_")
os.environ["MM_INSTANCE"] = TMP
os.environ["MM_MODELS"] = str(Path(TMP) / "models")
os.environ["MM_SECRET_KEY"] = "test-secret"

ADMIN_PW = "adminpass123"


def setUpModule():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "setup_app.py"), "--ratings",
                        str(ROOT / "data" / "sample" / "ratings.csv"), "--movies",
                        str(ROOT / "data" / "sample" / "movies.csv"), "--admin-password", ADMIN_PW],
                       capture_output=True, text=True, env=os.environ.copy())
    if r.returncode != 0:
        raise RuntimeError("setup_app.py failed:\n" + r.stdout + r.stderr)


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        from app import create_app
        cls.app = create_app({"TESTING": True})

    def client_with_token(self):
        c = self.app.test_client()
        page = c.get("/login").get_data(as_text=True)
        token = re.search(r'name="csrf-token" content="([0-9a-f]+)"', page).group(1)
        return c, token

    def login(self, username, password, mode="login"):
        c, token = self.client_with_token()
        r = c.post("/login", data={"username": username, "password": password, "mode": mode, "csrf": token})
        # Logging in starts a new session with a new form token, as a browser sees on the next page.
        page = c.get("/search").get_data(as_text=True)
        m = re.search(r'name="csrf-token" content="([0-9a-f]+)"', page)
        return c, (m.group(1) if m else token), r

    def rate(self, c, token, movie, stars):
        return c.post("/api/rate", json={"movie_id": movie, "stars": stars}, headers={"X-CSRF-Token": token})

    def train_and_wait(self, c, token, processes=2, threads=1):
        r = c.post("/admin/train", data={"processes": processes, "threads": threads, "k": 20, "iters": 5,
                                         "lambda": 0.05, "csrf": token})
        self.assertEqual(r.status_code, 302)
        for _ in range(240):
            s = c.get("/admin/status").get_json()
            if s["state"] in ("done", "failed"):
                return s
            time.sleep(0.25)
        self.fail("training did not finish in 60 s")

    # --- accounts and security -------------------------------------------------

    def test_01_signup_rules(self):
        _, _, r = self.login("ab", "longenough", mode="signup")
        self.assertIn("3-30 letters", r.get_data(as_text=True))
        _, _, r = self.login("newuser", "short", mode="signup")
        self.assertIn("at least 8", r.get_data(as_text=True))
        _, _, r = self.login("ml_7", "longenough", mode="signup")
        self.assertIn("reserved", r.get_data(as_text=True))
        _, _, r = self.login("admin", "longenough", mode="signup")
        self.assertIn("taken", r.get_data(as_text=True))

    def test_02_login_errors_do_not_say_which_field(self):
        for user, pw in (("admin", "wrongpassword"), ("nobody", "whatever1"), ("ml_7", "anything1")):
            _, _, r = self.login(user, pw)
            self.assertIn("Wrong username or password.", r.get_data(as_text=True))

    def test_03_post_without_token_is_rejected(self):
        c = self.app.test_client()
        self.assertEqual(c.post("/login", data={"username": "admin", "password": ADMIN_PW}).status_code, 400)
        c, token, _ = self.login("admin", ADMIN_PW)
        self.assertEqual(c.post("/api/rate", json={"movie_id": 1, "stars": 4}).status_code, 400)

    def test_04_pages_need_login_and_admin_needs_admin(self):
        c = self.app.test_client()
        for path in ("/picks", "/search", "/ratings", "/onboarding", "/admin"):
            r = c.get(path)
            self.assertEqual(r.status_code, 302, path)
            self.assertIn("/login", r.headers["Location"])
        c, token, _ = self.login("viewer01", "viewerpass1", mode="signup")
        self.assertEqual(c.get("/admin").status_code, 403)
        self.assertEqual(c.post("/admin/train", data={"csrf": token}).status_code, 403)

    # --- ratings ---------------------------------------------------------------

    def test_05_rating_api_validation(self):
        c, token, _ = self.login("viewer02", "viewerpass2", mode="signup")
        self.assertEqual(self.rate(c, token, 1, 7).status_code, 400)
        self.assertEqual(self.rate(c, token, 1, 3.3).status_code, 400)
        self.assertEqual(self.rate(c, token, 999999, 4).status_code, 404)
        self.assertEqual(self.rate(c, token, "abc", 4).status_code, 400)
        r = self.rate(c, token, 1, 4.5)
        self.assertTrue(r.get_json()["ok"])
        self.assertEqual(r.get_json()["count"], 1)
        self.assertEqual(self.rate(c, token, 1, 3).get_json()["count"], 1)  # update, not a second rating
        self.assertEqual(self.rate(c, token, 1, 0).get_json()["count"], 0)  # remove

    def test_06_new_user_flow_onboarding_to_picks(self):
        c, token, r = self.login("viewer03", "viewerpass3", mode="signup")
        self.assertIn("/onboarding", r.headers["Location"])
        page = c.get("/onboarding").get_data(as_text=True)
        movie_ids = [int(x) for x in re.findall(r'data-movie="(\d+)"', page)]
        self.assertEqual(len(movie_ids), 20)
        self.assertIn('class="btn off"', page.replace("btn  off", "btn off"))  # locked before 5 ratings
        self.assertEqual(c.get("/picks").status_code, 302)  # too few ratings: back to onboarding
        for m, s in zip(movie_ids[:5], (5, 4, 1, 5, 2)):
            self.rate(c, token, m, s)

        # Train through the admin page (one run shared by the next tests).
        a, atoken, _ = self.login("admin", ADMIN_PW)
        s = self.train_and_wait(a, atoken)
        self.assertEqual(s["state"], "done", s.get("message"))
        self.assertEqual(len(s["iterations"]), 5)

        page = c.get("/picks").get_data(as_text=True)
        self.assertIn("Your top 10", page)
        self.assertEqual(page.count('class="rank"'), 10)
        more = c.get("/picks?n=20").get_data(as_text=True)
        self.assertEqual(more.count('class="rank"'), 20)
        self.assertIn("Because you liked", page)
        self.assertIn("Users like you also liked", page)
        # Movies the user rated never appear in their picks.
        top_titles = re.findall(r"<h3>([^<]+)</h3>", page)
        rated_titles = re.findall(r"<strong>([^<]+)</strong>", c.get("/ratings").get_data(as_text=True))
        self.assertFalse(set(top_titles) & set(rated_titles))

    def test_07_search(self):
        c, token, _ = self.login("viewer04", "viewerpass4", mode="signup")
        page = c.get("/search?q=Movie+12").get_data(as_text=True)
        self.assertIn("results", page)
        self.assertIn("Synthetic Movie 12 ", page)
        page = c.get("/search?q=zzzz-no-such").get_data(as_text=True)
        self.assertIn("No movies match", page)
        page = c.get("/search?year=19x4").get_data(as_text=True)
        self.assertIn("four digits", page)
        page = c.get("/search?q=%25").get_data(as_text=True)  # a literal % must not match everything
        self.assertIn("No movies match", page)
        page = c.get("/search").get_data(as_text=True)  # no filters: every movie, paged
        self.assertIn("of 1200 movies, most rated first", page)
        self.assertEqual(page.count("data-movie="), 25)
        page = c.get("/search?genre=Drama&page=2").get_data(as_text=True)
        self.assertIn('aria-current="page">2<', page)

    def test_08_my_ratings_page(self):
        c, token, _ = self.login("viewer05", "viewerpass5", mode="signup")
        self.rate(c, token, 3, 4)
        self.rate(c, token, 4, 2)
        page = c.get("/ratings?sort=title").get_data(as_text=True)
        self.assertEqual(page.count("data-remove="), 2)
        self.assertIn('class="on">Title', page)

    def test_09_admin_history_and_failed_run_keeps_model(self):
        a, token, _ = self.login("admin", ADMIN_PW)
        page = a.get("/admin").get_data(as_text=True)
        self.assertIn("Run history", page)
        self.assertIn("Active", page)
        r = a.post("/admin/train", data={"processes": 3, "threads": 1, "k": 20, "iters": 5, "lambda": 0.05,
                                         "csrf": token}, follow_redirects=True)
        self.assertIn("choose 1, 2, 4, 6, 8 or 10 processes", r.get_data(as_text=True))
        # A run whose engine fails must leave the previous model active (NFR-5).
        trainer = self.app.extensions["mm_trainer"]
        good_engine = trainer.client.engine
        before = a.get("/admin").get_data(as_text=True).count('tag good">Active')
        broken = Path(TMP) / ("broken.exe" if os.name == "nt" else "broken.sh")
        broken.write_text("exit 1\n")
        broken.chmod(0o755)
        trainer.client.engine = broken
        try:
            s = self.train_and_wait(a, token, processes=1, threads=1)
        finally:
            trainer.client.engine = good_engine
        self.assertEqual(s["state"], "failed")
        page = a.get("/admin").get_data(as_text=True)
        self.assertIn("Failed: old model kept", page)
        self.assertEqual(page.count('tag good">Active'), before)

    def test_10_admin_sees_accounts_and_their_ratings(self):
        c, token, _ = self.login("viewer10", "viewerpass10", mode="signup")
        self.rate(c, token, 3, 4.5)
        self.assertEqual(c.get("/admin/users/1").status_code, 403)
        a, _, _ = self.login("admin", ADMIN_PW)
        page = a.get("/admin").get_data(as_text=True)
        self.assertIn("Accounts", page)
        self.assertIn("viewer10", page)
        self.assertNotIn("scrypt:", page)
        self.assertNotIn("pbkdf2:", page)
        uid = re.search(r'href="/admin/users/(\d+)"><strong>viewer10<', page).group(1)
        detail = a.get(f"/admin/users/{uid}").get_data(as_text=True)
        self.assertIn("1 rating<", detail)
        self.assertIn("★ 4.5", detail)
        self.assertEqual(a.get("/admin/users/999999").status_code, 404)

    # --- passwords -------------------------------------------------------------

    def test_11_change_own_password(self):
        c, token, _ = self.login("viewer11", "oldpassword1", mode="signup")
        bad = [({"current": "wrongpass1", "new": "newpassword1", "confirm": "newpassword1"}, "current password is wrong"),
               ({"current": "oldpassword1", "new": "short", "confirm": "short"}, "at least 8 characters"),
               ({"current": "oldpassword1", "new": "newpassword1", "confirm": "different1"}, "do not match")]
        for form, msg in bad:
            page = c.post("/account", data={**form, "csrf": token}).get_data(as_text=True)
            self.assertIn(msg, page)
        r = c.post("/account", data={"current": "oldpassword1", "new": "newpassword1", "confirm": "newpassword1",
                                     "csrf": token}, follow_redirects=True)
        self.assertIn("password has been changed", r.get_data(as_text=True))
        self.assertEqual(self.login("viewer11", "oldpassword1")[2].status_code, 200)  # form shown again: refused
        self.assertEqual(self.login("viewer11", "newpassword1")[2].status_code, 302)

    def test_12_admin_resets_a_forgotten_password(self):
        v, vtoken, _ = self.login("viewer12", "forgotten12", mode="signup")
        uid = self.app_user_id("viewer12")
        self.assertEqual(v.post(f"/admin/users/{uid}/password",
                                data={"new": "x" * 8, "confirm": "x" * 8, "csrf": vtoken}).status_code, 403)
        a, token, _ = self.login("admin", ADMIN_PW)
        r = a.post(f"/admin/users/{uid}/password", data={"new": "resetpass12", "confirm": "nomatch12", "csrf": token})
        self.assertEqual(r.status_code, 400)
        r = a.post(f"/admin/users/{uid}/password", data={"new": "resetpass12", "confirm": "resetpass12",
                                                         "csrf": token}, follow_redirects=True)
        self.assertIn("Password for viewer12 has been reset", r.get_data(as_text=True))
        self.assertEqual(self.login("viewer12", "forgotten12")[2].status_code, 200)
        self.assertEqual(self.login("viewer12", "resetpass12")[2].status_code, 302)
        ml = self.app_user_id("ml_1")
        self.assertEqual(a.post(f"/admin/users/{ml}/password",
                                data={"new": "x" * 8, "confirm": "x" * 8, "csrf": token}).status_code, 400)

    def test_13_reset_script_for_a_forgotten_admin_password(self):
        script = str(ROOT / "scripts" / "reset_password.py")
        run = lambda *a: subprocess.run([sys.executable, script, *a], capture_output=True, text=True,
                                        env=os.environ.copy())
        self.assertNotEqual(run("nobody_here", "--password", "whatever12").returncode, 0)
        self.assertNotEqual(run("admin", "--password", "short").returncode, 0)
        r = run("admin", "--password", "brandnew123")
        self.assertEqual(r.returncode, 0, r.stderr)
        try:
            self.assertEqual(self.login("admin", ADMIN_PW)[2].status_code, 200)
            self.assertEqual(self.login("admin", "brandnew123")[2].status_code, 302)
        finally:
            run("admin", "--password", ADMIN_PW)  # later tests log in with the original password

    def app_user_id(self, username):
        import sqlite3
        con = sqlite3.connect(Path(TMP) / "moviematch.sqlite3")
        try:
            return con.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()[0]
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
