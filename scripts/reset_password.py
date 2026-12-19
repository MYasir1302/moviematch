"""Reset the password of a MovieMatch account from the command line.

Use it when the admin has forgotten their own password (viewers can be reset
from the Admin page). Only someone with access to this computer can run it.

Usage (from the repository root):
    python scripts/reset_password.py admin
    python scripts/reset_password.py safa --password NEW_PASSWORD
Without --password the script asks for the new password without showing it.
"""
import argparse
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from werkzeug.security import generate_password_hash  # noqa: E402

from app import db  # noqa: E402
from app.config import Config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("username")
    ap.add_argument("--password", help="the new password (asked for if left out)")
    args = ap.parse_args()

    if not Config.DB_PATH.exists():
        raise SystemExit(f"No database at {Config.DB_PATH}; run start_demo.bat or scripts/setup_app.py first.")
    con = db.connect(Config.DB_PATH)
    row = con.execute("SELECT id, source FROM users WHERE username = ?", (args.username,)).fetchone()
    if row is None:
        names = [r[0] for r in con.execute("SELECT username FROM users WHERE source = 'app' ORDER BY username")]
        raise SystemExit(f"No account called '{args.username}'. Accounts: {', '.join(names) or 'none'}")
    if row["source"] != "app":
        raise SystemExit(f"'{args.username}' is an imported MovieLens user; those accounts cannot log in.")

    password = args.password
    if password is None:
        password = getpass.getpass("New password (8 or more characters): ")
        if getpass.getpass("Type it again: ") != password:
            raise SystemExit("The two passwords do not match; nothing was changed.")
    if len(password) < 8:
        raise SystemExit("The password must have at least 8 characters; nothing was changed.")

    con.execute("UPDATE users SET password_hash = ? WHERE id = ?", (generate_password_hash(password), row["id"]))
    con.commit()
    con.close()
    print(f"Password for '{args.username}' changed. It works at the next login; the app does not need restarting.")


if __name__ == "__main__":
    main()
