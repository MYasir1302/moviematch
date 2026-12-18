"""MovieMatch web app settings. Every path can be overridden with an environment variable."""
import os
import secrets
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTANCE = Path(os.environ.get("MM_INSTANCE", ROOT / "instance"))
EXE = ".exe" if os.name == "nt" else ""


def _secret_key() -> str:
    """Read the session key from instance/secret_key, creating it on first run."""
    if os.environ.get("MM_SECRET_KEY"):
        return os.environ["MM_SECRET_KEY"]
    INSTANCE.mkdir(parents=True, exist_ok=True)
    path = INSTANCE / "secret_key"
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip()


class Config:
    SECRET_KEY = _secret_key()
    DB_PATH = Path(os.environ.get("MM_DB", INSTANCE / "moviematch.sqlite3"))
    ENGINE = Path(os.environ.get("MM_ENGINE", ROOT / "build" / f"mm_engine{EXE}"))
    # Command that starts MPI jobs; e.g. MM_MPIEXEC="mpirun --oversubscribe" on Linux.
    MPIEXEC = shlex.split(os.environ.get("MM_MPIEXEC", "mpiexec"), posix=os.name != "nt")
    MODELS_DIR = Path(os.environ.get("MM_MODELS", ROOT / "models" / "app"))
    WORK_DIR = INSTANCE / "work"
    QUERY_THREADS = int(os.environ.get("MM_QUERY_THREADS", "4"))
    ENGINE_TIMEOUT_S = 60
    MIN_RATINGS = 5        # ratings needed before recommendations unlock (FR-3)
    PAGE_SIZE = 25         # search results per page
    MIN_MOVIE_RATINGS = 20 # picks skip movies rated by fewer people: their predictions are unreliable
    MAX_PICKS = 50
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
