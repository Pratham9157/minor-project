"""Backend settings (env-overridable)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # foot_analysis_pipeline/
DATA_DIR = Path(os.environ.get("FA_DATA_DIR", ROOT / "backend" / "data"))
STORAGE_DIR = DATA_DIR / "storage"
DB_URL = os.environ.get("FA_DB_URL", f"sqlite:///{(DATA_DIR / 'app.db').as_posix()}")
MODEL_DIR = os.environ.get("FA_MODEL_DIR", str(ROOT / "models"))
TOKEN_TTL_MIN = int(os.environ.get("FA_TOKEN_TTL_MIN", "480"))
MAX_UPLOAD_MB = int(os.environ.get("FA_MAX_UPLOAD_MB", "50"))
ALLOWED_EXT = {".xlsx", ".xlsm", ".csv", ".txt", ".npy", ".nii"}

DATA_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def _secret() -> str:
    env = os.environ.get("FA_SECRET_KEY")
    if env:
        return env
    f = DATA_DIR / ".secret_key"
    if not f.exists():
        f.write_text(secrets.token_urlsafe(48))
    return f.read_text().strip()


SECRET_KEY = _secret()
