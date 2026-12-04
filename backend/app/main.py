"""FastAPI application: `uvicorn backend.app.main:app` from the foot_analysis_pipeline/ folder."""
from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from .config import DATA_DIR, ROOT
from .db import Base, SessionLocal, engine
from .models import User
from .routes import api
from .security import hash_password

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("fa")

app = FastAPI(title="Foot Analysis API", version="0.1.0",
              description="Plantar-pressure based DFU risk analysis and custom insole suggestion (research prototype).")
app.include_router(api)

FRONTEND = ROOT / "frontend"
if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html")


@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok"}


def bootstrap():
    """Create tables and the first admin account (credentials from env or written once to a local file)."""
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        if db.scalar(select(User).limit(1)) is None:
            email = os.environ.get("FA_ADMIN_EMAIL", "admin@example.com")
            pw = os.environ.get("FA_ADMIN_PASSWORD") or secrets.token_urlsafe(12)
            db.add(User(email=email, full_name="Administrator", password_hash=hash_password(pw), role="admin"))
            db.commit()
            if not os.environ.get("FA_ADMIN_PASSWORD"):
                f = DATA_DIR / "initial_admin_credentials.txt"
                f.write_text(f"email: {email}\npassword: {pw}\nChange this password after first login and delete this file.\n")
                log.warning("Created initial admin %s; password written to %s", email, f)


bootstrap()
