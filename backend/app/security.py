"""Password hashing (PBKDF2-SHA256, stdlib), JWT access tokens and role-based access control."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from .config import SECRET_KEY, TOKEN_TTL_MIN
from .db import get_db
from .models import AuditLog, User

PBKDF2_ITER = 310_000
oauth2 = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

# Role -> permissions. Admins have everything.
PERMISSIONS = {
    "admin": {"*"},
    "clinician": {"patient:read", "patient:write", "patient:delete", "assessment:read", "assessment:create",
                  "assessment:review", "assessment:delete", "report:read"},
    "technician": {"patient:read", "patient:write", "assessment:read", "assessment:create", "report:read"},
}
ROLES = tuple(PERMISSIONS)


def hash_password(pw: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, PBKDF2_ITER)
    return f"pbkdf2_sha256${PBKDF2_ITER}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        algo, it, salt, dk = stored.split("$")
        new = hashlib.pbkdf2_hmac("sha256", pw.encode(), base64.b64decode(salt), int(it))
        return hmac.compare_digest(new, base64.b64decode(dk))
    except Exception:
        return False


def create_token(user: User) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=TOKEN_TTL_MIN)
    return jwt.encode({"sub": str(user.id), "role": user.role, "exp": exp}, SECRET_KEY, algorithm="HS256")


def current_user(token: str = Depends(oauth2), db: Session = Depends(get_db)) -> User:
    cred_exc = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token",
                             headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
        uid = int(payload["sub"])
    except Exception:
        raise cred_exc
    user = db.get(User, uid)
    if not user or not user.is_active:
        raise cred_exc
    return user


def has_perm(user: User, perm: str) -> bool:
    p = PERMISSIONS.get(user.role, set())
    return "*" in p or perm in p


def require(perm: str):
    def dep(user: User = Depends(current_user)) -> User:
        if not has_perm(user, perm):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Role '{user.role}' lacks permission '{perm}'")
        return user
    return dep


def audit(db: Session, user: User | None, action: str, entity: str, entity_id: int | None = None, detail: dict | None = None):
    db.add(AuditLog(user_id=user.id if user else None, action=action, entity=entity, entity_id=entity_id, detail=detail))
