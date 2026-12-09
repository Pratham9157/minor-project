"""REST API: auth, users (admin), patients, assessments (uploads + analysis), reports, audit."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import (APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile, status)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from . import schemas
from .config import ALLOWED_EXT, MAX_UPLOAD_MB
from .db import get_db
from .models import Assessment, AuditLog, Patient, Recording, User
from .report_html import render_report_html
from .security import (ROLES, audit, create_token, current_user, hash_password, has_perm, require,
                       verify_password)
from .services import assessment_dir, run_assessment

api = APIRouter(prefix="/api")


# ----------------------------------------------------------------------------- auth

@api.post("/auth/login", response_model=schemas.Token, tags=["auth"])
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(func.lower(User.email) == form.username.strip().lower()))
    if not user or not user.is_active or not verify_password(form.password, user.password_hash):
        audit(db, None, "login_failed", "user", None, {"email": form.username}); db.commit()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect email or password")
    user.last_login = datetime.now(timezone.utc)
    audit(db, user, "login", "user", user.id); db.commit()
    return {"access_token": create_token(user), "token_type": "bearer", "user": user}


@api.get("/auth/me", response_model=schemas.UserOut, tags=["auth"])
def me(user: User = Depends(current_user)):
    return user


@api.post("/auth/change-password", tags=["auth"])
def change_password(body: schemas.PasswordChange, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if not verify_password(body.old_password, user.password_hash):
        raise HTTPException(400, "Old password is incorrect")
    user.password_hash = hash_password(body.new_password)
    audit(db, user, "change_password", "user", user.id); db.commit()
    return {"ok": True}


# ----------------------------------------------------------------------------- users (admin)

@api.get("/users", response_model=list[schemas.UserOut], tags=["users"])
def list_users(user: User = Depends(require("user:admin")), db: Session = Depends(get_db)):
    return db.scalars(select(User).order_by(User.id)).all()


@api.post("/users", response_model=schemas.UserOut, status_code=201, tags=["users"])
def create_user(body: schemas.UserCreate, user: User = Depends(require("user:admin")), db: Session = Depends(get_db)):
    if body.role not in ROLES:
        raise HTTPException(400, f"role must be one of {ROLES}")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", body.email.strip()):
        raise HTTPException(400, "invalid email")
    if db.scalar(select(User).where(func.lower(User.email) == body.email.strip().lower())):
        raise HTTPException(409, "email already registered")
    u = User(email=body.email.strip().lower(), full_name=body.full_name, password_hash=hash_password(body.password), role=body.role)
    db.add(u); db.flush(); audit(db, user, "create", "user", u.id, {"role": u.role}); db.commit()
    return u


@api.patch("/users/{uid}", response_model=schemas.UserOut, tags=["users"])
def update_user(uid: int, body: schemas.UserUpdate, user: User = Depends(require("user:admin")), db: Session = Depends(get_db)):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "user not found")
    if body.role is not None:
        if body.role not in ROLES:
            raise HTTPException(400, f"role must be one of {ROLES}")
        if u.id == user.id and body.role != "admin":
            raise HTTPException(400, "admins cannot demote themselves")
        u.role = body.role
    if body.is_active is not None:
        if u.id == user.id and not body.is_active:
            raise HTTPException(400, "admins cannot deactivate themselves")
        u.is_active = body.is_active
    if body.full_name is not None:
        u.full_name = body.full_name
    if body.password:
        u.password_hash = hash_password(body.password)
    audit(db, user, "update", "user", u.id, body.model_dump(exclude={"password"}, exclude_none=True)); db.commit()
    return u


# ----------------------------------------------------------------------------- patients

def _patient_out(p: Patient) -> dict:
    d = schemas.PatientOut.model_validate(p).model_dump()
    d["n_assessments"] = len(p.assessments)
    done = [a for a in p.assessments if a.status == "done"]
    d["last_risk"] = done[0].overall_level if done else None
    d["age"] = p.age()
    return d


@api.get("/patients", tags=["patients"])
def list_patients(q: str | None = None, limit: int = Query(100, le=500), offset: int = 0,
                  user: User = Depends(require("patient:read")), db: Session = Depends(get_db)):
    stmt = select(Patient)
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(or_(Patient.full_name.ilike(like), Patient.external_id.ilike(like)))
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(stmt.order_by(Patient.updated_at.desc()).offset(offset).limit(limit)).all()
    return {"total": total, "items": [_patient_out(p) for p in rows]}


@api.post("/patients", status_code=201, tags=["patients"])
def create_patient(body: schemas.PatientCreate, user: User = Depends(require("patient:write")), db: Session = Depends(get_db)):
    if body.external_id and db.scalar(select(Patient).where(Patient.external_id == body.external_id)):
        raise HTTPException(409, "a patient with this ID already exists")
    p = Patient(**body.model_dump(), created_by=user.id)
    db.add(p); db.flush(); audit(db, user, "create", "patient", p.id); db.commit()
    return _patient_out(p)


def _get_patient(db, pid) -> Patient:
    p = db.get(Patient, pid)
    if not p:
        raise HTTPException(404, "patient not found")
    return p


@api.get("/patients/{pid}", tags=["patients"])
def get_patient(pid: int, user: User = Depends(require("patient:read")), db: Session = Depends(get_db)):
    p = _get_patient(db, pid)
    audit(db, user, "view", "patient", pid); db.commit()
    return _patient_out(p)


@api.patch("/patients/{pid}", tags=["patients"])
def update_patient(pid: int, body: schemas.PatientUpdate, user: User = Depends(require("patient:write")), db: Session = Depends(get_db)):
    p = _get_patient(db, pid)
    changes = body.model_dump(exclude_unset=True)
    if "external_id" in changes and changes["external_id"]:
        other = db.scalar(select(Patient).where(Patient.external_id == changes["external_id"], Patient.id != pid))
        if other:
            raise HTTPException(409, "a patient with this ID already exists")
    for k, v in changes.items():
        if k == "full_name" and not v:
            continue
        setattr(p, k, v)
    audit(db, user, "update", "patient", pid, {"fields": sorted(changes)}); db.commit()
    return _patient_out(p)


@api.delete("/patients/{pid}", status_code=204, tags=["patients"])
def delete_patient(pid: int, user: User = Depends(require("patient:delete")), db: Session = Depends(get_db)):
    p = _get_patient(db, pid)
    for a in p.assessments:
        _remove_files(a)
    db.delete(p); audit(db, user, "delete", "patient", pid); db.commit()


# ----------------------------------------------------------------------------- assessments

def _remove_files(a: Assessment):
    import shutil
    d = assessment_dir(a.id)
    shutil.rmtree(d, ignore_errors=True)


def _side_of(value: str | None) -> str | None:
    if not value:
        return None
    v = value.strip().upper()[:1]
    return v if v in ("L", "R") else None


@api.post("/patients/{pid}/assessments", response_model=schemas.AssessmentOut, status_code=202, tags=["assessments"])
async def create_assessment(pid: int, background: BackgroundTasks,
                            left: list[UploadFile] | None = File(None), right: list[UploadFile] | None = File(None),
                            pitch_x_mm: float | None = Form(None), pitch_y_mm: float | None = Form(None),
                            fps: float | None = Form(None), unit_to_kpa: float | None = Form(None),
                            calibrated: bool = Form(False), notes: str | None = Form(None),
                            user: User = Depends(require("assessment:create")), db: Session = Depends(get_db)):
    p = _get_patient(db, pid)
    # several files per foot are allowed (repeated trials); the analysis picks the most complete one
    files = [(f, s) for fs, s in ((left, "L"), (right, "R")) for f in (fs or []) if f is not None and f.filename]
    if not files:
        raise HTTPException(400, "upload at least one recording (left and/or right foot)")
    device = {k: v for k, v in dict(pitch_x_mm=pitch_x_mm, pitch_y_mm=pitch_y_mm, fps=fps, unit_to_kpa=unit_to_kpa).items() if v}
    device["calibrated"] = calibrated
    a = Assessment(patient_id=p.id, created_by=user.id, device=device, clinical_snapshot=p.clinical_dict(), notes=notes)
    db.add(a); db.flush()
    d = assessment_dir(a.id) / "uploads"; d.mkdir(parents=True, exist_ok=True)
    seen = set()
    for i, (f, side) in enumerate(files):
        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            db.rollback()
            raise HTTPException(400, f"{f.filename}: unsupported file type {ext}; allowed {sorted(ALLOWED_EXT)}")
        data = await f.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            db.rollback()
            raise HTTPException(413, f"{f.filename}: larger than {MAX_UPLOAD_MB} MB")
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:                     # identical file uploaded twice: keep one copy
            continue
        seen.add(digest)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(f.filename).name)
        path = d / f"{side}{i}_{safe}"
        path.write_bytes(data)
        db.add(Recording(assessment_id=a.id, side=side, original_filename=Path(f.filename).name, stored_path=str(path),
                         sha256=digest, size_bytes=len(data), uploaded_by=user.id))
    audit(db, user, "create", "assessment", a.id, {"patient_id": pid, "files": [f.filename for f, _ in files]})
    db.commit(); db.refresh(a)
    background.add_task(run_assessment, a.id)
    return a


@api.get("/patients/{pid}/assessments", response_model=list[schemas.AssessmentOut], tags=["assessments"])
def list_assessments(pid: int, user: User = Depends(require("assessment:read")), db: Session = Depends(get_db)):
    return _get_patient(db, pid).assessments


def _get_assessment(db, aid) -> Assessment:
    a = db.get(Assessment, aid)
    if not a:
        raise HTTPException(404, "assessment not found")
    return a


@api.get("/assessments/{aid}", response_model=schemas.AssessmentOut, tags=["assessments"])
def get_assessment(aid: int, user: User = Depends(require("assessment:read")), db: Session = Depends(get_db)):
    return _get_assessment(db, aid)


@api.post("/assessments/{aid}/rerun", response_model=schemas.AssessmentOut, tags=["assessments"])
def rerun_assessment(aid: int, background: BackgroundTasks, user: User = Depends(require("assessment:create")),
                     db: Session = Depends(get_db)):
    a = _get_assessment(db, aid)
    a.clinical_snapshot = a.patient.clinical_dict(); a.status = "pending"
    audit(db, user, "rerun", "assessment", aid); db.commit()
    background.add_task(run_assessment, aid)
    return a


@api.post("/assessments/{aid}/review", response_model=schemas.AssessmentOut, tags=["assessments"])
def review_assessment(aid: int, body: schemas.ReviewIn, user: User = Depends(require("assessment:review")),
                      db: Session = Depends(get_db)):
    a = _get_assessment(db, aid)
    if a.status != "done":
        raise HTTPException(400, "only completed assessments can be reviewed")
    a.reviewed_by, a.reviewed_at, a.review_comment = user.id, datetime.now(timezone.utc), body.comment
    audit(db, user, "review", "assessment", aid); db.commit()
    return a


@api.delete("/assessments/{aid}", status_code=204, tags=["assessments"])
def delete_assessment(aid: int, user: User = Depends(require("assessment:delete")), db: Session = Depends(get_db)):
    a = _get_assessment(db, aid)
    _remove_files(a); db.delete(a); audit(db, user, "delete", "assessment", aid); db.commit()


# ----------------------------------------------------------------------------- reports

def _full_report(a: Assessment) -> dict:
    if a.status != "done" or not a.report_dir:
        raise HTTPException(409, f"report not available (status: {a.status})")
    return json.loads((Path(a.report_dir) / "report.json").read_text(encoding="utf-8"))


@api.get("/assessments/{aid}/report", tags=["reports"])
def get_report(aid: int, figures: bool = True, user: User = Depends(require("report:read")), db: Session = Depends(get_db)):
    a = _get_assessment(db, aid)
    rep = _full_report(a) if figures else a.report
    if rep is None:
        raise HTTPException(409, f"report not available (status: {a.status})")
    audit(db, user, "view", "report", aid); db.commit()
    return JSONResponse(rep)


@api.get("/assessments/{aid}/report.html", response_class=HTMLResponse, tags=["reports"])
def get_report_html(aid: int, user: User = Depends(require("report:read")), db: Session = Depends(get_db)):
    a = _get_assessment(db, aid)
    rep = _full_report(a)
    reviewer = db.get(User, a.reviewed_by) if a.reviewed_by else None
    audit(db, user, "view", "report", aid); db.commit()
    return HTMLResponse(render_report_html(rep, a, a.patient, reviewer))


@api.get("/assessments/{aid}/insole/{side}", tags=["reports"])
def get_insole_spec(aid: int, side: str, user: User = Depends(require("report:read")), db: Session = Depends(get_db)):
    a = _get_assessment(db, aid)
    s = _side_of(side)
    p = Path(a.report_dir or "") / f"insole_spec_{s}.json"
    if a.status != "done" or not s or not p.exists():
        raise HTTPException(404, "insole spec not available for this side")
    return FileResponse(p, media_type="application/json", filename=f"insole_spec_patient{a.patient_id}_A{aid}_{s}.json")


@api.get("/assessments/{aid}/insole/{side}/stl", tags=["reports"])
def get_insole_stl(aid: int, side: str, user: User = Depends(require("report:read")), db: Session = Depends(get_db)):
    """The three STL bodies of footcore.stl_export (whole insole, plug layer, top cover) as one zip, built from the
    stored insole spec."""
    import io
    import tempfile
    import zipfile

    from fastapi.responses import Response
    from footcore.stl_export import spec_to_stl

    a = _get_assessment(db, aid)
    s = _side_of(side)
    p = Path(a.report_dir or "") / f"insole_spec_{s}.json"
    if a.status != "done" or not s or not p.exists():
        raise HTTPException(404, "insole spec not available for this side")
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        res = spec_to_stl(json.loads(p.read_text(encoding="utf-8")), tmp)
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in res["files"].values():
                z.write(f, Path(f).name)
            if res["warnings"]:
                z.writestr("WARNINGS.txt", "\n".join(res["warnings"]))
    audit(db, user, "download", "insole_stl", aid, {"side": s}); db.commit()
    name = f"insole_stl_patient{a.patient_id}_A{aid}_{s}.zip"
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@api.get("/recordings/{rid}/download", tags=["reports"])
def download_recording(rid: int, user: User = Depends(require("assessment:read")), db: Session = Depends(get_db)):
    r = db.get(Recording, rid)
    if not r or not os.path.exists(r.stored_path):
        raise HTTPException(404, "recording not found")
    audit(db, user, "download", "recording", rid); db.commit()
    return FileResponse(r.stored_path, filename=r.original_filename)


# ----------------------------------------------------------------------------- audit / system

@api.get("/audit", tags=["admin"])
def list_audit(limit: int = Query(200, le=1000), user: User = Depends(require("user:admin")), db: Session = Depends(get_db)):
    rows = db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)).all()
    return [dict(id=r.id, at=r.at.isoformat(), user_id=r.user_id, action=r.action, entity=r.entity,
                 entity_id=r.entity_id, detail=r.detail) for r in rows]


@api.get("/system/info", tags=["admin"])
def system_info(user: User = Depends(current_user)):
    from footcore.analyze import ModelRegistry
    from .config import MODEL_DIR
    reg = ModelRegistry(MODEL_DIR)
    return {"models": reg.items, "normative_loaded": reg.normative is not None,
            "permissions": sorted(p for p in ("patient:read", "patient:write", "patient:delete", "assessment:read",
                                               "assessment:create", "assessment:review", "assessment:delete",
                                               "report:read", "user:admin") if has_perm(user, p))}
