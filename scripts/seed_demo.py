"""Populate a local instance with demo users and one analysed demo patient (uses the sample workbook).

Usage (from foot_analysis_pipeline/):  python scripts/seed_demo.py
Creates (if missing): clinician@demo.local / technician@demo.local with password 'demo-pass-123'
and patient 'Demo Patient (sample left foot)'. Demo accounts are for local demonstration only.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAMPLE = Path(os.environ.get("FA_SAMPLE", ROOT.parent / "content_provided_by_sir" / "2026-03-07_15-01_Test-1_Left_0.xlsx"))

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import select  # noqa: E402

from backend.app.db import SessionLocal  # noqa: E402
from backend.app.main import app  # noqa: E402
from backend.app.models import Patient, User  # noqa: E402
from backend.app.security import create_token, hash_password  # noqa: E402

DEMO_PW = "demo-pass-123"


def main():
    with SessionLocal() as db:
        for role in ("clinician", "technician"):
            email = f"{role}@demo.local"
            if not db.scalar(select(User).where(User.email == email)):
                db.add(User(email=email, full_name=f"Demo {role.title()}", password_hash=hash_password(DEMO_PW), role=role))
        db.commit()
        tech = db.scalar(select(User).where(User.email == "technician@demo.local"))
        token = create_token(tech)
        existing = db.scalar(select(Patient).where(Patient.external_id == "DEMO-001"))
    c = TestClient(app)
    h = {"Authorization": f"Bearer {token}"}
    if existing:
        print("demo patient already exists: id", existing.id)
        return
    p = c.post("/api/patients", headers=h, json={
        "full_name": "Demo Patient (sample left foot)", "external_id": "DEMO-001", "sex": "male",
        "date_of_birth": "1965-04-12", "height_cm": 172, "weight_kg": 78, "diabetes": True, "diabetes_type": "type 2",
        "diabetes_years": 12, "hba1c": 8.1, "lops": True, "deformity": True,
        "notes": "Demo record created from the sample workbook provided by the project guide."}).json()
    with open(SAMPLE, "rb") as f:
        a = c.post(f"/api/patients/{p['id']}/assessments", headers=h, files={"left": (SAMPLE.name, f.read())},
                   data={"notes": "demo"}).json()
    a = c.get(f"/api/assessments/{a['id']}", headers=h).json()
    print(f"patient {p['id']} assessment {a['id']} status {a['status']} risk {a.get('overall_level')}")
    print(f"demo logins: clinician@demo.local / technician@demo.local  password: {DEMO_PW}")


if __name__ == "__main__":
    main()
