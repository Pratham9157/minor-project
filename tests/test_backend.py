"""End-to-end API tests (isolated temp data dir). Run: pytest tests -q"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = Path(os.environ.get("FA_SAMPLE", ROOT.parent / "content_provided_by_sir" / "2026-03-07_15-01_Test-1_Left_0.xlsx"))
TMP = tempfile.mkdtemp(prefix="fa_test_")
os.environ.update(FA_DATA_DIR=TMP, FA_ADMIN_EMAIL="admin@test.local", FA_ADMIN_PASSWORD="admin-pass-123",
                  FA_SECRET_KEY="test-secret-key-for-unit-tests-only-0123456789")
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.main import app  # noqa: E402

client = TestClient(app)


def login(email, pw):
    r = client.post("/api/auth/login", data={"username": email, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(scope="module")
def admin():
    return login("admin@test.local", "admin-pass-123")


@pytest.fixture(scope="module")
def users(admin):
    out = {}
    for role in ("clinician", "technician"):
        r = client.post("/api/users", json={"email": f"{role}@test.local", "full_name": role.title(),
                                             "password": "password-123", "role": role}, headers=admin)
        assert r.status_code == 201, r.text
        out[role] = login(f"{role}@test.local", "password-123")
    return out


def test_auth_required():
    assert client.get("/api/patients").status_code == 401
    assert client.post("/api/auth/login", data={"username": "admin@test.local", "password": "wrong"}).status_code == 401


def test_rbac(users):
    tech = users["technician"]
    assert client.get("/api/users", headers=tech).status_code == 403
    r = client.post("/api/patients", json={"full_name": "RBAC Test"}, headers=tech)
    assert r.status_code == 201
    assert client.delete(f"/api/patients/{r.json()['id']}", headers=tech).status_code == 403
    assert client.delete(f"/api/patients/{r.json()['id']}", headers=users["clinician"]).status_code == 204


def test_patient_crud_validation(users):
    c = users["clinician"]
    assert client.post("/api/patients", json={"full_name": "  "}, headers=c).status_code == 422
    r = client.post("/api/patients", json={"full_name": "Jane Roe", "external_id": "MRN-1", "diabetes": True,
                                           "lops": True, "weight_kg": 70}, headers=c)
    assert r.status_code == 201
    assert client.post("/api/patients", json={"full_name": "Dup", "external_id": "MRN-1"}, headers=c).status_code == 409
    pid = r.json()["id"]
    r = client.patch(f"/api/patients/{pid}", json={"deformity": True}, headers=c)
    assert r.status_code == 200 and r.json()["deformity"] is True
    assert client.get("/api/patients?q=roe", headers=c).json()["total"] >= 1


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample workbook not available")
def test_assessment_flow(users):
    t, c = users["technician"], users["clinician"]
    pid = client.post("/api/patients", json={"full_name": "Flow Test", "diabetes": True, "lops": True,
                                             "deformity": True}, headers=t).json()["id"]
    with open(SAMPLE, "rb") as f:
        r = client.post(f"/api/patients/{pid}/assessments", files={"left": (SAMPLE.name, f.read())},
                        data={"notes": "test"}, headers=t)
    assert r.status_code == 202, r.text
    aid = r.json()["id"]
    a = client.get(f"/api/assessments/{aid}", headers=t).json()   # background task ran inside TestClient
    assert a["status"] == "done", a
    assert a["iwgdf_category"] == 2 and a["overall_level"] in ("Low", "Moderate", "High")
    rep = client.get(f"/api/assessments/{aid}/report", headers=t).json()
    foot = rep["feet"]["L"]
    assert 200 < foot["geometry"]["foot_length_mm"] < 320
    assert foot["figures"]["maps"]
    spec = client.get(f"/api/assessments/{aid}/insole/L", headers=t).json()
    assert spec["insole"]["outline_polygon_mm"] and spec["insole"]["length_mm"] > foot["geometry"]["foot_length_mm"]
    html = client.get(f"/api/assessments/{aid}/report.html", headers=t)
    assert html.status_code == 200 and "Overall DFU risk" in html.text
    assert "Analysis layers" in html.text and "Metatarsal support" in html.text
    assert "Plugs removed and FE check" in html.text and "Posting (medial" not in html.text
    assert "rearfoot posting" not in html.text
    assert foot["conditions"]["summary"] and spec["insole"]["layers"]
    stl = client.get(f"/api/assessments/{aid}/insole/L/stl", headers=t)
    assert stl.status_code == 200 and stl.headers["content-type"] == "application/zip"
    import io
    import zipfile
    names = zipfile.ZipFile(io.BytesIO(stl.content)).namelist()
    assert {"insole_L.stl", "insole_L_plug_layer.stl", "insole_L_top.stl"} <= set(names)
    assert client.get(f"/api/assessments/{aid}/insole/X/stl", headers=t).status_code == 404
    assert client.post(f"/api/assessments/{aid}/review", json={"comment": "ok"}, headers=t).status_code == 403
    assert client.post(f"/api/assessments/{aid}/review", json={"comment": "ok"}, headers=c).status_code == 200


def test_bad_upload(users):
    t = users["technician"]
    pid = client.post("/api/patients", json={"full_name": "Bad Upload"}, headers=t).json()["id"]
    r = client.post(f"/api/patients/{pid}/assessments", files={"left": ("x.exe", b"MZ")}, headers=t)
    assert r.status_code == 400
    r = client.post(f"/api/patients/{pid}/assessments", files={"left": ("empty.csv", b"0,0\n0,0\n")}, headers=t)
    assert r.status_code == 202
    a = client.get(f"/api/assessments/{r.json()['id']}", headers=t).json()
    assert a["status"] == "failed" and a["error"]


def test_audit(admin):
    rows = client.get("/api/audit", headers=admin).json()
    assert any(r["action"] == "login" for r in rows)
