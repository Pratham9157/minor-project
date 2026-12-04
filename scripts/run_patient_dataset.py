"""Run the full pipeline on a folder of OHM 3000 patient recordings and write per-patient outputs.

Layout expected (as exported): <dataset>/<PATIENT>/<YYYY-MM-DD_HH-MM>_Test-1_<Left|Right>_<trial>.xlsx
Files directly in <dataset>/ get the patient id "UNASSIGNED". Files are grouped into sessions by patient + date-time;
identical files (same SHA-256) are analysed once. All trials of a foot go into one analysis, which picks the most
complete trial and reports between-trial consistency.

Outputs (default data_local/patient_outputs/, git-ignored because it holds patient data):
  <PATIENT>/<session>/report.json, report.html, insole_spec_<L|R>.json, maps_<L|R>.png, force_<L|R>.png
  summary.csv, SUMMARY.md       one row per patient session

Usage (from foot_analysis_pipeline/):
  python scripts/run_patient_dataset.py data_local/patients/Dataset
  python scripts/run_patient_dataset.py data_local/patients/Dataset --webapp    # also load into the local web app
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from footcore.analyze import FootInput, analyze_session  # noqa: E402
from footcore.config import OHM_3000  # noqa: E402
from footcore.io import infer_side  # noqa: E402

SESSION_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})")


def collect(dataset: Path) -> dict:
    sessions, seen, dupes = defaultdict(list), {}, []
    for f in sorted(dataset.rglob("*.xlsx")):
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if digest in seen:
            dupes.append((f, seen[digest]))
            continue
        seen[digest] = f
        patient = f.parent.name if f.parent != dataset else "UNASSIGNED"
        m = SESSION_RE.search(f.name)
        session = m.group(1) if m else "session"
        side = infer_side(f.name.replace("Copy of ", ""))
        sessions[(patient, session)].append((f, side))
    return sessions, dupes


def write_outputs(out: Path, patient: str, session: str, report: dict) -> None:
    d = out / patient / session
    d.mkdir(parents=True, exist_ok=True)
    for side, foot in report["feet"].items():
        for name, b64 in (foot.get("figures") or {}).items():
            (d / f"{name}_{side}.png").write_bytes(base64.b64decode(b64))
        (d / f"insole_spec_{side}.json").write_text(json.dumps(foot["insole_spec"], indent=1), encoding="utf-8")
    slim = json.loads(json.dumps(report))
    for foot in slim["feet"].values():
        foot.pop("figures", None)
    (d / "report.json").write_text(json.dumps(slim, indent=1), encoding="utf-8")
    from backend.app.report_html import render_report_html
    a = SimpleNamespace(id=f"{patient}-{session}", created_at=datetime.now(timezone.utc), reviewed_at=None, review_comment=None)
    p = SimpleNamespace(full_name=f"Patient {patient}", external_id=f"OHM-{patient}", age=lambda: None)
    (d / "report.html").write_text(render_report_html(report, a, p, None), encoding="utf-8")


def summary_row(patient: str, session: str, files: list, report: dict) -> dict:
    row = {"patient": patient, "session": session, "files": len(files),
           "overall_risk": report["overall_risk"]["level"], "reasons": " | ".join(report["overall_risk"]["reasons"])}
    asym = report.get("asymmetry") or {}
    row["asymmetry_flags"] = ", ".join(report["region_labels"][k] for k, v in asym.items() if v["flag"]) or "-"
    for side in ("L", "R"):
        f = report["feet"].get(side)
        if not f:
            continue
        ev, ins = f["evidence"], f["insole_spec"]["insole"]
        row.update({
            f"{side}_file": f["file"],
            f"{side}_trials": (f.get("trials") or {}).get("n", 1),
            f"{side}_peak_kpa": ev["global"]["peak_max_kpa"],
            f"{side}_stance_s": ev["global"]["stance_time_s"],
            f"{side}_length_mm": round(f["geometry"]["foot_length_mm"], 1),
            f"{side}_arch_index": ev["global"]["arch_index"],
            f"{side}_arch_type": ins["arch_support"]["type"],
            f"{side}_hotspots": "; ".join(f"{h['label']} ({h['severity']})" for h in ev["hotspots"]) or "none",
            f"{side}_insole_len_mm": ins["length_mm"], f"{side}_eu_size": ins["shoe_size_eu_estimate"],
            f"{side}_offloading": "; ".join((e.get("label") or e["type"]) for e in ins["offloading_elements"]) or "none",
            f"{side}_warnings": " | ".join(f["quality_warnings"]) or "none",
        })
    return row


def write_summary_md(out: Path, sessions: dict, dupes: list, dataset: Path) -> None:
    """Human-readable overview of every session (local file: contains patient identifiers)."""
    a = OHM_3000
    L = [f"# OHM 3000 patient dataset: analysis results", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M}. Device: {a.device}, {a.pitch_x_mm} mm pitch, {a.fps:g} Hz, kPa "
         "(D-024). No clinical history was supplied, so the IWGDF category is not applicable and the overall level "
         "reflects pressure findings only.", ""]
    if dupes:
        L += ["Duplicate files skipped: " + "; ".join(f"`{f.relative_to(dataset)}`" for f, _ in dupes), ""]
    L += ["| Patient | Session | Overall | Hotspots (L / R) | Asymmetry flags | Insole (L / R) | Quality warnings |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    reps = {}
    for (patient, session) in sorted(sessions):
        r = json.loads((out / patient / session / "report.json").read_text(encoding="utf-8"))
        reps[(patient, session)] = r
        hs = " / ".join("; ".join(f"{h['label']} ({h['severity']})" for h in r["feet"][s]["evidence"]["hotspots"]) or "none"
                        for s in ("L", "R") if s in r["feet"])
        asym = ", ".join(f"{r['region_labels'][k]} {v['symmetry_index_pct']:+.0f}%" for k, v in (r.get("asymmetry") or {}).items() if v["flag"]) or "none"
        ins = " / ".join(f"{r['feet'][s]['insole_spec']['insole']['length_mm']:.0f} mm, EU {r['feet'][s]['insole_spec']['insole']['shoe_size_eu_estimate']}, "
                         f"{r['feet'][s]['insole_spec']['insole']['arch_support']['type']} arch" for s in ("L", "R") if s in r["feet"])
        warn = sum(len(r["feet"][s]["quality_warnings"]) for s in r["feet"])
        L.append(f"| {patient} | {session} | {r['overall_risk']['level']} | {hs} | {asym} | {ins} | {warn} |")
    L += ["", "## Per patient", ""]
    for (patient, session), r in reps.items():
        L += [f"### {patient} ({session})", "", f"Overall: **{r['overall_risk']['level']}**. " + " ".join(f"{x}." for x in r["overall_risk"]["reasons"]), ""]
        for s in ("L", "R"):
            f = r["feet"].get(s)
            if not f:
                continue
            ev, ins, g = f["evidence"], f["insole_spec"]["insole"], f["geometry"]
            L.append(f"- **{'Left' if s == 'L' else 'Right'}** ({f['file']}): length {g['foot_length_mm']:.0f} mm, width "
                     f"{g['foot_width_mm']:.0f} mm, peak {ev['peak_region']['peak_kpa']:.0f} kPa at {ev['peak_region']['label']}, "
                     f"arch index {ev['global']['arch_index']:.3f}. Hotspots: "
                     + ("; ".join(f"{h['label']} ({h['severity']}: {', '.join(h['reasons'])})" for h in ev["hotspots"]) or "none")
                     + f". Insole {ins['length_mm']:.0f} mm, EU {ins['shoe_size_eu_estimate']}, {ins['arch_support']['type']} arch "
                     f"{ins['arch_support']['height_mm']:.0f} mm, offloading: "
                     + (", ".join(e.get("label") or e["type"].replace("_", " ") for e in ins["offloading_elements"]) or "none") + ".")
            for n in ev.get("notes", []):
                L.append(f"    - Note: {n}")
            for w in f["quality_warnings"]:
                L.append(f"    - Quality: {w}")
            if f.get("trials"):
                L.append(f"    - Trials: {f['trials']['n']}, analysed {next(t['file'] for t in f['trials']['trials'] if t['used'])}. "
                         f"{f['trials']['consistency_note']}")
        L += [f"- Files: `report.html` (printable), `report.json`, `insole_spec_L.json` / `insole_spec_R.json`, `maps_*.png`, `force_*.png` in `{patient}/{session}/`.", ""]
    (out / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")


def to_webapp(sessions: dict) -> None:
    """Create one patient per folder and one assessment per session in the local web app (backend/data)."""
    from fastapi.testclient import TestClient
    from sqlalchemy import select
    from backend.app.db import SessionLocal
    from backend.app.main import app
    from backend.app.models import Patient, User
    from backend.app.security import create_token
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.role == "admin").limit(1))
        token = create_token(user)
    c = TestClient(app)
    h = {"Authorization": f"Bearer {token}"}
    for (patient, session), files in sorted(sessions.items()):
        ext = f"OHM-{patient}"
        with SessionLocal() as db:
            p = db.scalar(select(Patient).where(Patient.external_id == ext))
            pid = p.id if p else None
        if pid is None:
            pid = c.post("/api/patients", headers=h, json={
                "full_name": f"Patient {patient}", "external_id": ext,
                "notes": "Imported from the OHM 3000 dataset (folder name used as identifier). "
                         "Clinical history not provided: fill it in to get the IWGDF category."}).json()["id"]
        existing = c.get(f"/api/patients/{pid}/assessments", headers=h).json()
        if any(a.get("notes") == f"session {session}" for a in existing):
            print(f"  web app: {patient} {session} already imported")
            continue
        up = [(("left" if s == "L" else "right"), (f.name, f.read_bytes())) for f, s in files if s in ("L", "R")]
        a = c.post(f"/api/patients/{pid}/assessments", headers=h, files=up, data={"notes": f"session {session}"}).json()
        a = c.get(f"/api/assessments/{a['id']}", headers=h).json()
        print(f"  web app: {patient} {session} -> assessment {a['id']} {a['status']} {a.get('overall_level')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data_local" / "patient_outputs")
    ap.add_argument("--webapp", action="store_true", help="also import patients + assessments into the local web app")
    args = ap.parse_args()
    sessions, dupes = collect(args.dataset)
    for f, orig in dupes:
        print(f"duplicate skipped: {f.relative_to(args.dataset)} == {orig.relative_to(args.dataset)}")
    print(f"{len(sessions)} sessions, device {OHM_3000.device}: {OHM_3000.pitch_x_mm} mm, {OHM_3000.fps} Hz, kPa")
    rows = []
    for (patient, session), files in sorted(sessions.items()):
        t = time.time()
        feet = [FootInput(str(f), f.name, side) for f, side in files]
        report, _ = analyze_session(feet, clinical=None, acq=OHM_3000, model_dir=str(ROOT / "models"))
        write_outputs(args.out, patient, session, report)
        rows.append(summary_row(patient, session, files, report))
        print(f"{patient:10s} {session}  {len(files)} files  risk {report['overall_risk']['level']:8s}  {time.time()-t:.0f}s"
              + (f"  errors: {report['errors']}" if report["errors"] else ""))
    args.out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    write_summary_md(args.out, sessions, dupes, args.dataset)
    print("outputs in", args.out)
    if args.webapp:
        to_webapp(sessions)


if __name__ == "__main__":
    main()
