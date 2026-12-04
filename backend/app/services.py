"""Runs footcore analysis for an assessment and persists the results."""
from __future__ import annotations

import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np

from .config import MODEL_DIR, ROOT, STORAGE_DIR
from .db import SessionLocal
from .models import Assessment

sys.path.insert(0, str(ROOT))
from footcore.analyze import FootInput, analyze_session  # noqa: E402
from footcore.config import AcquisitionConfig  # noqa: E402

log = logging.getLogger("fa.services")


def assessment_dir(aid: int) -> Path:
    d = STORAGE_DIR / "assessments" / str(aid)
    d.mkdir(parents=True, exist_ok=True)
    return d


def acq_from_device(device: dict) -> AcquisitionConfig:
    base = AcquisitionConfig()
    fields = AcquisitionConfig.__dataclass_fields__
    kw = {k: device[k] for k in fields if k in device and device[k] is not None}
    acq = AcquisitionConfig(**{**base.to_dict(), **kw})
    if "assumed" not in device:
        # Default = the OHM 3000 profile (published, calibrated values, D-024). Values typed in by the user count as
        # confirmed only when they tick "device values confirmed".
        overridden = any(k in kw for k in ("pitch_x_mm", "pitch_y_mm", "fps", "unit_to_kpa"))
        acq.assumed = overridden and not bool(device.get("calibrated", False))
    if any(k in kw for k in ("pitch_x_mm", "pitch_y_mm", "fps", "unit_to_kpa")):
        acq.device = f"{base.device}, user-adjusted"
    return acq


def strip_figures(report: dict) -> dict:
    r = json.loads(json.dumps(report))
    for f in r.get("feet", {}).values():
        f.pop("figures", None)
    return r


def run_assessment(aid: int) -> None:
    db = SessionLocal()
    try:
        a = db.get(Assessment, aid)
        if a is None:
            return
        a.status = "processing"; db.commit()
        feet = [FootInput(data=r.stored_path, filename=r.original_filename, side=r.side) for r in a.recordings]
        report, arrays = analyze_session(feet, clinical=a.clinical_snapshot, acq=acq_from_device(a.device or {}),
                                         model_dir=MODEL_DIR)
        d = assessment_dir(aid)
        (d / "report.json").write_text(json.dumps(report), encoding="utf-8")
        for side, arr in arrays.items():
            np.savez_compressed(d / f"canonical_{side}.npz", **arr)
            spec = report["feet"][side]["insole_spec"]
            (d / f"insole_spec_{side}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
        a.report = strip_figures(report)
        a.report_dir = str(d)
        a.overall_level = report["overall_risk"]["level"]
        a.iwgdf_category = report["iwgdf"]["category"]
        a.status = "done"; a.error = None
        db.commit()
    except Exception as e:  # record failure on the assessment
        db.rollback()
        a = db.get(Assessment, aid)
        if a is not None:
            a.status = "failed"
            a.error = f"{type(e).__name__}: {e}"
            db.commit()
        log.error("assessment %s failed: %s", aid, traceback.format_exc())
    finally:
        db.close()
