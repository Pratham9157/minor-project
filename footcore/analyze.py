"""End-to-end analysis of one session (one or two foot recordings) -> report dict.

This is the single entry point used by the backend:
    report = analyze_session([FootInput(...), ...], clinical={...}, acq=AcquisitionConfig(...), model_dir="models")
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from . import __version__
from .config import AcquisitionConfig, PipelineConfig
from .conditions import analyse_conditions, load_json
from .features import extract
from .insole import suggest
from .insole_gait import LAYOUTS, plate_bridge_features
from .io import Recording, load_any
from .preprocess import PipelineError, ProcessedStep, process_recording
from .regions import REGIONS, REGION_LABELS, label_map, region_masks
from .risk import (MIN_MODEL_AUROC, ClinicalInfo, asymmetry_evidence, iwgdf_category, overall_dfu_risk,
                   pressure_evidence)


@dataclass
class FootInput:
    data: bytes | str            # file bytes or a path
    filename: str
    side: str | None = None      # 'L' / 'R'; inferred from filename when None


# ----------------------------------------------------------------------------- models

class ModelRegistry:
    """Loads deployable models listed in <model_dir>/manifest.json (written after Kaggle experiments)."""

    def __init__(self, model_dir: str | None):
        self.dir = model_dir
        self.items, self._cache = [], {}
        self.normative = None
        self.hva_model = self.zmap = None
        if model_dir and os.path.exists(os.path.join(model_dir, "manifest.json")):
            with open(os.path.join(model_dir, "manifest.json"), encoding="utf-8") as f:
                man = json.load(f)
            self.items = man.get("models", [])
            nfile = man.get("normative")
            if nfile and os.path.exists(os.path.join(model_dir, nfile)):
                with open(os.path.join(model_dir, nfile), encoding="utf-8") as f:
                    self.normative = json.load(f)
            lay = man.get("layers", {})
            hv, zm = lay.get("hallux_valgus_severity", {}), lay.get("healthy_pixel_reference", {})
            # same use rule as the classifiers: enabled and cross-validated AUROC >= MIN_MODEL_AUROC
            if hv.get("enabled") and (hv.get("cv_auroc") or 0) >= MIN_MODEL_AUROC:
                self.hva_model = load_json(model_dir, hv["file"])
            if zm.get("enabled"):
                self.zmap = load_json(model_dir, zm["file"])

    def _load(self, item):
        if item["file"] not in self._cache:
            path = os.path.join(self.dir, item["file"])
            if path.endswith(".json"):
                from .linear_model import LinearModel
                lm = LinearModel.load(path)
                self._cache[item["file"]] = {"model": lm, "features": lm.features, "layout": lm.d.get("layout")}
            else:  # legacy pickle (requires matching scikit-learn version)
                import joblib
                self._cache[item["file"]] = joblib.load(path)
        return self._cache[item["file"]]

    def predict(self, step: ProcessedStep, flat: dict) -> list[dict]:
        outs = []
        for it in self.items:
            o = {"name": it["name"], "task": it["task"], "positive_class": it["positive_class"],
                 "trained_on": it.get("trained_on"), "cv_auroc": it.get("cv_auroc"),
                 "risk_relevant": it.get("risk_relevant", True), "input": it["input"]}
            o["used"] = (it.get("cv_auroc") or 0) >= MIN_MODEL_AUROC and it.get("enabled", True)
            if not o["used"]:
                o["why_not_used"] = (it.get("disabled_reason") if not it.get("enabled", True)
                                     else f"cross-validated AUROC {it.get('cv_auroc')} < {MIN_MODEL_AUROC}")
            try:
                bundle = self._load(it)
                if it["input"] == "plate_relative_features":
                    f = dict(flat)
                    pmax = f.get("peak_max_kpa") or 1.0
                    for r in REGIONS:
                        f[f"{r}__peak_rel"] = f.get(f"{r}__peak_kpa", np.nan) / pmax
                    x = np.array([[f.get(k, np.nan) for k in bundle["features"]]], float)
                elif it["input"] == "virtual_insole_bridge":
                    bf = plate_bridge_features(step, LAYOUTS[bundle["layout"]])
                    x = np.array([[bf.get(k.replace("mean__", ""), np.nan) for k in bundle["features"]]], float)
                else:
                    continue
                o["probability"] = float(bundle["model"].predict_proba(x)[0, 1])
                if hasattr(bundle["model"], "contributions"):
                    o["top_contributions"] = bundle["model"].contributions(x[0], top=5)
            except Exception as e:  # never fail the report because of one model
                o["used"] = False
                o["error"] = f"{type(e).__name__}: {e}"
                o["probability"] = None
            outs.append(o)
        return outs


# ----------------------------------------------------------------------------- figures

def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def figures(step: ProcessedStep, spec: dict, zmap=None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, Rectangle
    masks, _ = region_masks(step.peak, step.mask)
    lab = label_map(masks)
    L, W = step.peak.shape
    ext = [0, step.foot_width_mm, 0, step.foot_length_mm]
    out = {}
    n = 4 if zmap is not None else 3
    fig, ax = plt.subplots(1, n, figsize=(4 * n, 5.6), constrained_layout=True)
    im = ax[0].imshow(np.where(step.mask, step.peak, np.nan), origin="lower", cmap="jet", extent=ext, aspect="equal")
    ax[0].set_title("Peak pressure (kPa)"); fig.colorbar(im, ax=ax[0], fraction=0.046)
    edges = np.zeros_like(lab, bool)
    edges[1:, :] |= (lab[1:, :] != lab[:-1, :]) & (lab[1:, :] >= 0) & (lab[:-1, :] >= 0)
    edges[:, 1:] |= (lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] >= 0) & (lab[:, :-1] >= 0)
    ax[0].imshow(np.where(edges, 1.0, np.nan), origin="lower", cmap="gray_r", extent=ext, aspect="equal", alpha=0.7, vmin=0, vmax=1)
    im = ax[1].imshow(np.where(step.mask, step.pti, np.nan), origin="lower", cmap="magma", extent=ext, aspect="equal")
    ax[1].set_title("Pressure-time integral (kPa·s)"); fig.colorbar(im, ax=ax[1], fraction=0.046)
    cu, cv = step.cop_uv[:, 0], step.cop_uv[:, 1]
    ax[1].plot(cv * step.foot_width_mm, cu * step.foot_length_mm, "c.-", ms=2, lw=1, label="COP")
    k = 2
    if zmap is not None:
        zm = np.array(zmap, float)
        im = ax[2].imshow(zm, origin="lower", cmap="RdBu_r", extent=ext, aspect="equal", vmin=-5, vmax=5)
        ax[2].set_title("Load vs healthy feet (z)"); fig.colorbar(im, ax=ax[2], fraction=0.046)
        k = 3
    ins = spec["insole"]
    hm = np.array(ins["hardness_map_shore_a"]["grid"], float)
    cm = step.mask.reshape(hm.shape[0], L // hm.shape[0], hm.shape[1], W // hm.shape[1]).mean((1, 3))
    hm[cm < 0.15] = np.nan
    plug_spec = float(spec.get("spec_version") or 0) >= 3
    poly = np.array(ins["outline_polygon_mm"]) if ins["outline_polygon_mm"] else None
    if plug_spec and poly is not None and len(poly):
        # draw the plugs themselves: the outline bridges the arch, so the footprint mask would hide plugs there
        from matplotlib.collections import PatchCollection
        from .insole import plug_grid
        ps = float(ins.get("plug_size_mm") or 10.0)
        shore = next((float(l["shore_a"]) for l in ins.get("layers", []) if "plug" in l.get("layer", "")), 50.0)
        plugs = PatchCollection([Rectangle((py, px), ps, ps) for px, py in plug_grid(ins["outline_polygon_mm"])],
                                cmap="viridis_r", ec="white", lw=0.3)
        plugs.set_array(np.full(len(plugs.get_paths()), shore)); plugs.set_clim(0, 55)
        im = ax[k].add_collection(plugs)
        ax[k].set_xlim(ext[0], ext[1]); ax[k].set_ylim(ext[2], ext[3]); ax[k].set_aspect("equal")
    else:
        im = ax[k].imshow(hm, origin="lower", cmap="viridis_r", extent=ext, aspect="equal", vmin=10, vmax=55)
    if poly is not None and len(poly):
        ax[k].plot(np.r_[poly[:, 1], poly[0, 1]], np.r_[poly[:, 0], poly[0, 0]], "k-", lw=1)
    for e in ins["offloading_elements"]:
        (x, y), (sx, sy) = e["center_mm"], e["size_mm"]
        if plug_spec and e.get("removed_plugs_mm"):             # removable-plug insole: draw the removed plugs
            ps = e.get("plug_size_mm", 10.0)
            for px, py in e["removed_plugs_mm"]:
                ax[k].add_patch(Rectangle((py, px), ps, ps, fc="red", alpha=0.6, ec="darkred", lw=0.6))
        else:
            ax[k].add_patch(Ellipse((y, x), sy, sx, fill=False, ec="red", lw=1.4))
        ax[k].text(y, x, e["id"], color="red", fontsize=8, ha="center", va="center")
    met = ins.get("metatarsal_support") or {}
    if met.get("type") not in (None, "none"):
        (x, y), (sx, sy) = met["center_mm"], met["size_mm"]
        patch = (Rectangle((y - sy / 2, x - sx / 2), sy, sx, fill=False, ec="white", lw=1.4, ls="--")
                 if met["type"] == "transmetatarsal_bar" else Ellipse((y, x), sy, sx, fill=False, ec="white", lw=1.4, ls="--"))
        ax[k].add_patch(patch)
        pts = [p for p in met["metatarsal_head_line_mm"].values() if p]
        if pts:
            pts = sorted(pts, key=lambda p: p[1])
            ax[k].plot([p[1] for p in pts], [p[0] for p in pts], "w:", lw=1)
    ax[k].set_title("Plug layer, Shore A (red: removed)" if plug_spec else "Insole hardness (Shore A)"); fig.colorbar(im, ax=ax[k], fraction=0.046)
    for a in ax:
        a.set_xlabel("medial → lateral (mm)")
    ax[0].set_ylabel("heel → toe (mm)")
    out["maps"] = _fig_to_b64(fig)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    t = np.arange(len(step.force_N)) / float(step.acq.get("fps", 100))
    ax.plot(t, step.force_N, "b-")
    ax.set_xlabel("time in stance (s)"); ax.set_ylabel("vertical force (N, est.)"); ax.set_title("Force curve")
    out["force"] = _fig_to_b64(fig)
    return out


# ----------------------------------------------------------------------------- main entry

def _to_py(o):
    if isinstance(o, dict):
        return {k: _to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_py(v) for v in o]
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _to_py(o.tolist())
    return o


def _trial_quality(t: dict) -> tuple:
    """Rank trials of the same foot: fewest quality warnings (truncated / edge / saturated / short), then the
    most loaded stance (a complete heel-to-toe roll-off carries the largest impulse)."""
    qc = t["step"].qc
    serious = sum(k in qc for k in ("warning_truncated", "warning_edge", "warning_saturation", "warning_short_stance"))
    return (-serious, float(t["step"].pti.sum()))


def _trial_summary(trials: list[dict], best: dict) -> dict:
    """Per-trial key values + between-trial variability of regional load shares (repeatability check)."""
    rows = []
    for t in trials:
        regs = t["structured"]["regions"]
        rows.append({"file": t["fi"].filename, "used": t is best,
                     "stance_frames": list(t["step"].stance_frames),
                     "peak_max_kpa": round(float(t["structured"]["global"]["peak_max_kpa"]), 1),
                     "foot_length_mm": round(t["step"].foot_length_mm, 1),
                     "impulse_pct": {r: round(float(regs[r]["impulse_pct"]), 1) for r in REGIONS},
                     "warnings": [v for k, v in t["step"].qc.items() if k.startswith("warning_")]})
    sd = {r: round(float(np.std([x["impulse_pct"][r] for x in rows], ddof=1)), 1) for r in REGIONS}
    worst = max(sd, key=sd.get)
    return {"n": len(rows), "selection": "trial with the fewest quality warnings, then the largest pressure-time integral",
            "trials": rows, "load_share_sd_pct": sd,
            "consistency_note": (f"Regional load shares vary by up to {sd[worst]:.1f} percentage points between trials "
                                 f"({REGION_LABELS[worst]}).")}


def analyze_session(feet: list[FootInput], clinical: dict | None = None, acq: AcquisitionConfig | None = None,
                    model_dir: str | None = None, with_figures: bool = True,
                    cfg: PipelineConfig | None = None) -> tuple[dict, dict]:
    """Returns (report, arrays) where arrays holds canonical maps per side for storage/visualisation."""
    acq = acq or AcquisitionConfig()
    reg = ModelRegistry(model_dir)
    clin = ClinicalInfo.from_dict(clinical)
    calibrated = not acq.assumed
    errors, cands = [], {}            # cands: side key -> list of processed trials
    seen, duplicates = {}, []         # identical pressure data uploaded twice (e.g. "file.xlsx" and "file(1).xlsx")
    for fi in feet:
        try:
            rec: Recording = load_any(fi.data if not isinstance(fi.data, str) else fi.data, name=fi.filename)
            side = fi.side or rec.side
            digest = hashlib.sha256(np.ascontiguousarray(rec.frames, np.float32).tobytes()).hexdigest()
            if digest in seen:
                duplicates.append({"file": fi.filename, "same_data_as": seen[digest]})
                continue
            seen[digest] = fi.filename
            step = process_recording(rec.frames, acq, cfg, side_label=side)
            flat, structured = extract(step)
            key = side or f"foot{sum(len(v) for v in cands.values()) + 1}"
            cands.setdefault(key, []).append(dict(fi=fi, rec=rec, side=side, step=step, flat=flat, structured=structured))
        except PipelineError as e:
            errors.append({"file": fi.filename, "error": str(e)})

    results, arrays = {}, {}
    for key, trials in cands.items():
        best = max(trials, key=_trial_quality)       # several trials of one foot: analyse the most complete one
        step, flat, structured, fi, rec, side = (best[k] for k in ("step", "flat", "structured", "fi", "rec", "side"))
        ev = pressure_evidence(structured, flat, reg.normative, calibrated=calibrated)
        if not calibrated:
            ev["calibration_note"] = ("Device physics (pitch, frame rate, units) are assumed, not confirmed; absolute "
                                      "pressure thresholds are not applied and absolute values are indicative only.")
        models = reg.predict(step, flat)
        masks, _ = region_masks(step.peak, step.mask)
        cond = analyse_conditions(step, structured, flat, ev, reg.normative, reg.hva_model, reg.zmap, masks)
        zmap = cond["anomalies"].pop("zmap", None)
        spec = suggest(step, structured, ev, flat, reg.normative, models, cond)
        warnings = [v for k, v in step.qc.items() if k.startswith("warning_")]
        results[key] = {
            "file": fi.filename, "side": side, "side_from_geometry": step.side_geometry,
            "frames": int(rec.frames.shape[0]), "grid": list(rec.frames.shape[1:]),
            "stance_frames": list(step.stance_frames), "qc": step.qc, "quality_warnings": warnings,
            "geometry": {"foot_length_mm": step.foot_length_mm, "foot_width_mm": step.foot_width_mm,
                         "forefoot_width_mm": step.forefoot_width_mm, "heel_width_mm": step.heel_width_mm,
                         "placement_angle_deg": step.angle_deg},
            "features": structured, "evidence": ev, "models": models, "conditions": cond, "insole_spec": spec,
            "trials": _trial_summary(trials, best) if len(trials) > 1 else None,
            "figures": figures(step, spec, zmap) if with_figures else {},
        }
        arrays[key] = {"peak": step.peak, "pti": step.pti, "contact": step.contact, "mask": step.mask,
                       "video": step.video.astype(np.float16), "cop_uv": step.cop_uv, "force_N": step.force_N}
    if not results:
        raise PipelineError("; ".join(f"{e['file']}: {e['error']}" for e in errors) or "No usable recordings.")
    asym = asymmetry_evidence(results.get("L", {}).get("features"), results.get("R", {}).get("features"))
    iw = iwgdf_category(clin)
    all_models = [m for r in results.values() for m in r["models"]]
    overall = overall_dfu_risk(iw, {k: v["evidence"] for k, v in results.items()}, asym, all_models)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "footcore_version": __version__,
        "acquisition": acq.to_dict(), "clinical_input": clin.__dict__, "iwgdf": iw,
        "overall_risk": overall, "asymmetry": asym, "feet": results, "errors": errors, "duplicates_skipped": duplicates,
        "region_labels": REGION_LABELS,
        "disclaimer": "Research prototype for decision support only; not a medical device. "
                      "Findings must be interpreted by a qualified clinician.",
    }
    return _to_py(report), arrays
