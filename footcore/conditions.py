"""Extra analysis layers on top of the DFU risk assessment. Each layer is linked to an insole element.

Layer                                   method                                         insole element it drives
--------------------------------------  ---------------------------------------------  ---------------------------------
arch type                               arch index vs healthy percentiles              reported; one 14 mm arch fill
pronation / supination pattern          medial-lateral impulse index vs healthy        reported only (no posting)
hallux valgus severity estimate         ridge regression on hallux contact-area share, footwear advice (toe box)
                                        trained only inside the hallux valgus cohort
central forefoot transfer pattern       2nd-3rd MTH load share high while hallux /     metatarsal pad or dome / bar
                                        1st MTH share is low (Hofmann et al. 2019)
heel overload pattern                   heel load share above healthy range            plugs removed at the heel
local anomaly clusters                  pixel-wise z-score against healthy maps,       plugs removed at the site
                                        thresholds calibrated on held-out healthy
                                        people

All values are unit-free (shares, relative maps), so they do not depend on the plate's pressure calibration.
The hallux valgus estimate and pattern flags are screening hints and never add DFU risk points.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .regions import REGION_LABELS, REGIONS

ZMAP_CHANNELS = ("peak_rel", "pti_rel", "contact")
HV_BANDS = ((15.0, "within the normal range (< 15°)"), (20.0, "mild (15–20°)"), (40.0, "moderate (20–40°)"),
            (1e9, "severe (> 40°)"))         # Mann & Coughlin classification of the hallux valgus angle


# ----------------------------------------------------------------------------- model files

def load_json(model_dir: str | None, name: str) -> dict | None:
    if not model_dir:
        return None
    p = os.path.join(model_dir, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- z-map

def relative_maps(peak: np.ndarray, pti: np.ndarray, contact: np.ndarray) -> np.ndarray:
    """Unit-free canonical maps: peak and PTI lightly smoothed (sigma 0.8 cell, against single-cell noise) and divided
    by their own maximum; contact fraction unchanged."""
    from scipy.ndimage import gaussian_filter
    pk = gaussian_filter(np.asarray(peak, np.float32), 0.8); pt = gaussian_filter(np.asarray(pti, np.float32), 0.8)
    return np.stack([pk / max(float(pk.max()), 1e-6), pt / max(float(pt.max()), 1e-6),
                     np.asarray(contact, np.float32)])


def zscore_map(rel: np.ndarray, mu: np.ndarray, sd: np.ndarray, sd_floor: float = 0.05) -> np.ndarray:
    """Load z-score per cell: mean of the peak and pressure-time-integral z-scores (less noisy than either)."""
    z = (rel[:2] - mu[:2]) / np.maximum(sd[:2], sd_floor)
    return z.mean(0)


def find_clusters(rel, mask, mu, sd, contact_prob, z_thr=2.5, min_mass=0.0, sd_floor=0.05, min_pc=0.5) -> list[dict]:
    """Cluster-level inference as in pedobarographic statistical parametric mapping (Pataky et al. 2008): cells whose
    load differs from healthy feet by >= z_thr SD form clusters; a cluster is kept only if its mass (sum of |z| over
    its cells) exceeds min_mass, the 95th percentile of the largest cluster mass seen in healthy people who were not
    part of the reference. Only the area that healthy feet normally touch is tested (contact probability >= min_pc),
    so differences in footprint outline are ignored."""
    from scipy.ndimage import label
    mu, sd, pc = (np.asarray(a, np.float32) for a in (mu, sd, contact_prob))
    z = zscore_map(rel, mu, sd, sd_floor)
    valid = np.asarray(mask, bool) & (pc >= min_pc)
    out = []
    for direction, sel in (("over", valid & (z >= z_thr)), ("under", valid & (z <= -z_thr))):
        lab, n = label(sel)
        for k in range(1, n + 1):
            cells = lab == k
            w = np.abs(z[cells])
            mass = float(w.sum())
            if mass <= min_mass:
                continue
            r, c = np.nonzero(cells)
            out.append({"direction": direction, "cells": int(cells.sum()), "cell_mask": cells, "mass": mass,
                        "u": float((r * w).sum() / w.sum() / (z.shape[0] - 1)),
                        "v": float((c * w).sum() / w.sum() / (z.shape[1] - 1)),
                        "u_range": [float(r.min() / (z.shape[0] - 1)), float(r.max() / (z.shape[0] - 1))],
                        "v_range": [float(c.min() / (z.shape[1] - 1)), float(c.max() / (z.shape[1] - 1))],
                        "max_abs_z": float(w.max())})
    return out


def max_mass(clusters: list[dict], direction: str = "over") -> float:
    return max([c["mass"] for c in clusters if c["direction"] == direction], default=0.0)


def zmap_layer(step, zmodel: dict | None, masks: dict) -> dict:
    if not zmodel:
        return {"available": False, "clusters": [], "why": "healthy pixel reference not installed"}
    mu, sd, pc = (np.array(zmodel[k], np.float32) for k in ("mean", "sd", "contact_prob"))
    if mu.shape[1:] != step.peak.shape:
        return {"available": False, "clusters": [], "why": "map size differs from the healthy reference"}
    rel = relative_maps(step.peak, step.pti, step.contact)
    cl = find_clusters(rel, step.mask, mu, sd, pc, zmodel["z_threshold"], zmodel["min_mass"][0],
                       zmodel.get("sd_floor", 0.05), zmodel.get("min_contact_prob", 0.5))
    cl = [c for c in cl if c["mass"] > zmodel["min_mass"][0 if c["direction"] == "over" else 1]]
    L, W = step.peak.shape
    cell_area = (step.foot_length_mm / L) * (step.foot_width_mm / W)
    res = []
    for c in sorted(cl, key=lambda c: -c["max_abs_z"]):
        overlap = {r: int((c["cell_mask"] & masks[r]).sum()) for r in REGIONS}
        regs = [r for r, n in sorted(overlap.items(), key=lambda kv: -kv[1]) if n > 0]
        res.append({"direction": c["direction"], "region": regs[0] if regs else None,
                    "regions_addressed": regs, "label": REGION_LABELS.get(regs[0], "") if regs else "",
                    "center_mm": [round(c["u"] * step.foot_length_mm, 1), round(c["v"] * step.foot_width_mm, 1)],
                    "extent_mm": [round((c["u_range"][1] - c["u_range"][0]) * step.foot_length_mm + step.foot_length_mm / L, 1),
                                  round((c["v_range"][1] - c["v_range"][0]) * step.foot_width_mm + step.foot_width_mm / W, 1)],
                    "area_mm2": round(c["cells"] * cell_area, 0), "max_z": round(c["max_abs_z"], 1),
                    "mass": round(c["mass"], 1)})
    cal = zmodel.get("calibration", {})
    return {"available": True, "clusters": res, "z_threshold": zmodel["z_threshold"], "min_mass": zmodel["min_mass"],
            "reference": zmodel.get("source"),
            "healthy_false_flag_rate": cal.get("healthy_trials_flagged"),
            "zmap": np.round(np.where(step.mask, zscore_map(rel, mu, sd, zmodel.get("sd_floor", 0.05)), np.nan), 2)}


# ----------------------------------------------------------------------------- hallux valgus estimate

def hv_band(angle: float) -> str:
    return next(txt for lim, txt in HV_BANDS if angle < lim)


def hallux_valgus_layer(flat: dict, model: dict | None) -> dict:
    if not model:
        return {"available": False, "why": "model not installed"}
    x = np.array([flat.get(f, np.nan) for f in model["features"]], float)
    if not np.all(np.isfinite(x)):
        return {"available": False, "why": "hallux contact area could not be measured"}
    z = (x - np.array(model["mean"])) / np.array(model["scale"])
    est = float(z @ np.array(model["coef"]) + model["intercept"])
    cv = model["cv"]
    lo, hi = model["train_range"][model["features"][0]]
    flag = est >= model["screen_cutoff_pred_deg"]
    return {"available": True, "estimate_deg": round(est, 1), "plus_minus_deg": cv["mae_deg"],
            "band": hv_band(est), "likely_ge_30": bool(flag),
            "outside_training_range": bool(not lo <= x[0] <= hi),
            "input": {model["features"][0]: round(float(x[0]), 2)},
            "validation": cv, "screen_cutoff_pred_deg": model["screen_cutoff_pred_deg"],
            "note": ("Estimated from how much of the footprint the big toe covers (a smaller toe print goes with a larger "
                     f"angle). Trained on {cv['n_feet']} feet of people with hallux valgus and radiographs; typical error "
                     f"±{cv['mae_deg']:.0f}°. A screening hint for an X-ray or clinical check, not a measurement.")}


# ----------------------------------------------------------------------------- loading patterns

def _pos(value, pct):
    """Position of a value in the healthy percentiles [2.5, 16, 50, 84, 97.5]: -2 .. +2 (0 = typical)."""
    if pct is None or value is None or not np.isfinite(value):
        return None
    return -2 if value < pct[0] else -1 if value < pct[1] else 0 if value <= pct[3] else 1 if value <= pct[4] else 2


def transfer_pattern(flat: dict, nf: dict) -> dict:
    """Central forefoot transfer pattern: 2nd-3rd metatarsal heads carry more, the big toe / 1st head less (Hofmann
    et al. 2019, hallux valgus; also the mechanism behind transfer metatarsalgia)."""
    c = _pos(flat.get("mth23__impulse_pct"), nf.get("mth23__impulse_pct"))
    h = _pos(flat.get("hallux__impulse_pct"), nf.get("hallux__impulse_pct"))
    m = _pos(flat.get("mth1__impulse_pct"), nf.get("mth1__impulse_pct"))
    if c is None or (h is None and m is None):
        return {"present": False, "strength": None, "why": "load shares unavailable"}
    medial_low = min(v for v in (h, m) if v is not None)
    present = c >= 1 and medial_low <= -1
    strength = "strong" if present and (c == 2 or medial_low == -2) else ("present" if present else None)
    return {"present": bool(present), "strength": strength,
            "mth23_share_pct": _r(flat.get("mth23__impulse_pct")), "hallux_share_pct": _r(flat.get("hallux__impulse_pct")),
            "mth1_share_pct": _r(flat.get("mth1__impulse_pct")),
            "rule": "2nd-3rd metatarsal head load share above the healthy 84th percentile while the big toe or 1st "
                    "metatarsal head share is below the healthy 16th percentile"}


def heel_pattern(flat: dict, nf: dict, hotspots: list) -> dict:
    pos = [_pos(flat.get(f"{r}__impulse_pct"), nf.get(f"{r}__impulse_pct")) for r in ("heel_medial", "heel_lateral")]
    pos = [p for p in pos if p is not None]
    heel_hot = [h for h in hotspots if h["region"].startswith("heel")]
    present = bool(heel_hot) or (bool(pos) and max(pos) == 2)
    return {"present": present,
            "heel_share_pct": _r((flat.get("heel_medial__impulse_pct") or 0) + (flat.get("heel_lateral__impulse_pct") or 0)),
            "rule": "a heel hotspot, or a medial/lateral heel load share above the healthy 97.5th percentile"}


def _r(v, n=1):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def foot_type_layers(structured: dict, nf: dict) -> dict:
    """Arch type and pronation / supination loading pattern (published methods, existing layers)."""
    from .insole import arch_type
    g = structured["global"]
    at, basis = arch_type(g.get("arch_index"), nf.get("arch_index"))
    mli = g.get("medial_lateral_impulse_index")
    pct = nf.get("medial_lateral_impulse_index")
    hi = pct[3] if pct else 0.25
    lo = pct[1] if pct else -0.25
    if mli is None or not np.isfinite(mli):
        roll = "unknown"
    else:
        roll = "pronation pattern (medial loading)" if mli > hi else "supination pattern (lateral loading)" if mli < lo else "neutral"
    return {"arch": {"type": at, "basis": basis, "arch_index": _r(g.get("arch_index"), 3)},
            "rolling": {"pattern": roll, "medial_lateral_impulse_index": _r(mli, 3), "healthy_range": [round(lo, 3), round(hi, 3)]}}


def analyse_conditions(step, structured: dict, flat: dict, evidence: dict, normative: dict | None,
                       hva_model: dict | None, zmodel: dict | None, masks: dict) -> dict:
    nf = (normative or {}).get("features", {})
    ft = foot_type_layers(structured, nf)
    out = {"arch": ft["arch"], "rolling": ft["rolling"],
           "hallux_valgus": hallux_valgus_layer(flat, hva_model),
           "transfer": transfer_pattern(flat, nf),
           "heel": heel_pattern(flat, nf, evidence.get("hotspots", [])),
           "anomalies": zmap_layer(step, zmodel, masks)}
    out["summary"] = summarise(out)
    return out


def summarise(c: dict) -> list[dict]:
    """One line per layer for the app / printable report: finding and the insole element it drives."""
    rows = []
    a = c["arch"]
    rows.append({"layer": "Arch type", "finding": f"{a['type']} arch" if a["type"] != "unknown" else "unknown",
                 "flag": a["type"] in ("high", "flat"),
                 "insole": "arch type reported for the orthotist; one 14 mm arch fill for every type"})
    r = c["rolling"]
    rows.append({"layer": "Rolling pattern", "finding": r["pattern"], "flag": r["pattern"] not in ("neutral", "unknown"),
                 "insole": "reported only; no wedge or post"})
    hv = c["hallux_valgus"]
    if hv.get("available"):
        f = f"estimated angle {hv['estimate_deg']:.0f}° ± {hv['plus_minus_deg']:.0f}° ({hv['band']})"
        if hv["likely_ge_30"]:
            f += "; 30° or more is likely"
        rows.append({"layer": "Hallux valgus (screening)", "finding": f, "flag": hv["likely_ge_30"],
                     "insole": "footwear advice: wide, deep toe box"})
    t = c["transfer"]
    rows.append({"layer": "Forefoot transfer pattern",
                 "finding": f"{t['strength']}: 2nd–3rd heads {t['mth23_share_pct']}% of load" if t["present"] else "not present",
                 "flag": t["present"], "insole": "metatarsal pad"})
    h = c["heel"]
    rows.append({"layer": "Heel overload", "finding": "present" if h["present"] else "not present", "flag": h["present"],
                 "insole": "plugs removed at the more loaded heel region"})
    an = c["anomalies"]
    if an.get("available"):
        over = [x for x in an["clusters"] if x["direction"] == "over"]
        site = [x for x in over if not (x["region"] or "").startswith("midfoot")]
        mid = [x for x in over if (x["region"] or "").startswith("midfoot")]
        under = [x for x in an["clusters"] if x["direction"] == "under"]
        parts = [f"overloaded: " + ", ".join(f"{x['label']} (z {x['max_z']})" for x in site)] if site else []
        if mid:
            parts.append("midfoot loaded more than in healthy feet (" + ", ".join(x["label"] for x in mid)
                         + "): handled by the arch fill")
        if under:
            parts.append("under-loaded: " + ", ".join(x["label"] for x in under))
        rows.append({"layer": "Local anomalies vs healthy maps", "finding": "; ".join(parts) or "none",
                     "flag": bool(site), "insole": "plugs removed at the site (midfoot: arch fill)"})
    return rows
