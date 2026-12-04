"""Biomechanical feature extraction from a ProcessedStep (canonical frame)."""
from __future__ import annotations

import numpy as np

from .preprocess import ProcessedStep
from .regions import REGIONS, region_masks


def _safe(x, default=np.nan):
    try:
        x = float(x)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def force_curve_features(force: np.ndarray, dt: float) -> dict:
    out = {}
    F = force.astype(np.float64)
    if len(F) < 5 or F.max() <= 0:
        return out
    Fn = F / F.max()
    T = len(F)
    h = T // 2
    i1 = int(np.argmax(Fn[:h])) if h > 0 else 0
    i2 = h + int(np.argmax(Fn[h:]))
    lo, hi = max(i1, int(0.25 * T)), min(i2, int(0.75 * T))
    iv = lo + int(np.argmin(Fn[lo:hi + 1])) if hi > lo else (i1 + i2) // 2
    out.update({
        "force_peak1_rel": Fn[i1], "force_peak2_rel": Fn[i2], "force_valley_rel": Fn[iv],
        "force_t_peak1": i1 / (T - 1), "force_t_peak2": i2 / (T - 1), "force_t_valley": iv / (T - 1),
        "force_valley_ratio": Fn[iv] / max(min(Fn[i1], Fn[i2]), 1e-6),
        "force_peak_ratio_2to1": Fn[i2] / max(Fn[i1], 1e-6),
        "loading_rate_rel_per_s": Fn[i1] / max(i1 * dt, dt),
        "force_max_N": F.max(),
    })
    return out


def cop_features(cop_uv: np.ndarray, length_mm: float, width_mm: float, dt: float) -> dict:
    ok = ~np.isnan(cop_uv[:, 0])
    c = cop_uv[ok]
    if len(c) < 5:
        return {}
    xy = np.stack([c[:, 0] * length_mm, c[:, 1] * width_mm], 1)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    # COP excursion index (Song et al. 1996 style): lateral offset of COP from the straight
    # initial->final COP line, at the anterior third of the trajectory, % of foot width. + = lateral.
    p0, p1 = c[0], c[-1]
    k = int(np.argmin(np.abs(c[:, 0] - (p0[0] + (p1[0] - p0[0]) / 3))))
    t = (c[k, 0] - p0[0]) / max(p1[0] - p0[0], 1e-6)
    v_line = p0[1] + t * (p1[1] - p0[1])
    n = len(c)
    return {
        "cop_path_mm": seg.sum(),
        "cop_ap_range": float(np.ptp(c[:, 0])),
        "cop_ml_range": float(np.ptp(c[:, 1])),
        "cop_v_mean": float(c[:, 1].mean()),
        "cop_v_heel": float(c[: max(1, n // 5), 1].mean()),
        "cop_v_fore": float(c[-max(1, n // 5):, 1].mean()),
        "cop_excursion_index": float((c[k, 1] - v_line) * 100.0),
        "cop_ap_velocity_mm_s": float(np.ptp(xy[:, 0]) / max(n * dt, dt)),
        "cop_time_heel_frac": float((c[:, 0] < 0.30).mean()),
        "cop_time_fore_frac": float((c[:, 0] >= 0.60).mean()),
    }


def arch_index(mask: np.ndarray, toe_u_med: float, toe_u_lat: float) -> float:
    """Cavanagh & Rodgers (1987) arch index: midfoot contact area / total area excluding toes."""
    L, W = mask.shape
    U, V = np.meshgrid(np.linspace(0, 1, L), np.linspace(0, 1, W), indexing="ij")
    toe_u = toe_u_med + (toe_u_lat - toe_u_med) * V
    nt = mask & (U < toe_u)
    if nt.sum() == 0:
        return np.nan
    rows = np.where(nt.any(1))[0]
    r0, r1 = rows.min(), rows.max() + 1
    third = (r1 - r0) / 3
    a_mid = nt[int(r0 + third): int(r0 + 2 * third)].sum()
    return float(a_mid / nt.sum())


def gradient_map(peak: np.ndarray, length_mm: float, width_mm: float) -> np.ndarray:
    L, W = peak.shape
    gu, gv = np.gradient(peak, length_mm / (L - 1), width_mm / (W - 1))
    return np.hypot(gu, gv)   # kPa / mm


def extract(step: ProcessedStep) -> tuple[dict, dict]:
    """Return (flat feature dict for ML, structured dict for reports)."""
    dt = 1.0 / float(step.acq.get("fps", 100.0))
    masks, rinfo = region_masks(step.peak, step.mask)
    m = step.mask
    peak, pti = step.peak, step.pti
    grad = gradient_map(peak, step.foot_length_mm, step.foot_width_mm)
    total_pti = float(pti[m].sum()) or 1.0
    # video region loads over normalised time
    vid = step.video
    f: dict = {
        "stance_time_s": step.stance_time_s,
        "foot_length_mm": step.foot_length_mm,
        "foot_width_mm": step.foot_width_mm,
        "forefoot_width_mm": step.forefoot_width_mm,
        "heel_width_mm": step.heel_width_mm,
        "width_length_ratio": step.foot_width_mm / max(step.foot_length_mm, 1),
        "peak_max_kpa": float(peak.max()),
        "peak_p95_kpa": float(np.percentile(peak[m], 95)) if m.any() else np.nan,
        "peak_mean_kpa": float(peak[m].mean()) if m.any() else np.nan,
        "pti_max_kpas": float(pti.max()),
        "pti_mean_kpas": float(pti[m].mean()) if m.any() else np.nan,
        "contact_area_max_cm2": float(step.area_cm2.max()),
        "gradient_max_kpa_mm": float(grad[m].max()) if m.any() else np.nan,
        "arch_index": arch_index(m, rinfo["toe_line_medial_u"], rinfo["toe_line_lateral_u"]),
        "toe_line_medial_u": rinfo["toe_line_medial_u"],
        "toe_line_lateral_u": rinfo["toe_line_lateral_u"],
    }
    f.update(force_curve_features(step.force_N, dt))
    f.update(cop_features(step.cop_uv, step.foot_length_mm, step.foot_width_mm, dt))
    regions = {}
    for r in REGIONS:
        rm = masks[r]
        if rm.sum() == 0:
            vals = dict(peak_kpa=0.0, mean_peak_kpa=0.0, pti_kpas=0.0, impulse_pct=0.0, area_pct=0.0,
                        contact_frac=0.0, onset_frac=np.nan, t_peak_frac=np.nan, gradient_kpa_mm=0.0)
        else:
            load_t = vid[:, rm].sum(1)
            on = step.onset[rm]
            vals = dict(
                peak_kpa=float(peak[rm].max()),
                mean_peak_kpa=float(peak[rm].mean()),
                pti_kpas=float(pti[rm].max()),
                impulse_pct=float(pti[rm].sum() / total_pti * 100),
                area_pct=float(rm.sum() / max(m.sum(), 1) * 100),
                contact_frac=float(step.contact[rm].max()),
                onset_frac=_safe(np.nanmin(on)) if np.isfinite(on).any() else np.nan,
                t_peak_frac=float(np.argmax(load_t) / max(len(load_t) - 1, 1)) if load_t.max() > 0 else np.nan,
                gradient_kpa_mm=float(grad[rm].max()),
            )
        regions[r] = vals
        for k, v in vals.items():
            f[f"{r}__{k}"] = v
    # clinically used ratios
    fore = sum(regions[r]["impulse_pct"] for r in ("mth1", "mth23", "mth45"))
    rear = regions["heel_medial"]["impulse_pct"] + regions["heel_lateral"]["impulse_pct"]
    f["forefoot_rearfoot_impulse_ratio"] = fore / max(rear, 1e-6)
    med = sum(regions[r]["impulse_pct"] for r in ("heel_medial", "midfoot_medial", "mth1", "hallux"))
    lat = sum(regions[r]["impulse_pct"] for r in ("heel_lateral", "midfoot_lateral", "mth45", "toes_lesser"))
    f["medial_lateral_impulse_index"] = (med - lat) / max(med + lat, 1e-6)
    f["toes_impulse_pct"] = regions["hallux"]["impulse_pct"] + regions["toes_lesser"]["impulse_pct"]
    structured = {"global": {k: v for k, v in f.items() if "__" not in k}, "regions": regions,
                  "region_info": rinfo}
    return f, structured


def symmetry(left: dict, right: dict, keys=None) -> dict:
    """Robinson symmetry index (%) for paired left/right features."""
    keys = keys or [k for k in left if k in right]
    out = {}
    for k in keys:
        a, b = _safe(left[k]), _safe(right[k])
        if np.isfinite(a) and np.isfinite(b) and (abs(a) + abs(b)) > 1e-9:
            out[k] = 200.0 * (a - b) / (abs(a) + abs(b))
    return out
