"""Gait features from sparse in-shoe sensors (DFN-DS, PlantPre, PhysioNet gaitpdb) and the
'virtual insole' bridge that samples a canonical plate recording at the same sensor positions.

Bridge idea (D-008): models trained on labelled insole cohorts can be applied to plate data only through
features that (a) exist in both modalities and (b) are invariant to sensor units/gain. We therefore use
*relative* quantities: load shares, timing fractions, force-curve shape and sensor-COP geometry.
"""
from __future__ import annotations

import numpy as np

# Sensor positions in the canonical frame (u: heel 0 -> toe 1, v: medial 0 -> lateral 1).
# scut8: DFN-DS / PlantPre insole (photo in MSSDA supplement, Fig. 3). Channel identity verified from
#        data: 7,8 load first (heel); 1 last (hallux); 5 carries ~1.5% (medial arch). See D-009.
SCUT8 = {
    "names": ["hallux", "mth1", "mth23", "mth45", "midfoot_medial", "midfoot_lateral", "heel_medial", "heel_lateral"],
    "uv": [(0.91, 0.21), (0.75, 0.16), (0.79, 0.47), (0.72, 0.86), (0.44, 0.35), (0.45, 0.82), (0.10, 0.35), (0.105, 0.70)],
}
# gaitpdb8: PhysioNet gaitpdb (Ultraflex) format.txt coordinates, |X| 300 = medial, 700 = lateral,
#           Y -800 (heel) .. +800 (toe). Mapped to u = 0.08..0.92, v = 0.2..0.8 (inside the footprint).
GAITPDB8 = {
    "names": ["heel", "rear_lateral", "rear_medial", "mid_lateral", "mid_medial", "fore_lateral", "fore_medial", "toe"],
    "uv": [(0.08 + 0.84 * (y + 800) / 1600, 0.2 + 0.6 * (abs(x) - 300) / 400) for x, y in
           [(-500, -800), (-700, -400), (-300, -400), (-700, 0), (-300, 0), (-700, 400), (-300, 400), (-500, 800)]],
}
LAYOUTS = {"scut8": SCUT8, "gaitpdb8": GAITPDB8}
SENSOR_RADIUS_MM = 8.0
N_NORM = 50  # samples per stance after time normalisation


# ----------------------------------------------------------------------------- stance segmentation

def remove_baseline(S: np.ndarray, q: float = 5.0) -> np.ndarray:
    """Subtract each channel's resting offset (low percentile) - SCUT insoles read ~5-8 units during swing."""
    S = np.nan_to_num(S.astype(np.float32))
    return np.clip(S - np.percentile(S, q, axis=0, keepdims=True), 0, None)


def segment_stances(S: np.ndarray, fs: float, min_s: float = 0.25, max_s: float = 2.0, rel_thr: float = 0.08):
    """Stance intervals of one foot from its summed sensor signal. Ignores segments touching the ends."""
    tot = remove_baseline(S).sum(1)
    if tot.max() <= 0:
        return []
    thr = rel_thr * np.percentile(tot, 95)
    on = tot > thr
    segs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            if i > 0 and j < n and min_s * fs <= j - i <= max_s * fs:
                segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    t0 = np.linspace(0, 1, len(x))
    t1 = np.linspace(0, 1, n)
    return np.stack([np.interp(t1, t0, x[:, k]) for k in range(x.shape[1])], 1)


# ----------------------------------------------------------------------------- per-stance features

def stance_features(seg: np.ndarray, stance_s: float, layout=SCUT8) -> dict:
    """Unit-free features of one stance. seg: (n, 8) raw sensor values."""
    seg = np.clip(np.nan_to_num(seg), 0, None)
    x = _resample(seg, N_NORM)
    names = layout["names"]
    uv = np.array(layout["uv"])
    tot = x.sum(1)
    f = {"stance_s": stance_s}
    imp = x.sum(0)
    share = imp / max(imp.sum(), 1e-9)
    pk = x.max(0)
    pkrel = pk / max(pk.sum(), 1e-9)
    for k, nm in enumerate(names):
        f[f"share_{nm}"] = share[k]
        f[f"peakrel_{nm}"] = pkrel[k]
        col = x[:, k]
        if col.max() > 0:
            act = col > 0.1 * col.max()
            f[f"tpeak_{nm}"] = np.argmax(col) / (N_NORM - 1)
            f[f"on_{nm}"] = np.argmax(act) / (N_NORM - 1)
            f[f"off_{nm}"] = (N_NORM - 1 - np.argmax(act[::-1])) / (N_NORM - 1)
        else:
            f[f"tpeak_{nm}"] = f[f"on_{nm}"] = f[f"off_{nm}"] = np.nan
    # summed force curve shape
    F = tot / max(tot.max(), 1e-9)
    h = N_NORM // 2
    i1, i2 = int(np.argmax(F[:h])), h + int(np.argmax(F[h:]))
    iv = i1 + int(np.argmin(F[i1:i2 + 1])) if i2 > i1 else h
    f.update(fc_peak1=F[i1], fc_peak2=F[i2], fc_valley=F[iv], fc_t1=i1 / (N_NORM - 1), fc_t2=i2 / (N_NORM - 1),
             fc_tv=iv / (N_NORM - 1), fc_valley_ratio=F[iv] / max(min(F[i1], F[i2]), 1e-6))
    # sensor-based COP trajectory
    w = x / np.maximum(tot[:, None], 1e-9)
    cu, cv = w @ uv[:, 0], w @ uv[:, 1]
    ok = tot > 0.05 * tot.max()
    if ok.sum() > 3:
        f.update(cop_u_range=float(np.ptp(cu[ok])), cop_v_mean=float(cv[ok].mean()),
                 cop_v_early=float(cv[ok][: max(1, ok.sum() // 4)].mean()),
                 cop_v_late=float(cv[ok][-max(1, ok.sum() // 4):].mean()),
                 cop_v_range=float(np.ptp(cv[ok])))
    # regional ratios
    U, Vv = uv[:, 0], uv[:, 1]
    fore = share[U >= 0.6].sum()
    heel = share[U < 0.3].sum()
    f["fore_heel_ratio"] = fore / max(heel, 1e-6)
    f["medial_lateral_index"] = share[Vv < 0.45].sum() - share[Vv > 0.55].sum()
    f["midfoot_share"] = share[(U >= 0.3) & (U < 0.6)].sum()
    return f


BRIDGE_PREFIXES = ("share_", "peakrel_", "tpeak_", "on_", "off_", "fc_", "cop_", "fore_heel_ratio",
                   "medial_lateral_index", "midfoot_share", "stance_s")


def bridge_feature_names(layout=SCUT8) -> list[str]:
    dummy = stance_features(np.random.rand(20, len(layout["names"])), 0.7, layout)
    return sorted(k for k in dummy if k.startswith(BRIDGE_PREFIXES))


# ----------------------------------------------------------------------------- per-subject aggregation

def foot_features(S: np.ndarray, fs: float, layout=SCUT8, max_stances: int | None = None) -> tuple[dict, list]:
    S = remove_baseline(S)
    segs = segment_stances(S, fs)
    if max_stances:
        segs = segs[:max_stances]
    rows = [stance_features(S[a:b], (b - a) / fs, layout) for a, b in segs]
    out = {"n_stances": len(rows)}
    if not rows:
        return out, segs
    keys = rows[0].keys()
    M = np.array([[r.get(k, np.nan) for k in keys] for r in rows], float)
    med = np.nanmedian(M, 0)
    for k, v in zip(keys, med):
        out[k] = v
    # variability (insole-only, not bridgeable): CV of stance time and of key shape features
    for k in ("stance_s", "fc_peak1", "fc_valley", "cop_v_mean", "fc_t1"):
        if k in keys:
            col = M[:, list(keys).index(k)]
            out[f"var_cv_{k}"] = float(np.nanstd(col) / max(abs(np.nanmean(col)), 1e-9))
    if len(segs) > 2:
        starts = np.array([a for a, _ in segs]) / fs
        stride = np.diff(starts)
        stride = stride[(stride > 0.6) & (stride < 2.5)]
        if len(stride):
            out["var_stride_s"] = float(np.median(stride))
            out["var_cv_stride"] = float(np.std(stride) / max(np.mean(stride), 1e-9))
            out["var_swing_frac"] = float(1 - out["stance_s"] / np.median(stride))
    return out, segs


def subject_features(left: np.ndarray, right: np.ndarray, fs: float, layout=SCUT8) -> dict:
    fl, _ = foot_features(left, fs, layout)
    fr, _ = foot_features(right, fs, layout)
    out = {}
    for k in set(fl) | set(fr):
        a, b = fl.get(k, np.nan), fr.get(k, np.nan)
        out[f"mean__{k}"] = np.nanmean([a, b]) if np.isfinite([a, b]).any() else np.nan
        if k.startswith(("share_", "stance_s", "fc_", "cop_v_mean")) and np.isfinite([a, b]).all():
            out[f"asym__{k}"] = abs(a - b) / max((abs(a) + abs(b)) / 2, 1e-9)
    return out


# ----------------------------------------------------------------------------- virtual insole (plate -> sensors)

def virtual_insole(video: np.ndarray, length_mm: float, width_mm: float, layout=SCUT8,
                   radius_mm: float = SENSOR_RADIUS_MM) -> np.ndarray:
    """Sample a canonical stance video (T, L, W) at the layout's sensor positions -> (T, n_sensors)."""
    T, L, W = video.shape
    U, V = np.meshgrid(np.linspace(0, 1, L), np.linspace(0, 1, W), indexing="ij")
    out = np.zeros((T, len(layout["uv"])), np.float32)
    for k, (u, v) in enumerate(layout["uv"]):
        d = np.hypot((U - u) * length_mm, (V - v) * width_mm)
        m = d <= radius_mm
        if not m.any():
            m = d <= d.min() + 1e-6
        out[:, k] = video[:, m].mean(1)
    return out


def plate_bridge_features(step, layout=SCUT8) -> dict:
    """Per-stance insole-style features for a processed plate step (ProcessedStep)."""
    S = virtual_insole(step.video, step.foot_length_mm, step.foot_width_mm, layout)
    return stance_features(S, step.stance_time_s, layout)
