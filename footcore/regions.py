"""Anatomical region masks in the canonical foot frame (u: heel->toe, v: medial->lateral).

Percentage-mask approach (standard in plantar-pressure literature, e.g. Cavanagh & Ulbrecht style masks;
see docs/REFERENCES.md), with two data-adaptive refinements:
  * the metatarsal-head / toe boundary is located per foot as the pressure valley between the
    metatarsal heads and the toes, separately on the medial and lateral side (oblique MTH line);
  * the midfoot / forefoot boundary is placed parallel to it.
Fallback percentages are used when no clear valley exists (e.g. claw toes / no toe contact).
"""
from __future__ import annotations

import numpy as np

REGIONS = ["heel_medial", "heel_lateral", "midfoot_medial", "midfoot_lateral",
           "mth1", "mth23", "mth45", "hallux", "toes_lesser"]
REGION_LABELS = {
    "heel_medial": "Medial heel", "heel_lateral": "Lateral heel",
    "midfoot_medial": "Medial midfoot (arch)", "midfoot_lateral": "Lateral midfoot",
    "mth1": "1st metatarsal head", "mth23": "2nd-3rd metatarsal heads", "mth45": "4th-5th metatarsal heads",
    "hallux": "Hallux (big toe)", "toes_lesser": "Lesser toes",
}
HEEL_END = 0.30
DEFAULT_TOE_MED, DEFAULT_TOE_LAT = 0.84, 0.76
FOREFOOT_DEPTH = 0.24          # forefoot band depth (fraction of length) behind the toe line


def _valley(profile: np.ndarray, u: np.ndarray, lo: float, hi: float, default: float):
    """Pressure valley between metatarsal heads and toes, blended with the default position by how
    pronounced the dip is (continuous => stable under noise). Returns (u, weight in [0,1])."""
    sel = (u >= lo) & (u <= hi)
    if sel.sum() < 3 or profile[sel].max() <= 0:
        return default, 0.0
    p = profile[sel]
    i = int(np.argmin(p))
    if i in (0, len(p) - 1):
        return default, 0.0
    left, right = p[:i + 1].max(), p[i:].max()
    # prominence of the dip relative to the larger neighbouring peak: a toe 'rebound' that is tiny compared
    # with the metatarsal peak is not a reliable landmark
    depth = (min(left, right) - p[i]) / max(left, right, 1e-6)
    w = float(np.clip((depth - 0.05) / 0.15, 0.0, 1.0))
    return w * float(u[sel][i]) + (1 - w) * default, w


def toe_line(peak: np.ndarray) -> tuple[float, float, bool]:
    """(u at medial edge, u at lateral edge, adaptive?) of the MTH/toe boundary."""
    from scipy.ndimage import gaussian_filter
    L, W = peak.shape
    u = np.linspace(0, 1, L)
    # max-pressure profiles along the foot on a 2-D smoothed map (robust to single-cell noise)
    P = gaussian_filter(peak.astype(float), 1.0)
    med = P[:, : int(W * 0.4)].max(1)
    lat = P[:, int(W * 0.6):].max(1)
    um, wm = _valley(med, u, 0.72, 0.93, DEFAULT_TOE_MED)
    ul, wl = _valley(lat, u, 0.62, 0.88, DEFAULT_TOE_LAT)
    # keep slope plausible (MTH line obliquity)
    ul = float(np.clip(ul, um - 0.18, um + 0.02))
    return float(um), float(ul), bool(max(wm, wl) > 0.5)


def region_masks(peak: np.ndarray, mask: np.ndarray | None = None) -> tuple[dict, dict]:
    L, W = peak.shape
    U, V = np.meshgrid(np.linspace(0, 1, L), np.linspace(0, 1, W), indexing="ij")
    um, ul, adaptive = toe_line(peak)
    toe_u = um + (ul - um) * V                       # oblique toe line
    ff_u = toe_u - FOREFOOT_DEPTH
    m = {}
    heel = U < HEEL_END
    mid = (U >= HEEL_END) & (U < ff_u)
    fore = (U >= ff_u) & (U < toe_u)
    toes = U >= toe_u
    m["heel_medial"], m["heel_lateral"] = heel & (V < 0.5), heel & (V >= 0.5)
    m["midfoot_medial"], m["midfoot_lateral"] = mid & (V < 0.5), mid & (V >= 0.5)
    m["mth1"] = fore & (V < 0.35)
    m["mth23"] = fore & (V >= 0.35) & (V < 0.65)
    m["mth45"] = fore & (V >= 0.65)
    m["hallux"] = toes & (V < 0.40)
    m["toes_lesser"] = toes & (V >= 0.40)
    if mask is not None:
        m = {k: v & mask for k, v in m.items()}
    info = {"toe_line_medial_u": round(um, 3), "toe_line_lateral_u": round(ul, 3),
            "toe_line_adaptive": adaptive, "heel_end_u": HEEL_END}
    return m, info


def label_map(masks: dict) -> np.ndarray:
    lab = np.full(next(iter(masks.values())).shape, -1, int)
    for i, r in enumerate(REGIONS):
        lab[masks[r]] = i
    return lab
