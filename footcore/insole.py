"""Custom insole design (hand-off to the CAD / manufacturing stage).

Coordinate system of the spec (all mm, per foot):
    x: along the foot, 0 = back of the heel, increasing towards the toes
    y: across the foot, 0 = medial edge of the footprint, increasing laterally

Pipeline (every number is tagged with its source; the spec repeats them in `parameter_sources`):
  1. Base prototype, used as it is when there is no hotspot
       layer stack                   Lin et al. 2013 (3 mm EVA A35 / 2 mm attachment / 6 mm PORON A50, 1 cm plugs)
       arch type                     Cavanagh & Rodgers 1987 arch index (or the healthy-map percentiles)
       arch fill height              Jiang et al. 2021 (normal arch 12-16 mm -> 14 mm)
       arch fill zone                the medial midfoot region of footcore/regions.py (measured footprint)
       metatarsal support position   Hastings et al. 2007 (6.1-10.6 mm proximal to the metatarsal-head line)
       pad or bar                    Zwaferink et al. 2020 (pad for MTH2-4, bar for MTH1 and/or MTH5)
  2. Hotspot step                    Lin et al. 2013: remove the plugs of the forefoot region with the highest
                                     peak pressure (hallux, MTH1, MTH2-3, MTH4-5)
  3. Refinement and check            Tang et al. 2019 update rule with the FE model of footcore/fea.py; verdict on
                                     the Liu et al. 2025 / Bus et al. criteria (>= 25 % lower, < 400 kPa)
Values with no published source are labelled as such (CAD template values, footwear-fitting conventions).
Tissue modulus, tissue thickness and bone-head radius cannot be measured with a pressure plate: they are sampled
over literature ranges in fea.py.
"""
from __future__ import annotations

import os

import numpy as np
from matplotlib.path import Path as MplPath

from . import fea
from .preprocess import ProcessedStep
from .regions import REGION_LABELS, REGIONS, region_masks

SPEC_VERSION = "3.0"

# ----------------------------------------------------------------------------- constants (tagged by source)
# [paper] Lin et al. 2013, J Foot Ankle Res 6:29 (layer stack and plug grid)
TOP_LAYER = {"layer": "top cover", "material": "EVA", "thickness_mm": 3.0, "shore_a": 35, "shore_a_range": [35, 35]}
PLUG_LAYER = {"layer": "plug layer (removable 10 x 10 mm plugs)", "material": "PORON", "thickness_mm": 6.0,
              "shore_a": 50, "shore_a_range": [50, 50]}
ATTACHMENT_LAYER = {"layer": "attachment (between top cover and plug layer)", "material": "velcro + velvet",
                    "thickness_mm": 2.0}
PLUG_SIZE_MM = 10.0
TOTAL_THICKNESS_MM = TOP_LAYER["thickness_mm"] + ATTACHMENT_LAYER["thickness_mm"] + PLUG_LAYER["thickness_mm"]
LIN_REGIONS = ("hallux", "mth1", "mth23", "mth45")         # forefoot regions compared by Lin et al. 2013
# [paper] Jiang et al. 2021, Sensors 21:1780: normal arch height 12-16 mm, midfoot height set to 14 mm
ARCH_HEIGHT_MM, ARCH_HEIGHT_RANGE_MM = 14.0, [12.0, 16.0]
# [paper] Hastings et al. 2007, Foot Ankle Int 28:84-88: pad 6.1-10.6 mm proximal to the metatarsal-head line
MET_DISTAL_EDGE_MM, MET_APEX_MM = 6.1, 10.6
# [paper] Zwaferink et al. 2020, PLoS ONE 15:e0224010: pad for high pressure at MTH2-4, bar for MTH1 and/or MTH5
PAD_REGIONS, BAR_REGIONS = ("mth23",), ("mth1", "mth45")
# [no published source: CAD template values] pad / bar dimensions and material
MET_PAD = {"size_along_frac_length": 0.11, "size_along_clamp_mm": [22.0, 32.0], "size_across_frac_width": 0.28, "height_mm": 6.0, "height_range_mm": [4.0, 8.0]}
MET_BAR = {"size_along_frac_length": None, "size_along_clamp_mm": [20.0, 20.0], "size_across_frac_width": 0.80, "height_mm": 5.0, "height_range_mm": [3.0, 6.0]}
MET_MATERIAL, MET_SHORE_A = "PORON (same as the plug layer)", 50
# [convention] footwear fitting
TOE_ALLOWANCE_MM, OUTLINE_MARGIN_MM, PARIS_ALLOWANCE_MM = 10.0, 3.0, 15.0
HEEL_CUP_DEPTH_MM = 15.0


def shore_a_to_young_mpa(s: float) -> float:
    """Gent (1958) relation between Shore A hardness and Young's modulus (rubber-like solids)."""
    return 0.0981 * (56 + 7.62336 * s) / (0.137505 * (254 - 2.54 * s))


def arch_type(ai: float, normative_pct: list | None) -> tuple[str, str]:
    """Return (type, basis). Prefer device-relative normative percentiles; fall back to Cavanagh & Rodgers 1987."""
    if ai is None or not np.isfinite(ai):
        return "unknown", "arch index unavailable"
    if normative_pct:
        lo, hi = normative_pct[1], normative_pct[3]          # 16th / 84th percentile of healthy feet
        t = "high" if ai < lo else ("flat" if ai > hi else "normal")
        return t, f"arch index {ai:.3f} vs healthy 16th-84th percentile [{lo:.3f}, {hi:.3f}]"
    t = "high" if ai <= 0.21 else ("flat" if ai >= 0.26 else "normal")
    return t, f"arch index {ai:.3f} (Cavanagh & Rodgers 1987 cut-offs 0.21 / 0.26)"


def _medial_hull(med: np.ndarray, r0: int, r1: int) -> np.ndarray:
    """Medial edge bridged across inward notches: the lower convex hull of (row, medial column) between r0 and r1.
    A footprint's medial edge bends inwards at the arch, where the foot does not touch the plate; an insole
    (and the last it is made on) has a medial border that runs straight from the heel to the ball of the foot,
    so the arch fill sits on the insole and not beside it."""
    pts = [(r, med[r]) for r in range(r0, r1 + 1)]
    hull: list[tuple[int, float]] = []
    for p in pts:                                               # Andrew's monotone chain, lower hull
        while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                                  - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])) <= 0:
            hull.pop()
        hull.append(p)
    out = med.copy()
    out[r0:r1 + 1] = np.interp(np.arange(r0, r1 + 1), [h[0] for h in hull], [h[1] for h in hull])
    return np.minimum(out, med)


def outline_polygon(mask: np.ndarray, length_mm: float, width_mm: float, step: int = 2) -> list[list[float]]:
    """Medial and lateral footprint edges per canonical row -> closed polygon (mm) with a margin.
    Rows without contact (high-arch midfoot gap) are interpolated so the insole is continuous, and the medial
    edge is bridged across the arch (`_medial_hull`) so the insole covers the arch even where the foot does not
    touch the plate."""
    L, W = mask.shape
    rows = np.arange(L)
    med, lat = np.full(L, np.nan), np.full(L, np.nan)
    for r in rows:
        c = np.where(mask[r])[0]
        if len(c):
            med[r], lat[r] = c.min(), c.max()
    ok = ~np.isnan(med)
    if ok.sum() < 2:
        return []
    med = np.interp(rows, rows[ok], med[ok]); lat = np.interp(rows, rows[ok], lat[ok])
    r0, r1 = rows[ok].min(), rows[ok].max()
    med = _medial_hull(med, int(r0), int(r1))
    xs = (rows / (L - 1)) * length_mm
    to_y = lambda c: c / (W - 1) * width_mm
    medial = [[round(xs[r], 1), round(to_y(med[r]) - OUTLINE_MARGIN_MM, 1)] for r in range(r0, r1 + 1, step)]
    lateral = [[round(xs[r], 1), round(to_y(lat[r]) + OUTLINE_MARGIN_MM, 1)] for r in range(r1, r0 - 1, -step)]
    if medial and lateral:
        tip_y = (medial[-1][1] + lateral[0][1]) / 2
        medial.append([round(xs[r1] + TOE_ALLOWANCE_MM, 1), round(tip_y, 1)])
    return medial + lateral


def _peak_xy(step: ProcessedStep, mask_r: np.ndarray):
    L, W = step.peak.shape
    if not mask_r.any():
        return None
    pk = np.where(mask_r, step.peak, -1)
    i, j = np.unravel_index(np.argmax(pk), pk.shape)
    return float(i / (L - 1) * step.foot_length_mm), float(j / (W - 1) * step.foot_width_mm)


def _to_cell(step: ProcessedStep, x: np.ndarray, y: np.ndarray):
    """mm -> canonical grid index (clipped)."""
    L, W = step.peak.shape
    i = np.clip(np.round(np.asarray(x) / step.foot_length_mm * (L - 1)).astype(int), 0, L - 1)
    j = np.clip(np.round(np.asarray(y) / step.foot_width_mm * (W - 1)).astype(int), 0, W - 1)
    return i, j


def _regions_under(fp: np.ndarray, masks: dict, min_share: float = 0.15) -> list[str]:
    n = fp.sum() or 1
    share = {r: (fp & masks[r]).sum() / n for r in REGIONS}
    return [r for r, s in sorted(share.items(), key=lambda kv: -kv[1]) if s >= min_share]


# ----------------------------------------------------------------------------- plug grid (Lin et al. 2013)
def plug_grid(outline: list) -> np.ndarray:
    """Lower-left corners [x, y] (mm) of the 10 x 10 mm plugs whose centre lies inside the insole outline.
    The grid is anchored at x = 0 (back of the heel) and y = 0 (medial edge of the footprint)."""
    poly = np.array(outline, float)
    if len(poly) < 3:
        return np.zeros((0, 2))
    x0 = np.floor(poly[:, 0].min() / PLUG_SIZE_MM) * PLUG_SIZE_MM
    y0 = np.floor(poly[:, 1].min() / PLUG_SIZE_MM) * PLUG_SIZE_MM
    xs = np.arange(x0, poly[:, 0].max(), PLUG_SIZE_MM); ys = np.arange(y0, poly[:, 1].max(), PLUG_SIZE_MM)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    corners = np.c_[X.ravel(), Y.ravel()]
    inside = MplPath(poly).contains_points(corners + PLUG_SIZE_MM / 2)
    return corners[inside]


def _plugs_in_mask(step, grid: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
    """Plugs whose centre falls in the given canonical-grid mask."""
    if not len(grid):
        return np.zeros(0, bool)
    c = grid + PLUG_SIZE_MM / 2
    i, j = _to_cell(step, c[:, 0], c[:, 1])
    inb = (c[:, 0] >= 0) & (c[:, 0] <= step.foot_length_mm) & (c[:, 1] >= 0) & (c[:, 1] <= step.foot_width_mm)
    return inb & region_mask[i, j]


def _plugs_in_rings(grid: np.ndarray, center, rings: list) -> np.ndarray:
    """Plugs whose centre lies in a removed ring of the FE model around `center`."""
    if not len(grid):
        return np.zeros(0, bool)
    d = np.hypot(grid[:, 0] + PLUG_SIZE_MM / 2 - center[0], grid[:, 1] + PLUG_SIZE_MM / 2 - center[1])
    k = (d // PLUG_SIZE_MM).astype(int)
    rings = np.array(list(rings) + [False], bool)
    return rings[np.clip(k, 0, len(rings) - 1)]


def _plug_footprint(step, cells: np.ndarray) -> np.ndarray:
    """Canonical-grid mask covered by the given plugs."""
    L, W = step.peak.shape
    X = np.linspace(0, step.foot_length_mm, L)[:, None] * np.ones((1, W))
    Y = np.ones((L, 1)) * np.linspace(0, step.foot_width_mm, W)[None, :]
    fp = np.zeros((L, W), bool)
    for x0, y0 in cells:
        fp |= (X >= x0) & (X < x0 + PLUG_SIZE_MM) & (Y >= y0) & (Y < y0 + PLUG_SIZE_MM)
    return fp


# ----------------------------------------------------------------------------- design blocks
def metatarsal_head_line(step, masks) -> dict:
    pts = {r: _peak_xy(step, masks[r]) for r in ("mth1", "mth23", "mth45")}
    return {r: ([round(p[0], 1), round(p[1], 1)] if p else None) for r, p in pts.items()}


def _line_x_at(line: dict, y: float) -> float | None:
    pts = sorted([p for p in line.values() if p], key=lambda p: p[1])
    if not pts:
        return None
    if len(pts) == 1:
        return pts[0][0]
    return float(np.interp(y, [p[1] for p in pts], [p[0] for p in pts]))


def arch_support(step, g: dict, nf: dict, outline: list | None = None) -> tuple[dict, list[str]]:
    """Arch fill of Jiang et al. 2021 height over the medial midfoot region of the footprint geometry, limited
    to the part of that region that lies on the insole (inside `outline`)."""
    at, basis = arch_type(g.get("arch_index"), nf.get("arch_index"))
    zone, _ = region_masks(step.peak, None)                     # region geometry, not limited to contact cells
    z = zone["midfoot_medial"]
    L, W = z.shape
    ii, jj = np.nonzero(z)
    xmm = ii / (L - 1) * step.foot_length_mm; ymm = jj / (W - 1) * step.foot_width_mm
    if outline is not None and len(outline) >= 3:
        on = MplPath(np.array(outline, float)).contains_points(np.c_[xmm, ymm])
        if on.any():
            xmm, ymm = xmm[on], ymm[on]
    x0, x1, y0, y1 = float(xmm.min()), float(xmm.max()), float(ymm.min()), float(ymm.max())
    spec = {"type": "total-contact medial arch fill", "arch_type": at, "basis": basis,
            "apex_mm": [round((x0 + x1) / 2, 1), round((y0 + y1) / 2, 1)],
            "zone_mm": {"x": [round(x0, 1), round(x1, 1)], "y": [round(y0, 1), round(y1, 1)]},
            "length_mm": round(x1 - x0, 1), "width_mm": round(y1 - y0, 1),
            "added_height_mm": list(ARCH_HEIGHT_RANGE_MM), "cad_starting_value_mm": ARCH_HEIGHT_MM,
            "height_mm": ARCH_HEIGHT_MM, "material": PLUG_LAYER["material"] + " (same as the plug layer)",
            "shore_a": PLUG_LAYER["shore_a"],
            "height_source": "Jiang et al. 2021: normal arch height 12-16 mm, midfoot height set to 14 mm",
            "zone_source": ("medial midfoot region of footcore/regions.py on the measured footprint, limited to the "
                            "insole outline")}
    note = (f"Arch type '{at}' ({basis}). Arch fill {ARCH_HEIGHT_MM:.0f} mm high over the medial midfoot region "
            f"(Jiang et al. 2021; no published source gives a different height per arch type, so one height is used "
            f"and the arch type is reported for the orthotist). Lin et al. 2013 found an arch support lowered the "
            f"offloaded forefoot pressure by a further 9.5 %.")
    return spec, [note]


def metatarsal_support(step, masks, hot_regions: dict, cond: dict, line: dict) -> tuple[dict, list[str]]:
    Wmm = step.foot_width_mm
    mth_hot = [r for r in ("mth1", "mth23", "mth45") if r in hot_regions]
    over = [c for c in cond.get("anomalies", {}).get("clusters", []) if c["direction"] == "over"
            and c["region"] in ("mth1", "mth23", "mth45")]
    transfer = cond.get("transfer", {}).get("present", False)
    hv_flag = cond.get("hallux_valgus", {}).get("likely_ge_30", False)
    involved = sorted(set(mth_hot) | {c["region"] for c in over} | ({"mth23"} if transfer else set()),
                      key=["mth1", "mth23", "mth45"].index)
    none = {"type": "none", "center_mm": None, "height_mm": None, "material": None, "shore_a": None,
            "distal_edge_offset_proximal_to_metatarsal_head_mm": None,
            "apex_offset_proximal_to_metatarsal_head_mm": None, "metatarsal_head_line_mm": line,
            "reason": "no forefoot hotspot, transfer pattern or forefoot anomaly"}
    if not involved:
        return none, []
    why = []
    if mth_hot:
        why.append("hotspot at " + ", ".join(REGION_LABELS[r] for r in mth_hot))
    if over:
        why.append("load above healthy maps at " + ", ".join(sorted({c["label"] for c in over})))
    if transfer:
        why.append("central forefoot transfer pattern")
    if hv_flag:
        why.append("hallux valgus estimate 30° or more (transfer load expected)")
    if any(r in BAR_REGIONS for r in involved):
        typ, shape, dims = "transmetatarsal_bar", "bar, proximal edge bevelled", MET_BAR
        cy = 0.50 * Wmm
    else:
        typ, shape, dims = "metatarsal_pad_or_dome", "teardrop, apex in the distal third", MET_PAD
        cy = (line.get("mth23") or [0, 0.5 * Wmm])[1]
    lo, hi = dims["size_along_clamp_mm"]
    along = lo if dims["size_along_frac_length"] is None else min(max(dims["size_along_frac_length"] * step.foot_length_mm, lo), hi)
    size = [round(along, 1), round(dims["size_across_frac_width"] * Wmm, 1)]
    head_x = _line_x_at(line, cy)
    if head_x is None:
        return none, []
    distal_edge = head_x - MET_DISTAL_EDGE_MM
    cx = distal_edge - size[0] / 2
    spec = {"type": typ, "shape": shape, "center_mm": [round(cx, 1), round(cy, 1)], "size_mm": size,
            "apex_mm": [round(head_x - MET_APEX_MM, 1), round(cy, 1)], "height_mm": dims["height_mm"],
            "height_range_mm": dims["height_range_mm"], "material": MET_MATERIAL, "shore_a": MET_SHORE_A,
            "shore_a_range": [MET_SHORE_A, MET_SHORE_A],
            "distal_edge_offset_proximal_to_metatarsal_head_mm": MET_DISTAL_EDGE_MM,
            "apex_offset_proximal_to_metatarsal_head_mm": MET_APEX_MM,
            "metatarsal_head_line_mm": line, "regions_addressed": involved,
            "reason": "; ".join(why),
            "basis": ("Position: Hastings et al. 2007, 6.1-10.6 mm proximal to the metatarsal-head line (-32 %); a pad "
                      "> 1.8 mm distal to the line raised pressure. Type: Zwaferink et al. 2020, pad for MTH2-4, bar "
                      "for MTH1 and/or MTH5."),
            "dimensions_source": "CAD template values; no published source for pad / bar size and height found"}
    note = (f"Metatarsal support ({typ.replace('_', ' ')}) because of {spec['reason']}: front edge "
            f"{MET_DISTAL_EDGE_MM} mm and apex {MET_APEX_MM} mm behind the metatarsal-head line (Hastings et al. "
            f"2007); {'bar' if typ == 'transmetatarsal_bar' else 'pad'} per Zwaferink et al. 2020. Size and height "
            f"are CAD template values.")
    return spec, [note]


def _triggers(evidence: dict, cond: dict) -> tuple[dict, set]:
    """Upstream findings that call for offloading: pressure hotspots and healthy-map overload clusters, by region."""
    hot = {h["region"]: {"source": ["pressure hotspot"], "severity": h["severity"], "reasons": list(h["reasons"])}
           for h in evidence.get("hotspots", [])}
    for c in cond.get("anomalies", {}).get("clusters", []):
        if c["direction"] != "over" or c["region"] is None or c["region"].startswith("midfoot"):
            continue                                                # midfoot clusters go to the arch fill
        reason = f"load {c['max_z']} SD above healthy maps over {c['area_mm2']:.0f} mm²"
        t = hot.setdefault(c["region"], {"source": [], "severity": "moderate", "reasons": []})
        t["source"].append("healthy-map anomaly"); t["reasons"].append(reason)
    forefoot = {r for r in hot if r in LIN_REGIONS}
    return hot, forefoot


def plug_design(step, masks, evidence: dict, cond: dict, outline: list) -> tuple[list[dict], list[str]]:
    """Lin et al. 2013 plug removal, refined by the Tang et al. 2019 rule (fea.refine).
    No trigger -> no element: the base prototype is used as it is. Sites are handled one after another (the Lin et
    al. region of interest first, then other findings by peak pressure); a finding whose peak already lies over a
    removed plug is offloaded by that element and gets no element of its own."""
    hot, forefoot = _triggers(evidence, cond)
    notes = []
    if cond.get("heel", {}).get("present") and not any(r.startswith("heel") for r in hot):
        heel = max(("heel_medial", "heel_lateral"),
                   key=lambda r: float(step.peak[masks[r]].max()) if masks[r].any() else -1.0)
        hot[heel] = {"source": ["heel overload pattern"], "severity": "moderate",
                     "reasons": ["heel load share above the healthy range"]}
    if not hot:
        return [], ["No pressure hotspot or overload cluster -> base prototype (Lin et al. 2013 layer stack, all plugs "
                    "in place) is used as it is."]
    grid = plug_grid(outline)
    mean_kpa = float(step.peak[step.mask].mean()) if step.mask.any() else 0.0
    roi = None
    if forefoot:
        # Lin et al. 2013: the forefoot region with the highest peak pressure is the region of interest
        roi = max(LIN_REGIONS, key=lambda r: float(step.peak[masks[r]].max()) if masks[r].any() else -1.0)
        notes.append(f"Lin et al. 2013: forefoot finding at {', '.join(REGION_LABELS[r] for r in sorted(forefoot))}; "
                     f"the forefoot region with the highest peak pressure is {REGION_LABELS[roi]}, so its plugs are "
                     "removed.")
    order = ([roi] if roi else []) + sorted((r for r in hot if r != roi),
                                            key=lambda r: -float(step.peak[masks[r]].max()) if masks[r].any() else 0.0)
    fe_on = os.environ.get("FA_FEA", "1") != "0"
    elements, taken, any_fe = [], np.zeros(len(grid), bool), False
    for region in order:
        xy = _peak_xy(step, masks[region])
        if xy is None:
            continue
        cover = next((e for e in elements if _point_over_plugs(xy, e["removed_plugs_mm"])), None)
        if cover is not None:
            notes.append(f"{REGION_LABELS[region]}: its peak lies over plugs already removed for {cover['id']} "
                         f"({cover['label']}); no separate element.")
            continue
        i, j = _to_cell(step, xy[0], xy[1])
        is_lin = region == roi
        if is_lin:
            cells = _plugs_in_mask(step, grid, masks[region])
            r_eq = np.sqrt(cells.sum() * PLUG_SIZE_MM ** 2 / np.pi)
            start = [k * PLUG_SIZE_MM < r_eq for k in range(fea.N_RINGS)]
        else:
            cells, start = np.zeros(len(grid), bool), [False] * fea.N_RINGS
        trig = hot.get(region, {"source": ["Lin et al. 2013 region of interest"], "severity": "moderate", "reasons": []})
        eid = f"E{len(elements) + 1}"
        site = {"id": eid, "region": region, "p_kpa": float(step.peak[i, j]), "mean_kpa": mean_kpa,
                "removed_rings": start}
        r = None
        if fe_on:
            try:
                r = fea.refine([site], TOP_LAYER["shore_a"], PLUG_LAYER["shore_a"], shore_a_to_young_mpa)[eid]
                any_fe = True
            except Exception as exc:                               # keep the Lin et al. design if the FE step fails
                notes.append(f"FE refinement not run for {REGION_LABELS[region]} ({type(exc).__name__}); "
                             "Lin et al. 2013 design kept unchanged.")
        center = [round(xy[0], 1), round(xy[1], 1)]
        if r is None:                                              # FE off or failed: Lin et al. design only
            if not is_lin:
                notes.append(f"{REGION_LABELS[region]}: no Lin et al. 2013 rule outside the forefoot and the FE "
                             "refinement is off, so no plugs are removed here; verify at fitting.")
                continue
            rings = start
        else:
            rings = r["removed_rings"]
            cells = cells if (is_lin and not r["changed"]) else _plugs_in_rings(grid, center, rings)
        cells = cells & ~taken
        removed = grid[cells]
        if not len(removed):
            notes.append(f"{REGION_LABELS[region]}: Tang rule kept all plugs (ring pressures not above the foot "
                         f"mean of {mean_kpa:.0f} kPa)" + (f"; FE: {r['p_before']:.0f} -> {r['p_after']:.0f} kPa, "
                                                            f"{r['verdict']}." if r else "."))
            continue
        taken |= cells
        fp = _plug_footprint(step, removed)
        x0, y0 = removed.min(0); x1, y1 = removed.max(0) + PLUG_SIZE_MM
        e = {"id": eid, "type": "plug_removal", "region": region, "label": REGION_LABELS[region],
             "regions_addressed": _regions_under(fp & step.mask, masks) or [region],
             "center_mm": center, "size_mm": [round(float(x1 - x0), 1), round(float(y1 - y0), 1)],
             "shape": "10 x 10 mm plug cells", "plug_size_mm": PLUG_SIZE_MM,
             "removed_plugs_mm": [[round(float(a), 1), round(float(b), 1)] for a, b in removed],
             "cutout_depth_mm": PLUG_LAYER["thickness_mm"], "padding_thickness_mm": 0.0, "padding_material": None,
             "padding_max_shore_a": 0, "shore_a": 0, "fe_rings_removed": [bool(x) for x in rings],
             "severity": trig["severity"], "source": trig["source"] or ["Lin et al. 2013 ROI"],
             "reasons": trig["reasons"], "fe_check": None,
             "method": ("Lin et al. 2013 region of interest" if is_lin else "hotspot site") +
                       (", refined with the Tang et al. 2019 rule" if r else "")}
        if r:
            e["fe_check"] = {k: r[k] for k in ("p_before", "p_after", "reduction_pct", "range_pct", "verdict",
                                               "share_cases_meeting_target", "share_cases_worse_than_barefoot",
                                               "n_cases", "iterations", "stop", "changed", "start")}
            n_worse = int(round(r["share_cases_worse_than_barefoot"] * r["n_cases"]))
            e["fe_check"]["warning"] = (
                f"In {n_worse} of {r['n_cases']} sampled tissue cases the modelled peak is higher than barefoot "
                f"(typically thin tissue under a large bone head). Record the person again on the plate with the "
                f"insole in place before use." if n_worse else None)
            lo, hi = r["range_pct"]
            notes.append(f"{e['id']} {e['label']}: {len(removed)} plugs removed ({e['method']}; Tang loop "
                         f"{r['iterations']} iteration(s), stop: {r['stop']}). FE check: peak {r['p_before']:.0f} -> "
                         f"{r['p_after']:.0f} kPa ({-r['reduction_pct']:+d} % nominal tissue; {-hi:+d} to {-lo:+d} % "
                         f"over sampled tissue properties), {r['verdict']} on the Liu/Bus criteria; target met in "
                         f"{100 * r['share_cases_meeting_target']:.0f} % of {r['n_cases']} tissue cases."
                         + (f" Warning: {e['fe_check']['warning']}" if n_worse else ""))
        else:
            notes.append(f"{e['id']} {e['label']}: {len(removed)} plugs removed (Lin et al. 2013); FE check off.")
        elements.append(e)
    if any_fe:
        notes.append("FE = axisymmetric linear-elastic model per site, same load as the barefoot recording; tissue "
                     "modulus 0.15-1.19 MPa (Liu et al. 2025), tissue thickness and bone radius +-40 % are sampled, "
                     "not measured. A relative estimate for comparing designs, not an in-shoe pressure prediction.")
    return elements, notes


def _point_over_plugs(xy, plugs: list) -> bool:
    return any(x0 <= xy[0] < x0 + PLUG_SIZE_MM and y0 <= xy[1] < y0 + PLUG_SIZE_MM for x0, y0 in plugs)


def hardness_map(step, elements) -> dict:
    """Shore A of the plug layer per zone (50 = plug in place, 0 = plug removed), averaged to 4 x 4-cell blocks.
    The top cover (Shore A 35) is the same everywhere."""
    L, W = step.mask.shape
    grid = np.full((L, W), float(PLUG_LAYER["shore_a"]))
    for e in elements:
        grid[_plug_footprint(step, np.array(e["removed_plugs_mm"]))] = 0.0
    coarse = grid.reshape(L // 4, 4, W // 4, 4).mean((1, 3)).round().astype(int)
    return {"grid": coarse.tolist(), "rows": "heel->toe", "cols": "medial->lateral", "layer": "plug layer",
            "cell_mm": [round(step.foot_length_mm / coarse.shape[0], 1), round(step.foot_width_mm / coarse.shape[1], 1)],
            "base_shore_a": PLUG_LAYER["shore_a"], "top_cover_shore_a": TOP_LAYER["shore_a"]}


def fea_sites(step: ProcessedStep, elements: list[dict]) -> list[dict]:
    """One FE site per plug-removal element (used by evaluate.py): measured peak at the site centre, the measured
    footprint mean, and the removed rings of the design. Add E_tissue_mpa / t_tissue_mm / r_bone_mm to a site, if
    measured for the patient, to fix that unknown instead of sampling it."""
    mean_kpa = float(step.peak[step.mask].mean()) if step.mask.any() else 0.0
    sites = []
    for e in elements:
        i, j = _to_cell(step, e["center_mm"][0], e["center_mm"][1])
        p = float(step.peak[i, j])
        if p > 0 and e.get("fe_rings_removed") is not None:
            sites.append({"id": e["id"], "region": e["region"], "p_kpa": p, "mean_kpa": mean_kpa,
                          "removed_rings": list(e["fe_rings_removed"])})
    return sites


def parameter_sources() -> list[dict]:
    """Every design number with its source, for the report and for defending the design."""
    P, C, T, N = "paper", "convention", "CAD template (no published source found)", "tissue assumption (sampled)"
    return [
        {"parameter": "top cover", "value": "EVA, 3 mm, Shore A 35", "kind": P, "source": "Lin et al. 2013"},
        {"parameter": "attachment layer", "value": "velcro + velvet, 2 mm", "kind": P, "source": "Lin et al. 2013"},
        {"parameter": "plug layer", "value": "PORON, 6 mm, Shore A 50, 10 x 10 mm plugs", "kind": P,
         "source": "Lin et al. 2013"},
        {"parameter": "plug removal region", "value": "forefoot region with the highest peak pressure", "kind": P,
         "source": "Lin et al. 2013"},
        {"parameter": "refinement rule", "value": "above-average cell -> softer (plug out), below -> stiffer (plug in), "
         "stop at 5 % spread or fixed point", "kind": P, "source": "Tang et al. 2019"},
        {"parameter": "pass criteria", "value": ">= 25 % lower and < 400 kPa; < 200 kPa optimum", "kind": P,
         "source": "Liu et al. 2025 after Bus et al."},
        {"parameter": "arch type", "value": "arch index cut-offs 0.21 / 0.26 or healthy percentiles", "kind": P,
         "source": "Cavanagh & Rodgers 1987"},
        {"parameter": "arch fill height", "value": f"{ARCH_HEIGHT_MM:.0f} mm (12-16 mm)", "kind": P,
         "source": "Jiang et al. 2021"},
        {"parameter": "arch fill zone", "value": "medial midfoot region of the footprint", "kind": "measured",
         "source": "footcore/regions.py on the recording"},
        {"parameter": "metatarsal support position", "value": f"front edge {MET_DISTAL_EDGE_MM} mm, apex {MET_APEX_MM} mm "
         "proximal to the metatarsal-head line", "kind": P, "source": "Hastings et al. 2007"},
        {"parameter": "pad or bar", "value": "pad for MTH2-4, bar for MTH1 and/or MTH5", "kind": P,
         "source": "Zwaferink et al. 2020"},
        {"parameter": "pad / bar size and height", "value": "pad 0.11 L (22-32 mm) x 0.28 W, 6 mm; bar 20 mm x 0.80 W, 5 mm",
         "kind": T, "source": "none"},
        {"parameter": "Shore A -> Young's modulus", "value": "Gent relation", "kind": P, "source": "Gent 1958"},
        {"parameter": "toe allowance / outline margin / shoe size", "value": "10 mm / 3 mm / Paris point + 15 mm",
         "kind": C, "source": "footwear fitting convention"},
        {"parameter": "medial border", "value": "straight across the arch (convex hull of the medial footprint edge)",
         "kind": C, "source": "last / insole making convention; the arch fill needs insole under it"},
        {"parameter": "heel cup depth", "value": f"{HEEL_CUP_DEPTH_MM:.0f} mm", "kind": C,
         "source": "manufacturing convention; no published depth found"},
        {"parameter": "posting", "value": "none", "kind": P,
         "source": "Bonanno et al. 2012: a 4 mm medial heel skive raised medial rearfoot pressure 15 %"},
        {"parameter": "tissue modulus", "value": "0.15-1.19 MPa, nominal 0.45", "kind": N, "source": "Liu et al. 2025"},
        {"parameter": "tissue thickness / bone-head radius", "value": "per region, +-40 %", "kind": N,
         "source": "assumed; replace with ultrasound values if measured"},
    ]


REFERENCES = [
    "Lin TL, Sheen HM, Chung CT, et al. 2013, J Foot Ankle Res 6:29 (layer stack, plug removal, arch support effect)",
    "Tang L et al. 2019, J Mech Behav Biomed Mater, doi 10.1016/j.jmbbm.2019.03.003 (stiffness update rule)",
    "Liu A et al. 2025, Adv Mater Technol 10:e02173 (tissue modulus range, pass criteria)",
    "Jiang Y et al. 2021, Sensors 21:1780 (arch fill height from a pressure plate)",
    "Hastings MK et al. 2007, Foot Ankle Int 28:84-88 (metatarsal pad position)",
    "Zwaferink JBJ et al. 2020, PLoS ONE 15:e0224010 (pad vs bar by metatarsal head)",
    "Bonanno DR et al. 2012, J Foot Ankle Res 5:20 (medial heel skive raises rearfoot pressure)",
    "Cavanagh PR, Rodgers MM 1987, J Biomech 20:547-551 (arch index)",
    "Gent AN 1958, Trans Inst Rubber Ind 34:46-57 (Shore A to Young's modulus)",
]


def suggest(step: ProcessedStep, structured: dict, evidence: dict, flat: dict,
            normative: dict | None = None, model_outputs: list | None = None, conditions: dict | None = None) -> dict:
    nf = (normative or {}).get("features", {})
    cond = conditions or {}
    Lmm, Wmm = step.foot_length_mm, step.foot_width_mm
    masks, rinfo = region_masks(step.peak, step.mask)
    g = structured["global"]
    rationale = []

    # ---- size (footwear-fitting convention)
    insole_len = Lmm + TOE_ALLOWANCE_MM
    eu = (Lmm + PARIS_ALLOWANCE_MM) / 6.667
    outline = outline_polygon(step.mask, Lmm, Wmm)

    # ---- layers (Lin et al. 2013)
    layers = []
    for lay in (TOP_LAYER, PLUG_LAYER):
        d = dict(lay)
        d["young_modulus_mpa_approx"] = round(shore_a_to_young_mpa(d["shore_a"]), 2)
        layers.append(d)
    rationale.append(f"Layer stack of Lin et al. 2013: 3 mm EVA top cover (Shore A 35), 2 mm attachment layer, 6 mm "
                     f"PORON plug layer (Shore A 50) made of removable 10 x 10 mm plugs; {TOTAL_THICKNESS_MM:.0f} mm in "
                     "total. In their 26 feet, removing the plugs under the highest-pressure forefoot region lowered "
                     "its peak pressure by 32.3 %.")

    # ---- arch
    arch, notes = arch_support(step, g, nf, outline)
    rationale += notes

    # ---- posting: none
    rationale.append("No posting / wedge: it corrects foot posture rather than redistributing load, and a 4 mm "
                     "medial heel skive raised medial rearfoot peak pressure by 15 % (Bonanno et al. 2012).")

    # ---- metatarsal support
    line = metatarsal_head_line(step, masks)
    hot_regions = {h["region"]: h for h in evidence["hotspots"]}
    met, notes = metatarsal_support(step, masks, hot_regions, cond, line)
    rationale += notes

    # ---- plug removal + Tang refinement + FE check
    elements, notes = plug_design(step, masks, evidence, cond, outline)
    rationale += notes

    # ---- footwear advice
    footwear = []
    hv = cond.get("hallux_valgus", {})
    if hv.get("available") and hv.get("likely_ge_30"):
        footwear.append(f"Hallux valgus estimate {hv['estimate_deg']:.0f}° ± {hv['plus_minus_deg']:.0f}°: wide, deep "
                        "toe box with a soft upper over the 1st metatarsal head; confirm with an X-ray.")
    if any(m.get("used") and m.get("task") == "hallux_valgus_vs_healthy" and (m.get("probability") or 0) >= 0.5
           for m in (model_outputs or [])):
        footwear.append("Forefoot pattern resembles hallux valgus: ensure a wide toe box.")

    return {
        "spec_version": SPEC_VERSION, "side": step.side_label, "units": "mm",
        "coordinate_system": "x: heel(0) -> toe; y: medial edge(0) -> lateral",
        "foot": {"length_mm": round(Lmm, 1), "width_mm": round(Wmm, 1),
                 "forefoot_width_mm": round(step.forefoot_width_mm, 1), "heel_width_mm": round(step.heel_width_mm, 1),
                 "toe_line_x_mm": [round(rinfo["toe_line_medial_u"] * Lmm, 1), round(rinfo["toe_line_lateral_u"] * Lmm, 1)],
                 "metatarsal_head_line_mm": line},
        "insole": {"length_mm": round(insole_len, 1), "width_mm": round(Wmm + 2 * OUTLINE_MARGIN_MM, 1),
                   "shoe_size_eu_estimate": round(eu * 2) / 2,
                   "outline_polygon_mm": outline,
                   "type": "total-contact custom insole with removable plugs (Lin et al. 2013)",
                   "total_thickness_mm": TOTAL_THICKNESS_MM,
                   "layers": layers, "attachment_layer": dict(ATTACHMENT_LAYER), "plug_size_mm": PLUG_SIZE_MM,
                   "plug_count": int(len(plug_grid(outline))),
                   "arch_support": arch, "metatarsal_support": met,
                   "heel_cup_depth_mm": HEEL_CUP_DEPTH_MM, "heel_insert": None,
                   "posting": {"medial_rearfoot_wedge_deg": 0.0, "lateral_wedge_deg": 0.0},
                   "offloading_elements": elements, "hardness_map_shore_a": hardness_map(step, elements)},
        "footwear_advice": footwear,
        "targets": {"inshoe_peak_kpa_max": 200, "hotspot_reduction_pct_min": 25, "inshoe_peak_kpa_acceptable": 400,
                    "basis": "criteria used by Liu et al. 2025 (after Bus et al.): < 200 kPa optimum, >= 25 % reduction, "
                             "< 400 kPa acceptable",
                    "verify_with": "re-record on the pressure plate with the insole in place, or in-shoe pressure"},
        "parameter_sources": parameter_sources(),
        "rationale": rationale,
        "references": list(REFERENCES),
        "disclaimer": "Prototype decision support. Final design must be reviewed by a qualified orthotist/podiatrist.",
    }
