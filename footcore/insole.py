"""Custom insole parameter suggestion (hand-off to the CAD / manufacturing stage).

Coordinate system of the spec (all mm, per foot):
    x: along the foot, 0 = back of the heel, increasing towards the toes
    y: across the foot, 0 = medial edge of the footprint, increasing laterally
Design rules follow diabetic-footwear offloading practice (total-contact insole, metatarsal pad placed
proximal to the metatarsal heads, local softening/cut-outs under hotspots, arch fill by arch type,
posting from COP/load distribution). See DECISIONS D-011 and REFERENCES (R-01, R-05..R-08).
The spec is a *starting design* for an orthotist/CAD designer and must be verified with in-shoe
pressure measurement (target: hotspot in-shoe peak < 200 kPa and >= 30 % reduction vs. baseline).
"""
from __future__ import annotations

import numpy as np

from .preprocess import ProcessedStep
from .regions import REGION_LABELS, REGIONS, region_masks

SPEC_VERSION = "1.0"
TOE_ALLOWANCE_MM = 10.0
OUTLINE_MARGIN_MM = 3.0
BASE_SHORE_A = 40      # EVA base
SOFT_SHORE_A = 15      # soft insert under hotspots (e.g. PORON / PU foam)
ARCH_SHORE_A = 50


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


def outline_polygon(mask: np.ndarray, length_mm: float, width_mm: float, step: int = 2) -> list[list[float]]:
    """Medial and lateral footprint edges per canonical row -> closed polygon (mm) with a margin.
    Rows without contact (high-arch midfoot gap) are interpolated so the insole is continuous."""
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
    xs = (rows / (L - 1)) * length_mm
    to_y = lambda c: c / (W - 1) * width_mm
    medial = [[round(xs[r], 1), round(to_y(med[r]) - OUTLINE_MARGIN_MM, 1)] for r in range(r0, r1 + 1, step)]
    lateral = [[round(xs[r], 1), round(to_y(lat[r]) + OUTLINE_MARGIN_MM, 1)] for r in range(r1, r0 - 1, -step)]
    # extend toe end by the toe allowance
    if medial and lateral:
        tip_y = (medial[-1][1] + lateral[0][1]) / 2
        medial.append([round(xs[r1] + TOE_ALLOWANCE_MM, 1), round(tip_y, 1)])
    return medial + lateral


def _region_peak_location(step: ProcessedStep, mask_r: np.ndarray):
    L, W = step.peak.shape
    pk = np.where(mask_r, step.peak, -1)
    i, j = np.unravel_index(np.argmax(pk), pk.shape)
    return float(i / (L - 1) * step.foot_length_mm), float(j / (W - 1) * step.foot_width_mm)


def suggest(step: ProcessedStep, structured: dict, evidence: dict, flat: dict,
            normative: dict | None = None, model_outputs: list | None = None) -> dict:
    nf = (normative or {}).get("features", {})
    Lmm, Wmm = step.foot_length_mm, step.foot_width_mm
    masks, rinfo = region_masks(step.peak, step.mask)
    g = structured["global"]
    rationale = []

    # ---- size
    insole_len = Lmm + TOE_ALLOWANCE_MM
    eu = (Lmm + 15.0) / 6.667                      # Paris point (2/3 cm) with ~15 mm allowance
    # ---- arch
    at, basis = arch_type(g.get("arch_index"), nf.get("arch_index"))
    arch_h = {"high": 18.0, "normal": 12.0, "flat": 8.0, "unknown": 10.0}[at]
    rationale.append(f"Arch type '{at}' ({basis}) -> arch fill height {arch_h:.0f} mm (total-contact; "
                     f"{'full contact under the unloaded high arch to spread load' if at == 'high' else 'gentle medial arch support' if at == 'flat' else 'standard contour'}).")
    arch_x = 0.42 * Lmm
    # ---- posting from medial/lateral load distribution and COP excursion
    mli = g.get("medial_lateral_impulse_index")
    cpei = g.get("cop_excursion_index")
    medial_wedge = lateral_wedge = 0.0
    mli_pct = nf.get("medial_lateral_impulse_index")
    if mli is not None and np.isfinite(mli):
        hi = mli_pct[3] if mli_pct else 0.25
        lo = mli_pct[1] if mli_pct else -0.25
        if mli > hi:
            medial_wedge = 4.0
            rationale.append(f"Medial load bias (index {mli:.2f} > {hi:.2f}) suggests pronation -> 4 deg medial rearfoot post.")
        elif mli < lo:
            lateral_wedge = 4.0
            rationale.append(f"Lateral load bias (index {mli:.2f} < {lo:.2f}) suggests supination -> 4 deg lateral wedge.")
    # ---- heel cup
    heel_hot = any(h["region"].startswith("heel") for h in evidence["hotspots"])
    heel_cup = 18.0 if heel_hot else 15.0
    # ---- offloading elements
    elements = []
    hot_regions = {h["region"]: h for h in evidence["hotspots"]}
    mth_hot = [r for r in ("mth1", "mth23", "mth45") if r in hot_regions]
    if mth_hot:
        # metatarsal pad: centred between MTH2-3, distal edge ~8 mm proximal to the MTH peak line
        x_peak, _ = _region_peak_location(step, masks["mth23"] if masks["mth23"].any() else masks[mth_hot[0]])
        pad_len, pad_w = 0.13 * Lmm, 0.30 * Wmm
        cx = x_peak - 8.0 - pad_len / 2
        cy = 0.50 * Wmm
        elements.append({"type": "metatarsal_pad", "center_mm": [round(cx, 1), round(cy, 1)],
                         "size_mm": [round(pad_len, 1), round(pad_w, 1)], "height_mm": 6.0, "shore_a": 45,
                         "purpose": "shift load proximally off the metatarsal heads"})
        rationale.append(f"Forefoot hotspot(s) {', '.join(REGION_LABELS[r] for r in mth_hot)} -> metatarsal pad "
                         f"with distal edge ~8 mm proximal to the metatarsal-head peak.")
    for r, h in hot_regions.items():
        x, y = _region_peak_location(step, masks[r])
        size = 0.10 * Lmm
        elements.append({"type": "soft_insert" if h["severity"] == "moderate" else "cutout_with_soft_fill",
                         "region": r, "label": REGION_LABELS[r], "center_mm": [round(x, 1), round(y, 1)],
                         "size_mm": [round(size, 1), round(size, 1)], "depth_mm": 3.0 if h["severity"] == "moderate" else 5.0,
                         "shore_a": SOFT_SHORE_A, "reasons": h["reasons"]})
    if not hot_regions:
        rationale.append("No pressure hotspot detected -> uniform total-contact insole with standard cushioning.")
    if any(m.get("used") and m.get("task") == "hallux_valgus_vs_healthy" and m["probability"] >= 0.5 for m in (model_outputs or [])):
        elements.append({"type": "toe_box_note", "purpose": "forefoot pattern resembles hallux valgus: ensure wide toe box, "
                         "avoid pressure on the 1st MTH medial prominence", "center_mm": None})
    # ---- hardness map (coarse grid for CAD), Shore A per cell
    L, W = step.mask.shape
    grid = np.full((L, W), BASE_SHORE_A, float)
    U = np.linspace(0, 1, L)[:, None] * np.ones((1, W))
    V = np.ones((L, 1)) * np.linspace(0, 1, W)[None, :]
    grid[(U > 0.30) & (U < 0.60) & (V < 0.5)] = ARCH_SHORE_A      # medial arch support zone
    for e in elements:
        if e.get("center_mm") and e["type"] in ("soft_insert", "cutout_with_soft_fill"):
            cx, cy = e["center_mm"]; sx, sy = e["size_mm"]
            ii = np.abs(np.linspace(0, Lmm, L)[:, None] - cx) <= sx / 2
            jj = np.abs(np.linspace(0, Wmm, W)[None, :] - cy) <= sy / 2
            grid[ii & jj] = e["shore_a"]
    grid[~step.mask & ~((U > 0.30) & (U < 0.60) & (V < 0.5))] = BASE_SHORE_A
    coarse = grid.reshape(L // 4, 4, W // 4, 4).mean((1, 3)).round().astype(int)

    return {
        "spec_version": SPEC_VERSION, "side": step.side_label, "units": "mm",
        "coordinate_system": "x: heel(0) -> toe; y: medial edge(0) -> lateral",
        "foot": {"length_mm": round(Lmm, 1), "width_mm": round(Wmm, 1),
                 "forefoot_width_mm": round(step.forefoot_width_mm, 1), "heel_width_mm": round(step.heel_width_mm, 1),
                 "metatarsal_line_x_mm": [round(rinfo["toe_line_medial_u"] * Lmm, 1), round(rinfo["toe_line_lateral_u"] * Lmm, 1)]},
        "insole": {"length_mm": round(insole_len, 1), "shoe_size_eu_estimate": round(eu * 2) / 2,
                   "outline_polygon_mm": outline_polygon(step.mask, Lmm, Wmm),
                   "type": "total-contact custom insole",
                   "layers": [{"layer": "top cover", "material": "closed-cell PE / PU foam (e.g. Plastazote)", "thickness_mm": 3, "shore_a": 20},
                              {"layer": "base", "material": "EVA", "thickness_mm": 6, "shore_a": BASE_SHORE_A}],
                   "arch_support": {"type": at, "apex_mm": [round(arch_x, 1), round(0.12 * Wmm, 1)], "height_mm": arch_h,
                                    "length_mm": round(0.30 * Lmm, 1)},
                   "heel_cup_depth_mm": heel_cup,
                   "posting": {"medial_rearfoot_wedge_deg": medial_wedge, "lateral_wedge_deg": lateral_wedge},
                   "offloading_elements": elements,
                   "hardness_map_shore_a": {"grid": coarse.tolist(), "rows": "heel->toe", "cols": "medial->lateral",
                                            "cell_mm": [round(Lmm / coarse.shape[0], 1), round(Wmm / coarse.shape[1], 1)]}},
        "targets": {"inshoe_peak_kpa_max": 200, "hotspot_reduction_pct_min": 30,
                    "verify_with": "in-shoe pressure measurement after fitting"},
        "rationale": rationale,
        "disclaimer": "Prototype decision support. Final design must be reviewed by a qualified orthotist/podiatrist.",
    }
