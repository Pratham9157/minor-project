"""Custom insole design (hand-off to the CAD / manufacturing stage).

Coordinate system of the spec (all mm, per foot):
    x: along the foot, 0 = back of the heel, increasing towards the toes
    y: across the foot, 0 = medial edge of the footprint, increasing laterally

Every element is traceable to a finding (pressure hotspot, analysis layer in footcore/conditions.py) and to a source:
  * total-contact base, ~10 mm total thickness, soft material (Young's modulus ~2 MPa): Liu et al. 2025 (finite
    element study: 10 mm gave the lowest peak stress of 5 / 10 / 15 mm; softer insoles lowered stress);
  * Shore A <-> Young's modulus: Gent 1958 relation, used only to translate between the two units;
  * metatarsal support 6.1-10.6 mm proximal to the metatarsal-head line, never distal: Hastings et al. 2007
    (people with diabetes and neuropathy; -32 % peak pressure in that window, pressure rose when the pad was
    > 1.8 mm distal to the head line);
  * metatarsal bar for load spread over several heads, pad / dome for central heads: Jackson et al. 2004
    (bar -21 %, dome -12 % at the central metatarsal heads);
  * local cut-outs filled with soft material under hotspots; targets in-shoe peak < 200 kPa and >= 25 % reduction
    (criteria used by Liu et al. 2025 after Bus et al.).
Heights of the arch fill and wedge angles are heuristic starting values for the CAD designer; the design must be
checked with in-shoe pressure measurement after fitting.
"""
from __future__ import annotations

import numpy as np

from .preprocess import ProcessedStep
from .regions import REGION_LABELS, REGIONS, region_masks

SPEC_VERSION = "2.0"
TOE_ALLOWANCE_MM = 10.0
OUTLINE_MARGIN_MM = 3.0
TOTAL_THICKNESS_MM = 10.0          # Liu et al. 2025
TOP_COVER = {"layer": "top cover", "material": "closed-cell polyethylene / PU foam (e.g. Plastazote)",
             "thickness_mm": 3.0, "shore_a": 20, "shore_a_range": [15, 25]}
BASE = {"layer": "base (total-contact shell)", "material": "EVA", "thickness_mm": 7.0, "shore_a": 40,
        "shore_a_range": [35, 45]}
SOFT_FILL_MATERIAL = "soft open-cell PU foam (e.g. PORON)"
ARCH_SHORE_A = 50
MET_SUPPORT_SHORE_A = 45
HEEL_INSERT_SHORE_A = 25
MIN_BASE_UNDER_CUTOUT_MM = 2.0     # keep a continuous base under every cut-out
MET_DISTAL_EDGE_MM = 6.0           # Hastings et al. 2007 window 6.1-10.6 mm proximal to the head line
MET_APEX_MM = 10.0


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


def _grid_xy(step: ProcessedStep):
    L, W = step.peak.shape
    return (np.linspace(0, step.foot_length_mm, L)[:, None] * np.ones((1, W)),
            np.ones((L, 1)) * np.linspace(0, step.foot_width_mm, W)[None, :])


def _footprint(step, center, size, shape="ellipse"):
    X, Y = _grid_xy(step)
    dx, dy = (X - center[0]) / (size[0] / 2), (Y - center[1]) / (size[1] / 2)
    return (np.maximum(np.abs(dx), np.abs(dy)) <= 1) if shape == "rectangle" else (dx ** 2 + dy ** 2 <= 1)


def _regions_under(fp: np.ndarray, masks: dict, min_share: float = 0.15) -> list[str]:
    n = fp.sum() or 1
    share = {r: (fp & masks[r]).sum() / n for r in REGIONS}
    return [r for r, s in sorted(share.items(), key=lambda kv: -kv[1]) if s >= min_share]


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


def metatarsal_support(step, masks, hot_regions: dict, cond: dict, line: dict) -> tuple[dict, list[str]]:
    Lmm, Wmm = step.foot_length_mm, step.foot_width_mm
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
    if len(involved) >= 2:
        typ, shape = "transmetatarsal_bar", "bar, proximal edge bevelled"
        cy = 0.50 * Wmm
        size = [20.0, round(0.80 * Wmm, 1)]
        height = 5.0
    else:
        typ, shape = "metatarsal_pad_or_dome", "teardrop, apex in the distal third"
        cy = (line.get(involved[0]) or [0, 0.5 * Wmm])[1] if involved[0] != "mth23" else 0.50 * Wmm
        size = [round(min(max(0.11 * Lmm, 22.0), 32.0), 1), round(0.28 * Wmm, 1)]
        height = 6.0
    head_x = _line_x_at(line, cy)
    if head_x is None:
        return none, []
    distal_edge = head_x - MET_DISTAL_EDGE_MM
    cx = distal_edge - size[0] / 2
    spec = {"type": typ, "shape": shape, "center_mm": [round(cx, 1), round(cy, 1)], "size_mm": size,
            "apex_mm": [round(head_x - MET_APEX_MM, 1), round(cy, 1)], "height_mm": height,
            "height_range_mm": [4.0, 8.0] if typ == "metatarsal_pad_or_dome" else [3.0, 6.0],
            "material": "medium-density PU / EVA foam", "shore_a": MET_SUPPORT_SHORE_A, "shore_a_range": [40, 55],
            "distal_edge_offset_proximal_to_metatarsal_head_mm": MET_DISTAL_EDGE_MM,
            "apex_offset_proximal_to_metatarsal_head_mm": MET_APEX_MM,
            "metatarsal_head_line_mm": line, "regions_addressed": involved,
            "reason": "; ".join(why),
            "basis": ("Hastings et al. 2007: 6.1-10.6 mm proximal to the metatarsal-head line gave the most consistent "
                      "relief (-32 %); a pad > 1.8 mm distal to the line raised pressure. Jackson et al. 2004: bar for "
                      "several heads, dome for central heads.")}
    note = (f"Metatarsal support ({typ.replace('_', ' ')}) because of {spec['reason']}: front edge "
            f"{MET_DISTAL_EDGE_MM:.0f} mm and apex {MET_APEX_MM:.0f} mm behind the metatarsal-head line.")
    return spec, [note]


def _merge_targets(step, masks, hotspots: list, clusters: list) -> list[dict]:
    """One offloading target per site: hotspots first, then anomaly clusters that are not already covered."""
    targets = []
    for h in hotspots:
        xy = _peak_xy(step, masks[h["region"]])
        if xy:
            targets.append({"source": ["pressure hotspot"], "region": h["region"], "center_mm": list(xy),
                            "severity": h["severity"], "reasons": list(h["reasons"]), "extent_mm": None})
    for c in clusters:
        if c["direction"] != "over" or c["region"] is None or c["region"].startswith("midfoot"):
            continue
        near = next((t for t in targets if np.hypot(t["center_mm"][0] - c["center_mm"][0],
                                                     t["center_mm"][1] - c["center_mm"][1]) < 20), None)
        reason = f"load {c['max_z']} SD above healthy maps over {c['area_mm2']:.0f} mm²"
        if near:
            near["source"].append("healthy-map anomaly"); near["reasons"].append(reason); near["extent_mm"] = c["extent_mm"]
            near["severity"] = "high"
        else:
            targets.append({"source": ["healthy-map anomaly"], "region": c["region"], "center_mm": list(c["center_mm"]),
                            "severity": "moderate", "reasons": [reason], "extent_mm": c["extent_mm"]})
    return targets


def offloading_elements(step, masks, hotspots, cond) -> list[dict]:
    Lmm, Wmm = step.foot_length_mm, step.foot_width_mm
    clusters = cond.get("anomalies", {}).get("clusters", [])
    out = []
    for k, t in enumerate(_merge_targets(step, masks, hotspots, clusters), 1):
        high = t["severity"] == "high"
        heel = t["region"].startswith("heel")
        base = 0.13 * Lmm if heel else 0.10 * Lmm
        size = [base, base * (1.1 if heel else 0.9)]
        if t["extent_mm"]:                          # cover the whole anomaly cluster plus a 5 mm rim
            size = [max(size[0], t["extent_mm"][0] + 10), max(size[1], t["extent_mm"][1] + 10)]
        size = [round(min(size[0], 0.25 * Lmm), 1), round(min(size[1], 0.6 * Wmm), 1)]
        depth = 5.0 if high else 3.0
        depth = min(depth, BASE["thickness_mm"] - MIN_BASE_UNDER_CUTOUT_MM)
        fp = _footprint(step, t["center_mm"], size)
        out.append({"id": f"E{k}", "type": "cutout_with_soft_fill" if high else "soft_insert",
                    "region": t["region"], "label": REGION_LABELS[t["region"]],
                    "regions_addressed": _regions_under(fp & step.mask, masks) or [t["region"]],
                    "center_mm": [round(t["center_mm"][0], 1), round(t["center_mm"][1], 1)], "size_mm": size,
                    "shape": "ellipse", "cutout_depth_mm": depth, "padding_thickness_mm": depth,
                    "padding_material": SOFT_FILL_MATERIAL, "padding_max_shore_a": 15 if high else 20,
                    "shore_a": 15 if high else 20, "severity": t["severity"], "source": t["source"],
                    "reasons": t["reasons"]})
    return out


def hardness_map(step, elements, met, arch_zone, heel_insert) -> dict:
    """Shore A of the load-bearing surface per cell (what the foot feels: insert or support where present, base
    elsewhere), averaged to 4 x 4-cell blocks for CAD."""
    L, W = step.mask.shape
    grid = np.full((L, W), float(BASE["shore_a"]))
    grid[arch_zone] = ARCH_SHORE_A
    if heel_insert is not None:
        grid[_footprint(step, heel_insert["center_mm"], heel_insert["size_mm"])] = heel_insert["shore_a"]
    if met["type"] != "none":
        grid[_footprint(step, met["center_mm"], met["size_mm"],
                        "rectangle" if met["type"] == "transmetatarsal_bar" else "ellipse")] = met["shore_a"]
    for e in elements:
        grid[_footprint(step, e["center_mm"], e["size_mm"])] = e["padding_max_shore_a"]
    coarse = grid.reshape(L // 4, 4, W // 4, 4).mean((1, 3)).round().astype(int)
    return {"grid": coarse.tolist(), "rows": "heel->toe", "cols": "medial->lateral",
            "cell_mm": [round(step.foot_length_mm / coarse.shape[0], 1), round(step.foot_width_mm / coarse.shape[1], 1)],
            "base_shore_a": BASE["shore_a"]}


# ----------------------------------------------------------------------------- main

def suggest(step: ProcessedStep, structured: dict, evidence: dict, flat: dict,
            normative: dict | None = None, model_outputs: list | None = None, conditions: dict | None = None) -> dict:
    nf = (normative or {}).get("features", {})
    cond = conditions or {}
    Lmm, Wmm = step.foot_length_mm, step.foot_width_mm
    masks, rinfo = region_masks(step.peak, step.mask)
    g = structured["global"]
    rationale = []

    # ---- size
    insole_len = Lmm + TOE_ALLOWANCE_MM
    eu = (Lmm + 15.0) / 6.667                      # Paris point (2/3 cm) with ~15 mm allowance

    # ---- layers (Liu et al. 2025: ~10 mm total, soft)
    layers = []
    for lay in (TOP_COVER, BASE):
        d = dict(lay)
        d["young_modulus_mpa_approx"] = round(shore_a_to_young_mpa(d["shore_a"]), 2)
        layers.append(d)
    rationale.append(f"Total thickness {TOTAL_THICKNESS_MM:.0f} mm with a soft base (Shore A {BASE['shore_a']}, about "
                     f"{shore_a_to_young_mpa(BASE['shore_a']):.1f} MPa): the thickness and stiffness that gave the "
                     "lowest plantar stress in the finite element study of Liu et al. 2025.")

    # ---- arch
    at, basis = arch_type(g.get("arch_index"), nf.get("arch_index"))
    arch = {"high": ("full-contact medial arch fill", [14.0, 20.0], 17.0,
                     "fills the unloaded high arch so the midfoot shares the load"),
            "normal": ("standard total-contact arch contour", [10.0, 14.0], 12.0, "standard contour"),
            "flat": ("medial longitudinal arch support (low profile)", [6.0, 10.0], 8.0,
                     "gentle support; a high fill under a flat arch is poorly tolerated"),
            "unknown": ("standard total-contact arch contour", [8.0, 12.0], 10.0, "arch index unavailable")}[at]
    arch_x = 0.42 * Lmm
    arch_support = {"type": arch[0], "arch_type": at, "basis": basis,
                    "apex_mm": [round(arch_x, 1), round(0.12 * Wmm, 1)], "length_mm": round(0.30 * Lmm, 1),
                    "added_height_mm": arch[1], "cad_starting_value_mm": arch[2], "height_mm": arch[2],
                    "material": "EVA (firmer)", "shore_a": ARCH_SHORE_A,
                    "note": "heuristic starting value; adjust at fitting"}
    rationale.append(f"Arch type '{at}' ({basis}) -> {arch[0]}, start at {arch[2]:.0f} mm "
                     f"(range {arch[1][0]:.0f}-{arch[1][1]:.0f} mm): {arch[3]}.")

    # ---- posting
    mli = g.get("medial_lateral_impulse_index")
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

    # ---- metatarsal support
    line = metatarsal_head_line(step, masks)
    hot_regions = {h["region"]: h for h in evidence["hotspots"]}
    met, notes = metatarsal_support(step, masks, hot_regions, cond, line)
    rationale += notes

    # ---- offloading elements (hotspots + healthy-map anomalies)
    elements = offloading_elements(step, masks, evidence["hotspots"], cond)
    for e in elements:
        rationale.append(f"{e['id']} {e['label']}: {e['type'].replace('_', ' ')}, {e['cutout_depth_mm']:.0f} mm deep, "
                         f"filled with soft foam (max Shore A {e['padding_max_shore_a']}) - {'; '.join(e['reasons'])}.")
    if not elements:
        rationale.append("No pressure hotspot or local anomaly -> uniform total-contact insole with standard cushioning.")

    # ---- heel
    heel_flag = cond.get("heel", {}).get("present", False) or any(r.startswith("heel") for r in hot_regions)
    heel_cup = 18.0 if heel_flag else 15.0
    heel_insert = None
    if heel_flag and not any(e["region"].startswith("heel") for e in elements):
        heel_insert = {"center_mm": [round(0.12 * Lmm, 1), round(0.5 * Wmm, 1)],
                       "size_mm": [round(0.16 * Lmm, 1), round(0.55 * Wmm, 1)], "shape": "ellipse",
                       "material": SOFT_FILL_MATERIAL, "shore_a": HEEL_INSERT_SHORE_A, "thickness_mm": 3.0}
    if heel_flag:
        rationale.append(f"Heel overload -> heel cup {heel_cup:.0f} mm deep"
                         + (" and a soft heel insert" if heel_insert else "") + " to contain and cushion the heel pad.")

    # ---- footwear advice
    footwear = []
    hv = cond.get("hallux_valgus", {})
    if hv.get("available") and hv.get("likely_ge_30"):
        footwear.append(f"Hallux valgus estimate {hv['estimate_deg']:.0f}° ± {hv['plus_minus_deg']:.0f}°: wide, deep "
                        "toe box with a soft upper over the 1st metatarsal head; confirm with an X-ray.")
    if any(m.get("used") and m.get("task") == "hallux_valgus_vs_healthy" and (m.get("probability") or 0) >= 0.5
           for m in (model_outputs or [])):
        footwear.append("Forefoot pattern resembles hallux valgus: ensure a wide toe box.")

    # ---- hardness map
    U = np.linspace(0, 1, step.mask.shape[0])[:, None] * np.ones((1, step.mask.shape[1]))
    V = np.ones((step.mask.shape[0], 1)) * np.linspace(0, 1, step.mask.shape[1])[None, :]
    arch_zone = (U > 0.30) & (U < 0.60) & (V < 0.5)
    hmap = hardness_map(step, elements, met, arch_zone, heel_insert)

    return {
        "spec_version": SPEC_VERSION, "side": step.side_label, "units": "mm",
        "coordinate_system": "x: heel(0) -> toe; y: medial edge(0) -> lateral",
        "foot": {"length_mm": round(Lmm, 1), "width_mm": round(Wmm, 1),
                 "forefoot_width_mm": round(step.forefoot_width_mm, 1), "heel_width_mm": round(step.heel_width_mm, 1),
                 "toe_line_x_mm": [round(rinfo["toe_line_medial_u"] * Lmm, 1), round(rinfo["toe_line_lateral_u"] * Lmm, 1)],
                 "metatarsal_head_line_mm": line},
        "insole": {"length_mm": round(insole_len, 1), "width_mm": round(Wmm + 2 * OUTLINE_MARGIN_MM, 1),
                   "shoe_size_eu_estimate": round(eu * 2) / 2,
                   "outline_polygon_mm": outline_polygon(step.mask, Lmm, Wmm),
                   "type": "total-contact custom insole", "total_thickness_mm": TOTAL_THICKNESS_MM,
                   "layers": layers, "arch_support": arch_support, "metatarsal_support": met,
                   "heel_cup_depth_mm": heel_cup, "heel_insert": heel_insert,
                   "posting": {"medial_rearfoot_wedge_deg": medial_wedge, "lateral_wedge_deg": lateral_wedge},
                   "offloading_elements": elements, "hardness_map_shore_a": hmap},
        "footwear_advice": footwear,
        "targets": {"inshoe_peak_kpa_max": 200, "hotspot_reduction_pct_min": 25, "inshoe_peak_kpa_acceptable": 400,
                    "basis": "criteria used by Liu et al. 2025 (after Bus et al.): < 200 kPa optimum, >= 25 % reduction, "
                             "< 400 kPa acceptable",
                    "verify_with": "in-shoe pressure measurement after fitting"},
        "rationale": rationale,
        "references": ["Liu et al. 2025, Adv. Mater. Technol. 10:e02173 (thickness, stiffness, targets)",
                       "Hastings et al. 2007, Foot Ankle Int 28:84-88 (metatarsal pad position)",
                       "Jackson et al. 2004, J Am Podiatr Med Assoc 94:239-245 (bar vs dome)",
                       "Hofmann et al. 2019, BMC Musculoskelet Disord 20:149 (transfer pattern in hallux valgus)",
                       "Gent 1958, Trans. Inst. Rubber Ind. 34:46-57 (Shore A to Young's modulus)"],
        "disclaimer": "Prototype decision support. Final design must be reviewed by a qualified orthotist/podiatrist.",
    }
