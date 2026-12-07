"""Risk assessment: transparent clinical rules + pressure evidence + validated ML models.

Layers (DECISIONS D-010):
  1. IWGDF clinical risk category (from patient record; not from pressure).
  2. Plantar-pressure evidence per region: barefoot peak-pressure bands, pressure-time integral, peak
     pressure gradient, left/right asymmetry, and deviation from a healthy normative reference.
  3. Learned models, used ONLY if their subject-wise cross-validated AUROC >= MIN_MODEL_AUROC; each is
     reported with its validation numbers and the cohort it was trained on.
The overall DFU risk level is rule-based and explainable; ML outputs are supporting evidence.
This is a decision-support prototype, not a diagnostic device.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .regions import REGION_LABELS, REGIONS

MIN_MODEL_AUROC = 0.70

# Barefoot peak plantar pressure bands (kPa). Literature reports barefoot thresholds of ~450 and ~750 kPa
# (systematic review, Lazzarini/Chatwin et al. - see REFERENCES R-03, R-04) and an in-shoe target of 200 kPa.
PP_ELEVATED = 450.0
PP_HIGH = 700.0
INSHOE_TARGET = 200.0
ASYM_FLAG = 25.0           # % symmetry index on regional peak considered asymmetric
ASYM_MIN_KPA = 200.0       # compare only where at least one foot is loaded this much (D-025)
ASYM_REGIONS = ("heel_medial", "heel_lateral", "mth1", "mth23", "mth45", "hallux")   # ulcer-prone load-bearing sites
MIDFOOT = ("midfoot_medial", "midfoot_lateral")
GRADIENT_HIGH = 25.0       # kPa/mm peak pressure gradient (device-dependent, flagged only alongside high PP)


@dataclass
class ClinicalInfo:
    diabetes: bool = False
    lops: bool = False                 # loss of protective sensation (monofilament/vibration)
    pad: bool = False                  # peripheral artery disease
    deformity: bool = False
    prior_ulcer: bool = False
    prior_amputation: bool = False
    esrd: bool = False                 # end-stage renal disease
    age: float | None = None
    weight_kg: float | None = None
    height_cm: float | None = None

    @classmethod
    def from_dict(cls, d: dict | None):
        d = d or {}
        return cls(**{k: d.get(k) if d.get(k) is not None else getattr(cls, k) for k in cls.__dataclass_fields__})


def iwgdf_category(c: ClinicalInfo) -> dict:
    """IWGDF 2023 risk stratification (prevention guideline, Table 1) - see REFERENCES R-01."""
    if (c.lops or c.pad) and (c.prior_ulcer or c.prior_amputation or c.esrd):
        cat, txt, freq = 3, "High risk", "every 1-3 months"
    elif (c.lops and c.pad) or (c.lops and c.deformity) or (c.pad and c.deformity):
        cat, txt, freq = 2, "Moderate risk", "every 3-6 months"
    elif c.lops or c.pad:
        cat, txt, freq = 1, "Low risk", "every 6-12 months"
    else:
        cat, txt, freq = 0, "Very low risk", "once a year"
    return {"category": cat, "label": txt, "screening_frequency": freq,
            "basis": "IWGDF 2023 risk stratification (LOPS, PAD, deformity, ulcer/amputation/ESRD history)",
            "applicable": bool(c.diabetes)}


def _band(p: float) -> str:
    return "high" if p >= PP_HIGH else ("elevated" if p >= PP_ELEVATED else "normal")


def _percentile_of(value: float, pct: list[float]) -> str | None:
    """pct = values at [2.5, 16, 50, 84, 97.5]; returns a coarse position label."""
    if pct is None or value is None or not np.isfinite(value):
        return None
    if value < pct[0]: return "below 2.5th"
    if value < pct[1]: return "2.5th-16th"
    if value <= pct[3]: return "16th-84th (typical)"
    if value <= pct[4]: return "84th-97.5th"
    return "above 97.5th"


def pressure_evidence(structured: dict, flat: dict, normative: dict | None, calibrated: bool) -> dict:
    regs = structured["regions"]
    out = {"regions": {}, "hotspots": []}
    nf = (normative or {}).get("features", {})
    pmax = max(regs[r]["peak_kpa"] for r in REGIONS) or 1.0
    midfoot_abn = []
    for r in REGIONS:
        v = regs[r]
        rel = v["peak_kpa"] / pmax
        item = {
            "label": REGION_LABELS[r], "peak_kpa": round(v["peak_kpa"], 1), "pti_kpas": round(v["pti_kpas"], 1),
            "impulse_pct": round(v["impulse_pct"], 1), "peak_rel": round(rel, 3),
            "band": _band(v["peak_kpa"]) if calibrated else "uncalibrated",
            "normative_impulse": _percentile_of(v["impulse_pct"], nf.get(f"{r}__impulse_pct")),
            "normative_peak_rel": _percentile_of(rel, nf.get(f"{r}__peak_rel")),
            "gradient_kpa_mm": round(v["gradient_kpa_mm"], 1),
        }
        out["regions"][r] = item
        # D-025: with a calibrated device a hotspot needs an absolute pressure (>= 450 kPa) or a load share above
        # the healthy range at an ulcer-prone site. "Carries >= 85% of this foot's maximum" is only a fallback for
        # uncalibrated devices (it always fires on whichever region holds the peak). An unusually large midfoot
        # share means a low-arch loading pattern (handled by arch support), not a site to offload.
        abs_hot = calibrated and v["peak_kpa"] >= PP_ELEVATED
        rel_hot = (not calibrated) and rel >= 0.85 and r not in ("heel_medial", "heel_lateral")
        abn = item["normative_impulse"] == "above 97.5th"
        if abn and r in MIDFOOT:
            midfoot_abn.append(REGION_LABELS[r])
            abn = False
        if abs_hot or rel_hot or abn:
            reasons = []
            if abs_hot:
                reasons.append(f"peak {v['peak_kpa']:.0f} kPa ({item['band']})")
            if rel_hot:
                reasons.append(f"carries {rel*100:.0f}% of the foot's maximum pressure")
            if abn:
                reasons.append("load share above healthy 97.5th percentile")
            if calibrated:
                high = v["peak_kpa"] >= PP_HIGH or (abn and v["peak_kpa"] >= PP_ELEVATED)
            else:
                high = abn
            out["hotspots"].append({"region": r, "label": REGION_LABELS[r], "reasons": reasons,
                                    "severity": "high" if high else "moderate"})
    g = structured["global"]
    out["global"] = {k: (round(float(g[k]), 3) if g.get(k) is not None and np.isfinite(g[k]) else None) for k in
                     ("peak_max_kpa", "pti_max_kpas", "arch_index", "cop_excursion_index",
                      "medial_lateral_impulse_index", "forefoot_rearfoot_impulse_ratio", "stance_time_s")}
    out["global_normative"] = {k: _percentile_of(g.get(k), nf.get(k)) for k in
                               ("arch_index", "cop_excursion_index", "medial_lateral_impulse_index",
                                "forefoot_rearfoot_impulse_ratio")}
    peak_r = max(REGIONS, key=lambda r: regs[r]["peak_kpa"])
    out["peak_region"] = {"region": peak_r, "label": REGION_LABELS[peak_r], "peak_kpa": round(regs[peak_r]["peak_kpa"], 1)}
    out["notes"] = descriptive_markers(flat, nf)
    if midfoot_abn:
        out["notes"].insert(0, f"Midfoot load share above the healthy 97.5th percentile ({', '.join(midfoot_abn)}): a "
                               "low-arch / flat-foot loading pattern. Addressed by the insole's arch support, not offloaded.")
    return out


def descriptive_markers(flat: dict, nf: dict) -> list[str]:
    """Findings that are validated as markers but NOT as classifiers. These go in the report as notes and do not
    change the risk level. Hallux loading: in the CAD WALK hallux valgus cohort, hallux contact area fell with the
    radiographic hallux valgus angle (Spearman rho -0.59 on 70 feet, EXPERIMENTS E-007, DECISIONS D-022)."""
    notes = []
    for key, what in (("hallux__area_pct", "hallux contact area"), ("hallux__impulse_pct", "hallux share of load")):
        pos = _percentile_of(flat.get(key), nf.get(key))
        if pos == "below 2.5th":
            notes.append(f"Reduced {what} ({flat[key]:.1f}%, below the healthy 2.5th percentile). In people with hallux "
                         "valgus this tracked the hallux valgus angle; consider a clinical check of the big toe. "
                         "This is a marker, not a diagnosis.")
            break
    return notes


def asymmetry_evidence(left: dict | None, right: dict | None) -> dict | None:
    if not left or not right:
        return None
    out = {}
    for r in REGIONS:
        a, b = left["regions"][r]["peak_kpa"], right["regions"][r]["peak_kpa"]
        if a + b > 0:
            si = 200 * (a - b) / (a + b)
            # D-025: low-pressure areas give large but meaningless percentages (40 vs 60 kPa = 40 %)
            relevant = r in ASYM_REGIONS and max(a, b) >= ASYM_MIN_KPA
            out[r] = {"symmetry_index_pct": round(si, 1), "flag": bool(relevant and abs(si) >= ASYM_FLAG)}
    return out


def overall_dfu_risk(iwgdf: dict, feet: dict, asym: dict | None, model_outputs: list[dict]) -> dict:
    """Combine evidence into Low / Moderate / High with explicit reasons."""
    score, reasons = 0, []
    cat = iwgdf["category"]
    if iwgdf["applicable"]:
        score += cat * 2
        reasons.append(f"IWGDF category {cat} ({iwgdf['label']})")
    else:
        reasons.append("No diabetes recorded: IWGDF stratification not applicable; pressure findings shown for reference")
    n_high = sum(1 for f in feet.values() for h in f["hotspots"] if h["severity"] == "high")
    n_mod = sum(1 for f in feet.values() for h in f["hotspots"] if h["severity"] == "moderate")
    if n_high:
        score += 2; reasons.append(f"{n_high} high-severity pressure hotspot(s)")
    if n_mod:
        score += 1; reasons.append(f"{n_mod} moderate pressure hotspot(s)")
    if asym and any(v["flag"] for v in asym.values()):
        score += 1; reasons.append("left/right peak-pressure asymmetry >= 25% at a load-bearing site")
    for m in model_outputs:
        if m.get("used") and m["probability"] >= 0.5 and m.get("risk_relevant", True):
            score += 1; reasons.append(f"{m['name']}: pattern resembles '{m['positive_class']}' (p={m['probability']:.2f})")
    level = "High" if score >= 6 else ("Moderate" if score >= 3 else "Low")
    return {"level": level, "score": score, "reasons": reasons,
            "note": "Rule-based composite of clinical category and pressure evidence (see DECISIONS D-010)."}
