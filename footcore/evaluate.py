"""In-silico checks of a finished insole design: does it offload the hotspots, and does it spread the load.
Reads the design as it is (it does not change anything), so it can also be run on the design made with the FE
refinement switched off (FA_FEA=0, Lin et al. 2013 plug removal only) to compare.

All numbers come from the FE model in footcore/fea.py with the same unknowns as the refinement: tissue modulus,
tissue thickness and bone radius are SAMPLED over literature ranges (not measured).

Per plug-removal element
  offloading      nominal-case peak and reduction, verdict on the Liu et al. 2025 / Bus et al. criteria
                  (>= 25 % lower and < 400 kPa; < 200 kPa optimum), the 5th / 50th / 95th percentile reduction over
                  the tissue cases, the share of tissue cases meeting the same criteria and the share made worse
  redistribution  r50 = radius inside which half of the interface force is carried, with vs without the insole
                  (spread_gain_mm > 0: load carried over a wider area); where the new peak sits; steepest pressure
                  gradient with insole / barefoot. These are reported as numbers, with no pass/fail threshold of
                  their own, because no source gives one.
Per foot: the worst element verdict.
"""
from __future__ import annotations

import numpy as np

from . import fea
from .insole import PLUG_LAYER, TOP_LAYER, fea_sites, shore_a_to_young_mpa

_RANK = {"pass (optimum)": 0, "pass": 1, "fail": 2}


def evaluate_element(site: dict, top_shore: float = TOP_LAYER["shore_a"], plug_shore: float = PLUG_LAYER["shore_a"],
                     shore_to_E=shore_a_to_young_mpa, n_draws: int | None = None) -> dict:
    """site: one entry of insole.fea_sites() (hotspot peak, foot mean, region, removed rings of the design)."""
    tE, pE = shore_to_E(top_shore), shore_to_E(plug_shore)
    removed = tuple(bool(x) for x in site["removed_rings"])
    cases = fea.sample_cases(site, n_draws or fea.N_DRAWS)
    sc = fea.score_design(site, tE, pE, removed, cases)

    def metrics(case):
        E, t, rb = case
        r, bare, ins = fea.interface_profile(site["p_kpa"], site["region"], removed, tE, pE, E, t, rb)
        return fea.profile_metrics(r, bare, ins)

    nominal = metrics(fea.nominal_case(site))
    per_case = [metrics(c) for c in cases]
    gain = np.array([m["spread_gain_mm"] for m in per_case])
    return {
        "id": site["id"], "region": site["region"], "design": {"removed_rings": list(removed)},
        "barefoot_peak_kpa": round(site["p_kpa"], 1), "peak_nominal_kpa": round(sc["p_nom"], 1),
        "reduction_nominal_pct": round(sc["reduction_nom_pct"], 1),
        "reduction_pct_p05_p50_p95": [round(sc[k], 1) for k in ("reduction_pct_p05", "reduction_pct_p50", "reduction_pct_p95")],
        "share_cases_meeting_target": round(sc["share_cases_meeting_target"], 3),
        "share_cases_worse_than_barefoot": round(sc["share_cases_worse_than_barefoot"], 3), "n_cases": sc["n_cases"],
        "redistribution": {"spread_gain_mm_nominal": round(nominal["spread_gain_mm"], 2),
                           "spread_gain_mm_p50": round(float(np.median(gain)), 2),
                           "share_cases_load_spread_wider": round(float(np.mean(gain > 0)), 3),
                           "peak_radius_mm_nominal": nominal["peak_r_mm"],
                           "edge_gradient_ratio_nominal": round(nominal["grad_ratio"], 2)},
        "verdict": sc["verdict"]}


def evaluate_foot(step, spec: dict, n_draws: int | None = None, extra: dict | None = None) -> dict:
    """step: the ProcessedStep the spec was made from. spec: the dict returned by insole.suggest() (or its "insole"
    part). extra: optional {element id: {E_tissue_mpa, t_tissue_mm, r_bone_mm}} with measured values for that element.
    Returns {"side", "n_elements", "counts", "verdict", "elements": [...]}; JSON-serialisable."""
    ins = spec.get("insole", spec)
    elements = ins.get("offloading_elements", [])
    layers = ins["layers"]
    sites = fea_sites(step, elements)
    for s in sites:
        s.update((extra or {}).get(s["id"], {}))
    label = {e["id"]: e.get("label", e["region"]) for e in elements}
    res = []
    for s in sites:
        r = evaluate_element(s, layers[0]["shore_a"], layers[1]["shore_a"], n_draws=n_draws)
        r["label"] = label[s["id"]]
        res.append(r)
    counts = {k: sum(r["verdict"] == k for r in res) for k in _RANK}
    worst = max((r["verdict"] for r in res), key=_RANK.get) if res else "no elements"
    return {"side": getattr(step, "side_label", None), "n_elements": len(res), "counts": counts,
            "verdict": worst, "elements": res}


def summarise(foot_results: list[dict]) -> dict:
    """Cohort numbers from several evaluate_foot() results."""
    els = [e for f in foot_results for e in f["elements"]]
    if not els:
        return {"feet": len(foot_results), "elements": 0}
    n = len(els)
    passed = lambda e: e["verdict"].startswith("pass")
    by_region: dict = {}
    for e in els:
        by_region.setdefault(e["region"], []).append(passed(e))
    return {"feet": len(foot_results), "elements": n,
            "pass": round(sum(passed(e) for e in els) / n, 3),
            "optimum": round(sum(e["verdict"] == "pass (optimum)" for e in els) / n, 3),
            "fail": round(sum(e["verdict"] == "fail" for e in els) / n, 3),
            "median_reduction_nominal_pct": round(float(np.median([e["reduction_nominal_pct"] for e in els])), 1),
            "median_share_cases_meeting_target": round(float(np.median([e["share_cases_meeting_target"] for e in els])), 3),
            "median_spread_gain_mm": round(float(np.median([e["redistribution"]["spread_gain_mm_p50"] for e in els])), 2),
            "pass_rate_by_region": {k: round(float(np.mean(v)), 3) for k, v in sorted(by_region.items())},
            "feet_with_a_failed_element": sum(f["counts"]["fail"] > 0 for f in foot_results)}
