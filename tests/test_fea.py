"""Tests for footcore/fea.py and its hook in insole.suggest (no sample recording needed)."""
import json

import numpy as np

from footcore import fea, insole
from footcore.insole import shore_a_to_young_mpa as G
from footcore.preprocess import ProcessedStep


def _step():
    L, W = 64, 32
    yy, xx = np.mgrid[0:L, 0:W]
    u, v = yy / (L - 1), xx / (W - 1)
    mask = (np.abs(v - 0.5) < 0.22 + 0.15 * (u > 0.6) * (1 - u)) & (u > 0.03) & (u < 0.97)
    blob = lambda cu, cv, a: a * np.exp(-(((u - cu) / 0.05) ** 2 + ((v - cv) / 0.07) ** 2))
    peak = np.where(mask, 120 + blob(0.12, 0.45, 420) + blob(0.72, 0.38, 520), 0.0)
    T = 10
    return ProcessedStep(video=np.zeros((T, L, W)), peak=peak, pti=peak, contact=mask.astype(float),
                         onset=np.zeros((L, W)), mask=mask, force_N=np.ones(T) * 600, area_cm2=np.ones(T) * 100,
                         cop_uv=np.zeros((T, 2)), stance_frames=(0, T), stance_time_s=0.7, foot_length_mm=250.0,
                         foot_width_mm=95.0, forefoot_width_mm=95.0, heel_width_mm=65.0, angle_deg=0.0,
                         side_label="L", side_geometry="L", medial_confidence=0.9)


def _keys(d, pre=""):
    out = set()
    if isinstance(d, dict):
        for k, v in d.items():
            out |= {pre + k} | _keys(v, pre + k + ".")
    elif isinstance(d, list) and d and isinstance(d[0], dict):
        for x in d:
            out |= _keys(x, pre + "[].")
    return out


def _args():
    ev = {"hotspots": [{"region": "mth1", "severity": "high", "reasons": ["x"]},
                       {"region": "heel_medial", "severity": "moderate", "reasons": ["y"]}]}
    return (_step(), {"global": {"arch_index": 0.24, "medial_lateral_impulse_index": 0.0}}, ev, {}, None, [], {})


TE, PE = G(35), G(50)                       # Lin et al. 2013 top cover and plug layer
NONE, CENTRE, TWO = (False,) * 4, (True, False, False, False), (True, True, False, False)


def test_removing_the_plug_under_the_hotspot_lowers_peak():
    assert fea.peak_after(500, "mth1", CENTRE, TE, PE) < fea.peak_after(500, "mth1", NONE, TE, PE)
    assert fea.peak_after(500, "heel_medial", TWO, TE, PE) < fea.peak_after(500, "heel_medial", NONE, TE, PE)


def test_layer_stack_matches_lin_2013():
    assert (fea.PLUG_LAYER_MM, fea.ATTACH_LAYER_MM, fea.TOP_LAYER_MM, fea.PLUG_SIZE_MM) == (6, 2, 3, 10)
    assert fea.INSOLE_ROWS == insole.TOTAL_THICKNESS_MM == 11
    assert fea.RADIUS_MM % fea.PLUG_SIZE_MM == 0


def test_mesh_is_conservative_and_close():
    """Halving the element size lowers the peak under a removed plug by about 4 % (314 -> 302 kPa; 297 at a third),
    so the 1 mm mesh slightly over-predicts the peak: conservative for a pass/fail on a reduction target."""
    a = fea.peak_after(500, "mth1", CENTRE, TE, PE)
    keep = (fea.PLUG_LAYER_MM, fea.ATTACH_LAYER_MM, fea.TOP_LAYER_MM, fea.INSOLE_ROWS, fea.PLUG_SIZE_MM,
            dict(fea.SITE_GEOMETRY), fea.RADIUS_MM)
    try:                                   # all lengths doubled = element size halved (linear problem, scale-free ratio)
        (fea.PLUG_LAYER_MM, fea.ATTACH_LAYER_MM, fea.TOP_LAYER_MM, fea.INSOLE_ROWS, fea.PLUG_SIZE_MM,
         fea.SITE_GEOMETRY, fea.RADIUS_MM) = 12, 4, 6, 22, 20, {"mth": (20, 20)}, 80
        fea._barefoot.cache_clear(); fea._insole.cache_clear()
        b = fea.peak_after(500, "mth1", CENTRE, TE, PE)
    finally:
        (fea.PLUG_LAYER_MM, fea.ATTACH_LAYER_MM, fea.TOP_LAYER_MM, fea.INSOLE_ROWS, fea.PLUG_SIZE_MM,
         fea.SITE_GEOMETRY, fea.RADIUS_MM) = keep
        fea._barefoot.cache_clear(); fea._insole.cache_clear()
    assert b <= a and (a - b) / a < 0.08


def test_profile_carries_same_force_and_matches_peak():
    r, bare, ins = fea.interface_profile(500, "mth1", CENTRE, TE, PE)
    f = lambda p: float((p * 2 * np.pi * r).sum())                            # force through the interface
    assert abs(f(ins) / f(bare) - 1) < 0.02                                   # same load through both cases
    assert abs(bare.max() - 500) < 1e-6
    assert abs(ins.max() - fea.peak_after(500, "mth1", CENTRE, TE, PE)) < 1e-6


# ----------------------------------------------------------------------------- Tang et al. 2019 rule
SITE = {"id": "E1", "region": "mth1", "p_kpa": 500, "mean_kpa": 150, "removed_rings": list(NONE)}


def test_tang_rule_removes_only_rings_above_the_foot_mean_and_stops():
    tg = fea.tang_refine(SITE, TE, PE)
    assert tg["stop"] in ("fixed point", "spread within tolerance") and tg["iterations"] <= fea.MAX_ITER
    last = tg["history"][-1]
    if tg["stop"] == "fixed point":                                          # every ring obeys the rule at the end
        assert [p > last["reference_mean_kpa"] for p in last["ring_kpa"]] == tg["removed_rings"]
    assert tg["removed_rings"][0]                                            # the hotspot ring is above the mean


def test_tang_keeps_plugs_when_nothing_is_above_the_mean():
    tg = fea.tang_refine({**SITE, "p_kpa": 120, "mean_kpa": 150}, TE, PE)
    assert tg["removed_rings"] == [False] * fea.N_RINGS


def test_refine_is_reproducible_and_reports_spread():
    a = fea.refine([SITE], 35, 50, G)["E1"]
    b = fea.refine([SITE], 35, 50, G)["E1"]
    assert a == b                                                              # fixed seed -> same answer
    assert a["verdict"] in ("pass", "pass (optimum)", "fail") and a["n_cases"] == fea.N_DRAWS
    assert a["range_pct"][0] <= a["reduction_pct"] <= a["range_pct"][1] + 5
    assert 0 <= a["share_cases_meeting_target"] <= 1 and 0 <= a["share_cases_worse_than_barefoot"] <= 1


def test_verdict_uses_liu_bus_criteria():
    assert fea.verdict_of(150, 300) == "pass (optimum)"                       # -50 %, < 200 kPa
    assert fea.verdict_of(390, 600) == "pass"                                 # -35 %, < 400 kPa
    assert fea.verdict_of(430, 600) == "fail"                                 # -28 % but > 400 kPa
    assert fea.verdict_of(240, 300) == "fail"                                 # only -20 %


def test_measured_geometry_replaces_sampling():
    site = {**SITE, "E_tissue_mpa": 0.45, "t_tissue_mm": 14, "r_bone_mm": 6}
    assert len(set(fea.sample_cases(site, 12))) == 1                          # nothing left to sample
    out = fea.refine([site], 35, 50, G)["E1"]
    assert out["range_pct"][0] == out["range_pct"][1]


# ----------------------------------------------------------------------------- hook in insole.suggest
def test_insole_output_keys_same_with_fe_on_and_off(monkeypatch):
    monkeypatch.setenv("FA_FEA", "0")
    off = insole.suggest(*_args())
    monkeypatch.delenv("FA_FEA")
    on = insole.suggest(*_args())
    assert set(on) == set(off) and set(on["insole"]) == set(off["insole"])
    assert on["insole"]["layers"] == off["insole"]["layers"]
    for e in on["insole"]["offloading_elements"]:
        assert e["type"] == "plug_removal" and e["cutout_depth_mm"] == insole.PLUG_LAYER["thickness_mm"]
        assert e["removed_plugs_mm"] and e["fe_check"]["verdict"] in ("pass", "pass (optimum)", "fail")
    assert np.array(on["insole"]["hardness_map_shore_a"]["grid"]).shape == (16, 8)
    json.dumps(on)


def test_fe_off_gives_lin_design_only(monkeypatch):
    monkeypatch.setenv("FA_FEA", "0")
    off = insole.suggest(*_args())
    els = off["insole"]["offloading_elements"]
    assert len(els) == 1 and els[0]["region"] in insole.LIN_REGIONS and els[0]["fe_check"] is None


def test_fea_failure_keeps_lin_design(monkeypatch):
    monkeypatch.setenv("FA_FEA", "0")
    off = insole.suggest(*_args())
    monkeypatch.delenv("FA_FEA")
    monkeypatch.setattr(fea, "refine", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    on = insole.suggest(*_args())
    assert on["insole"]["offloading_elements"] == off["insole"]["offloading_elements"]


def test_no_hotspot_gives_the_base_prototype():
    step, g, _, flat, *rest = _args()
    spec = insole.suggest(step, g, {"hotspots": []}, flat, *rest)
    assert spec["insole"]["offloading_elements"] == []
    assert set(np.array(spec["insole"]["hardness_map_shore_a"]["grid"]).ravel()) == {50}


def test_every_design_number_has_a_declared_source():
    spec = insole.suggest(*_args())
    kinds = {p["kind"] for p in spec["parameter_sources"]}
    assert kinds <= {"paper", "convention", "measured", "CAD template (no published source found)",
                     "tissue assumption (sampled)"}
    assert all(p["source"] for p in spec["parameter_sources"])
    assert spec["insole"]["posting"] == {"medial_rearfoot_wedge_deg": 0.0, "lateral_wedge_deg": 0.0}


def test_a_finding_already_over_removed_plugs_gets_no_second_element():
    spec = insole.suggest(*_args())                       # synthetic MTH1 hotspot lies inside the MTH2-3 ROI plugs
    els = spec["insole"]["offloading_elements"]
    assert [e["region"] for e in els].count("mth1") == 0 and any("no separate element" in r for r in spec["rationale"])
    seen = set()
    for e in els:                                          # no plug is listed twice
        cells = {tuple(c) for c in e["removed_plugs_mm"]}
        assert not cells & seen
        seen |= cells


def test_heel_overload_pattern_starts_a_heel_site():
    step, g, _, flat, norm, models, _c = _args()
    spec = insole.suggest(step, g, {"hotspots": []}, flat, norm, models, {"heel": {"present": True}})
    els = spec["insole"]["offloading_elements"]
    assert els and els[0]["region"].startswith("heel") and "heel overload pattern" in els[0]["source"]


def test_refined_designs_never_worse_than_barefoot_over_a_sweep():
    for reg, start in (("mth1", NONE), ("mth23", TWO), ("heel_medial", NONE)):
        for p in (300, 600):
            for m in (100, 200):
                r = fea.refine([{"id": "x", "region": reg, "p_kpa": p, "mean_kpa": m, "removed_rings": list(start)}],
                               35, 50, G, n_draws=8)["x"]
                assert r["share_cases_worse_than_barefoot"] == 0 and r["p_after"] <= p


def test_toe_sites_never_worse_nominally_but_some_tissue_cases_are():
    """Hallux and lesser toes (8 mm tissue, 8 mm bone radius, +-40 %): the chosen design is never worse than
    barefoot for the nominal tissue, but with thin tissue under a large bone head a few sampled cases are. That
    share is reported and stays small; the spec carries a warning for it (next test)."""
    for reg in ("hallux", "toes_lesser"):
        for p in (300, 600):
            for m in (100, 200):
                r = fea.refine([{"id": "x", "region": reg, "p_kpa": p, "mean_kpa": m, "removed_rings": list(NONE)}],
                               35, 50, G)["x"]
                assert r["p_after"] <= p
                assert r["share_cases_worse_than_barefoot"] <= 0.1


def test_spec_warns_when_some_tissue_cases_are_worse(monkeypatch):
    step, g, ev, flat, norm, models, cond = _args()
    spec = insole.suggest(step, g, ev, flat, norm, models, cond)
    els = spec["insole"]["offloading_elements"]
    assert els and all(e["fe_check"]["warning"] is None for e in els
                       if e["fe_check"]["share_cases_worse_than_barefoot"] == 0)
    real = fea.refine

    def two_worse(sites, *a, **k):                       # same result, but 2 of the tissue cases worse than barefoot
        out = real(sites, *a, **k)
        for r in out.values():
            r["share_cases_worse_than_barefoot"] = 2 / r["n_cases"]
        return out
    monkeypatch.setattr(fea, "refine", two_worse)
    spec = insole.suggest(step, g, ev, flat, norm, models, cond)
    els = spec["insole"]["offloading_elements"]
    assert els and all("2 of" in e["fe_check"]["warning"] for e in els)
    assert any("Warning:" in n for n in spec["rationale"])
