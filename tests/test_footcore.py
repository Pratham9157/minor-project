"""footcore robustness tests on the real sample recording. Run: pytest tests -q"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAMPLE = Path(os.environ.get("FA_SAMPLE", ROOT.parent / "content_provided_by_sir" / "2026-03-07_15-01_Test-1_Left_0.xlsx"))
CACHE = ROOT / "data_local" / "sir_sample_left.npy"

from footcore.config import AcquisitionConfig  # noqa: E402
from footcore.features import extract  # noqa: E402
from footcore.insole import suggest  # noqa: E402
from footcore.io import load_any  # noqa: E402
from footcore.preprocess import PipelineError, process_recording  # noqa: E402
from footcore.risk import ClinicalInfo, iwgdf_category, pressure_evidence  # noqa: E402

ACQ = AcquisitionConfig()


@pytest.fixture(scope="module")
def frames():
    if CACHE.exists():
        return np.load(CACHE)
    if not SAMPLE.exists():
        pytest.skip("sample not available")
    return load_any(str(SAMPLE)).frames


def shares(step):
    flat, s = extract(step)
    return np.array([s["regions"][r]["impulse_pct"] for r in s["regions"]]), flat


@pytest.fixture(scope="module")
def base(frames):
    st = process_recording(frames, ACQ, side_label="L")
    return st, *shares(st)


def test_basic_geometry(base):
    st, sh, flat = base
    assert 230 < st.foot_length_mm < 300
    assert st.qc["line_artifacts_removed"] == [["row", 38]] or st.qc["line_artifacts_removed"] == [("row", 38)]
    assert 0.0 <= np.nanmin(st.cop_uv[:, 0]) < 0.3 and np.nanmax(st.cop_uv[:, 0]) > 0.8   # heel -> toe progression
    assert abs(sh.sum() - 100) < 1e-3


@pytest.mark.parametrize("k", [1, 2, 3])
def test_rotation_invariance(frames, base, k):
    _, sh0, _ = base
    st = process_recording(np.rot90(frames, k, axes=(1, 2)).copy(), ACQ, side_label=None)
    sh, _ = shares(st)
    assert abs(st.foot_length_mm - base[0].foot_length_mm) < 15
    assert np.abs(sh - sh0).max() < 6.0, (sh - sh0).round(1)


def test_mirror_is_right_foot(frames, base):
    """A mirrored left foot is a right foot: with the side flipped, regions must be identical."""
    _, sh0, _ = base
    st = process_recording(frames[:, :, ::-1].copy(), ACQ, side_label="R")
    sh, _ = shares(st)
    assert np.abs(sh - sh0).max() < 3.0
    assert st.side_geometry in (None, "R")


def test_noise_robustness(frames, base):
    rng = np.random.default_rng(0)
    noisy = frames + rng.gamma(1.0, 1.0, frames.shape).astype(np.float32) * (rng.random(frames.shape) < 0.02)
    st = process_recording(noisy * rng.normal(1, 0.03, frames.shape).astype(np.float32), ACQ, side_label="L")
    sh, _ = shares(st)
    assert np.abs(sh - base[1]).max() < 4.0


def test_empty_and_tiny_inputs():
    with pytest.raises(PipelineError):
        process_recording(np.zeros((50, 56, 56), np.float32), ACQ)
    f = np.zeros((50, 56, 56), np.float32); f[10, 5, 5] = 50
    with pytest.raises(PipelineError):
        process_recording(f, ACQ)


def test_insole_spec_and_risk(base):
    st, _, flat = base
    _, s = extract(st)
    ev = pressure_evidence(s, flat, None, calibrated=False)
    spec = suggest(st, s, ev, flat)
    json.dumps(spec)
    ins = spec["insole"]
    assert ins["length_mm"] > st.foot_length_mm
    assert len(ins["outline_polygon_mm"]) > 20
    assert np.array(ins["hardness_map_shore_a"]["grid"]).shape == (16, 8)
    assert iwgdf_category(ClinicalInfo(diabetes=True, lops=True, prior_ulcer=True))["category"] == 3
    assert iwgdf_category(ClinicalInfo(diabetes=True))["category"] == 0
    assert iwgdf_category(ClinicalInfo(diabetes=True, pad=True, deformity=True))["category"] == 2


def test_two_foot_session(frames, tmp_path):
    """Left + (mirrored) right foot: both analysed, asymmetry computed, near-symmetric by construction."""
    from footcore.analyze import FootInput, analyze_session
    lp, rp = tmp_path / "s_Left_0.npy", tmp_path / "s_Right_0.npy"
    np.save(lp, frames); np.save(rp, frames[:, :, ::-1].copy())
    rep, arrays = analyze_session([FootInput(str(lp), lp.name), FootInput(str(rp), rp.name)],
                                  clinical={"diabetes": True}, with_figures=False)
    assert set(rep["feet"]) == {"L", "R"} and set(arrays) == {"L", "R"}
    assert rep["asymmetry"] is not None
    assert max(abs(v["symmetry_index_pct"]) for v in rep["asymmetry"].values()) < 15
    json.dumps(rep)


def test_ohm3000_profile():
    """D-024: default device = OHM 3000 (2916 sensors = 54 x 54 on 380 mm, 50 Hz, kPa, calibrated)."""
    from footcore.config import OHM_3000
    assert OHM_3000.sensor_rows * OHM_3000.sensor_cols == 2916
    assert abs(OHM_3000.pitch_x_mm - 380 / 54) < 0.01 and OHM_3000.fps == 50.0 and not OHM_3000.assumed


def test_multi_trial_and_duplicates(frames, tmp_path):
    """Several trials of one foot -> one result with a trial summary; identical data is analysed once."""
    from footcore.analyze import FootInput, analyze_session
    a, b, c = tmp_path / "x_Left_1.npy", tmp_path / "x_Left_2.npy", tmp_path / "x_Left_2(1).npy"
    np.save(a, frames); np.save(b, (frames * 1.1).astype(frames.dtype)); np.save(c, (frames * 1.1).astype(frames.dtype))
    rep, _ = analyze_session([FootInput(str(p), p.name) for p in (a, b, c)], with_figures=False)
    assert list(rep["feet"]) == ["L"]
    assert rep["feet"]["L"]["trials"]["n"] == 2
    assert len(rep["duplicates_skipped"]) == 1
    json.dumps(rep)


def test_relative_rule_only_when_uncalibrated(base):
    """D-025: 'carries >= 85% of the foot maximum' marks hotspots only for uncalibrated devices."""
    st, _, flat = base
    _, s = extract(st)
    rel = [h for h in pressure_evidence(s, flat, None, calibrated=True)["hotspots"]
           if any("maximum pressure" in x for x in h["reasons"])]
    assert rel == []
    assert pressure_evidence(s, flat, None, calibrated=False)["hotspots"]


def test_asymmetry_ignores_low_pressure_regions():
    from footcore.risk import asymmetry_evidence
    from footcore.regions import REGIONS
    regs = lambda vals: {"regions": {r: {"peak_kpa": vals.get(r, 0.0)} for r in REGIONS}}
    L = regs({"midfoot_medial": 40, "mth23": 300, "hallux": 100})
    R = regs({"midfoot_medial": 70, "mth23": 310, "hallux": 160})
    out = asymmetry_evidence(L, R)
    assert not out["midfoot_medial"]["flag"]          # not a load-bearing ulcer site
    assert not out["hallux"]["flag"]                  # both feet below 200 kPa
    assert not out["mth23"]["flag"]


# ----------------------------------------------------------------------------- analysis layers + insole spec

REQUIRED_MET = ("type", "center_mm", "height_mm", "material", "shore_a",
                "distal_edge_offset_proximal_to_metatarsal_head_mm", "apex_offset_proximal_to_metatarsal_head_mm")
REQUIRED_EL = ("center_mm", "region", "regions_addressed", "cutout_depth_mm", "padding_thickness_mm",
               "padding_max_shore_a", "shape")


def _layers(st, flat, s, ev):
    from footcore.analyze import ModelRegistry
    from footcore.conditions import analyse_conditions
    from footcore.regions import region_masks
    reg = ModelRegistry(str(ROOT / "models"))
    masks, _ = region_masks(st.peak, st.mask)
    return reg, analyse_conditions(st, s, flat, ev, reg.normative, reg.hva_model, reg.zmap, masks)


def test_layers_and_full_insole_spec(base):
    st, _, flat = base
    _, s = extract(st)
    ev = pressure_evidence(s, flat, None, calibrated=False)
    reg, cond = _layers(st, flat, s, ev)
    assert reg.hva_model is not None and reg.zmap is not None, "layer models must be installed and enabled"
    hv = cond["hallux_valgus"]
    assert hv["available"] and 0 < hv["estimate_deg"] < 60 and hv["plus_minus_deg"] > 0
    assert cond["anomalies"]["available"] and {r["layer"] for r in cond["summary"]} >= {"Arch type", "Heel overload"}
    spec = suggest(st, s, ev, flat, reg.normative, [], {k: v for k, v in cond.items()})
    ins = spec["insole"]
    for k in ("length_mm", "outline_polygon_mm", "layers", "arch_support", "metatarsal_support",
              "offloading_elements", "hardness_map_shore_a"):
        assert k in ins
    assert abs(sum(l["thickness_mm"] for l in ins["layers"]) + ins["attachment_layer"]["thickness_mm"]
               - ins["total_thickness_mm"]) < 1e-6
    for l in ins["layers"]:
        assert l["shore_a_range"][0] <= l["shore_a"] <= l["shore_a_range"][1]
    ar = ins["arch_support"]
    assert ar["added_height_mm"][0] <= ar["cad_starting_value_mm"] <= ar["added_height_mm"][1] and len(ar["apex_mm"]) == 2
    for k in REQUIRED_MET:
        assert k in ins["metatarsal_support"]
    for e in ins["offloading_elements"]:
        for k in REQUIRED_EL:
            assert k in e
        assert e["type"] == "plug_removal" and e["cutout_depth_mm"] == ins["layers"][1]["thickness_mm"]
    json.dumps(spec)


def test_metatarsal_support_sits_behind_the_heads(base):
    """Hastings et al. 2007: the pad must never reach the metatarsal-head line (forced with a transfer pattern)."""
    st, _, flat = base
    _, s = extract(st)
    ev = pressure_evidence(s, flat, None, calibrated=False)
    _, cond = _layers(st, flat, s, ev)
    cond["transfer"] = {"present": True}
    met = suggest(st, s, ev, flat, None, [], cond)["insole"]["metatarsal_support"]
    assert met["type"] in ("metatarsal_pad_or_dome", "transmetatarsal_bar")
    head_x = met["center_mm"][0] + met["size_mm"][0] / 2 + met["distal_edge_offset_proximal_to_metatarsal_head_mm"]
    line_x = [p[0] for p in met["metatarsal_head_line_mm"].values() if p]
    assert min(line_x) - 1 <= head_x <= max(line_x) + 1
    assert 6.1 <= met["distal_edge_offset_proximal_to_metatarsal_head_mm"] <= met["apex_offset_proximal_to_metatarsal_head_mm"] <= 10.6


def test_zmap_false_flag_rate_is_calibrated():
    z = json.load(open(ROOT / "models" / "plantar_zmap.json"))
    assert z["calibration"]["healthy_trials_flagged"] <= 0.08
    from footcore.insole import shore_a_to_young_mpa
    assert 1.5 < shore_a_to_young_mpa(40) < 1.9          # Gent 1958: Shore A 40 ~ 1.7 MPa


def test_outline_bridges_the_arch_notch():
    """A footprint whose midfoot touches only on the lateral side still gets an insole under the arch."""
    from footcore.insole import outline_polygon
    m = np.zeros((64, 32), bool)
    m[2:20, 8:24] = True          # heel
    m[20:40, 18:28] = True        # lateral midfoot band only (arch off the plate)
    m[40:62, 2:30] = True         # forefoot
    poly = np.array(outline_polygon(m, 260.0, 100.0))
    medial = poly[: len(poly) // 2]
    mid = medial[(medial[:, 0] > 90) & (medial[:, 0] < 150)]
    # the footprint's medial edge in the midfoot is at column 18 (~58 mm); the bridged border lies well inside it,
    # on the straight line between the heel (column 8) and the forefoot (column 2)
    assert len(mid) and mid[:, 1].max() < 30


def test_arch_fill_lies_on_the_insole(base):
    """Arch apex inside the outline and most of the arch-fill zone on the insole (CAD and STL clip to the outline)."""
    from matplotlib.path import Path as MplPath
    st, _, flat = base
    s = extract(st)[1]
    ev = pressure_evidence(s, flat, None, calibrated=False)
    ins = suggest(st, s, ev, flat)["insole"]
    path = MplPath(np.array(ins["outline_polygon_mm"]))
    a = ins["arch_support"]
    assert path.contains_point(a["apex_mm"])
    (x0, x1), (y0, y1) = a["zone_mm"]["x"], a["zone_mm"]["y"]
    X, Y = np.meshgrid(np.linspace(x0, x1, 25), np.linspace(y0, y1, 25))
    inside = path.contains_points(np.c_[X.ravel(), Y.ravel()])
    assert inside.mean() > 0.8, inside.mean()
