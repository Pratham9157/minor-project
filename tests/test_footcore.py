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
