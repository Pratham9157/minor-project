"""Tests for footcore/evaluate.py (no sample recording needed)."""
import json

from footcore import evaluate, insole
from tests.test_fea import SITE, _args


def _specs(monkeypatch):
    monkeypatch.setenv("FA_FEA", "0")
    lin = insole.suggest(*_args())
    monkeypatch.delenv("FA_FEA")
    return lin, insole.suggest(*_args())


def test_evaluate_foot_structure_and_json(monkeypatch):
    _, tuned = _specs(monkeypatch)
    ev = evaluate.evaluate_foot(_args()[0], tuned)
    assert ev["n_elements"] == len(tuned["insole"]["offloading_elements"]) > 0
    assert sum(ev["counts"].values()) == ev["n_elements"]
    assert ev["verdict"] in ("pass", "pass (optimum)", "fail")
    for e in ev["elements"]:
        assert {"share_cases_meeting_target", "redistribution", "verdict", "label"} <= set(e)
        assert e["barefoot_peak_kpa"] > 0
    json.dumps(ev)


def test_evaluate_matches_the_fe_check_in_the_spec(monkeypatch):
    _, tuned = _specs(monkeypatch)
    ev = {e["id"]: e for e in evaluate.evaluate_foot(_args()[0], tuned)["elements"]}
    for el in tuned["insole"]["offloading_elements"]:
        assert ev[el["id"]]["verdict"] == el["fe_check"]["verdict"]
        assert abs(ev[el["id"]]["peak_nominal_kpa"] - el["fe_check"]["p_after"]) < 0.1


def test_lin_only_design_can_be_evaluated(monkeypatch):
    lin, _ = _specs(monkeypatch)
    ev = evaluate.evaluate_foot(_args()[0], lin)
    assert ev["n_elements"] == 1


def test_measured_values_are_used_by_evaluate_element():
    site = {**SITE, "removed_rings": [True, False, False, False], "E_tissue_mpa": 0.45, "t_tissue_mm": 14,
            "r_bone_mm": 6}
    e = evaluate.evaluate_element(site)
    assert e["reduction_pct_p05_p50_p95"][0] == e["reduction_pct_p05_p50_p95"][2]


def test_summarise(monkeypatch):
    _, tuned = _specs(monkeypatch)
    s = evaluate.summarise([evaluate.evaluate_foot(_args()[0], tuned)] * 2)
    assert s["feet"] == 2 and abs(s["pass"] + s["fail"] - 1) < 0.01
    assert evaluate.summarise([])["elements"] == 0
