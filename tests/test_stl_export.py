"""Tests for footcore/stl_export.py (spec JSON -> STL). Uses a synthetic step, no sample recording needed."""
import copy
from collections import Counter

import numpy as np

from footcore import insole, stl_export
from tests.test_fea import _args


def _spec(side="L"):
    spec = insole.suggest(*_args())
    spec["side"] = side
    return spec


def _edges(tris):
    c = Counter()
    for a, b, d in tris:
        for p, q in ((a, b), (b, d), (d, a)):
            c[(p, q)] += 1
    return c


def _volume(verts, tris):
    v = verts[tris]
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6)


def _closed(part):
    verts, tris = part
    e = _edges(tris)
    return all(e[(p, q)] == 1 and e.get((q, p)) == 1 for (p, q) in e) and _volume(verts, tris) > 0


def test_all_bodies_are_watertight_and_outward():
    m = stl_export.build(_spec(), 2.0)
    for k in ("body", "plug_layer", "top"):
        assert _closed(m[k]), k                                            # every edge used once each way, volume > 0


def test_size_matches_spec_and_removed_plugs_remove_material():
    spec = _spec()
    m = stl_export.build(spec, 1.0)
    verts, tris = m["body"]
    used = verts[np.unique(tris)]                                          # only the nodes the mesh really uses
    poly = np.array(spec["insole"]["outline_polygon_mm"])
    assert abs(np.ptp(used[:, 0]) - np.ptp(poly[:, 0])) < 2.0
    assert used[:, 2].min() == 0.0
    no_cut = copy.deepcopy(spec); no_cut["insole"]["offloading_elements"] = []
    v2, t2 = stl_export.build(no_cut, 1.0)["body"]
    n_plugs = sum(len(e["removed_plugs_mm"]) for e in spec["insole"]["offloading_elements"])
    assert n_plugs > 0 and m["n_holes"] > 0
    hole_vol = _volume(v2, t2) - _volume(verts, tris)
    assert abs(hole_vol - m["n_holes"] * 1.0 * spec["insole"]["layers"][1]["thickness_mm"]) < 1e-6


def test_layer_bodies_add_up_to_the_whole_insole():
    spec = _spec()
    m = stl_export.build(spec, 1.0)
    att = spec["insole"]["attachment_layer"]["thickness_mm"]
    cells_area = (_volume(*m["plug_layer"]) + m["n_holes"] * spec["insole"]["layers"][1]["thickness_mm"]) / \
        spec["insole"]["layers"][1]["thickness_mm"]
    total = _volume(*m["plug_layer"]) + _volume(*m["top"]) + att * cells_area
    assert abs(total - _volume(*m["body"])) < 1e-3 * total


def test_right_foot_is_mirrored_and_still_outward():
    left = stl_export.build(_spec("L"), 2.0)["body"]
    right = stl_export.build(_spec("R"), 2.0)["body"]
    used = lambda m: m[0][np.unique(m[1])]
    assert used(left)[:, 1].min() >= -3 and used(right)[:, 1].max() <= 3
    assert abs(_volume(*left) - _volume(*right)) < 1e-6 and _volume(*right) > 0


def test_files_are_written(tmp_path):
    res = stl_export.spec_to_stl(_spec(), tmp_path, 1.0)
    assert (tmp_path / "insole_L.stl").stat().st_size == 84 + 50 * res["triangles"]
    assert {"body", "plug_layer", "top"} <= set(res["files"]) and "heel cup walls not modelled" in res["warnings"]


def test_earlier_spec_format_is_still_read():
    spec = _spec()
    old = copy.deepcopy(spec)
    old["insole"]["layers"] = [{"layer": "top cover", "thickness_mm": 3.0}, {"layer": "base", "thickness_mm": 7.0}]
    old["insole"]["total_thickness_mm"] = 10.0
    old["insole"]["arch_support"].pop("zone_mm")
    old["insole"]["offloading_elements"] = [{"center_mm": [180, 40], "size_mm": [25, 22], "cutout_depth_mm": 3.0}]
    m = stl_export.build(old, 2.0)
    assert m["plug_layer"] is None and _closed(m["body"])
