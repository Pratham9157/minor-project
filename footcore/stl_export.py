"""Insole spec (JSON from footcore.insole.suggest) -> STL files for a first 3D print / CAD starting point.

Reads the spec only; nothing upstream changes. Run from the project folder:

    python -m footcore.stl_export path/to/insole_spec_L.json [out_dir] [--pitch 1.0]

Writes (spec_version 3, layer stack of Lin et al. 2013)
        insole_<side>.stl             whole insole as one body (for viewing / a single-material print)
        insole_<side>_plug_layer.stl  6 mm plug layer with the removed plugs as through-holes
        insole_<side>_top.stl         3 mm top cover with the arch fill and metatarsal support on top
The 2 mm attachment layer (velcro + velvet) is a fabric and is not exported; the top cover sits on it, so the top
body starts at z = plug layer + attachment.

Geometry (all mm, same frame as the spec: x heel -> toe, y medial -> lateral, z up, bottom flat at z = 0):
  * outline        = spec insole.outline_polygon_mm, extruded
  * removed plugs  = the 10 x 10 mm cells listed in offloading_elements[].removed_plugs_mm, open at the bottom
  * arch fill      = dome of arch_support.height_mm over arch_support.zone_mm (medial midfoot region)
  * metatarsal     = dome at metatarsal_support.center_mm, size_mm, height_mm (a bar is a rounded rectangle)
  * dome profile   = cos^2 from the centre to the zone edge: a CAD smoothing profile, not a design parameter
  * right foot     = mirrored in y (the spec frame has the medial side at y = 0 for both feet)
NOT modelled (listed as warnings when present in the spec): heel cup walls, posting, heel insert.
The staircase outline and cell-wide walls are limits of the grid (pitch).
Older specs (version 2, elliptical cut-outs with a soft fill) are still read: the cut-out becomes a recess.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath



# ----------------------------------------------------------------------------- geometry helpers
def _dome(X, Y, center, size, height, rectangular=False):
    """cos^2 dome: `height` at the centre, 0 at the edge of an ellipse (or rounded rectangle) of full size `size`."""
    rho_x, rho_y = np.abs(X - center[0]) / (size[0] / 2), np.abs(Y - center[1]) / (size[1] / 2)
    rho = np.maximum(rho_x, rho_y) if rectangular else np.hypot(rho_x, rho_y)
    return np.where(rho < 1, height * np.cos(np.pi / 2 * rho) ** 2, 0.0)


def _inside_ellipse(X, Y, center, size):
    return ((X - center[0]) / (size[0] / 2)) ** 2 + ((Y - center[1]) / (size[1] / 2)) ** 2 <= 1.0


def _slab(xs, ys, cells, z_bot, z_top):
    """Closed triangle mesh of the solid between z_bot and z_top (node arrays) over the included grid cells.
    Triangles are counter-clockwise seen from outside. Shared node indices make the mesh watertight."""
    nx, ny = cells.shape
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    verts = np.vstack([np.stack([X, Y, z_top], -1).reshape(-1, 3), np.stack([X, Y, z_bot], -1).reshape(-1, 3)])
    off = (nx + 1) * (ny + 1)
    idx = lambda i, j: i * (ny + 1) + j
    i, j = np.nonzero(cells)
    a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
    tris = [np.stack([a, b, c], 1), np.stack([a, c, d], 1),                              # top
            np.stack([a + off, c + off, b + off], 1), np.stack([a + off, d + off, c + off], 1)]   # bottom
    pad = np.pad(cells, 1)
    for (p, q, di, dj) in ((a, b, 0, -1), (b, c, 1, 0), (c, d, 0, 1), (d, a, -1, 0)):    # ccw cell edges
        open_edge = ~pad[i + 1 + di, j + 1 + dj]
        p, q = p[open_edge], q[open_edge]
        tris += [np.stack([p, p + off, q + off], 1), np.stack([p, q + off, q], 1)]
    return verts, np.vstack(tris)


def _write_stl(path: Path, verts: np.ndarray, tris: np.ndarray, name: str):
    v = verts[tris]                                                   # (n, 3, 3)
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, v
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


# ----------------------------------------------------------------------------- main
def _mirror(part):
    if part is not None:
        part[0][:, 1] *= -1
        part[1][:, [1, 2]] = part[1][:, [2, 1]]                       # keep outward-facing triangle order


def build(spec: dict, pitch: float = 1.0) -> dict:
    """Returns {"body", "plug_layer", "top": (verts, tris) or None, "warnings": [...], "side": str}."""
    ins = spec["insole"]
    poly = np.array(ins["outline_polygon_mm"], float)
    if len(poly) < 3:
        raise ValueError("spec has no outline polygon")
    T = float(ins["total_thickness_mm"])
    layers = ins.get("layers") or []
    plug_t = next((float(l["thickness_mm"]) for l in layers if "plug" in l.get("layer", "")), None)
    top_t = float(layers[0]["thickness_mm"]) if (plug_t is not None and layers) else None
    xs = np.arange(poly[:, 0].min() - pitch, poly[:, 0].max() + 2 * pitch, pitch)
    ys = np.arange(poly[:, 1].min() - pitch, poly[:, 1].max() + 2 * pitch, pitch)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cx, cy = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    CX, CY = np.meshgrid(cx, cy, indexing="ij")
    cells = MplPath(poly).contains_points(np.c_[CX.ravel(), CY.ravel()]).reshape(CX.shape)

    domes = np.zeros(X.shape)
    arch = ins.get("arch_support") or {}
    if arch.get("apex_mm") and arch.get("height_mm"):
        if arch.get("zone_mm"):
            zx, zy = arch["zone_mm"]["x"], arch["zone_mm"]["y"]
            size = [zx[1] - zx[0], zy[1] - zy[0]]
        else:                                                         # spec version 2
            size = [float(arch["length_mm"]), 0.5 * float(spec["foot"]["width_mm"])]
        domes += _dome(X, Y, arch["apex_mm"], size, float(arch["height_mm"]))
    met = ins.get("metatarsal_support") or {}
    if met.get("type") not in (None, "none") and met.get("center_mm"):
        domes += _dome(X, Y, met["center_mm"], met["size_mm"], float(met["height_mm"]),
                       rectangular=met["type"] == "transmetatarsal_bar")

    holes = np.zeros(cells.shape, bool)                               # removed plugs (cell centres)
    recess = np.zeros(X.shape)                                        # spec version 2 cut-outs (node values)
    for e in ins.get("offloading_elements") or []:
        if e.get("removed_plugs_mm"):
            ps = float(e.get("plug_size_mm") or ins.get("plug_size_mm") or 10.0)
            for x0, y0 in e["removed_plugs_mm"]:
                holes |= (CX >= x0) & (CX < x0 + ps) & (CY >= y0) & (CY < y0 + ps)
        else:
            inn = _inside_ellipse(X, Y, e["center_mm"], e["size_mm"])
            recess = np.where(inn, float(e["cutout_depth_mm"]), recess)
    holes &= cells

    if plug_t is None:                                                # spec version 2: one body with recesses
        body = _slab(xs, ys, cells, np.zeros(X.shape), T + domes - recess)
        parts = {"body": body, "plug_layer": None, "top": None}
    else:
        # one body: plug holes are open at the bottom (z 0 .. plug_t); above them the insole is solid
        body = (_slab_with_holes(xs, ys, cells, holes, plug_t, T + domes) if holes.any()
                else _slab(xs, ys, cells, np.zeros(X.shape), T + domes))
        plug_layer = _slab(xs, ys, cells & ~holes, np.zeros(X.shape), np.full(X.shape, plug_t))
        top = _slab(xs, ys, cells, np.full(X.shape, T - top_t), T + domes)
        parts = {"body": body, "plug_layer": plug_layer, "top": top}

    side = (spec.get("side") or "").upper()
    warnings = []
    if side == "R":                                                   # mirror: real right insole = mirrored left
        for part in parts.values():
            _mirror(part)
    elif side != "L":
        warnings.append("spec has no side (L/R): not mirrored")
    if float(ins.get("heel_cup_depth_mm") or 0) > 0:
        warnings.append("heel cup walls not modelled")
    post = ins.get("posting") or {}
    if post.get("medial_rearfoot_wedge_deg") or post.get("lateral_wedge_deg"):
        warnings.append("medial/lateral wedge (posting) not modelled")
    if ins.get("heel_insert"):
        warnings.append("heel insert not modelled")
    if plug_t is not None:
        warnings.append("attachment layer (fabric) not exported; top cover body starts above it")
    return {**parts, "warnings": warnings, "side": side or "X", "n_holes": int(holes.sum())}


def _slab_with_holes(xs, ys, cells, holes, z_hole_top, z_top):
    """One watertight body over `cells`: solid from z = 0 where there is no hole, and from z = z_hole_top where a
    plug was removed (the hole is open at the bottom). Built as a union-free mesh: the bottom surface steps up at
    hole cells, and vertical walls close every step."""
    nx, ny = cells.shape
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    top = np.stack([X, Y, z_top], -1).reshape(-1, 3)
    bot0 = np.stack([X, Y, np.zeros(X.shape)], -1).reshape(-1, 3)
    bot1 = np.stack([X, Y, np.full(X.shape, z_hole_top)], -1).reshape(-1, 3)
    off = (nx + 1) * (ny + 1)
    verts = np.vstack([top, bot0, bot1])                               # blocks: top, bottom z=0, bottom z=hole
    idx = lambda i, j: i * (ny + 1) + j
    i, j = np.nonzero(cells)
    a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
    h = holes[i, j]
    boff = np.where(h, 2 * off, off)                                  # which bottom block each cell uses
    tris = [np.stack([a, b, c], 1), np.stack([a, c, d], 1),
            np.stack([a + boff, c + boff, b + boff], 1), np.stack([a + boff, d + boff, c + boff], 1)]
    pad_c = np.pad(cells, 1); pad_h = np.pad(holes, 1)
    for (p, q, di, dj) in ((a, b, 0, -1), (b, c, 1, 0), (c, d, 0, 1), (d, a, -1, 0)):
        nb_in = pad_c[i + 1 + di, j + 1 + dj]; nb_h = pad_h[i + 1 + di, j + 1 + dj]
        # outer wall, split at z_hole_top so that it shares nodes with the step walls (no T-junctions)
        o = ~nb_in
        pp, qq = p[o], q[o]
        tris += [np.stack([pp, pp + 2 * off, qq + 2 * off], 1), np.stack([pp, qq + 2 * off, qq], 1)]
        o2 = o & ~h
        pp, qq = p[o2], q[o2]
        tris += [np.stack([pp + 2 * off, pp + off, qq + off], 1), np.stack([pp + 2 * off, qq + off, qq + 2 * off], 1)]
        # step wall: this cell solid to z=0, neighbour is a hole -> wall from z=0 up to z_hole_top
        s_ = nb_in & nb_h & ~h
        pp, qq = p[s_], q[s_]
        tris += [np.stack([pp + 2 * off, pp + off, qq + off], 1), np.stack([pp + 2 * off, qq + off, qq + 2 * off], 1)]
    return verts, np.vstack(tris)


def spec_to_stl(spec: dict, out_dir: str | Path, pitch: float = 1.0) -> dict:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    m = build(spec, pitch)
    files = {}
    names = {"body": "", "plug_layer": "_plug_layer", "top": "_top"}
    for k, suffix in names.items():
        if m.get(k) is not None:
            p = out / f"insole_{m['side']}{suffix}.stl"
            _write_stl(p, *m[k], name=f"insole {m['side']}{suffix.replace('_', ' ')}")
            files[k] = str(p)
    return {"files": files, "warnings": m["warnings"], "triangles": len(m["body"][1]), "removed_plug_cells": m["n_holes"]}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pitch = float(sys.argv[sys.argv.index("--pitch") + 1]) if "--pitch" in sys.argv else 1.0
    if "--pitch" in sys.argv:
        args.remove(sys.argv[sys.argv.index("--pitch") + 1])
    if not args:
        sys.exit(__doc__)
    res = spec_to_stl(json.loads(Path(args[0]).read_text()), args[1] if len(args) > 1 else ".", pitch)
    print(json.dumps(res, indent=2))
