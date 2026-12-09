# STL export (`footcore/stl_export.py`)

Turns the insole spec JSON (the output of `insole.suggest`) into STL files. It only **reads** the JSON, so nothing upstream changes.

## Run it

```bash
python -m footcore.stl_export path/to/insole_spec_L.json out_folder            # 1 mm grid
python -m footcore.stl_export path/to/insole_spec_L.json out_folder --pitch 0.5  # smoother, bigger files
```

Files written (layer stack of Lin et al. 2013):

| File | What |
|---|---|
| `insole_L.stl` (or `_R`) | the whole insole as one body, removed plugs open at the bottom (for viewing or a single-material print) |
| `insole_L_plug_layer.stl` | the 6 mm plug layer with every removed plug as a through-hole |
| `insole_L_top.stl` | the 3 mm top cover with the arch fill and metatarsal support on top |

The 2 mm attachment layer (velcro + velvet) is a fabric and is not exported. The top-cover body starts above it, so the three parts stack as in Lin et al. 2013: plug layer at the bottom, attachment, top cover.

From Python: `from footcore.stl_export import spec_to_stl; spec_to_stl(spec_dict, "out_folder")`.

## How the shape is built (all mm, spec frame: x heel -> toe, y medial -> lateral, z up)

| Spec field | Becomes |
|---|---|
| `insole.outline_polygon_mm` + `total_thickness_mm` | flat bottom at z = 0, top at 11 mm, outline extruded |
| `offloading_elements[].removed_plugs_mm` | 10 × 10 mm cells removed from the plug layer (z 0–6) |
| `arch_support` (`zone_mm`, `apex_mm`, `height_mm`) | dome over the medial midfoot zone |
| `metatarsal_support` (`center_mm`, `size_mm`, `height_mm`) | dome (rounded rectangle for a bar) |
| `side == "R"` | whole model mirrored in y (a right insole is the mirror of a left one) |

The domes use a cos² profile from the centre to the zone edge. This is a CAD smoothing shape, not a design parameter: the height and the zone come from the spec. The CAD designer can reshape it.

Specs in the earlier format (elliptical cut-outs with a soft fill) are still read. Their cut-outs become recesses in one body.

## Not modelled (the script prints a warning when the spec has them)

Heel cup walls, the attachment fabric. The outline is a staircase at the grid pitch, and hole walls are one cell wide.

## Checks

`tests/test_stl_export.py`: all three bodies are watertight (every edge shared by two triangles, once each way) and face outward (positive volume); the size matches the spec outline; the removed plugs remove exactly (number of hole cells × 6 mm) of material; plug layer + attachment + top cover add up to the whole body; a right-foot file is mirrored and still faces outward; file size matches the triangle count; a spec in the earlier format still builds. Run `python -m pytest tests -q` **from the project root**.

Still check by eye once: open the STLs in a viewer (MeshLab, Blender, PrusaSlicer) and confirm that the holes sit under the hotspots and that a right-foot file looks like a right insole.
