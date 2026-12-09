# Insole spec (hand-off to CAD and manufacturing)

The analysis produces one JSON file per analysed foot (`insole_spec_<L|R>.json`). Get it from the report page ("Download insole spec (JSON)"), from `GET /api/assessments/{id}/insole/{L|R}`, or from `backend/data/storage/assessments/<id>/`. Turn it into STL files with `python -m footcore.stl_export` (see `docs/STL.md`).

## The pipeline in one table

Every design number has a declared source. The spec repeats this list in `parameter_sources`, so the source travels with each design.

| Step | What | Source |
|---|---|---|
| 1. Base prototype | 3 mm EVA top cover (Shore A 35), 2 mm velcro/velvet attachment, 6 mm PORON plug layer (Shore A 50) of removable 10 × 10 mm plugs; 11 mm total | Lin et al. 2013 |
| | Arch type from the arch index | Cavanagh & Rodgers 1987 (or healthy-map percentiles) |
| | Arch fill 14 mm (12–16 mm) over the medial midfoot region | Jiang et al. 2021 (height); `regions.py` on the footprint (zone) |
| | Metatarsal support front edge 6.1 mm, apex 10.6 mm behind the metatarsal-head line | Hastings et al. 2007 |
| | Pad for MTH2–3, bar when MTH1 or MTH4–5 is involved | Zwaferink et al. 2020 (pad MTH2–4, bar MTH1 and/or MTH5) |
| | No posting | Bonanno et al. 2012: a 4 mm medial heel skive raised medial rearfoot pressure by 15 % |
| 2. Hotspot step | With a forefoot finding, remove the plugs of the forefoot region (hallux, MTH1, MTH2–3, MTH4–5) with the highest peak pressure | Lin et al. 2013 |
| 3. Refinement | Tang's update rule on the plugs around each site: above the foot's mean pressure → plug out, below → plug in; re-solve until the spread is within 5 % or nothing changes | Tang et al. 2019; FE model in `footcore/fea.py` |
| 4. Check | Pass = ≥ 25 % lower and < 400 kPa; optimum < 200 kPa | Liu et al. 2025 after Bus et al. |
| Not from a paper | Pad / bar size and height | CAD template values (labelled) |
| | Toe allowance 10 mm, outline margin 3 mm, medial border straight across the arch, shoe size by Paris point + 15 mm, heel cup 15 mm | footwear-fitting / manufacturing conventions (labelled) |
| Assumed (cannot be measured on a plate) | Tissue modulus 0.15–1.19 MPa (nominal 0.45); tissue thickness and bone-head radius ± 40 % | Liu et al. 2025 range; sampled, never fitted |

**No finding, no change.** When the analysis finds no hotspot, no overload cluster and no heel-overload pattern, the base prototype (all plugs in place) is the design.

## Coordinate system
- Units: **mm**. One spec describes one foot.
- **x** runs along the foot: 0 is the back of the heel and x increases towards the toes.
- **y** runs across the foot: 0 is the medial edge of the footprint (big-toe side) and y increases laterally.
- The footprint is measured barefoot on the pressure plate. The outline already includes a 3 mm margin and a 10 mm toe allowance. Its medial border runs straight across the arch (convex hull of the medial footprint edge), so the insole and the arch fill cover the arch even where the foot does not touch the plate; the arch-fill zone is limited to the outline.
- The plug grid is anchored at x = 0, y = 0 in 10 mm steps. A plug belongs to the insole when its centre is inside the outline.

## Fields

### Foot
| Field | Meaning |
|---|---|
| `foot.length_mm`, `width_mm`, `forefoot_width_mm`, `heel_width_mm` | Measured from the footprint |
| `foot.toe_line_x_mm` | x of the toe line at the medial and lateral edge (oblique line) |
| `foot.metatarsal_head_line_mm` | `[x, y]` of the highest cell of MTH1, MTH2–3 and MTH4–5; the line through them is the metatarsal-head line |

### Insole
| Field | Meaning |
|---|---|
| `insole.length_mm`, `width_mm`, `shoe_size_eu_estimate`, `outline_polygon_mm` | Size and closed outline `[x, y]` (medial edge heel→toe, then lateral edge toe→heel) |
| `insole.total_thickness_mm` | 11 (3 + 2 + 6) |
| `insole.layers[]` | `[top cover, plug layer]`, each with `layer`, `material`, `thickness_mm`, `shore_a`, `shore_a_range`, `young_modulus_mpa_approx` (Gent 1958) |
| `insole.attachment_layer` | The 2 mm velcro + velvet layer between them (a fabric, no Shore A) |
| `insole.plug_size_mm` | 10 |
| `insole.arch_support` | `type`, `arch_type`, `basis`, `apex_mm`, `zone_mm` {x: [from, to], y: [from, to]}, `length_mm`, `width_mm`, `added_height_mm` [12, 16], `cad_starting_value_mm` = `height_mm` = 14, `material`, `shore_a`, `height_source`, `zone_source` |
| `insole.metatarsal_support` | `type` (`metatarsal_pad_or_dome`, `transmetatarsal_bar` or `none`), `shape`, `center_mm`, `apex_mm`, `size_mm` [along, across], `height_mm`, `height_range_mm`, `material`, `shore_a`, `distal_edge_offset_proximal_to_metatarsal_head_mm` (6.1), `apex_offset_proximal_to_metatarsal_head_mm` (10.6), `regions_addressed`, `reason`, `basis`, `dimensions_source` |
| `insole.offloading_elements[]` | One per offloaded site, `type` = `plug_removal`: `id`, `region`, `label`, `regions_addressed`, `center_mm` (the site's peak), `size_mm` (bounding box of the removed plugs), `shape`, `plug_size_mm`, **`removed_plugs_mm`** (lower-left corner of each removed plug), `cutout_depth_mm` (= plug layer, 6), `padding_thickness_mm` 0, `padding_material` null, `padding_max_shore_a` 0 (empty), `fe_rings_removed`, `severity`, `source`, `reasons`, `method`, **`fe_check`** (below) |
| `insole.hardness_map_shore_a` | `grid` 16 × 8 (rows heel→toe, cols medial→lateral) of the **plug layer**: 50 where the plug is in place, 0 where removed (blocks partly removed show the average); `top_cover_shore_a` 35 everywhere |
| `insole.heel_cup_depth_mm` | 15 (convention) |
| `insole.heel_insert` | always `null` (no source) |
| `insole.posting` | always 0 / 0 (see Bonanno et al. 2012 above) |

`fe_check` per element: `p_before` (measured barefoot peak, kPa), `p_after` (model peak with the insole, nominal tissue), `reduction_pct`, `range_pct` (5th–95th percentile over the sampled tissue cases), `verdict` (`pass (optimum)`, `pass`, `fail`), `share_cases_meeting_target`, `share_cases_worse_than_barefoot`, `n_cases`, `iterations`, `stop` (`fixed point`, `spread within tolerance`, `cycle`), `changed` (did Tang change the Lin et al. start), `start` (the same numbers for the start design), `warning` (text when some tissue cases end above barefoot, else `null`; seen at hallux and lesser-toe sites, see `docs/FEA.md` section 7). `null` when the FE step is off (`FA_FEA=0`).

### Other
| Field | Meaning |
|---|---|
| `parameter_sources[]` | `parameter`, `value`, `kind` (`paper`, `measured`, `convention`, `CAD template (no published source found)`, `tissue assumption (sampled)`), `source` |
| `targets` | In-shoe peak < 200 kPa optimum, ≥ 25 % reduction, < 400 kPa acceptable; verify by re-recording on the plate with the insole, or with in-shoe pressure |
| `footwear_advice[]` | e.g. a wide toe box when the hallux valgus estimate is ≥ 31° |
| `rationale[]` | Plain-language reason for every design choice, with its source |
| `references[]`, `disclaimer` | Sources; prototype notice |

## Rules in detail

- **Which findings start a site.** Pressure hotspots and healthy-map overload clusters (by region) from the analysis, plus the heel-overload pattern (the more loaded heel region). These come from the analysis stage; the insole stage only reacts to them.
- **Lin et al. 2013 step.** If any finding is in the forefoot (hallux, MTH1, MTH2–3, MTH4–5), the forefoot region with the highest peak pressure is the region of interest and all its plugs are removed (plugs whose centre lies in the region on the footprint). In their 26 feet this lowered the region's mean peak pressure by 32.3 %, other regions did not change significantly, and an arch support lowered it by a further 9.5 %.
- **Tang et al. 2019 step.** Each site (the region of interest first, then the other findings by peak pressure) is refined with the update rule in `fea.tang_refine` (see `docs/FEA.md`). A finding whose peak already lies over a removed plug is offloaded by that element and gets no element of its own. A plug is never listed twice.
- **Metatarsal support** is added for a forefoot hotspot, an overloaded cluster at a metatarsal head, or a forefoot transfer pattern. Zwaferink et al. 2020 give the pad for MTH2–4 and the bar for MTH1 and/or MTH5; the analysis groups heads as MTH1, MTH2–3, MTH4–5, so MTH4–5 is read as "includes MTH5" → bar.
- **FE off** (`FA_FEA=0`): only the Lin et al. step runs; findings outside the forefoot get no element (no rule from Lin et al.), and the rationale says so.

All constants live at the top of `footcore/insole.py` and `footcore/fea.py`, each tagged `[paper]`, `[tissue]`, `[model]`, `[convention]` or "CAD template".
