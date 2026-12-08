# Insole spec (hand-off to CAD and manufacturing)

The analysis produces one JSON file per analysed foot (`insole_spec_<L|R>.json`, `spec_version` **2.0**). Get it from the report page ("Download insole spec (JSON)"), from `GET /api/assessments/{id}/insole/{L|R}`, or from `backend/data/storage/assessments/<id>/`.

## Coordinate system
- Units: **mm**. One spec describes one foot.
- **x** runs along the foot: 0 is the back of the heel and x increases towards the toes.
- **y** runs across the foot: 0 is the medial edge of the footprint (big-toe side) and y increases laterally.
- The footprint is measured barefoot on the pressure plate. The outline already includes a 3 mm margin and a 10 mm toe allowance.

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
| `insole.length_mm`, `width_mm` | Foot length + 10 mm; footprint width + margin |
| `insole.shoe_size_eu_estimate` | Paris-point estimate, (foot length + 15 mm) / 6.667. Confirm by fitting |
| `insole.outline_polygon_mm` | Closed polygon `[x, y]`: medial edge heel→toe, then lateral edge toe→heel |
| `insole.type`, `total_thickness_mm` | Total-contact custom insole, 10 mm |
| `insole.layers[]` | Per layer: `layer`, `material`, `thickness_mm`, `shore_a`, `shore_a_range`, `young_modulus_mpa_approx` |
| `insole.arch_support` | `type`, `arch_type` (high / normal / flat), `basis`, `apex_mm` [x, y], `length_mm`, `added_height_mm` [min, max], `cad_starting_value_mm`, `height_mm`, `material`, `shore_a` |
| `insole.metatarsal_support` | `type` (`metatarsal_pad_or_dome`, `transmetatarsal_bar` or `none`), `shape`, `center_mm`, `apex_mm`, `size_mm` [along, across], `height_mm`, `height_range_mm`, `material`, `shore_a`, `shore_a_range`, `distal_edge_offset_proximal_to_metatarsal_head_mm`, `apex_offset_proximal_to_metatarsal_head_mm`, `regions_addressed`, `reason`, `basis` |
| `insole.heel_cup_depth_mm` | 15 mm, or 18 mm with heel overload |
| `insole.heel_insert` | `null`, or a soft heel insert (3 mm, Shore A 25) when the heel is overloaded and no offloading element covers it |
| `insole.posting` | `medial_rearfoot_wedge_deg` / `lateral_wedge_deg` |
| `insole.offloading_elements[]` | `id`, `type` (`soft_insert` or `cutout_with_soft_fill`), `region`, `label`, `regions_addressed`, `center_mm` [x, y], `size_mm` [along, across], `shape` (ellipse), `cutout_depth_mm`, `padding_thickness_mm`, `padding_material`, `padding_max_shore_a`, `severity`, `source` (pressure hotspot and/or healthy-map cluster), `reasons` |
| `insole.hardness_map_shore_a` | `grid` 16 × 8 (rows heel→toe, cols medial→lateral) of the Shore A the foot meets in each zone; `cell_mm` gives the zone size; `base_shore_a` |

### Other
| Field | Meaning |
|---|---|
| `footwear_advice[]` | e.g. a wide, deep toe box when the hallux valgus estimate is ≥ 31° |
| `targets` | In-shoe peak < 200 kPa (`inshoe_peak_kpa_max`), ≥ 25 % reduction at hotspots (`hotspot_reduction_pct_min`), < 400 kPa acceptable; to be verified with in-shoe measurement |
| `rationale[]` | Plain-language reason for each design choice |
| `references[]`, `disclaimer` | Sources of the rules; prototype notice |

## Design rules
- **Layers** (Liu et al. 2025): 3 mm closed-cell foam top cover, Shore A 20 (15–25), on a 7 mm EVA base, Shore A 40 (35–45); 10 mm in total. Shore A is converted to an approximate Young's modulus with Gent's relation (A40 ≈ 1.7 MPa, A20 ≈ 0.7 MPa) so that an equivalent foam can be substituted.
- **Arch support** (EVA, Shore A 50), by arch type from the healthy arch-index percentiles: high 14–20 mm (start 17), normal 10–14 mm (start 12), flat 6–10 mm (start 8). Apex at (0.42 × foot length, 0.12 × foot width), length 0.30 × foot length.
- **Metatarsal support** (Shore A 45), added for a forefoot hotspot, an overloaded healthy-map cluster at a metatarsal head, or a forefoot transfer pattern. One head: teardrop pad, 6 mm (4–8 mm). Two or more heads: transmetatarsal bar, 5 mm high, 20 mm long (Jackson et al. 2004). Front edge 6 mm and apex 10 mm proximal to the metatarsal-head line, so both readings of the Hastings et al. 2007 window (6.1–10.6 mm) are met and the pad never reaches the line.
- **Offloading elements**: an ellipse centred on the regional peak or the cluster, 0.10 × foot length long (heel 0.13), grown to cover the cluster plus a 5 mm rim, at most 0.25 × length by 0.6 × width. A hotspot and a cluster within 20 mm are merged into one element. Moderate: 3 mm soft insert, fill ≤ Shore A 20. High: 5 mm cut-out with soft PU fill, ≤ Shore A 15. A cut-out never goes deeper than the base minus 2 mm.
- **Posting**: a pronation pattern gives a 4° medial rearfoot wedge, a supination pattern a 4° lateral wedge.
- **Heel**: 15 mm cup; 18 mm and a soft insert with heel overload.

All of these numbers are starting values chosen to be easy to change. They live at the top of `footcore/insole.py`.
