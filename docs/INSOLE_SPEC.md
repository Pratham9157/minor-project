# Insole spec (hand-off to part 3: CAD and manufacturing)

The analysis produces one JSON file per analysed foot (`insole_spec_<L|R>.json`). Get it from the report page ("Download insole spec"), from `GET /api/assessments/{id}/insole/{L|R}`, or from `backend/data/storage/assessments/<id>/`.

## Coordinate system
- Units: **mm**. One spec describes one foot.
- **x** runs along the foot: 0 is the back of the heel and x increases towards the toes.
- **y** runs across the foot: 0 is the medial edge of the footprint (big-toe side) and y increases laterally.
- The footprint is measured barefoot on the pressure plate. The outline already includes a 3 mm margin and a 10 mm toe allowance.

## Fields
| Field | Meaning |
|---|---|
| `foot.length_mm`, `width_mm`, `forefoot_width_mm`, `heel_width_mm` | Measured from the footprint |
| `foot.metatarsal_line_x_mm` | x of the metatarsal-head / toe boundary at the medial and lateral edge (oblique line) |
| `insole.length_mm` | Foot length + 10 mm |
| `insole.shoe_size_eu_estimate` | Paris-point estimate. Confirm by fitting |
| `insole.outline_polygon_mm` | Closed polygon `[x, y]`: medial edge heel→toe, then lateral edge toe→heel |
| `insole.layers` | Suggested top cover / base materials, thickness and Shore A |
| `insole.arch_support` | `type` (high/normal/flat), `apex_mm` [x, y], `height_mm`, `length_mm` |
| `insole.heel_cup_depth_mm` | 15 mm by default, 18 mm if there is a heel hotspot |
| `insole.posting` | Medial rearfoot wedge / lateral wedge in degrees |
| `insole.offloading_elements[]` | `type` (`metatarsal_pad`, `soft_insert`, `cutout_with_soft_fill`, `toe_box_note`), `center_mm` [x, y], `size_mm` [along, across], `height_mm` or `depth_mm`, `shore_a`, and `reasons` |
| `insole.hardness_map_shore_a` | 16 × 8 grid (rows heel→toe, cols medial→lateral) of suggested Shore A per zone; `cell_mm` gives the zone size |
| `targets` | In-shoe peak < 200 kPa and ≥ 30 % reduction at hotspots, to be verified with in-shoe measurement |
| `rationale[]` | Plain-language reason for each design choice |

## Design rules used (see DECISIONS D-011)
- **Metatarsal pad:** centred between MTH 2–3, with its distal edge about 8 mm proximal to the measured metatarsal-head pressure peak. It is about 13 % of foot length long, 30 % of foot width wide and 6 mm high.
- **Hotspot relief:**
  - A moderate hotspot gets a 3 mm soft insert (Shore A 15).
  - A high hotspot gets a 5 mm cut-out with soft fill.
  - Both are centred on the regional peak.
- **Arch fill height by arch type:** high 18 mm, normal 12 mm, flat 8 mm. The type comes from healthy-population percentiles of the arch index when a normative reference is installed; otherwise the Cavanagh & Rodgers cut-offs are used.
- **Posting:** a medial or lateral load bias beyond the healthy 16th–84th percentile gives a 4° wedge.

All of these numbers are starting values chosen to be easy to change. They live at the top of `footcore/insole.py`.
