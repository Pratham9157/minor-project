# FE check and Tang-rule refinement of the plug design (`footcore/fea.py`, `footcore/evaluate.py`)

Plain-language guide. Section 1 has the idea, section 6 lists every constant and its source, and section 8 should be read before trusting a number.

---

## 1. The idea in one minute

The insole is the removable-plug insole of **Lin et al. 2013**: 3 mm EVA top cover (Shore A 35), 2 mm velcro/velvet attachment, and 6 mm of PORON (Shore A 50) cut into 10 × 10 mm plugs. In their study, removing the plugs under the forefoot region with the highest pressure lowered that region's peak pressure by 32.3 %.

`insole.py` applies their rule first. `fea.py` then asks two questions for every offloaded site:

1. **Which plugs should come out?** It uses the update rule of **Tang et al. 2019**: an insole cell under more than the average pressure is made softer, and a cell under less is made stiffer, then the model is solved again. In this insole a cell can only be in one of two states, plug in or plug out, so "softer" means remove the plug and "stiffer" means put it back.
2. **Does the result meet the target?** The target is the **Liu et al. 2025 / Bus et al.** criteria: at least 25 % lower and below 400 kPa ("pass"), and below 200 kPa for "pass (optimum)".

A pressure plate cannot measure tissue stiffness, tissue thickness or bone-head radius for a patient. These are **sampled** over literature ranges and never fitted. The design is chosen on the nominal tissue case. The spread over the sampled cases is reported next to it.

```
recording -> analysis (hotspots, clusters, heel pattern)          [other team members' stages, unchanged]
          -> insole.suggest
               1. base prototype: Lin et al. 2013 layers, arch fill (Jiang 2021), metatarsal support (Hastings 2007,
                  Zwaferink 2020)                                   -> used as it is when there is no finding
               2. Lin et al. 2013: plugs out under the forefoot region with the highest peak
               3. per site: Tang et al. 2019 rule with the FE model (fea.refine)
               4. verdict per site on the Liu / Bus criteria, spread over tissue cases
          -> spec JSON (parameter_sources lists every number's source) -> stl_export
```

## 2. What goes in and what comes out

**In, per site (nothing new is asked of the analysis):**
- `p_kpa`: the measured barefoot peak at the site (the highest cell of the region);
- `mean_kpa`: the measured mean barefoot peak pressure over the whole footprint (Tang's "whole-insole average", see section 4);
- `removed_rings`: the start design (the Lin et al. region converted to rings, or no plug removed for other findings);
- *optional, per patient:* `E_tissue_mpa`, `t_tissue_mm`, `r_bone_mm` if measured (e.g. by ultrasound). Each one replaces the sampling of that unknown.

**Out:** the final removed rings, which `insole.py` turns back into the list of removed plugs (`removed_plugs_mm`), and `fe_check` in each element: measured peak, model peak, reduction, 5th–95th percentile range, verdict, share of tissue cases meeting the target, share made worse than barefoot, Tang iterations and stop reason, and the same numbers for the start design.

## 3. The model

One small model **per site**: axisymmetric (a "slice" rotated around the hotspot axis), linear elastic, all layers bonded, 1 mm square elements, solved with a sparse direct solver (a few ms per solve).

```
        bone head (parabolic profile, pushes down)
   ----------------------------------------------
        plantar soft tissue                       E_tissue (sampled)
   ----------------------------------------------   <- interface: pressure is read here
        top cover 3 mm EVA  + attachment 2 mm     Shore A 35 -> Gent
   ----------------------------------------------
        plug layer 6 mm PORON                     Shore A 50 -> Gent
        | ring 0 | ring 1 | ring 2 | ring 3 |     each 10 mm wide = one plug; removed = empty (E_VOID)
   ----------------------------------------------
        ground (fixed)
```

### How the load is set

The real load and the tissue stiffness are both unknown. So:

1. Solve the **barefoot** case (tissue on the ground, no insole) -> peak pressure per unit force `P0/F0`.
2. Solve the **insole** case -> `P1/F1`.
3. Scale so that the barefoot peak equals the measured one, for the same force:

```
P_new = P_measured * (P1 / F1) / (P0 / F0)
```

The model is linear, so the absolute bone displacement cancels and only the ratio matters. The output is a relative change, not an absolute in-shoe pressure. `P_new` is the maximum over the whole modelled interface (0–40 mm), so a pressure rise at the edge of a removed plug would count.

## 4. The Tang et al. 2019 rule here (`fea.tang_refine`)

Tang et al. compare each cell's stress with the average over the whole insole, lower the modulus of cells above it, raise the modulus of cells below it, solve again, and stop when the pressure spread is within 5 %.

Here:
- **Cells** are the four 10 mm plug rings around the site (axisymmetric equivalent of Lin et al.'s 1 × 1 cm plugs).
- **Cell stress** is the area-weighted mean interface pressure over the ring.
- **Whole-insole average** is the measured mean barefoot pressure over the footprint (`mean_kpa`). The modelled disc is only one hotspot's neighbourhood, so its own average would depend on the chosen model radius; the measured foot mean does not. The insole carries the same force, so the same mean.
- **Update**: ring above the mean -> plug out; ring below -> plug in. There are only two states, so no step size is needed (none is invented).
- **Stop**: spread within 5 % (Tang), or no ring changes (a fixed point). With two discrete states the loop can also **cycle** between designs. Tang's rule then gives no single answer, and the visited design with the lowest peak is kept, because that is the criterion the design is judged on (Liu / Bus). The stop reason is written into the spec.

`refine()` runs this per site, then scores the start design and the final design on the same 24 tissue cases.

### Verdict

`pass (optimum)` if the nominal peak is ≥ 25 % lower and < 200 kPa; `pass` if ≥ 25 % lower and < 400 kPa; otherwise `fail`. The share of tissue cases that meet the same criteria is reported as information. No extra probability threshold is applied, because no source gives one.

## 5. In-silico checks (`footcore/evaluate.py`)

`evaluate_foot(step, spec)` re-checks a finished design and changes nothing. It also works on a design made with `FA_FEA=0` (Lin et al. step only).

| Output | Meaning |
|---|---|
| verdict, `peak_nominal_kpa`, `reduction_nominal_pct` | Liu / Bus criteria, nominal tissue |
| `reduction_pct_p05_p50_p95`, `share_cases_meeting_target`, `share_cases_worse_than_barefoot` | over the sampled tissue cases |
| `redistribution.spread_gain_mm_*` | radius that carries half of the interface force, with insole minus barefoot (> 0 = load carried over a wider area) |
| `redistribution.peak_radius_mm_nominal`, `edge_gradient_ratio_nominal` | where the new peak sits; steepest pressure gradient with insole / barefoot |

The redistribution numbers are reported without pass/fail thresholds of their own (none is published). `summarise(...)` gives cohort numbers: pass / optimum / fail shares, median reduction, pass rate per region.

## 6. Every constant and its source (top of `footcore/fea.py`)

| Constant | Value | Tag | Source / reason |
|---|---|---|---|
| `PLUG_LAYER_MM`, `ATTACH_LAYER_MM`, `TOP_LAYER_MM`, `PLUG_SIZE_MM` | 6, 2, 3, 10 | paper | Lin et al. 2013 |
| Shore A 35 (top) / 50 (plugs) | | paper | Lin et al. 2013, converted with Gent 1958 (≈ 1.4 / 2.5 MPa) |
| `NU` | 0.45 | paper | Liu et al. 2025 Table 1; Poisson ratio had negligible influence there |
| `REDUCTION_MIN_PCT`, `PEAK_ACCEPTABLE_KPA`, `PEAK_OPTIMUM_KPA` | 25, 400, 200 | paper | Liu et al. 2025 after Bus et al. |
| `TANG_TOL` | 0.05 | paper | Tang et al. 2019 |
| `E_TISSUE_NOMINAL`, `E_TISSUE_RANGE` | 0.45; 0.15–1.19 MPa | tissue | Liu et al. 2025 Table 1, sampled on a log scale |
| `SITE_GEOMETRY`, `GEOM_SCALE_RANGE` | per region; ± 40 % | tissue | assumed; replace with measured values when available |
| `N_DRAWS` | 24 | model | sampled tissue cases per site (Latin hypercube, fixed seed) |
| `RADIUS_MM` | 40 | model | modelled radius (4 plug rings) |
| `E_VOID` | 0.001 MPa | model | numerical stand-in for an empty plug cell |
| `MAX_ITER` | 10 | model | safety cap; the loop ends in 1–4 iterations |
| attachment layer stiffness | modelled as the top-cover EVA | model | no published stiffness for the velcro/velvet layer |

To turn the FE step off, set `FA_FEA=0`. Only the Lin et al. step then runs.

## 7. What the model says (sweep: MTH1, MTH2–3, medial heel; peaks 300–800 kPa; foot mean 100–200 kPa)

- **Metatarsal-head and heel sites were never made worse than barefoot** in any of the sampled tissue cases (36 sites × 24 cases; also a test).
- **Hallux and lesser-toe sites:** the chosen design is never worse for the nominal tissue, but in 2 of 24 sampled cases the modelled peak ends slightly above barefoot. These are the cases with thin tissue (5–6 mm) under a large bone head (9 mm radius), where keeping every plug in place would have been better. The six real sessions showed the same at all four hallux sites. The share is reported in `fe_check`, and `fe_check.warning` plus a line in the rationale ask for the insole to be checked on the plate before use (tests: `test_toe_sites_never_worse_nominally_but_some_tissue_cases_are`, `test_spec_warns_when_some_tissue_cases_are_worse`).
- **Typical final designs:** forefoot sites end with the plug under the head removed (ring 0), about −37 % nominal (−26 to −49 % over tissue cases). Heel sites often end with rings 0–1 removed (20 mm radius), about −57 %.
- **The percentage does not depend on the pressure** (linear model). What changes with the pressure is the verdict, because the 400 kPa cap applies: an 800 kPa forefoot hotspot gets −37 % (≈ 500 kPa) and fails. That is an honest limit of a 6 mm plug layer, not a code fault.
- **The foot mean decides whether plugs come out.** A 300 kPa forefoot peak on a foot with a 150 kPa mean is not far enough above average for Tang's rule to remove a plug, and the site fails the 25 % target (−21 %). The rationale reports this.
- **Cycles** occurred in about a fifth of the sweep (mostly at the heel). In every case the kept design passed.
- **The Lin et al. start is often changed:** with the MTH2–3 region converted to two rings, Tang's rule usually puts the outer ring back (only the plug under the heads stays out).

### Checks already done

| Check | Result |
|---|---|
| Mesh refinement with a removed plug (1 / 0.5 / 0.33 mm) | 314 / 302 / 297 kPa: converges from above, so the 1 mm mesh over-predicts the insole peak by about 6 % (conservative). Without a removed plug: < 1 % |
| Same force through barefoot and insole interface | within 2 % (test) |
| Same inputs twice | same result (fixed seed; test) |
| Tang rule at a fixed point | every ring obeys the rule (test) |
| Nothing above the foot mean | no plug removed (test) |
| Measured tissue values given | that unknown is fixed, not sampled (test) |
| FE step raises an error | Lin et al. design kept (test) |
| Runtime | about 0.05 s per site (Tang loop + 2 × 24 tissue cases) |

## 8. What you can and cannot trust

**Use it for:** deciding which plugs to remove under the stated assumptions, comparing designs, and showing how robust a design is to the unknown tissue properties.

**Do not use it for:** an absolute in-shoe pressure in kPa, clinical validation, or comfort.

Reasons:
- linear elastic foam and tissue (both are really nonlinear and time-dependent);
- static peak load, not a gait cycle; barefoot on a rigid plate is not in-shoe loading;
- one axisymmetric model per site, not the real foot shape; neighbouring hotspots are modelled separately;
- tissue modulus, thickness and bone radius are sampled, not measured;
- Shore A -> modulus by Gent's relation is approximate for foams;
- the attachment layer has no published stiffness and is modelled as EVA.

**Verify by measurement:** put the made insole on the same pressure plate and record again (insole-to-ground pressure, smoother than foot-to-insole pressure but shows the peak drop and the shift in regional load), or use in-shoe sensors.

## 9. Sources used here

Lin et al. 2013 (layer stack, plug size, plug-removal rule, 32.3 % / 9.5 % results) · Tang et al. 2019 (update rule, 5 % tolerance) · Liu et al. 2025 (tissue modulus range, Poisson ratio, pass criteria after Bus et al.) · Gent 1958 (Shore A -> modulus). Full citations in `docs/REFERENCES.md`.
