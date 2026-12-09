"""Finite element check and Tang-rule refinement of the plug-removal design (numpy/scipy only).

Used by footcore/insole.py. Every constant below is tagged with where it comes from:
  [paper]      a value taken from the cited study
  [tissue]     a tissue property a pressure plate cannot measure: sampled over a literature range, never fitted
  [model]      a modelling or numerical choice (mesh, domain size, void stiffness), checked for convergence
See docs/FEA.md for the full method and docs/REFERENCES.md for the citations.

Model (one per hotspot site, axisymmetric, linear elastic, bonded layers, 1 mm elements)
    ground (fixed) | plug layer 6 mm PORON | attachment 2 mm + top cover 3 mm EVA | plantar soft tissue | bone head
  * layer stack of Lin et al. 2013 (J Foot Ankle Res 6:29);
  * the plug layer is divided into 10 mm radial rings, the axisymmetric equivalent of Lin et al.'s 1 x 1 cm plugs;
    a removed plug is a void (E_VOID);
  * the bone head presses the tissue with a parabolic profile; the load is calibrated so that the BAREFOOT interface
    pressure equals the pressure measured on the plate, then the same FORCE is carried through the insole:
        P_new = P_measured * (P1 / F1) / (P0 / F0)      (1 = with insole, 0 = barefoot, per unit bone displacement)

Refinement (Tang et al. 2019, J Mech Behav Biomed Mater, doi 10.1016/j.jmbbm.2019.03.003)
  Tang's rule: compare the stress of each insole cell with the average over the insole; above average -> softer,
  below average -> stiffer; re-solve; stop when the pressure spread is within 5 %. The insole average is the
  measured mean barefoot pressure over the footprint (the modelled disc is only one hotspot's neighbourhood).
  Here the cells are the plug rings and the only two states are the two that Lin et al.'s insole has: plug present
  (PORON) or plug removed (void). So "softer" = remove the plug, "stiffer" = put it back. Because the states are
  discrete, the loop also stops when no ring changes (a fixed point). No step size is invented. If it cycles, the
  visited design with the lowest peak is kept (Liu / Bus criterion).

Verdict (Liu et al. 2025 after Bus et al.): pass = at least 25 % lower peak AND below 400 kPa in the nominal tissue
case; "optimum" if also below 200 kPa. The share of sampled tissue cases that meet the same target is reported as
information, without an extra probability threshold.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

# ----------------------------------------------------------------------------- constants (tagged by source)
E_TISSUE_NOMINAL = 0.45                 # [tissue] MPa, Liu et al. 2025 Table 1 (Cheung & Zhang 2005)
E_TISSUE_RANGE = (0.15, 1.19)           # [tissue] MPa, range of plantar tissue moduli in Liu et al. 2025 Table 1
NU = 0.45                               # [paper] Poisson ratio, Liu et al. 2025 Table 1; Liu found it of negligible influence
# region prefix -> (soft tissue thickness mm, bone head radius mm)
SITE_GEOMETRY = {"heel": (15, 20), "mth": (10, 10), "hallux": (8, 8), "toes": (8, 8), "midfoot": (10, 15)}  # [tissue]
GEOM_SCALE_RANGE = (0.6, 1.4)           # [tissue] thickness and bone radius sampled over +-40 % of SITE_GEOMETRY
N_DRAWS = 24                            # [model] tissue cases per site (env FA_FEA_DRAWS overrides)

PLUG_LAYER_MM = 6                       # [paper] Lin et al. 2013: 6 mm PORON layer of removable plugs
ATTACH_LAYER_MM = 2                     # [paper] Lin et al. 2013: 2 mm velcro/velvet attachment layer
TOP_LAYER_MM = 3                        # [paper] Lin et al. 2013: 3 mm EVA top layer
PLUG_SIZE_MM = 10                       # [paper] Lin et al. 2013: 1 x 1 cm plugs -> 10 mm rings here
# [model] the attachment layer has no published stiffness: it is modelled with the top-layer EVA (see FEA.md)
INSOLE_ROWS = PLUG_LAYER_MM + ATTACH_LAYER_MM + TOP_LAYER_MM
RADIUS_MM = 40                          # [model] modelled radius around the hotspot axis
# [model] 1 mm elements: with a removed plug the peak converges from above (314 / 302 / 297 kPa at 1 / 0.5 / 0.33 mm),
# so the 1 mm mesh over-predicts the insole peak by ~6 % (conservative); without a removed plug it is converged (< 1 %)
N_RINGS = RADIUS_MM // PLUG_SIZE_MM
E_VOID = 1e-3                           # [model] MPa, numerical stand-in for a removed plug (empty cell)

REDUCTION_MIN_PCT = 25.0                # [paper] Liu et al. 2025 "fit" class (after Bus et al.)
PEAK_ACCEPTABLE_KPA = 400.0             # [paper] Liu et al. 2025 "useful" class
PEAK_OPTIMUM_KPA = 200.0                # [paper] Liu et al. 2025 "optimum" class
TANG_TOL = 0.05                         # [paper] Tang et al. 2019: stop when the pressure spread is within 5 %
MAX_ITER = 10                           # [model] safety cap; the discrete loop reaches a fixed point in 1-3 steps


# ----------------------------------------------------------------------------- Q4 axisymmetric element
def _element_k0(r1: float, dr: float, dz: float, nu: float) -> np.ndarray:
    """Unit-modulus stiffness of one rectangular axisymmetric Q4 element (selective reduced integration:
    deviatoric part 2x2, volumetric part 1 point, to avoid locking at nu = 0.45)."""
    lam = nu / ((1 + nu) * (1 - 2 * nu)); mu = 0.5 / (1 + nu)
    D = np.array([[lam + 2 * mu, lam, lam, 0], [lam, lam + 2 * mu, lam, 0], [lam, lam, lam + 2 * mu, 0],
                  [0, 0, 0, mu]])
    m = np.array([1, 1, 1, 0.0]); Dvol = (lam + 2 * mu / 3) * np.outer(m, m); Ddev = D - Dvol
    xi_i = np.array([-1, 1, 1, -1.0]); eta_i = np.array([-1, -1, 1, 1.0]); r_i = r1 + dr * (xi_i + 1) / 2
    g = 1 / np.sqrt(3)
    K = np.zeros((8, 8))
    for xi, eta, w, Dm in [(a * g, b * g, 1.0, Ddev) for a in (-1, 1) for b in (-1, 1)] + [(0.0, 0.0, 4.0, Dvol)]:
        B, r = _b_matrix(xi, eta, r_i, dr, dz)
        K += B.T @ Dm @ B * (w * r * dr * dz / 4)
    return K


def _b_matrix(xi, eta, r_i, dr, dz):
    N = 0.25 * (1 + xi * np.array([-1, 1, 1, -1.0])) * (1 + eta * np.array([-1, -1, 1, 1.0]))
    dNdr = 0.25 * np.array([-1, 1, 1, -1.0]) * (1 + eta * np.array([-1, -1, 1, 1.0])) * 2 / dr
    dNdz = 0.25 * np.array([-1, -1, 1, 1.0]) * (1 + xi * np.array([-1, 1, 1, -1.0])) * 2 / dz
    r = float(N @ r_i)
    B = np.zeros((4, 8))
    B[0, 0::2] = dNdr; B[1, 1::2] = dNdz; B[2, 0::2] = N / r; B[3, 0::2] = dNdz; B[3, 1::2] = dNdr
    return B, r


@lru_cache(maxsize=None)
def _column_matrices(n_cols: int):
    """K0 (unit modulus), stress operator at the element centre, per column (identical for every row, dz = dr = 1)."""
    K0 = np.zeros((n_cols, 8, 8)); S0 = np.zeros((n_cols, 4, 8))
    lam = NU / ((1 + NU) * (1 - 2 * NU)); mu = 0.5 / (1 + NU)
    D = np.array([[lam + 2 * mu, lam, lam, 0], [lam, lam + 2 * mu, lam, 0], [lam, lam, lam + 2 * mu, 0], [0, 0, 0, mu]])
    for c in range(n_cols):
        K0[c] = _element_k0(float(c), 1.0, 1.0, NU)
        r_i = c + np.array([0, 1, 1, 0.0])
        S0[c] = D @ _b_matrix(0.0, 0.0, r_i, 1.0, 1.0)[0]
    return K0, S0


@lru_cache(maxsize=None)
def _mesh(n_rows: int, n_cols: int):
    node = lambda i, j: i * (n_cols + 1) + j            # row i (0 = bottom), column j (0 = axis)
    conn = np.array([[node(i, j), node(i, j + 1), node(i + 1, j + 1), node(i + 1, j)]
                     for i in range(n_rows) for j in range(n_cols)])
    dofs = np.stack([2 * conn, 2 * conn + 1], axis=2).reshape(len(conn), 8)
    I = np.repeat(dofs[:, :, None], 8, 2).ravel(); J = np.repeat(dofs[:, None, :], 8, 1).ravel()
    return conn, dofs, I, J


def _solve(E: np.ndarray, r_bone: int, n_ins: int, profile: bool = False):
    """E: (rows, cols) element moduli, row 0 at the ground. Unit peak bone displacement (1 mm), parabolic head.
    Returns (peak interface pressure, force) per unit displacement; interface = bottom row of the tissue.
    With profile=True the first value is the whole interface pressure profile instead (one value per 1 mm column,
    from the axis outwards, element centres at r = 0.5, 1.5, ... mm)."""
    n_rows, n_cols = E.shape
    K0, S0 = _column_matrices(n_cols)
    conn, dofs, I, J = _mesh(n_rows, n_cols)
    n_nodes = (n_rows + 1) * (n_cols + 1)
    data = (E.reshape(-1, 1, 1) * np.tile(K0, (n_rows, 1, 1))).ravel()
    K = coo_matrix((data, (I, J)), shape=(2 * n_nodes, 2 * n_nodes)).tocsr()
    top = n_rows * (n_cols + 1) + np.arange(n_cols + 1)
    u = np.zeros(2 * n_nodes); fixed = np.zeros(2 * n_nodes, bool)
    fixed[2 * np.arange(0, n_nodes, n_cols + 1)] = True                      # axis: u_r = 0
    fixed[2 * np.arange(n_cols + 1) + 1] = True                              # ground: u_z = 0
    head = np.arange(n_cols + 1) <= r_bone
    pres = top[head]; fixed[2 * pres + 1] = True
    u[2 * pres + 1] = -(1 - (np.arange(n_cols + 1)[head] / r_bone) ** 2)     # bone head moves down
    free = ~fixed
    u[free] = spsolve(K[free][:, free].tocsc(), -(K[free][:, fixed] @ u[fixed]))
    force = -float((K @ u)[2 * pres + 1].sum())
    ue = u[dofs]                                                              # (elements, 8)
    sig = E.reshape(-1, 1) * np.einsum("eij,ej->ei", np.tile(S0, (n_rows, 1, 1)), ue)
    sz = -sig[:, 1].reshape(n_rows, n_cols)[n_ins]                            # normal pressure, bottom tissue row
    return (sz if profile else float(sz.max())), force




# ----------------------------------------------------------------------------- one site
def _geometry(region: str) -> tuple[int, int]:
    for k, v in SITE_GEOMETRY.items():
        if region.startswith(k):
            return v
    return SITE_GEOMETRY["mth"]


def _geom(region: str, t_tissue=None, r_bone=None) -> tuple[int, int]:
    """(tissue thickness, bone-head radius) in whole mm: the assumed values for the region unless given."""
    t, rb = _geometry(region)
    if t_tissue is not None:
        t = int(round(t_tissue))
    if r_bone is not None:
        rb = int(round(r_bone))
    return max(t, 3), int(min(max(rb, 3), RADIUS_MM - 5))


def _ring_of_column() -> np.ndarray:
    return (np.arange(RADIUS_MM) // PLUG_SIZE_MM).astype(int)


def _stack(top_E: float, plug_E: float, removed: tuple, t_tissue: int, E_tissue: float) -> np.ndarray:
    """Element moduli, row 0 at the ground: plug layer (rings removed -> void), attachment + top layer, tissue."""
    gone = np.array(removed, bool)[_ring_of_column()]
    plug_row = np.where(gone, E_VOID, plug_E)
    rows = [plug_row for _ in range(PLUG_LAYER_MM)]
    rows += [np.full(RADIUS_MM, top_E) for _ in range(ATTACH_LAYER_MM + TOP_LAYER_MM)]
    rows += [np.full(RADIUS_MM, E_tissue) for _ in range(t_tissue)]
    return np.array(rows)


@lru_cache(maxsize=None)
def _barefoot(t: int, rb: int, E_tissue: float):
    sz0, f0 = _solve(np.full((t, RADIUS_MM), E_tissue), rb, 0, profile=True)
    return sz0, f0


@lru_cache(maxsize=None)
def _insole(top_E: float, plug_E: float, removed: tuple, t: int, rb: int, E_tissue: float):
    return _solve(_stack(top_E, plug_E, removed, t, E_tissue), rb, INSOLE_ROWS, profile=True)


def interface_profile(p_meas_kpa: float, region: str, removed: tuple, top_E: float, plug_E: float,
                      E_tissue: float = E_TISSUE_NOMINAL, t_tissue: float | None = None,
                      r_bone: float | None = None):
    """Interface pressure along the radius for the SAME force, barefoot and with the insole.
    Returns (r_mm, barefoot_kpa, insole_kpa), RADIUS_MM values each (r = 0.5, 1.5, ... mm from the hotspot axis).
    The barefoot peak equals p_meas_kpa."""
    t, rb = _geom(region, t_tissue, r_bone)
    sz0, f0 = _barefoot(t, rb, float(E_tissue))
    sz1, f1 = _insole(float(top_E), float(plug_E), tuple(bool(x) for x in removed), t, rb, float(E_tissue))
    p0 = float(sz0.max())
    return np.arange(RADIUS_MM) + 0.5, sz0 * (p_meas_kpa / p0), sz1 * (p_meas_kpa * f0 / (p0 * f1))


def peak_after(p_meas_kpa: float, region: str, removed: tuple, top_E: float, plug_E: float,
               E_tissue: float = E_TISSUE_NOMINAL, t_tissue: float | None = None, r_bone: float | None = None) -> float:
    """Peak interface pressure (kPa, anywhere in the modelled radius, so a spike at a plug edge counts) with the
    insole, for the same load that gave `p_meas_kpa` barefoot."""
    return float(interface_profile(p_meas_kpa, region, removed, top_E, plug_E, E_tissue, t_tissue, r_bone)[2].max())


def ring_stress(r: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Area-weighted mean interface pressure per plug ring, plus the area-weighted mean and standard deviation over
    the whole modelled area (reported only; the Tang comparison uses the measured foot mean, see tang_refine)."""
    w = 2 * np.pi * r
    ring = _ring_of_column()
    per = np.array([(p * w)[ring == k].sum() / w[ring == k].sum() for k in range(N_RINGS)])
    mean = float((p * w).sum() / w.sum())
    sd = float(np.sqrt(((p - mean) ** 2 * w).sum() / w.sum()))
    return per, mean, sd


def ring_spread(per: np.ndarray, ref: float) -> float:
    """Area-weighted RMS deviation of the loaded ring pressures from the reference mean, as a share of it."""
    area = np.array([(2 * k + 1) for k in range(N_RINGS)], float)          # ring areas are proportional to 2k+1
    loaded = per > 0
    if not loaded.any() or ref <= 0:
        return 0.0
    return float(np.sqrt((area[loaded] * (per[loaded] - ref) ** 2).sum() / area[loaded].sum()) / ref)


def _allowed(p_meas: float) -> float:
    return min((1 - REDUCTION_MIN_PCT / 100) * p_meas, PEAK_ACCEPTABLE_KPA)


def verdict_of(p_after: float, p_meas: float) -> str:
    """Liu et al. 2025 / Bus et al. criteria on the nominal case."""
    if p_after > _allowed(p_meas):
        return "fail"
    return "pass (optimum)" if p_after <= PEAK_OPTIMUM_KPA else "pass"


# ----------------------------------------------------------------------------- uncertainty samples (tissue only)
def nominal_case(site: dict) -> tuple[float, int, int]:
    """(tissue modulus, tissue thickness, bone radius) of the nominal case: measured values where the site has them."""
    t, rb = _geom(site["region"], site.get("t_tissue_mm"), site.get("r_bone_mm"))
    return float(site.get("E_tissue_mpa") or E_TISSUE_NOMINAL), t, rb


def sample_cases(site: dict, n: int, seed: int = 0) -> list[tuple[float, int, int]]:
    """n (E_tissue, thickness, bone radius) cases: Latin hypercube over the modulus range (log scale) and +-40 % of
    the assumed thickness / radius. A dimension with a measured value in the site is fixed, not sampled
    (site keys: E_tissue_mpa, t_tissue_mm, r_bone_mm). Fixed seed -> same cases every run."""
    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((3, n)), axis=1) + rng.random((3, n))) / n
    lo, hi = E_TISSUE_RANGE
    E = lo * (hi / lo) ** u[0]
    tn, rn = _geometry(site["region"])
    a, b = GEOM_SCALE_RANGE
    t = tn * (a + (b - a) * u[1]); rb = rn * (a + (b - a) * u[2])
    if site.get("E_tissue_mpa"):
        E = np.full(n, float(site["E_tissue_mpa"]))
    if site.get("t_tissue_mm"):
        t = np.full(n, float(site["t_tissue_mm"]))
    if site.get("r_bone_mm"):
        rb = np.full(n, float(site["r_bone_mm"]))
    return [(float(E[i]), *_geom(site["region"], t[i], rb[i])) for i in range(n)]


def score_design(site: dict, top_E: float, plug_E: float, removed: tuple, cases=None, n: int | None = None) -> dict:
    """Nominal-case result plus the spread over the sampled tissue cases."""
    cases = cases if cases is not None else sample_cases(site, n or N_DRAWS)
    p, region = site["p_kpa"], site["region"]
    En, tn, rn = nominal_case(site)
    p_nom = peak_after(p, region, removed, top_E, plug_E, En, tn, rn)
    peaks = np.array([peak_after(p, region, removed, top_E, plug_E, E, t, rb) for E, t, rb in cases])
    red = 100 * (1 - peaks / p)
    return {"p_nom": p_nom, "reduction_nom_pct": 100 * (1 - p_nom / p), "verdict": verdict_of(p_nom, p),
            "share_cases_meeting_target": float(np.mean(peaks <= _allowed(p))),
            "share_cases_worse_than_barefoot": float(np.mean(peaks > p)),
            "reduction_pct_p05": float(np.percentile(red, 5)), "reduction_pct_p50": float(np.percentile(red, 50)),
            "reduction_pct_p95": float(np.percentile(red, 95)), "n_cases": len(peaks), "peaks": peaks}


# ----------------------------------------------------------------------------- Tang refinement
def tang_refine(site: dict, top_E: float, plug_E: float) -> dict:
    """Tang et al. 2019 update rule on the plug rings, nominal tissue case, starting from site["removed_rings"].
    Tang compare each insole cell with the average over the whole insole. The modelled disc is only the
    neighbourhood of one hotspot, so its own average would depend on the chosen model radius. The whole-insole
    average is therefore taken from the measurement: site["mean_kpa"], the mean barefoot peak pressure over the
    footprint (same force carried by the insole, so the same mean). Each iteration: ring above that mean -> plug
    removed; ring below -> plug present; re-solve. Stops when the ring spread is within TANG_TOL, or no ring changes
    (fixed point). If the states cycle (possible with two discrete states) Tang's rule gives no answer; the visited
    design with the lowest peak is then kept (the Liu / Bus criterion the design is judged on), and this is reported.
    The ring spread is reported but not used to choose: rings far from the hotspot carry little load in a one-hotspot
    model, so a spread over rings is not a meaningful score."""
    En, tn, rn = nominal_case(site)
    state = tuple(bool(x) for x in site.get("removed_rings", (False,) * N_RINGS))
    history, stop = [], "max_iter"
    for _ in range(MAX_ITER):
        r, _, ins = interface_profile(site["p_kpa"], site["region"], state, top_E, plug_E, En, tn, rn)
        per, area_mean, _ = ring_stress(r, ins)
        ref = float(site.get("mean_kpa") or area_mean)
        spread = ring_spread(per, ref)
        history.append({"removed_rings": list(state), "peak_kpa": round(float(ins.max()), 1),
                        "ring_kpa": [round(float(x), 1) for x in per], "reference_mean_kpa": round(ref, 1),
                        "ring_spread": round(spread, 3)})
        if spread <= TANG_TOL:
            stop = "spread within tolerance"
            break
        new = tuple(bool(x) for x in per > ref)
        if new == state:
            stop = "fixed point"
            break
        if any(h["removed_rings"] == list(new) for h in history):
            stop = "cycle"
            break
        state = new
    if stop in ("cycle", "max_iter"):
        state = tuple(min(history, key=lambda h: h["peak_kpa"])["removed_rings"])
    return {"removed_rings": list(state), "iterations": len(history), "stop": stop, "history": history}


def refine(sites: list[dict], top_shore: float, plug_shore: float, shore_to_E, n_draws: int | None = None) -> dict:
    """sites: [{id, region, p_kpa, mean_kpa, removed_rings (start)}] plus optional measured {E_tissue_mpa, t_tissue_mm,
    r_bone_mm}. Runs the Tang loop per site, then scores the start and the final design on the same tissue cases.
    Returns {id: {removed_rings, start_rings, changed, iterations, stop, p_before, p_after, reduction_pct,
    range_pct, verdict, share_cases_meeting_target, share_cases_worse_than_barefoot, n_cases, start: {...}}}."""
    n = n_draws or int(os.environ.get("FA_FEA_DRAWS", N_DRAWS))
    tE, pE = shore_to_E(top_shore), shore_to_E(plug_shore)
    out = {}
    for s in sites:
        start = tuple(bool(x) for x in s.get("removed_rings", (False,) * N_RINGS))
        tg = tang_refine(s, tE, pE)
        cases = sample_cases(s, n)
        sc = score_design(s, tE, pE, tuple(tg["removed_rings"]), cases)
        sc0 = score_design(s, tE, pE, start, cases)
        out[s["id"]] = {"removed_rings": tg["removed_rings"], "start_rings": list(start),
                        "changed": tuple(tg["removed_rings"]) != start, "iterations": tg["iterations"],
                        "stop": tg["stop"], "history": tg["history"],
                        "p_before": s["p_kpa"], "p_after": sc["p_nom"], "reduction_pct": round(sc["reduction_nom_pct"]),
                        "range_pct": [round(sc["reduction_pct_p05"]), round(sc["reduction_pct_p95"])],
                        "verdict": sc["verdict"], "share_cases_meeting_target": sc["share_cases_meeting_target"],
                        "share_cases_worse_than_barefoot": sc["share_cases_worse_than_barefoot"],
                        "n_cases": sc["n_cases"],
                        "start": {"p_after": sc0["p_nom"], "reduction_pct": round(sc0["reduction_nom_pct"]),
                                  "verdict": sc0["verdict"]}}
    return out


def profile_metrics(r: np.ndarray, bare: np.ndarray, ins: np.ndarray) -> dict:
    """Redistribution numbers from one pair of profiles (same force).
    r50_*_mm       radius inside which half of the interface force is carried (bigger = load spread wider)
    spread_gain_mm r50 with insole - r50 barefoot (> 0: load carried over a wider area)
    peak_r_mm      where the insole peak sits
    grad_ratio     steepest pressure gradient with insole / barefoot (<= 1: no sharper pressure edge than barefoot)"""
    def r50(p):
        c = np.cumsum(np.clip(p, 0, None) * 2 * np.pi * r)
        return float(np.interp(0.5 * c[-1], c, r))
    gb = float(np.abs(np.gradient(bare, r)).max()); gi = float(np.abs(np.gradient(ins, r)).max())
    return {"peak_kpa": float(ins.max()), "peak_r_mm": float(r[int(ins.argmax())]),
            "r50_bare_mm": r50(bare), "r50_ins_mm": r50(ins), "spread_gain_mm": r50(ins) - r50(bare),
            "grad_ratio": gi / gb if gb > 0 else 1.0}
