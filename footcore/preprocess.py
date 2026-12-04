"""Raw pressure frames -> cleaned, oriented, canonical foot representation.

Canonical frame (see DECISIONS D-003):
    u in [0,1]  : heel (0) -> toe tip (1) along the foot's principal axis
    v in [0,1]  : medial (0) -> lateral (1)
    grid        : canon_len rows (u) x canon_wid cols (v); row 0 = heel. Plot with origin='lower'.
Every foot (left/right, any device, any placement angle) is mapped into this frame, so regions,
features and models are device- and side-independent. Physical size is kept separately in mm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .config import AcquisitionConfig, PipelineConfig


class PipelineError(ValueError):
    """Raised when a recording cannot be analysed (no stance found, empty file, ...)."""


@dataclass
class ProcessedStep:
    # canonical representations (kPa, kPa*s, s)
    video: np.ndarray            # (canon_t, L, W) time-normalised stance
    peak: np.ndarray             # (L, W) peak pressure
    pti: np.ndarray              # (L, W) pressure-time integral
    contact: np.ndarray          # (L, W) contact duration fraction of stance [0..1]
    onset: np.ndarray            # (L, W) first-contact time as fraction of stance (nan = no contact)
    mask: np.ndarray             # (L, W) bool foot mask
    # time series over raw stance frames
    force_N: np.ndarray          # (Ts,) vertical force estimate
    area_cm2: np.ndarray         # (Ts,)
    cop_uv: np.ndarray           # (Ts, 2) COP in canonical (u, v) coords
    # geometry / meta
    stance_frames: tuple         # (start, end_exclusive) in the raw recording
    stance_time_s: float
    foot_length_mm: float
    foot_width_mm: float         # max width
    forefoot_width_mm: float
    heel_width_mm: float
    angle_deg: float             # foot axis angle in the raw grid (0 = along +columns)
    side_label: str | None       # from file name / user
    side_geometry: str | None    # inferred from footprint chirality ('L'/'R'/None)
    medial_confidence: float     # 0..1 how confidently the medial side was identified
    qc: dict = field(default_factory=dict)
    acq: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- cleaning

def remove_line_artifacts(frames: np.ndarray, peak: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, list]:
    """Zero rows/cols that light up as thin, low-amplitude lines across most of the plate (crosstalk)."""
    removed = []
    pmax = float(peak.max()) or 1.0
    H, W = peak.shape
    for axis in (0, 1):
        n_other = W if axis == 0 else H
        for idx in range(peak.shape[axis]):
            line = peak[idx, :] if axis == 0 else peak[:, idx]
            on = line > 0
            if on.sum() >= 0.5 * n_other and np.median(line[on]) < 0.08 * pmax:
                # make sure the neighbours are not also broadly active (that would be real foot)
                nb = []
                for d in (-1, 1):
                    j = idx + d
                    if 0 <= j < peak.shape[axis]:
                        nl = peak[j, :] if axis == 0 else peak[:, j]
                        nb.append((nl > 0).mean())
                if not nb or max(nb) < 0.5:
                    if axis == 0:
                        frames[:, idx, :] = 0
                    else:
                        frames[:, :, idx] = 0
                    removed.append(("row" if axis == 0 else "col", int(idx)))
    return frames, removed


def denoise(frames: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, dict]:
    f = np.clip(np.nan_to_num(frames.astype(np.float32)), 0, None)
    qc: dict = {}
    if f.max() <= 0:
        raise PipelineError("Recording contains no pressure (all frames are zero).")
    # 1) temporal persistence: real contact (and crosstalk lines) last >= 2 consecutive frames;
    #    single-frame flicker is noise. Done first so random specks cannot mask line artifacts.
    act = f > 0
    if f.shape[0] >= 3:
        prev = np.zeros_like(act); prev[1:] = act[:-1]
        nxt = np.zeros_like(act); nxt[:-1] = act[1:]
        f[act & ~prev & ~nxt] = 0.0
    if f.max() <= 0:
        raise PipelineError("Recording contains no sustained pressure (only single-frame noise).")
    # 2) crosstalk rows/columns
    f, removed = remove_line_artifacts(f, f.max(0), cfg)
    qc["line_artifacts_removed"] = removed
    # 3) noise floor
    floor = max(cfg.noise_abs, cfg.noise_rel * float(f.max()))
    f[f < floor] = 0.0
    qc["noise_floor_kpa"] = round(floor, 3)
    # remove spatially isolated specks per frame cheaply: a cell needs >=1 active 8-neighbour
    act = f > 0
    nb = ndi.convolve(act.astype(np.uint8), np.ones((1, 3, 3), np.uint8), mode="constant") - act
    f[(act) & (nb == 0)] = 0.0
    return f, qc


# ----------------------------------------------------------------------------- stance / mask

def _segments(active: np.ndarray, min_len: int, max_gap: int = 2):
    """Contiguous True runs, bridging gaps <= max_gap."""
    idx = np.where(active)[0]
    if len(idx) == 0:
        return []
    segs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            segs.append((s, prev + 1))
            s = i
        prev = i
    segs.append((s, prev + 1))
    return [(a, b) for a, b in segs if b - a >= min_len]


def foot_mask_from_peak(peak: np.ndarray, cfg: PipelineConfig, acq: AcquisitionConfig | None = None) -> np.ndarray:
    m = peak > 0
    m = ndi.binary_closing(m, structure=np.ones((3, 3)), iterations=1) | m
    # Group pieces of the same footprint (toes / forefoot / heel are often disconnected, esp. high arches)
    # by merging components closer than cfg.merge_gap_mm (physical distance; a high-arched foot has
    # no midfoot contact, leaving a ~40-50 mm gap between heel and forefoot), then pick the footprint
    # with the largest contact AREA.
    acq = acq or AcquisitionConfig()
    if not m.any():
        return m
    dist = ndi.distance_transform_edt(~m, sampling=(acq.pitch_y_mm, acq.pitch_x_mm))
    keep = None
    for gap in (cfg.merge_gap_mm, cfg.merge_gap_mm * 0.6, cfg.merge_gap_mm * 0.3, 0.0):
        grouped = (dist <= gap / 2.0) if gap > 0 else m
        lab, n = ndi.label(grouped, structure=np.ones((3, 3)))
        if n == 0:
            continue
        areas = ndi.sum(m, lab, index=np.arange(1, n + 1))
        main = int(np.argmax(areas)) + 1
        keep = m & (lab == main)
        r, c = np.nonzero(keep)
        span = np.hypot(np.ptp(r) * acq.pitch_y_mm, np.ptp(c) * acq.pitch_x_mm)
        if span <= cfg.max_foot_span_mm:      # plausible single footprint
            break
    if keep is None:
        return m
    # drop tiny specks inside the group
    l2, n2 = ndi.label(keep, structure=np.ones((3, 3)))
    if n2 > 1:
        sz = ndi.sum(keep, l2, index=np.arange(1, n2 + 1))
        for k in range(1, n2 + 1):
            if sz[k - 1] < 2:
                keep[l2 == k] = False
    keep = ndi.binary_fill_holes(keep)
    return keep


def select_stance(f: np.ndarray, cfg: PipelineConfig, acq: AcquisitionConfig | None = None) -> tuple[int, int, np.ndarray]:
    """Pick the dominant footprint (spatial component) and its stance interval."""
    peak = f.max(0)
    mask = foot_mask_from_peak(peak, cfg, acq)
    if mask.sum() < cfg.min_component_cells:
        raise PipelineError("No foot contact large enough to analyse was found.")
    load = (f * mask[None]).sum((1, 2))
    active = load > 0.03 * load.max()
    segs = _segments(active, cfg.min_stance_frames)
    if not segs:
        raise PipelineError("No stance phase found (too few frames with foot contact).")
    best = max(segs, key=lambda ab: load[ab[0]:ab[1]].sum())
    # widen slightly to include the faint loading/unloading tails
    a, b = best
    while a > 0 and load[a - 1] > 0:
        a -= 1
    while b < len(load) and load[b] > 0:
        b += 1
    return a, b, mask


# ----------------------------------------------------------------------------- orientation

def _weighted_pca(pts: np.ndarray, w: np.ndarray):
    c = (pts * w[:, None]).sum(0) / w.sum()
    d = pts - c
    cov = (d * w[:, None]).T @ d / w.sum()
    evals, evecs = np.linalg.eigh(cov)
    return c, evecs[:, 1], evecs[:, 0]   # centre, major axis, minor axis


def orient(stance: np.ndarray, mask: np.ndarray, acq: AcquisitionConfig):
    """Return centre (mm), toe unit vector e1, medial unit vector e2, extents and diagnostics.

    Coordinates are (x=col*pitch_x, y=row*pitch_y) in mm.
    """
    rows, cols = np.nonzero(mask)
    pts = np.stack([cols * acq.pitch_x_mm, rows * acq.pitch_y_mm], 1).astype(np.float64)
    pk = stance.max(0)[rows, cols].astype(np.float64)
    w = np.sqrt(pk + 1e-6)                                   # temper the pressure weighting
    c, e1, e2 = _weighted_pca(pts, np.ones_like(w) * 0.5 + 0.5 * w / w.max())

    diag = {}
    # --- heel -> toe direction from COP progression (dynamic) ---
    T = stance.shape[0]
    cop = []
    for t in range(T):
        fr = stance[t][rows, cols]
        if fr.sum() > 0:
            cop.append((pts * fr[:, None]).sum(0) / fr.sum())
        else:
            cop.append(np.array([np.nan, np.nan]))
    cop = np.array(cop)
    valid = ~np.isnan(cop[:, 0])
    proj = (cop[valid] - c) @ e1
    toe_sign = 0.0
    if valid.sum() >= 6:
        k = max(2, valid.sum() // 5)
        toe_sign = float(np.sign(proj[-k:].mean() - proj[:k].mean()))
        diag["toe_from"] = "cop_progression"
        diag["cop_travel_mm"] = float(abs(proj[-k:].mean() - proj[:k].mean()))
    if toe_sign == 0.0 or diag.get("cop_travel_mm", 0) < 10:
        # static fallback: forefoot is wider than the heel
        u = (pts - c) @ e1
        v = (pts - c) @ e2
        lo, hi = np.quantile(u, 0.2), np.quantile(u, 0.8)
        wid_lo = np.ptp(v[u <= lo]) if (u <= lo).sum() > 1 else 0
        wid_hi = np.ptp(v[u >= hi]) if (u >= hi).sum() > 1 else 0
        toe_sign = 1.0 if wid_hi >= wid_lo else -1.0
        diag["toe_from"] = "width_heuristic"
    e1 = e1 * toe_sign

    # --- refine axis: clinical foot axis = heel centre -> forefoot centre (iterate) ---
    for _ in range(3):
        u = (pts - c) @ e1
        un = (u - u.min()) / max(np.ptp(u), 1e-6)
        heel = un < 0.18
        ff = (un > 0.62) & (un < 0.82)
        if heel.sum() < 2 or ff.sum() < 2:
            break
        hc = pts[heel].mean(0)
        e2t = np.array([-e1[1], e1[0]])
        vf = (pts[ff] - c) @ e2t
        fc_v = (vf.min() + vf.max()) / 2                       # mid-width of forefoot band
        fc = c + e1 * ((pts[ff] - c) @ e1).mean() + e2t * fc_v
        hv = (pts[heel] - c) @ e2t
        hc = c + e1 * ((pts[heel] - c) @ e1).mean() + e2t * (hv.min() + hv.max()) / 2
        new = fc - hc
        new = new / (np.linalg.norm(new) + 1e-9)
        if np.dot(new, e1) < 0.8:      # refuse implausible jumps
            break
        e1 = new
    diag["axis"] = "heel_to_forefoot_centre"

    # --- medial direction: midfoot contact lies on the LATERAL side (arch is medial) ---
    u = (pts - c) @ e1
    e2 = np.array([-e1[1], e1[0]])          # e1 rotated +90deg
    v = (pts - c) @ e2
    umin, umax = u.min(), u.max()
    L = umax - umin
    un = (u - umin) / max(L, 1e-6)
    mid = (un > 0.35) & (un < 0.6)
    fore = (un > 0.6) & (un < 0.85)
    med_score = 0.0
    if mid.sum() >= 2 and fore.sum() >= 2:
        # centre of the midfoot contact relative to the forefoot's centre line, normalised by forefoot width
        fw = np.ptp(v[fore]) + 1e-6
        off = (v[mid].mean() - (v[fore].min() + v[fore].max()) / 2) / fw
        med_score = -float(off)                   # midfoot on +v side => medial is -v
    conf = float(min(1.0, abs(med_score) / 0.15))
    if med_score < 0:
        e2 = -e2
        v = -v
    # e2 now points medial; geometric chirality: in a right-handed (x=col, y=row) frame,
    # cross(e1, e2) sign differs between left and right feet for a fixed viewing convention.
    cross = float(e1[0] * e2[1] - e1[1] * e2[0])
    diag["chirality_cross"] = cross
    diag["medial_score"] = med_score
    angle = float(np.degrees(np.arctan2(e1[1], e1[0])))
    return c, e1, e2, pts, (u, v), cop, conf, angle, diag


# ----------------------------------------------------------------------------- resampling

def _sampler(c, e1, e2, umin, umax, vmin, vmax, acq: AcquisitionConfig, Lc: int, Wc: int):
    """Grid coordinates (row, col) in raw image for each canonical cell. Canonical v runs medial->lateral."""
    uu = np.linspace(umin, umax, Lc)
    # e2 points MEDIAL; v_canonical=0 is medial => v_raw = vmax (most medial) ... vmin
    vv = np.linspace(vmax, vmin, Wc)
    U, V = np.meshgrid(uu, vv, indexing="ij")
    X = c[0] + U * e1[0] + V * e2[0]
    Y = c[1] + U * e1[1] + V * e2[1]
    return np.stack([Y / acq.pitch_y_mm, X / acq.pitch_x_mm])   # (2, Lc, Wc)


def _warp(img: np.ndarray, coords: np.ndarray) -> np.ndarray:
    return ndi.map_coordinates(img, coords, order=1, mode="constant", cval=0.0)


GEOMETRY_CONVENTION = {"cross_for_left": None}  # calibrated per device; see calibrate_side_convention


def process_recording(frames: np.ndarray, acq: AcquisitionConfig | None = None,
                      cfg: PipelineConfig | None = None, side_label: str | None = None,
                      left_cross_sign: float | None = None) -> ProcessedStep:
    """Full preprocessing of one recording containing (at least) one stance of one foot."""
    acq = acq or AcquisitionConfig()
    cfg = cfg or PipelineConfig()
    if left_cross_sign is None:
        left_cross_sign = acq.left_cross_sign
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise PipelineError(f"Expected (T,H,W) frames, got shape {frames.shape}.")
    f = frames.astype(np.float32) * acq.unit_to_kpa
    f, qc = denoise(f, cfg)
    a, b, mask = select_stance(f, cfg, acq)
    st = f[a:b] * mask[None]
    dt = 1.0 / acq.fps
    c, e1, e2, pts, (u, v), cop_xy, conf, angle, diag = orient(st, mask, acq)
    qc.update(diag)
    # geometric (heuristic) side guess, before any override
    side_geom = None
    if left_cross_sign is not None and conf >= 0.5:
        side_geom = "L" if np.sign(diag["chirality_cross"]) == np.sign(left_cross_sign) else "R"
    # When the side is known AND the device chirality is calibrated, the medial direction is fully
    # determined by geometry: use it instead of the arch heuristic (D-005).
    qc["medial_from"] = "arch_heuristic"
    if side_label in ("L", "R") and left_cross_sign is not None:
        want = np.sign(left_cross_sign) * (1 if side_label == "L" else -1)
        if np.sign(diag["chirality_cross"]) != want:
            e2, v = -e2, -v
            qc["medial_flipped_by_side_label"] = True
        qc["medial_from"] = "side_label+device_chirality"
    umin, umax = float(u.min()) - 0.5 * acq.pitch_y_mm, float(u.max()) + 0.5 * acq.pitch_y_mm
    vmin, vmax = float(v.min()) - 0.5 * acq.pitch_x_mm, float(v.max()) + 0.5 * acq.pitch_x_mm
    Lc, Wc = cfg.canon_len, cfg.canon_wid
    coords = _sampler(c, e1, e2, umin, umax, vmin, vmax, acq, Lc, Wc)

    peak_raw = st.max(0)
    pti_raw = st.sum(0) * dt
    contact_raw = (st > 0).sum(0) / st.shape[0]
    on = np.argmax(st > 0, axis=0).astype(np.float32) / max(st.shape[0] - 1, 1)
    on[~(st > 0).any(0)] = np.nan
    peak = np.clip(_warp(peak_raw, coords), 0, None)
    pti = np.clip(_warp(pti_raw, coords), 0, None)
    contact = np.clip(_warp(contact_raw, coords), 0, 1)
    onset = ndi.map_coordinates(np.nan_to_num(on, nan=2.0), coords, order=0, mode="constant", cval=2.0)
    onset = np.where(onset > 1.5, np.nan, onset)
    cmask = _warp(mask.astype(np.float32), coords) > 0.5
    cmask &= peak > 0

    # time-normalised canonical video
    Ts = st.shape[0]
    tgrid = np.linspace(0, Ts - 1, cfg.canon_t)
    video = np.zeros((cfg.canon_t, Lc, Wc), np.float32)
    for i, t in enumerate(tgrid):
        t0 = int(np.floor(t)); t1 = min(t0 + 1, Ts - 1); wt = t - t0
        fr = (1 - wt) * st[t0] + wt * st[t1]
        video[i] = np.clip(_warp(fr, coords), 0, None)

    # time series
    cell_mm2 = acq.pitch_x_mm * acq.pitch_y_mm
    force = st.sum((1, 2)) * cell_mm2 * 1e-3                    # kPa*mm^2 = 1e-3 N
    area = (st > 0).sum((1, 2)) * cell_mm2 / 100.0             # cm^2
    cop_uv = np.full((Ts, 2), np.nan)
    ok = ~np.isnan(cop_xy[:, 0])
    du = (cop_xy[ok] - c) @ e1
    dv = (cop_xy[ok] - c) @ e2
    cop_uv[ok, 0] = (du - umin) / (umax - umin)
    cop_uv[ok, 1] = (vmax - dv) / (vmax - vmin)

    # geometry in mm
    Lmm = float(u.max() - u.min()) + acq.pitch_y_mm
    un = (u - u.min()) / max(np.ptp(u), 1e-6)

    def width(sel):
        return float(np.ptp(v[sel]) + acq.pitch_x_mm) if sel.sum() > 1 else 0.0

    qc["medial_confidence"] = conf
    qc["stance_frames"] = [int(a), int(b)]
    if side_label and side_geom and side_label != side_geom:
        qc["warning_side_mismatch"] = f"file says {side_label}, footprint geometry suggests {side_geom}"
    if b - a < 15:
        qc["warning_short_stance"] = f"only {b - a} frames of contact"
    if a == 0 or b == frames.shape[0]:
        load0 = float(st[0].sum() / max(st.sum((1, 2)).max(), 1e-6)) if a == 0 else 0.0
        qc["warning_truncated"] = ("stance touches the start/end of the recording (may be incomplete)"
                                   + (f"; the foot already carried {load0*100:.0f}% of its peak load in the first frame"
                                      if load0 > 0.1 else ""))
    # footprint at the border of the physical sensor matrix -> part of the foot may be off the plate
    H, W = mask.shape
    nr = min(acq.sensor_rows or H, H); nc = min(acq.sensor_cols or W, W)
    edge = mask[0, :nc].any() or mask[nr - 1, :nc].any() or mask[:nr, 0].any() or mask[:nr, nc - 1].any()
    if edge:
        qc["warning_edge"] = ("footprint touches the edge of the sensing area; part of the foot may be off the plate, "
                              "so length, width and regional loads may be underestimated")
    if acq.max_kpa and float(st.max()) >= 0.98 * acq.max_kpa:
        qc["warning_saturation"] = f"peak reaches the device's measuring limit ({acq.max_kpa:.0f} kPa); true peak may be higher"

    return ProcessedStep(
        video=video, peak=peak.astype(np.float32), pti=pti.astype(np.float32),
        contact=contact.astype(np.float32), onset=onset.astype(np.float32), mask=cmask,
        force_N=force.astype(np.float32), area_cm2=area.astype(np.float32), cop_uv=cop_uv.astype(np.float32),
        stance_frames=(int(a), int(b)), stance_time_s=float((b - a) * dt),
        foot_length_mm=Lmm, foot_width_mm=width(np.ones_like(un, bool)),
        forefoot_width_mm=width((un > 0.6) & (un < 0.8)), heel_width_mm=width(un < 0.2),
        angle_deg=angle, side_label=side_label, side_geometry=side_geom, medial_confidence=conf,
        qc=qc, acq=acq.to_dict())
