"""CAD WALK (Booth et al.) footscan NIfTI datasets: Healthy Controls (Zenodo 1265420) and
Hallux Valgus pre-surgery (Zenodo 3406523). One NIfTI = one stance of one foot, 500 Hz, N/cm^2."""
from __future__ import annotations

import glob
import os
import re

import numpy as np

from ..config import CADWALK, PipelineConfig
from ..features import extract
from ..io import load_nifti
from ..preprocess import PipelineError, process_recording

LEFT_CROSS_SIGN = -1.0   # calibrated on CAD WALK healthy controls (see EXPERIMENTS E-001)


def list_trials(root: str, group: str):
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "*.nii*"), recursive=True)):
        name = os.path.basename(p)
        m = re.match(r"(?i)(left|right)_foot_trial_(\d+)", name)
        if not m:
            continue
        subj = os.path.basename(os.path.dirname(p))
        out.append(dict(path=p, subject=f"{group}_{subj}", side="L" if m.group(1).lower() == "left" else "R",
                        trial=int(m.group(2)), group=group))
    return out


def acq_from_header(zooms) -> "AcquisitionConfig":
    """Per-file acquisition from the NIfTI header: zooms = (row mm, col mm, frame ms). E-004 showed the HV
    release differs from the healthy release, so the defaults must never be assumed across releases."""
    from dataclasses import replace
    if not zooms or len(zooms) < 3 or min(zooms[:3]) <= 0:
        return CADWALK
    return replace(CADWALK, pitch_y_mm=float(zooms[0]), pitch_x_mm=float(zooms[1]), fps=1000.0 / float(zooms[2]))


def process_trial(t: dict, cfg: PipelineConfig | None = None):
    rec = load_nifti(t["path"])
    acq = acq_from_header(rec.meta.get("zooms"))
    try:
        step = process_recording(rec.frames, acq, cfg, side_label=t["side"], left_cross_sign=LEFT_CROSS_SIGN)
    except PipelineError as e:
        return None, str(e)
    flat, _ = extract(step)
    return step, flat
