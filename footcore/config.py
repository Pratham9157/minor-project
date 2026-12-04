"""Acquisition + pipeline configuration.

Physical parameters of the user's pressure plate are NOT stated in the sample file.
They are configurable; every report records which values were used and whether they were assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field


@dataclass
class AcquisitionConfig:
    """Describes how a recording was captured.

    Defaults = the project's device, the OHM 3000 plantar pressure system (Kan Innovations, Mumbai), D-024:
    2916 piezoresistive sensors (54 x 54) on a 380 x 380 mm active area -> 7.04 mm pitch; 50 Hz; kPa (7-1034 kPa);
    bladder-calibrated per sensor (Sawant & Vaidya, IJPR 2022; kaninnovations.com/ohm-series). The exported
    workbooks are 56 x 56: columns 54-55 are always empty padding (checked on 15 patient recordings).
    """
    pitch_x_mm: float = 7.04        # sensor spacing along grid columns (380 mm / 54 sensors)
    pitch_y_mm: float = 7.04        # sensor spacing along grid rows
    fps: float = 50.0               # frames per second (published OHM 3000 sampling frequency)
    unit_to_kpa: float = 1.0        # OHM 3000 exports kPa
    assumed: bool = False           # True when values above are defaults, not device-confirmed
    device: str = "OHM 3000 (Kan Innovations)"
    left_cross_sign: float | None = 1.0  # footprint chirality of a LEFT foot on this device (D-005); None = unknown
    sensor_rows: int | None = 54    # physical sensor matrix; cells outside it are export padding
    sensor_cols: int | None = 54
    max_kpa: float | None = 1034.0  # upper end of the measuring range (values at it may be saturated)

    def to_dict(self) -> dict:
        return asdict(self)


# Known public-dataset acquisitions (from dataset documentation / file headers)
CADWALK = AcquisitionConfig(pitch_x_mm=5.08, pitch_y_mm=7.62, fps=500.0, unit_to_kpa=10.0,
                            assumed=False, device="RSscan footscan (CAD WALK); raw N/cm^2",
                            left_cross_sign=-1.0, sensor_rows=None, sensor_cols=None, max_kpa=None)
# NOTE: CAD WALK NIfTI zooms are (7.62, 5.08, 2.0): axis0 = 7.62 mm, axis1 = 5.08 mm, axis2 = 2 ms.
# io.load_nifti transposes to (T, H=axis0, W=axis1) so pitch_y=7.62 (rows), pitch_x=5.08 (cols).
OHM_3000 = AcquisitionConfig()
SIR_PLATE_DEFAULT = OHM_3000          # the guide's sample was recorded on the OHM 3000
# Previous placeholder (before the device was known): 7 mm, 100 Hz, raw = kPa, all assumed.
UNKNOWN_56_PLATE = AcquisitionConfig(pitch_x_mm=7.0, pitch_y_mm=7.0, fps=100.0, unit_to_kpa=1.0, assumed=True,
                                     device="unknown-56x56-plate", sensor_rows=None, sensor_cols=None, max_kpa=None)


@dataclass
class PipelineConfig:
    canon_len: int = 64             # canonical grid rows (heel -> toe)
    canon_wid: int = 32             # canonical grid cols (medial -> lateral)
    canon_t: int = 32               # time-normalised stance frames for spatio-temporal DL input
    noise_abs: float = 3.0          # kPa; values below are treated as noise (sample file noise ~1-2)
    noise_rel: float = 0.01        # fraction of the recording max also treated as noise floor
    min_component_cells: int = 6
    merge_gap_mm: float = 100.0     # foot pieces closer than this belong to one footprint (cavus heel gap up to ~85 mm)
    max_foot_span_mm: float = 340.0  # larger merged footprint => probably two feet; retry with a tighter merge
    min_stance_frames: int = 8
    artifact_line_frac: float = 0.5  # a row/col 'on' in > this fraction of no-contact frames is an artifact
    regions: list = field(default_factory=lambda: [
        "heel_medial", "heel_lateral", "midfoot_medial", "midfoot_lateral",
        "mth1", "mth23", "mth45", "hallux", "toes_lesser"])
