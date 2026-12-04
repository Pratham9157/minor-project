# KAGGLE: {"slug": "fa-03-end-to-end-pipeline", "title": "FA-03 End-to-end foot analysis pipeline", "gpu": false, "internet": true, "datasets": [], "kernels": ["{USER}/fa-02-cadwalk-pathology"]}
# %% [markdown]
# # FA-03 · End-to-end pipeline on the project's input format
# Input: the guide's sample workbook format (one sheet per frame, 56×56 pressure grid), embedded here as a
# compressed array (`content_provided_by_sir/2026-03-07_15-01_Test-1_Left_0.xlsx`, left foot, 300 frames).
# Steps: clean → stance + footprint → orientation → canonical foot → regions → features → normative comparison
# → validated models → risk report → insole spec (hand-off JSON for the CAD team).
# Models and the healthy normative reference come from notebook FA-02 (attached as kernel source).

# %%
import base64, io, json, glob, os, shutil
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display
from footcore.analyze import analyze_session, FootInput
from footcore.config import AcquisitionConfig
frames = np.load(io.BytesIO(base64.b64decode("__SAMPLE_B64__")))["frames"]
np.save(os.path.join(TMP, "sample_Left_0.npy"), frames)
print("recording", frames.shape, "max", frames.max())

# %%
# Collect deployable models from the attached FA-02 output (JSON logistic models + normative percentiles)
MODEL_DIR = os.path.join(WORK, "models"); os.makedirs(MODEL_DIR, exist_ok=True)
models = []
for p in glob.glob(f"{INPUT}/**/plate_hv_logreg_relative.json", recursive=True):
    shutil.copy(p, MODEL_DIR); d = json.load(open(p))
    models.append(dict(name="Hallux-valgus forefoot pattern (logistic regression)", task="hallux_valgus_vs_healthy",
                       positive_class="hallux valgus", trained_on="CAD WALK footscan plate", risk_relevant=True,
                       file=os.path.basename(p), input="plate_relative_features",
                       cv_auroc=round(d.get("cv", {}).get("auroc", {}).get("mean", 0), 3), enabled=False,
                       disabled_reason="cohort/acquisition confound: scores affected and unaffected feet of the same "
                                       "patient equally (AUROC 0.48, EXPERIMENTS E-007, DECISIONS D-022)"))
norm = glob.glob(f"{INPUT}/**/normative_cadwalk.json", recursive=True)
if norm: shutil.copy(norm[0], MODEL_DIR)
json.dump({"models": models, "normative": "normative_cadwalk.json" if norm else None}, open(f"{MODEL_DIR}/manifest.json", "w"), indent=1)
print("models:", [m["name"] for m in models], "| normative:", bool(norm))

# %%
acq = AcquisitionConfig()   # OHM 3000: 7.04 mm pitch, 50 Hz, kPa, calibrated (DECISIONS D-024)
clinical = dict(diabetes=True, lops=True, deformity=False, pad=False, prior_ulcer=False)   # example clinical history
report, arrays = analyze_session([FootInput(os.path.join(TMP, "sample_Left_0.npy"), "sample_Left_0.npy")], clinical, acq, MODEL_DIR)
foot = report["feet"]["L"]
print("Overall DFU risk:", report["overall_risk"]["level"]); print(*report["overall_risk"]["reasons"], sep="\n - ")
print("IWGDF:", report["iwgdf"]["category"], report["iwgdf"]["label"])
print("QC:", {k: v for k, v in foot["qc"].items() if k in ("line_artifacts_removed", "stance_frames", "medial_from", "toe_from")})

# %%
display(Image(data=base64.b64decode(foot["figures"]["maps"])))
display(Image(data=base64.b64decode(foot["figures"]["force"])))

# %%
import pandas as pd
print(pd.DataFrame(foot["evidence"]["regions"]).T[["label", "peak_kpa", "pti_kpas", "impulse_pct", "peak_rel", "normative_impulse"]].to_string())
print("\nHotspots:", json.dumps(foot["evidence"]["hotspots"], indent=1))
print("\nModels:", json.dumps(foot["models"], indent=1))

# %%
spec = foot["insole_spec"]
print(json.dumps({k: v for k, v in spec["insole"].items() if k not in ("outline_polygon_mm", "hardness_map_shore_a")}, indent=1))
print("\nRationale:", *spec["rationale"], sep="\n - ")
json.dump(spec, open(f"{WORK}/insole_spec_L.json", "w"), indent=1)
json.dump({k: v for k, v in report.items() if k != "feet"} | {"feet": {"L": {k: v for k, v in foot.items() if k != "figures"}}},
          open(f"{WORK}/report_L.json", "w"), indent=1)
print("saved", WORK, "insole_spec_L.json and report_L.json")
