"""Copy deployable artefacts from Kaggle outputs (experiments/results/*) into models/ and write models/manifest.json.

Each model entry carries its subject-wise CV AUROC so the backend can apply the D-010 gate (>= 0.70).
Usage: python scripts/install_models.py
"""
import glob
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")
CURRENT = ["fa-01-insole-benchmarks", "fa-02-cadwalk-pathology"]   # only the latest runs are deployed
OUT = os.path.join(ROOT, "models")
os.makedirs(OUT, exist_ok=True)

INSOLE_TASKS = {
    "plantpre": dict(name="Fall-risk gait pattern (PlantPre)", task="fall_risk", positive_class="high fall risk (elderly)",
                     trained_on="PlantPre, 49 elderly, SCUT insole (virtual-insole bridge)", risk_relevant=False),
    "dfnds": dict(name="Diabetic neuropathy gait pattern (DFN-DS)", task="dfn_vs_dm", positive_class="diabetic foot neuropathy",
                  trained_on="DFN-DS, 135 diabetics, SCUT insole (virtual-insole bridge)", risk_relevant=True),
    "gaitpdb": dict(name="Parkinsonian gait pattern (PhysioNet gaitpdb)", task="parkinson_vs_control", positive_class="Parkinson's disease",
                    trained_on="PhysioNet gaitpdb, 93 PD / 73 controls, Ultraflex insole (virtual-insole bridge)", risk_relevant=False),
}


def auroc_of(cv):
    try:
        return round(float(cv["auroc"]["mean"]), 3)
    except Exception:
        return None


def to_json(b: dict, fn_json: str, extra: dict) -> str:
    """Convert a pickled sklearn logreg pipeline bundle to the version-proof JSON format (D-014)."""
    import sys
    sys.path.insert(0, ROOT)
    from footcore.linear_model import export_pipeline
    d = export_pipeline(b["model"], b["features"], {**extra, "cv": b.get("cv")})
    with open(os.path.join(OUT, fn_json), "w", encoding="utf-8") as f:
        json.dump(d, f)
    return fn_json


def found(pattern):
    hits = []
    for slug in CURRENT:
        hits += glob.glob(os.path.join(RES, slug, pattern))
    return hits


def main():
    import warnings
    warnings.filterwarnings("ignore")
    for old in glob.glob(os.path.join(OUT, "*.joblib")) + glob.glob(os.path.join(OUT, "*.json")):
        os.remove(old)
    models, normative = [], None
    for p in found("insole_*_logreg_bridge.joblib"):
        import joblib
        b = joblib.load(p)
        ds = b["dataset"]
        fn = to_json(b, os.path.basename(p).replace(".joblib", ".json"), {"layout": b["layout"], "dataset": ds})
        models.append({**INSOLE_TASKS[ds], "file": fn, "input": "virtual_insole_bridge", "cv_auroc": auroc_of(b.get("cv")),
                       "model_type": "logistic regression", "enabled": False,
                       "disabled_reason": "modality shift plate vs insole (EXPERIMENTS E-006, DECISIONS D-013)"})
    for p in found("plate_hv_logreg_relative.joblib"):
        import joblib
        b = joblib.load(p)
        fn = to_json(b, os.path.basename(p).replace(".joblib", ".json"), {"task": "hallux_valgus_vs_healthy"})
        kind = "logistic regression"
        models.append(dict(name=f"Hallux-valgus forefoot pattern ({kind})", task="hallux_valgus_vs_healthy",
                           positive_class="hallux valgus", trained_on="CAD WALK, 55 healthy + HV patients, footscan plate",
                           risk_relevant=True, file=fn, input="plate_relative_features", cv_auroc=auroc_of(b.get("cv")),
                           model_type=kind, enabled=False,
                           disabled_reason="cohort/acquisition confound: scores affected and unaffected feet of the same "
                                           "patient equally (AUROC 0.48, EXPERIMENTS E-007, DECISIONS D-022)"))
    for p in found("normative_cadwalk.json"):
        shutil.copy(p, os.path.join(OUT, "normative_cadwalk.json")); normative = "normative_cadwalk.json"
    man = {"models": models, "normative": normative}
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
