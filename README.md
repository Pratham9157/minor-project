# Foot Analysis Pipeline

Plantar pressure recording → diabetic foot ulcer (DFU) risk report → custom insole specification.

You upload a barefoot pressure recording of each foot (from the OHM 3000 pressure plate, exported to Excel). The app finds the foot, splits it into 9 regions, measures how pressure is spread, compares it with healthy feet and with the IWGDF 2023 clinical guideline, and produces:

- a **risk report** (Low / Moderate / High, with the reason for every point), viewable in the browser and printable;
- six **analysis layers** that look for signs of specific foot conditions (arch type, rolling pattern, hallux valgus angle, forefoot transfer, heel overload, areas unlike healthy feet);
- an **insole spec** (JSON, in millimetres) for designing the insole in CAD: outline, layers with thickness and Shore A hardness, arch support, metatarsal pad or bar, offloading cut-outs and a hardness map.

It runs as a web app (**PlantarView**) with logins, roles, records of the people assessed and an audit log.

> **Research prototype, not a medical device.** Every output is decision support for a qualified clinician.

---

## 1. Requirements

- Python **3.10 or newer** ([python.org](https://www.python.org/downloads/); on Windows tick "Add Python to PATH").
- Git.
- No GPU and no internet connection are needed to run the app.

## 2. Install

```bash
git clone https://github.com/Pratham9157/minor-project.git
cd minor-project

python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# Windows (Git Bash):     source .venv/Scripts/activate
# macOS / Linux:          source .venv/bin/activate

pip install -r requirements.txt
```

## 3. Start the web app

```bash
python -m uvicorn backend.app.main:app --port 8000
```

Open **http://127.0.0.1:8000** in a browser. Leave the terminal open while you use the app; press `Ctrl+C` to stop it.

**First login.** On the first start the app creates an admin account and writes its email and password to
`backend/data/initial_admin_credentials.txt`. Sign in with those, then change the password under **System**.
To choose them yourself, set the variables before the first start:

```bash
# PowerShell
$env:FA_ADMIN_EMAIL="admin@example.com"; $env:FA_ADMIN_PASSWORD="choose-a-password"
# bash
export FA_ADMIN_EMAIL=admin@example.com FA_ADMIN_PASSWORD=choose-a-password
```

All local data (database, uploads, reports) lives in `backend/data/`. Delete that folder to start fresh.

## 4. Analyse a recording

1. **People → New person.** Enter the details and tick the clinical history boxes (diabetes, loss of sensation, artery disease, deformity, past ulcer, amputation, kidney failure). These decide the IWGDF risk category.
2. Open the person and **upload** one or more recordings for the left and/or right foot.
3. Click **Upload and analyse**. The report usually appears within 10–15 seconds for both feet.
4. On the report page: the risk level with its reasons, the maps, the **analysis layers** table and the **suggested insole** for each foot. Use **Printable report** (save as PDF from the browser) and **Download insole spec (JSON)** per foot.

**Users and roles** (admin → Users):

| Role | Can do |
|---|---|
| technician | Add people, upload recordings, view reports |
| clinician | Everything a technician can, plus review/sign-off and deleting |
| admin | Everything, plus user management and the audit log |

### Input format

One Excel workbook (`.xlsx`) per foot and trial, as exported by the OHM 3000 software:

- one sheet per frame (`Frame_0`, `Frame_1`, …), each a 56 × 56 grid of pressures in kPa;
- the file name contains `Left` or `Right` (otherwise choose the side in the upload form).

`.csv`, `.npy` and NIfTI (`.nii`) recordings are also accepted.

### Device settings

The defaults are the **OHM 3000** (Kan Innovations): 54 × 54 sensors on 380 × 380 mm (7.04 mm sensor spacing), 50 Hz, kPa, range up to 1,034 kPa. They are set in `footcore/config.py`. For another plate, change them per upload under **Device settings** in the upload form.

## 5. Analyse a whole folder of recordings (optional)

With one sub-folder per patient:

```bash
python scripts/run_patient_dataset.py path/to/Dataset             # reports only
python scripts/run_patient_dataset.py path/to/Dataset --webapp    # also load them into the web app
```

Results go to `data_local/patient_outputs/`: a `SUMMARY.md` and `summary.csv`, and per session `report.html`, `report.json`, `insole_spec_L.json` / `insole_spec_R.json` and pressure-map images.

> Patient recordings and results are personal health data. Keep them in `data_local/` (ignored by git) and never commit them.

## 6. Run the tests

```bash
python -m pytest tests -q
```

One test needs a real sample workbook, which is not in this repository; without it that test is skipped. To run it, point it at any OHM 3000 left-foot recording:

```bash
# PowerShell
$env:FA_SAMPLE="C:\path\to\Test-1_Left_0.xlsx"
# bash
export FA_SAMPLE=/path/to/Test-1_Left_0.xlsx
```

The same variable lets `python scripts/seed_demo.py` create demo users and a demo person.

## 7. How the analysis works

Per foot (code in `footcore/`, entry point `footcore.analyze.analyze_session`):

1. **Clean** the recording: remove noise, stuck cells and the frames before and after the step.
2. **Find the footprint** and turn it into a standard foot picture (heel → toe, inner side on the left), whatever its angle on the plate.
3. **Split** the foot into 9 regions: inner/outer heel, inner/outer midfoot, 1st, 2nd–3rd and 4th–5th metatarsal heads, big toe, lesser toes.
4. **Measure** 120 features: peak pressure, pressure-time integral, load share per region, centre-of-pressure path, arch index, contact area, stance time.
5. **Compare** with healthy feet (percentiles from 55 healthy adults, CAD WALK dataset).
6. **Judge risk**: IWGDF 2023 category from the clinical history, plus pressure hotspots (peak ≥ 450 kPa moderate, ≥ 700 kPa high, or a load share above the healthy 97.5th percentile) and left/right asymmetry.
7. **Run the analysis layers** (below). They describe the foot and drive the insole, but add no risk points.
8. **Design the insole** from the measurements and the layers (below, and `docs/INSOLE_SPEC.md`).

### Analysis layers

Code in `footcore/conditions.py`. Every layer uses only quantities without units, so it does not depend on the plate's calibration.

| Layer | Rule | Drives in the insole |
|---|---|---|
| Arch type | arch index below the healthy 16th percentile (high arch) or above the 84th (flat) | type and height of the arch support |
| Rolling pattern | medial–lateral load index above the healthy 84th (pronation) or below the 16th percentile (supination) | 4° medial post or lateral wedge |
| Hallux valgus angle | estimated from big-toe contact area: θ = 27.4 − 3.37 (A − 8.48); note and X-ray suggestion when θ ≥ 31° | footwear note (wide toe box) |
| Forefoot transfer | MTH2–3 load share above the healthy 84th percentile while hallux or MTH1 is below the 16th | metatarsal pad or bar |
| Heel overload | heel hotspot, or heel load share above the healthy 97.5th percentile | 18 mm heel cup and a soft heel insert |
| Areas unlike healthy feet | cell-by-cell z-map against healthy maps; clusters of \|z\| ≥ 2.5 with mass above 219 | offloading element at ulcer-prone sites (midfoot clusters go to the arch support) |

- The **hallux valgus estimate** (`models/hva_severity_ridge.json`) was trained and tested inside the CAD WALK hallux valgus group only (70 feet, 48 people, leave-one-person-out): mean error 7.2° against 9.8° for guessing the average, AUROC 0.77 for angles ≥ 30°. It is a screening hint, not a measurement.
- The **healthy-map comparison** (`models/plantar_zmap.json`) uses the mean and spread of 2,640 healthy steps. Its cluster threshold was set on healthy people left out of the reference and flags 5.6% of healthy steps.
- Both are listed under `layers` in `models/manifest.json`. To rebuild them from the processed public CAD WALK data: `python scripts/build_condition_models.py <cadwalk_processed.npz> <radiographic_measurements.xlsx> models/`.

### Insole design

Each foot gets one JSON spec (format version 2.0, all sizes in mm in the foot's own frame; full field list in `docs/INSOLE_SPEC.md`):

- **Outline and size**: outline polygon with a 3 mm margin, insole length = foot length + 10 mm, EU size estimate.
- **Layers** (after Liu et al. 2025): 3 mm top cover, Shore A 20 (15–25), on a 7 mm EVA base, Shore A 40 (35–45); 10 mm in total, with the approximate Young's modulus of each layer.
- **Arch support** (Shore A 50): high arch 14–20 mm (start 17), normal 10–14 mm (start 12), flat 6–10 mm (start 8).
- **Metatarsal support** (Shore A 45): one overloaded head gives a teardrop pad, 6 mm high; two or more give a bar, 5 mm high. Front edge 6 mm and apex 10 mm behind the measured metatarsal-head line (Hastings et al. 2007: 6.1–10.6 mm).
- **Offloading elements**: an ellipse at every hotspot and every overloaded cluster at an ulcer-prone site (merged when within 20 mm). Moderate: 3 mm soft insert, fill ≤ Shore A 20. High: 5 mm cut-out, fill ≤ Shore A 15. At least 2 mm of base always stays under the foot.
- **Heel cup, wedges, footwear note** from the layers above, a **16 × 8 Shore A hardness map**, and **targets** to check after fitting (in-shoe peak < 200 kPa and ≥ 25% lower at each hotspot; < 400 kPa acceptable).

Every element comes with the finding that produced it. All values are starting points for the CAD designer and live at the top of `footcore/insole.py`.

### Machine learning models

The repository includes trained models (`models/`) and the code to train more: logistic regression, random forest and XGBoost, and PyTorch CNNs (`footcore/dl.py`). **They are switched off.** None passed a fair test on data from this device:

- the models trained on public insole datasets do not transfer to plate data;
- a hallux valgus model that scored 0.99 had learned which dataset a recording came from, not the deformity;
- on real OHM 3000 recordings they gave contradictory answers, e.g. 0.02 for one foot and 0.99 for the other foot of the same person.

A model is used only if it reaches AUROC ≥ 0.70 on people it was not trained on and was trained on the same kind of device (`models/manifest.json`). The one learned output that meets this, the hallux valgus angle estimate, is shown as a note and adds no risk points. With labelled OHM 3000 recordings (about 30–50 people per group), the same code can retrain them.

## 8. Project layout

| Path | What |
|---|---|
| `footcore/` | Analysis library (numpy/scipy), shared by the app and the notebooks; `conditions.py` holds the analysis layers, `insole.py` the insole design |
| `backend/app/` | FastAPI app: database models, login and roles, background analysis, printable report |
| `frontend/` | Web interface (plain HTML/CSS/JavaScript, no build step), served by the backend |
| `models/` | Healthy reference, layer models (hallux valgus estimate, healthy z-map) and trained classifiers, with `manifest.json` saying which are enabled |
| `scripts/` | Batch analysis, demo data, layer-model builder, notebook build and Kaggle helpers |
| `tests/` | Automated tests |
| `kaggle/src/`, `notebooks/` | Research notebooks (model training and benchmarks) |
| `docs/` | `ARCHITECTURE.md`, `INSOLE_SPEC.md` (insole JSON format for the CAD team), `REFERENCES.md` |

## 9. Research notebooks (optional)

Only needed to retrain models. They download public datasets and are meant for Kaggle (GPU for the deep-learning parts).

```bash
pip install -r requirements-research.txt
export KAGGLE_USERNAME=your-kaggle-username        # and a Kaggle API token in ~/.kaggle/kaggle.json
source scripts/kaggle_env.sh
python scripts/build_kernels.py 02                 # build a notebook
python scripts/kaggle_run.py fa-02-cadwalk-pathology   # push to Kaggle, wait, download outputs
python scripts/install_models.py                   # install validated models into models/
python scripts/run_notebook_local.py fa-03-end-to-end-pipeline   # small notebook, runs locally on CPU
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found | Reinstall Python with "Add to PATH", or use `py` instead of `python` on Windows |
| PowerShell refuses to activate the venv | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| Port 8000 already in use | Use another port: `--port 8001`, then open http://127.0.0.1:8001 |
| Forgot the admin password | Stop the app, delete `backend/data/`, start again (this deletes all local data) |
| Report says "recording quality" warnings | The step started before the recording or the foot touched the plate edge; record again |
