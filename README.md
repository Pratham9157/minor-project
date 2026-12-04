# Foot Analysis Pipeline

Plantar pressure recording → diabetic foot ulcer (DFU) risk report → custom insole specification.

You upload a barefoot pressure recording of each foot (from the OHM 3000 pressure plate, exported to Excel). The app finds the foot, splits it into 9 regions, measures how pressure is spread, compares it with healthy feet and with the IWGDF 2023 clinical guideline, and produces:

- a **risk report** (Low / Moderate / High, with the reason for every point), viewable in the browser and printable;
- an **insole spec** (JSON, in millimetres) for designing the insole in CAD.

It also runs a web app with logins, roles, patient records and an audit log.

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

1. **Patients → New patient.** Enter the details and tick the clinical history boxes (diabetes, loss of sensation, artery disease, deformity, past ulcer, amputation, kidney failure). These decide the IWGDF risk category.
2. Open the patient and **upload** one or more recordings for the left and/or right foot.
3. Click **Upload & analyse**. The report appears after about 20 seconds per foot.
4. On the report page: **Printable report** (save as PDF from the browser) and **Download insole spec** per foot.

**Users and roles** (admin → Users):

| Role | Can do |
|---|---|
| technician | Add patients, upload recordings, view reports |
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

The same variable lets `python scripts/seed_demo.py` create demo users and a demo patient.

## 7. How the analysis works

Per foot (code in `footcore/`, entry point `footcore.analyze.analyze_session`):

1. **Clean** the recording: remove noise, stuck cells and the frames before and after the step.
2. **Find the footprint** and turn it into a standard foot picture (heel → toe, inner side on the left), whatever its angle on the plate.
3. **Split** the foot into 9 regions: inner/outer heel, inner/outer midfoot, 1st, 2nd–3rd and 4th–5th metatarsal heads, big toe, lesser toes.
4. **Measure** 120 features: peak pressure, pressure-time integral, load share per region, centre-of-pressure path, arch index, contact area, stance time.
5. **Compare** with healthy feet (percentiles from 55 healthy adults, CAD WALK dataset).
6. **Judge risk**: IWGDF 2023 category from the clinical history, plus pressure hotspots (peak ≥ 450 kPa moderate, ≥ 700 kPa high, or a load share above the healthy 97.5th percentile) and left/right asymmetry.
7. **Design the insole**: length and size from the foot, arch support from the arch type, wedges from the load bias, soft inserts and a metatarsal pad under hotspots.

### Machine learning models

The repository includes trained models (`models/`) and the code to train more: logistic regression, random forest and XGBoost, and PyTorch CNNs (`footcore/dl.py`). **They are switched off.** None passed a fair test on data from this device:

- the models trained on public insole datasets do not transfer to plate data;
- a hallux valgus model that scored 0.99 had learned which dataset a recording came from, not the deformity;
- on real OHM 3000 patients they gave contradictory answers, e.g. 0.02 for one foot and 0.99 for the other foot of the same person.

A model is used only if it reaches AUROC ≥ 0.70 on people it was not trained on (`models/manifest.json`). With labelled OHM 3000 recordings (about 30–50 people per group), the same code can retrain them.

## 8. Project layout

| Path | What |
|---|---|
| `footcore/` | Analysis library (numpy/scipy), shared by the app and the notebooks |
| `backend/app/` | FastAPI app: database models, login and roles, background analysis, printable report |
| `frontend/` | Web interface (plain HTML/CSS/JavaScript, no build step), served by the backend |
| `models/` | Healthy reference and trained models, with `manifest.json` saying which are enabled |
| `scripts/` | Batch analysis, demo data, notebook build and Kaggle helpers |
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
