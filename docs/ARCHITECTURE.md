# Architecture

```
 Browser (frontend/ SPA) ──HTTPS/JSON + JWT──► FastAPI (backend/app)
                                               │  routes.py   auth · users · patients · assessments · reports · audit
                                               │  security.py PBKDF2 passwords · JWT · role→permission matrix
                                               │  models.py   users, patients, assessments, recordings, audit_log (SQLAlchemy)
                                               │  services.py background analysis job
                                               ▼
                                     footcore.analyze.analyze_session()
   upload (.xlsx frames) ─► io.load_any ─► preprocess.process_recording ─► features.extract ─┬─► risk.*  ─► report JSON + figures
                                                                                              ├─► insole.suggest ─► insole_spec JSON (→ CAD team)
                                                                                              └─► ModelRegistry (models/manifest.json)
```

## Analysis stages (footcore)
1. **Load** (`io.py`): workbook with one sheet per frame → array (T, 56, 56). Inflated sheet ranges are trimmed, and the side (L/R) is read from the file name.
2. **Clean** (`preprocess.denoise`): temporal-persistence filter, crosstalk row/column removal, noise floor, isolated-speck removal.
3. **Footprint and stance** (`select_stance`): foot pieces within 100 mm are grouped (cavus heels), the largest-area footprint is kept, and its stance interval is found.
4. **Orientation** (`orient`): weighted PCA, then refined to the heel-centre → forefoot-centre axis. Toe direction comes from COP progression. The medial side comes from the declared side + device chirality, with the arch heuristic as a cross-check.
5. **Canonical frame**: 64 × 32 grid (heel→toe × medial→lateral), with peak / PTI / contact / onset maps and a 32-frame time-normalised stance video. Physical length/width are kept in mm.
6. **Regions** (`regions.py`): 9 anatomical masks. The oblique toe line is found per foot.
7. **Features** (`features.py`): about 120 per foot. Regional peak, PTI, load share, contact, timing and gradient; force-curve shape; COP metrics; arch index; ratios.
8. **Evidence and risk** (`risk.py`): IWGDF category, pressure hotspots, normative percentiles, asymmetry and gated ML models feed an explainable overall level.
9. **Insole spec** (`insole.py`): outline polygon, size, arch fill, heel cup, posting, offloading elements and a Shore-A hardness grid, all in mm.

## Models and evidence (filled from Kaggle runs; see EXPERIMENTS.md)
- **Plate models** (CAD WALK, same modality as the user's plate): hallux-valgus pattern from relative features; normative percentiles from 55 healthy adults.
- **Insole cohort models** via the virtual insole: fall risk (PlantPre), Parkinsonian gait (gaitpdb) and DFN (DFN-DS). Each is shown only if its subject-wise CV AUROC is ≥ 0.70.

## Data storage
- DB (SQLite by default; set `FA_DB_URL` for PostgreSQL): users, patients, assessments (report JSON without images, risk level, IWGDF category), recordings (path, SHA-256), audit log.
- Files: `backend/data/storage/assessments/<id>/` holds `uploads/`, `report.json` (with figures), `canonical_<side>.npz` and `insole_spec_<side>.json`.
