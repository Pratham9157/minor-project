# References

Status legend: **[read]** = opened and used this session · **[search]** = verified via search-result snippet only ·
**[known]** = standard reference cited from background knowledge, not re-opened this session (verify before formal citation).

## Clinical guidance & thresholds
| ID | Reference | Used for | Status |
|---|---|---|---|
| R-01 | Bus SA, et al. *IWGDF guidelines on the prevention of foot ulcers in persons with diabetes (2023 update).* Diabetes Metab Res Rev 2024. https://iwgdfguidelines.org/prevention-guideline-2023/ | IWGDF risk categories 0–3 and screening intervals (`footcore/risk.py`) | [known] |
| R-02 | Chatwin KE, Abbott CA, Boulton AJM, Bowling FL, Reeves ND. *The role of foot pressure measurement in the prediction and prevention of diabetic foot ulceration — a comprehensive review.* Diabetes Metab Res Rev 2020;36:e3258. https://pmc.ncbi.nlm.nih.gov/articles/PMC7317473/ | Peak pressure is consistently higher before ulceration; prediction ability of pressure alone is modest; cumulative pressure (PTI) relevance | [search] |
| R-03 | *Plantar pressure thresholds as a strategy to prevent diabetic foot ulcers: a systematic review.* https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10882031/ | 200 kPa in-shoe target; barefoot thresholds 450 / 750 kPa (risk bands in `risk.py`) | [search] |
| R-04 | Abbott CA, et al. *Medicina* 2022;58(2):166. https://mdpi.com/1648-9144/58/2/166 | Barefoot threshold ~4.1 kg/cm² (~400 kPa) at prior-ulcer sites; 200 kPa is an in-shoe, not barefoot, figure | [search] |
| R-05 | Bus SA, et al. *Effect of custom-made footwear on foot ulcer recurrence in diabetes: a multicenter RCT.* Diabetes Care 2013;36:4109–16. | Offloading target: ≥ 25–30 % peak reduction / < 200 kPa in-shoe (`insole.py` targets) | [known] |
| R-06 | *Pressure relief and load redistribution by custom-made insoles in diabetic patients with neuropathy and foot deformity.* https://pure.psu.edu/en/publications/pressure-relief-and-load-redistribution-by-custom-made-insoles-in/ | Metatarsal pad / custom insole load transfer; patient-specific effect | [search] |
| R-07 | Huang W., et al. FEM-based customised insole design (IOS Press FAIA220023). https://ebooks.iospress.nl/pdf/doi/10.3233/FAIA220023 | High-pressure contour extraction → insole region modification; materials (EVA/PU/TPU) | [search] |

## Biomechanical measures
| ID | Reference | Used for | Status |
|---|---|---|---|
| R-10 | Cavanagh PR, Rodgers MM. *The arch index: a useful measure from footprints.* J Biomech 1987;20(5):547–51. | Arch index definition & 0.21/0.26 cut-offs (`features.arch_index`, `insole.arch_type`) | [known] |
| R-11 | Song J, Hillstrom HJ, et al. *Foot type biomechanics: comparison of planus and rectus foot types.* JAPMA 1996;86(1):16–23. | Centre-of-pressure excursion index (CPEI) | [known] |
| R-12 | Robinson RO, Herzog W, Nigg BM. *Use of force platform variables to quantify the effects of chiropractic manipulation on gait symmetry.* JMPT 1987;10(4):172–6. | Symmetry index for left/right comparison | [known] |
| R-13 | Booth BG, et al. *An assessment of the information lost when applying data reduction techniques to dynamic plantar pressure measurements.* J Biomech 2019. Zenodo 3521455 | Motivation for keeping full spatio-temporal maps (canonical video) rather than only regional summaries | [search] |
| R-14 | Booth BG, et al. *PAPPI: personalized analysis of plantar pressure images using statistical modelling and parametric mapping.* PLoS ONE 2020. Zenodo 3690729 | Normative (healthy-reference) modelling of pressure images → our normative percentiles / autoencoder | [search] |

## ML / DL on plantar pressure
| ID | Reference | Used for | Status |
|---|---|---|---|
| R-20 | Zhong Y, et al. *MSSDA: Multi-Sub-Source Adaptation for Diabetic Foot Neuropathy Recognition.* AAAI 2025. arXiv:2409.14154; code/data https://github.com/YuGuilliman/MSSDA | DFN-DS dataset; sensor photo (supplement Fig. 3); reported cross-subject ERM ≈ 0.59 acc vs MSSDA 0.889 | [read] supplement + README |
| R-21 | Zhao et al. *A deep learning method for foot-type classification using plantar pressure images.* Front Bioeng Biotechnol 2023;11:1239246. https://www.frontiersin.org/articles/10.3389/fbioe.2023.1239246/full | CNN (ResNet-50) on plantar pressure images for foot type — supports MapCNN design | [search] |
| R-22 | *Plantar pressure image classification (concave/normal/flat) with VGG16/InceptionV3.* Sensors 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7472491 | Image-CNN baselines for foot type | [search] |
| R-23 | *A Model for Medical Diagnosis based on plantar pressure* (CNN mapping pressure to diagnosis). arXiv:1802.10316 | CNN on pressure data; arch index as reference measure | [search] |
| R-24 | Feofanov V, et al. *Mantis: lightweight calibrated foundation model for time-series classification.* 2025 | Considered in old stage2 work; not adopted (see D-012) | [read] old stage2 PDF |
| R-25 | *ML in diabetic foot care: narrative review*, Front Endocrinol 2024; *AI/ML across DFU care* review 2025 (PMC). | Landscape; most work uses supervised models on small cohorts | [search] |
| R-26 | Sawant N, Vaidya S. *Reliability of OHM 3000 Plantar Pressure System for Measurement of Plantar Pressures in Healthy Indian Population.* Int J Physiother Res 2022;10(1):4095-4101. https://www.ijmhr.org/IntJPhysiotherRes/IJPR.2021.210/ | Device specs used in D-024: 2916 piezoresistive sensors, 2/cm², 50 Hz, 7–1034 kPa, bladder calibration; ICC 0.61–0.98 | [read] |
| R-27 | Kan Innovations, *OHM Series* product page. https://kaninnovations.com/ohm-series/ | OHM 3000: 2916 sensors, 380 × 380 mm active area, 701 × 508 × 8 mm, piezoresistive (D-024) | [read] |

## Datasets
| ID | Dataset | Licence | Status |
|---|---|---|---|
| DS-1 | DFN-DS (MSSDA): 135 diabetic subjects (94 DFN / 41 DM), 8+8 insole sensors, ~20 Hz, 5-min walks. github.com/YuGuilliman/MSSDA | repo licence (MIT per LICENSE file) | used |
| DS-2 | PlantPre: 48–49 elderly, Berg-scale fall-risk labels, same SCUT insole. https://github.com/scut-bds/PlantPre | Apache-2.0 (LICENSE) | used |
| DS-3 | CAD WALK Healthy Controls — Booth et al., Zenodo 10.5281/zenodo.1265420 (55 subjects, footscan 500 Hz, NIfTI). Source of the normative reference | CC BY-NC-SA (per the dataset readme; non-commercial) | used |
| DS-4 | CAD WALK Hallux Valgus (pre-surgery) — Zenodo 10.5281/zenodo.3406523 (50 subjects, 200 Hz, with radiographic HVA/IMA and affected-foot labels; used for E-007) | CC BY-NC-SA (per the dataset readme) | used |
| DS-5 | PhysioNet *Gait in Parkinson's Disease* (gaitpdb) v1.0.0, doi:10.13026/C24H3N — 93 PD / 73 controls, 8 sensors per foot, 100 Hz; sensor coordinates from format.txt | ODC-By 1.0 | used (downloaded inside Kaggle) |
| DS-6 | Plantar pressure dataset for foot health assessment — Zenodo 14621923 (400 Footbird images, 5 foot types) | CC-BY-4.0 | **not usable for supervision: files carry no labels** |
| DS-7 | Niemann et al. 2016 (PLOS ONE) diabetic polyneuropathy vs control, pressure+temperature insole | see article | not used: 3-s sampling of standing/sitting sessions, not gait |
| DS-8 | JCU *Plantar pressures are higher in cases with DFU…* research data | open (per search) | lead only — page redirects, not retrieved |
| DS-9 | UNB StepUP-P150 (150 participants, 240×720 walkway) — arXiv:2502.17244 | — | future work (healthy only, very large) |
