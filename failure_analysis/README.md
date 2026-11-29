# Failure analysis of the baseline (CVPR 2026, "Adapting Lightweight Image-based Counting Models for Video Crowd Counting")

This folder tests the **released, unchanged checkpoints** of the baseline on datasets that are **not in the paper**,
finds where they fail, and prepares the data for the improvement experiments.
The baseline reproduction itself lives in `../baseline/`. The improved system lives in `../improved/`.

Baseline code: https://github.com/wbshu/SR (checkpoints: FDST, Venice, Mall, UCSD, DroneCrowd, VSCrowd)

## Datasets used (all outside the paper)

| Dataset | Test images | Setting |
|---|---|---|
| ShanghaiTech Part A | 182 | dense, free-view crowds |
| ShanghaiTech Part B | 316 | street scenes |
| UCF_CC_50 | 50 | extremely dense, heavily occluded |
| Beijing-BRT | 560 | bus-station surveillance, morning to night |

Sources, sizes, preprocessing, edge cases and ethics: see `dataset_notes.md`.

## Notebooks (run in this order, Google Colab)

| Notebook | Runtime | What it does |
|---|---|---|
| `Shanghai_Tech_Test.ipynb`, `UCF_CC_50_Test.ipynb`, `Beijing_BRT_Test.ipynb` | GPU | zero-shot test of every checkpoint on one dataset (MAE, RMSE, % of mean count) |
| `Data_Preparation.ipynb` | CPU | convert to one format, verify annotations, train/val splits, enhancement and augmentation examples, test-set fingerprints |
| `Failure_Analysis.ipynb` | GPU (T4) | per-image predictions, error against crowd size, time of day and camera, 7 stress conditions at 3 levels on every test image, weakness ranking |

`common.py` holds the shared helpers (stress corruptions, enhancement, augmentation, annotation checks, diagrams).

### Setup used
1. Google Drive folder `SR_Part2` containing: `common.py`, the six checkpoint `.tar` files, and the four datasets (downloaded from their official pages).
2. Open a notebook in Colab, set the runtime (GPU for the model notebooks), run all cells from the top.
3. Each notebook clones this repository and installs `baseline/requirements.txt`.

## Evaluation protocol
- Metrics: MAE, RMSE, signed bias (predicted minus true), error as % of mean true count, error by crowd-size group.
- Every test image is used. Test sets are never edited: test JPEGs are copied byte for byte and fingerprinted (`results/test_set_hashes.csv`).
- Stress conditions (same seeds for every model): darkening, Gaussian noise, blur, low resolution, JPEG compression, occlusion, scale change; each at 3 levels (`results/stress_conditions.csv`).
- The evaluator reads one prediction per image from the baseline's own model code, and checks its MAE against the official one.

## Outputs
- `results/`: all tables as CSV (summary tables, per-image predictions, stress results, weakness ranking).
- `figures/`: all charts and diagrams used in the report.

## Key findings

Reference checkpoint: `vscrowd` (lowest MAE on 3 of 4 new datasets).

| Priority | Tier | Weakness | People missed (moderate / strongest) | Evidence in natural images |
|---|---|---|---|---|
| 1 | primary | W1 dense crowds / small heads | 52% / 96% | measured: ShanghaiTech A and UCF_CC_50 fail on clean images; error grows with count in every dataset |
| 2 | primary | W2 loss of fine detail (noise, blur, low resolution, compression) | 49% / 85% | partial: natural sharpness only weakly related to error (|rho| <= 0.16) |
| 3 | secondary | W3 occlusion | 32% / 49% | indirect: dense scenes are heavily self-occluded (overlaps W1) |
| 4 | minor | W4 low illumination | 17% / 41% | not observed: real evening footage on Beijing-BRT is not worse; only severe darkening (x0.15) hurts |
| 5 | minor | W5 zoomed-out view (smaller scale) | 14% / 39% | indirect: distant, small heads in ShanghaiTech A / UCF_CC_50 (same cause as W1) |

- **Clean images already fail on dense crowds.** `vscrowd` MAE is 56% of the mean count on ShanghaiTech A and 85% on UCF_CC_50, against 18% on Beijing-BRT. 22 of 24 dataset x checkpoint pairs undercount. Log-log slope of predicted vs true count: 0.73.
- **Condition ranking** (mean over 8 dataset x checkpoint pairs, worst first): noise, lowres, jpeg, blur, occlusion, scale, brightness.
- The detail-loss conditions (noise, blur, low resolution, JPEG) remove the same people image by image (mean correlation 0.72), so they are one weakness with one fix.
- Shrinking images x0.5 hurts in 8 of 8 pairs; enlarging x1.5 helps in 6 of 6 pairs on the dense sets but hurts on sparse Beijing-BRT: the model works within a narrow head-size range and dense crowds have heads below it.
- Real low light is not a failure case: Beijing-BRT evening frames are not worse; only severe synthetic darkening (x0.15) hurts.
- MAE change understates damage on UCF_CC_50 (floor effect); the "extra people missed" measure corrects this.
- Annotation errors are below 1% of points and cannot explain the undercount.

Tables, figures and hand-off file: `results/weakness_scorecard.csv`, `figures/weakness_scorecard.png`, `results/weakness_handoff.json`.

## Notes on the released baseline code
- The released `Model_Test` cannot run without a GPU (its CPU branch assigns the return value of `load_state_dict` to the model).
- Per-dataset settings (resize, ROI, grayscale) are hard-coded in `test.py`; new datasets were run through the `VSCROWD` setting (batch size 1, no resizing).
