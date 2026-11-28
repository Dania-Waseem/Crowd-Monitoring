# Baseline reproducibility: SR (CVPR 2026)

**Paper:** W. Shu and A. B. Chan, *Adapting Lightweight Image-based Counting Models for Video Crowd Counting*, CVPR 2026.
**Code:** <https://github.com/wbshu/SR>, commit `6c5f66c` (copied into [`SR/`](SR/) under its MIT licence, with the fixes listed below).
**Scope:** 4 of the paper's 6 datasets: UCSD, Mall, FDST, Venice. The released pretrained models were evaluated; full retraining was not performed because of compute limits (free Colab T4).

## Summary

The paper's reported results are reproducible on all four datasets: Mall and FDST with the released code, UCSD and Venice after a one-line fix to how the evaluation code resizes the region-of-interest (ROI) mask.

| Dataset | Test frames | Released code (MAE / MSE) | With ROI fix (MAE / MSE) | Paper, Table 5 (MAE / MSE) |
| --- | --- | --- | --- | --- |
| Mall | 1,200 | **1.428 / 1.826** | n/a (no ROI) | 1.43 / 1.82 |
| FDST | 6,000 | **1.270 / 1.613** | n/a (no ROI) | 1.27 / 1.61 |
| UCSD | 1,200 | 0.970 / 1.236 | **0.756 / 0.988** | 0.75 / 0.97 |
| Venice | 87 | 9.545 / 12.560 | **8.351 / 10.694** | 8.2 / 10.5 |

MAE = mean absolute counting error per frame (people). "MSE" in this paper is the root mean squared error. Environment: Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.
Raw numbers: [`results/`](results/).

## Findings

1. **The released code does not run on current libraries.** `Dataset/datapath.py` is missing (it is in the authors' `.gitignore`), and `np.bool` / `np.bool8` were removed from NumPy. Fixed in [`SR/`](SR/), see [`patches/reproducibility_fixes.patch`](patches/reproducibility_fixes.patch).
2. **ROI-mask resizing bug (UCSD, Venice).** `roi_resize` resizes the boolean ROI mask with `scipy.ndimage.zoom(order=1)`, which shrinks it; predictions near the ROI border are dropped and the model appears to under-count (mean error −0.70 people/frame on UCSD, −6.36 on Venice). Resizing as float and rounding at 0.5 reproduces the paper. The behaviour is identical in SciPy 1.7.3 to 1.18.1. Diagnosis: [`results/roi_diagnosis.md`](results/roi_diagnosis.md).
3. **ε\* differs between paper and code.** The paper defines the bound as the maximum frame-to-frame change (Eq. 3); `Utils/statistics.py` uses the 95th percentile over random crops.
4. **Test-set model selection.** The released checkpoints appear to be the best epoch on the test set (e.g., the Venice model is from epoch 51 of 1,000), and `train.py` evaluates on the test set every epoch.
5. **FDST raw data contains duplicate files** (names with `(1)`), removed by the authors' `basic_washing`.

## Changes to the authors' code

All changes are in [`SR/`](SR/) and listed in [`patches/reproducibility_fixes.patch`](patches/reproducibility_fixes.patch). The method, model and settings are unchanged.

| File | Change | Reason |
| --- | --- | --- |
| `Dataset/datapath.py` | Added (3 lines) | Missing from the repository but imported by `trainer.py` and `Utils/statistics.py` |
| `Dataset/preprocessor.py`, `Dataset/dataprocessor.py` | `astype(np.bool)` / `astype(np.bool8)` → `astype(bool)` | Removed from NumPy; UCSD and Venice crash otherwise |
| `Dataset/dataprocessor.py` | ROI fix behind a switch: set `SR_ROI_FIX=1` | Off by default = released behaviour |
| `.gitignore` (authors') | Removed | It ignores every file not in its whitelist, including `LICENSE` and `datapath.py` |

## How to reproduce

### 1. Install

```bash
git clone https://github.com/Dania-Waseem/Crowd-Monitoring.git
cd Crowd-Monitoring/baseline
pip install -r requirements.txt
cd SR
```

On Colab, the notebook [`notebooks/SR_reproducibility_stage1.ipynb`](notebooks/SR_reproducibility_stage1.ipynb) does every step below (download, preprocessing, evaluation, ROI fix) and keeps data on Google Drive.

### 2. Datasets

| Dataset | Download | Size |
| --- | --- | --- |
| Mall | <https://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip> | small |
| Venice | <https://datasets-cvlab.epfl.ch/2019-venice-crowd/VeniceCrowdDensity.zip> | small |
| UCSD | `ucsdpeds.zip` (frames) and `vidf-cvpr.zip` (annotations) from the UCSD SVCL people-counting page | about 0.8 GB |
| FDST | Google Drive folder linked in <https://github.com/sweetyy83/Lstn_fdst_dataset> | about 1 GB |

Preprocess with the authors' functions (run inside `SR/`; `root` is your raw folder):

```bash
python -c "from Dataset import preprocessor as pp; pp.Prep_Mall.basic_washing(new_root='Dataset/MALL', root='RAW/MALL')"      # RAW/MALL/mall_dataset/{frames, mall_gt.mat, perspective_roi.mat}
python -c "from Dataset import preprocessor as pp; pp.Prep_Venice.basic_washing(new_root='Dataset/VENICE', root='RAW/VENICE')" # RAW/VENICE/venice/{train_data, test_data}
python -c "from Dataset import preprocessor as pp; pp.Prep_UCSD.basic_washing(new_root='Dataset/UCSD', root='RAW/UCSD')"       # RAW/UCSD/{ucsdpeds/vidf, vidf-cvpr}
python -c "from Dataset import preprocessor as pp; pp.Prep_FDST.basic_washing(new_root='Dataset/FDST', root='RAW/FDST')"       # RAW/FDST/{train_data, test_data}
```

Expected train / test frames: UCSD 800 / 1200, Mall 800 / 1200, FDST 9000 / 6000, Venice 80 / 87.

### 3. Pretrained models

Download `ucsd.tar`, `mall.tar`, `fdst.tar` and `venice.tar` (82 MB each) from <https://github.com/wbshu/SR/releases> into `SR/Model/model_pretrain/`. Do not use the release's "Source code" archives; they contain only a LICENSE and README.

### 4. Evaluation and inference (`test.py`)

`test.py` runs the model on every test frame (inference) and prints `(MAE, MSE)` (evaluation).

```bash
python test.py MALL   Model/model_pretrain/mall.tar
python test.py FDST   Model/model_pretrain/fdst.tar
python test.py UCSD   Model/model_pretrain/ucsd.tar     # released behaviour
python test.py VENICE Model/model_pretrain/venice.tar   # released behaviour
SR_ROI_FIX=1 python test.py UCSD   Model/model_pretrain/ucsd.tar     # with ROI fix (Windows: set SR_ROI_FIX=1)
SR_ROI_FIX=1 python test.py VENICE Model/model_pretrain/venice.tar
```

The first run downloads `nwpu.pth` (the authors' VGG19-BN initialisation) from GitHub.
To repeat the ROI diagnosis: `python ../scripts/diag_roi.py UCSD` and `python ../scripts/diag_roi.py VENICE`.

### 5. Training (`train.py`) (not run in this study)

The authors' training script:

```bash
WANDB_MODE=offline python train.py MALL     # UCSD, FDST, VENICE, MALL, DRONECROWD or VSCROWD
```

Settings (epochs, crop size, learning rate, α = 0.8) are in `trainer.py`. As released, it loads all training and test frames into RAM (about 29 GB for FDST), evaluates on the test set every epoch, and uses `VM_empty_Saver`, which saves no weights.

For free Colab, [`scripts/run_train.py`](scripts/run_train.py) wraps the same trainer with resume from Google Drive, a time limit, validation every N epochs, disk-based loading for FDST, and a `--coeff 0` option for the ChfL baseline. It has been tested end to end on CPU with synthetic data, but not run on the real datasets. Notebook: [`notebooks/SR_reproducibility_stage2_training.ipynb`](notebooks/SR_reproducibility_stage2_training.ipynb).

```bash
python ../scripts/run_train.py --dataset MALL --coeff 0.8 --out ../results/stage2
```

## Folder contents

| Path | Contents |
| --- | --- |
| `SR/` | Authors' code with the fixes above (training: `train.py`, `trainer.py`; evaluation/inference: `test.py`) |
| `patches/reproducibility_fixes.patch` | Every change made to the authors' code |
| `notebooks/` | Colab notebooks: stage 1 (data + evaluation, executed) and stage 2 (retraining, not executed) |
| `scripts/diag_roi.py` | ROI diagnosis used for finding 2 |
| `scripts/run_train.py` | Colab-friendly wrapper around the authors' trainer |
| `results/` | Evaluation results and the ROI diagnosis |

## Citation

```bibtex
@inproceedings{shu2026adapting,
  title={Adapting Lightweight Image-based Counting Models for Video Crowd Counting},
  author={Shu, Weibo and Chan, Antoni B},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={35227--35237},
  year={2026}
}
```
