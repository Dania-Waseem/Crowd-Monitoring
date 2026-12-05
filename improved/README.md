# Improved system

The improved system keeps the baseline paper's model and training method (SR, Shu & Chan, CVPR 2026) and adapts it
to the weaknesses found in [`../failure_analysis/`](../failure_analysis/) (`results/weakness_handoff.json`):

| Weakness (failure analysis) | Tier | What the improved system does |
|---|---|---|
| W1 dense crowds / small heads | primary | fine-tune on dense new-domain data (ShanghaiTech A/B); scale jitter biased towards enlarging; gated test-time upscaling for dense images |
| W2 loss of fine detail (noise, blur, low resolution, JPEG) | primary | one view of every training pair is damaged; in Option B, SR's regulariser also penalises predictions that change between the clean and the damaged view |
| W3 occlusion | secondary | grey-rectangle occlusion in training; heads under the rectangles are removed from the labels |
| W4 low illumination | minor | darkening down to ×0.15 in training |
| W5 zoomed-out view | minor | same mechanism as W1 (scale jitter, test-time upscaling) |

## Two options, one controlled difference

Both start from the released `vscrowd` checkpoint and train on the training splits of ShanghaiTech A, ShanghaiTech B and
Beijing-BRT with identical data, augmentation, optimiser and model selection. Only the loss differs:

| | Loss | Paper reference |
|---|---|---|
| **Option A** | ground-truth characteristic-function (ChF) loss on both views, α = 0 | the paper's "baseline (α = 0)" row (Table 3) |
| **Option B** | ChF loss + 0.8 × SR's motion-tolerant regulariser between the views (Eq. 13) | the full SR method |

**Why pseudo pairs?** SR's regulariser compares the predictions for two consecutive video frames. The new datasets are
still images (Beijing-BRT frames are seconds to days apart), so each training crop is turned into a pair:

* view 2 = view 1 after a small, smooth, known motion field (global shift up to 4 px plus local elastic displacement up
  to 3 px), like a camera seeing the scene a moment later;
* the same displacement field moves the head labels, so view 2's labels are exact by construction. They are verified
  by `srplus.check_pairs`: label residual below 1e-4 px, and an independent blob-centroid test shows that the warp
  adds no measurable error;
* the crop is cut from a larger region with a margin wider than the largest displacement, so no empty or mirrored
  border (with unlabeled heads) enters the crop;
* one view may additionally get noise, blur, low resolution, JPEG or darkening. The regulariser then penalises
  predictions that change because of image damage (W2), not only because of motion.

ε\* (95th percentile of ‖C_post − C_pre‖₁, the paper's "slightly modified" Eq. 3) and Λ (fitted to S(w) with the
authors' `fit_lambda`, Eq. 11–12) are estimated from the pseudo pairs with the authors' code. As a sanity check, the
fitted Λ corresponds to a motion standard deviation of about 3–3.5 px, which matches the motion used to build the
pairs. The pseudo motion can also be compared with real consecutive FDST frames (`check_pairs --real_root`).

**Limitation (to state in the report):** pseudo pairs imitate camera motion, small local motion and changes in image
quality. They cannot make individual people walk in different directions as real video does.

## Model selection and test-time upscaling

* The best epoch is chosen on the **validation splits only**: score = mean of clean nMAE and stressed nMAE (one
  moderate corruption per validation image, fixed seeds), where nMAE = mean over SHA/SHB/BRT of MAE / mean count.
  The test sets are never used for selection. The released baseline checkpoints were selected on the test set
  (`../baseline/README.md`, finding 4).
* **Gated TTA**: enlarging helps dense scenes and hurts sparse ones (failure analysis, scale asymmetry). So an image
  is re-run at ×1.5 or ×2 only when the first-pass predicted density exceeds a threshold τ, calibrated on the
  validation splits (`gate.json`). Every model is reported with and without it ("+TTA"), and the baseline gets its
  own gate, so the effect of TTA can be separated from the effect of fine-tuning.
* UCF_CC_50 has no training split. It is never used for training or calibration, so it is an unseen test domain.

## Folder contents

| Path | Contents |
|---|---|
| `srplus/model.py` | network construction and loading without download, CPU-capable prediction identical to the authors' evaluation, gated TTA |
| `srplus/data.py` | reader for the converted datasets, challenging subsets, test-set md5 check |
| `srplus/pairs.py` | targeted augmentation and pseudo pairs (exact point transforms) |
| `srplus/regstats.py` | ε\* and Λ from pseudo pairs; builds the authors' loss (`V_Chf_L2`, `V_Chf_reg`, `V_reg_comp`) |
| `srplus/train.py` | fine-tuning (Option A / B), resumable, validation-based selection, gate calibration |
| `srplus/check_pairs.py` | pseudo-pair quality checks (label accuracy, counts, overlay, motion realism) |
| `srplus/evaluate.py` | evaluation on the new datasets: test sets, subsets, stress copies, significance, before/after scorecard |
| `srplus/preserve.py` | preservation check on the paper's benchmarks (Mall, FDST, UCSD, Venice) via the authors' evaluation path |
| `srplus/figures.py` | comparison figures and the qualitative before/after gallery |
| `srplus/infer.py` | single-image side-by-side comparison for the demo |
| `notebooks/Option_A_ChfL_finetune.ipynb` | Colab: train Option A |
| `notebooks/Option_B_SR_pseudo_pairs.ipynb` | Colab: check pairs, train Option B |
| `notebooks/Comparative_Evaluation.ipynb` | Colab: comparative evaluation (all comparisons, preservation, figures) |

The baseline code in `../baseline/SR/` is imported, not copied or modified: model, ChF loss, regulariser, density
maps and `fit_lambda` are the authors' functions. The stress corruptions come from `../failure_analysis/common.py`.

## How to run

### Colab (recommended)
1. Add the shared `SR_Part2` folder (converted data, checkpoints) to your Drive as a shortcut. For the preservation
   check, also add `SR_reproducibility`.
2. Run `Option_A_ChfL_finetune.ipynb` and `Option_B_SR_pseudo_pairs.ipynb` (they can run in parallel on different
   accounts). Each writes `best.pth`, `gate.json`, `history.csv` and `config.json` to `MyDrive/SR_improved/option_X`.
3. Put both run folders in one account and run `Comparative_Evaluation.ipynb`.

### Command line (from `improved/`)
```bash
pip install -r ../baseline/requirements.txt matplotlib
python -m srplus.check_pairs --data_root <converted> --out runs/pair_checks
python -m srplus.train --option A --data_root <converted> --init vscrowd.tar --out runs/A
python -m srplus.train --option B --data_root <converted> --init vscrowd.tar --out runs/B
python -m srplus.evaluate --data_root <converted> --out runs/eval --model baseline=vscrowd.tar \
    --model A=runs/A/best.pth --model B=runs/B/best.pth --calibrate_baseline_gate --figures
python -m srplus.preserve --out runs/eval --model baseline=vscrowd.tar --model A=runs/A/best.pth --model B=runs/B/best.pth
python -m srplus.infer --image img.jpg --points gt.npy --model baseline=vscrowd.tar --model B=runs/B/best.pth --stress noise 25
```
`<converted>` is `SR_Part2/converted` (layout `<DATASET>/<split>_data/<split>_001/000001.jpg` + `gt_points/000001.npy`).

## Outputs of the evaluation

| File | Contents |
|---|---|
| `clean_summary.csv`, `clean_per_image.csv` | MAE, RMSE, bias, pred/true, MAE % of mean count per dataset and model |
| `subsets_summary.csv` | the same on dense_third, sparse_third, worst_decile, brt_evening |
| `stress_summary.csv`, `stress_per_image.csv` | every stress condition and level, with MAE change and extra people missed |
| `significance_clean.csv`, `significance_stress.csv` | paired one-sided Wilcoxon (improved vs baseline per image), Holm-corrected |
| `weakness_scorecard_before_after.csv` | the failure analysis scorecard recomputed for every model |
| `baseline_reproduction_check.csv` | baseline numbers against `../failure_analysis/results` (must agree within 1%) |
| `preservation.csv` | Mall, FDST, UCSD, Venice for every model (and the dedicated released checkpoints) |
| `figures/` | clean and subset bars, stress curves, before/after scorecard, worst-case gallery |

## Deviations from the paper (documented on purpose)

* Frame pairs are pseudo pairs built from still images (see above), not consecutive video frames.
* ε\* and Λ are estimated on training crops of the pseudo pairs, per dataset, instead of on full frames per video clip.
* Fine-tuning starts from the released `vscrowd` weights instead of the ImageNet/NWPU initialisation, as the project
  workflow requires.
* Model selection uses the validation split. The authors' code evaluates on the test set every epoch.
