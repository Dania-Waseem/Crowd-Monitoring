# Comparative evaluation, final run

Model: **Option A v2** (ChfL fine-tuning of `vscrowd` with targeted augmentation, α = 0), retrained after
the Beijing-BRT label fix (images without annotations are skipped). Baseline: the released `vscrowd`
checkpoint, unchanged. `Comparative_Evaluation_run.ipynb` is the executed notebook with all outputs;
`figures/` holds the figures it produced. The evaluated weights are in `../../weights/option_A_v2_best.pth`. Stress tests (`RUN_STRESS`) and Option B v2 were not run.

## Training (Option A v2)

40 epochs on a Tesla T4 (about one hour). Best validation score 0.174 at epoch 36
(vscrowd at the start: 0.446).

| validation MAE | vscrowd | Option A v2 |
|---|---|---|
| Beijing-BRT | – | 2.23 |
| ShanghaiTech A | 370 | 76.1 |
| ShanghaiTech B | 32 | 17.6 |

## Test sets (MAE, lower is better)

| model | Beijing-BRT | ShanghaiTech B | ShanghaiTech A | UCF_CC_50 |
|---|---|---|---|---|
| baseline | 2.33 | 30.33 | 243.77 | 1092.83 |
| baseline + TTA | 2.33 | 30.33 | 240.85 | 1070.09 |
| **Option A** | **2.10** | **16.75** | **67.70** | **402.04** |
| change vs baseline | −10.0 % | −44.8 % | −72.2 % | −63.2 % |
| images improved | 45.7 % | 84.2 % | 89.0 % | 94.0 % |
| significant (Wilcoxon, Holm) | no (p = 0.80) | yes | yes | yes |

* The baseline reproduces the failure-analysis numbers (4/4 checks within 1 %).
* The test-time upscaling gate never fires for Option A (A + TTA = A), so the gain comes from the fine-tuning.
  For the baseline, TTA helps only slightly on the dense sets (SHA −1.2 %, UCF −2.1 %, not significant).

## Challenging subsets (MAE)

| dataset | subset | baseline | Option A |
|---|---|---|---|
| Beijing-BRT | evening | 1.48 | 1.66 |
| | dense third | 3.92 | 2.54 |
| | sparse third | 1.05 | 1.93 |
| | worst decile | 5.49 | 3.56 |
| ShanghaiTech A | dense third | 518.87 | 123.67 |
| | sparse third | 64.26 | 23.07 |
| | worst decile | 593.27 | 141.93 |
| ShanghaiTech B | dense third | 70.96 | 36.67 |
| | sparse third | 5.17 | 2.99 |
| | worst decile | 134.58 | 56.60 |
| UCF_CC_50 | dense third | 2164.72 | 713.78 |
| | sparse third | 292.60 | 71.69 |
| | worst decile | 1725.70 | 1057.28 |

Option A improves every dense and worst-case subset. On Beijing-BRT it slightly overcounts the sparse and
evening images (the remaining weakness).

## Preservation on the paper's benchmarks (MAE)

| model | Mall | FDST | UCSD | Venice |
|---|---|---|---|---|
| dedicated checkpoints (paper, unchanged) | 1.43 | 1.27 | 0.76 | 8.35 |
| vscrowd (starting point) | 7.16 | 2.87 | 6.24 | 26.92 |
| Option A | 5.81 | 3.05 | 8.14 | 21.17 |
| change vs vscrowd | −18.9 % | +6.1 % | +30.5 % | −21.4 % |

The paper's results come from the dataset-specific checkpoints, which are not modified, so they are fully
preserved. Compared with its own starting point, Option A improves Mall and Venice and loses some accuracy
on FDST and UCSD (both small, sparse, low-resolution scenes).
