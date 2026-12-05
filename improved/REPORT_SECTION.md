# Report text: improved system and comparative evaluation

Ready to paste into the report. Figure: `results/evaluation_v2/figures/method_diagram.png` (method),
`results/evaluation_v2/figures/clean_mae_pct.png` and `subsets_mae_pct.png` (results),
`results/evaluation_v2/figures/gallery_*.png` (qualitative examples). All numbers come from
`results/evaluation_v2/` (executed notebook included).

---

## Improved system

### Motivation

The failure analysis showed that the released SR model (`vscrowd`) breaks down on the new datasets, mainly on
dense crowds with small heads (W1), loss of fine detail through noise, blur, low resolution or compression (W2),
occlusion (W3), low illumination (W4) and zoomed-out views (W5). Its test MAE was 243.8 on ShanghaiTech A and
1092.8 on UCF_CC_50, i.e. it missed most people in dense scenes. We therefore keep SR's network and loss, and change
what the model is trained on, so that every improvement can be traced to a specific weakness.

### Method

Figure X (`method_diagram.png`) summarises the pipeline.

1. **Starting point and network.** The SR network (VGG19-BN backbone, density-map head at 1/8 resolution; the count
   is the sum of the map) is initialised from the released `vscrowd` weights and fine-tuned end to end.
2. **Training data.** The training splits of ShanghaiTech A, ShanghaiTech B and Beijing-BRT, sampled equally. While
   checking the data we found that 430 of 720 Beijing-BRT training/validation images had no annotations after
   conversion and were treated as empty scenes; these images are skipped. UCF_CC_50 has no training split and is
   used only as an unseen test domain.
3. **Targeted augmentation** (one mechanism per weakness), on 256 × 256 crops with random flips:
   * W1/W5: scale jitter, log-uniform in 0.7–1.6×, biased towards enlarging small heads;
   * W2: Gaussian noise, blur, low resolution (1.5–4× down/up-sampling) or JPEG compression (quality 10–60), one or
     two at a time, applied to 80 % of the samples;
   * W3: grey rectangles covering 5–25 % of the crop (20 % of samples); heads under them are removed from the labels
     so the model is not asked to count invisible people;
   * W4: darkening down to 0.15× brightness.
4. **Loss.** SR's characteristic-function loss (ChfL) against the ground truth. We compared two variants that differ
   only in the loss: **Option A** (α = 0, ChfL only) and **Option B** (ChfL + 0.8 × SR's motion-tolerant regulariser,
   applied to pseudo frame pairs built from still images by a small known motion). Option A scored better on
   validation in our first run and is the final model; Option B is reported as an ablation.
5. **Model selection.** Adam, learning rate 1e-5, weight decay 1e-4, 40 epochs. The epoch is selected on the
   validation splits only, with score = mean of clean and stressed normalised MAE, so the test sets are never used for
   any decision. (The released checkpoints were selected on their test sets.)
6. **Gated test-time upscaling (TTA).** Enlarging helps dense images and hurts sparse ones, so an image is re-run at
   1.5× or 2× only when its predicted density exceeds a threshold τ calibrated on validation. Every model is reported
   with and without it.

## Training

Option A was trained on a Colab Tesla T4 for 40 epochs (about one hour). The validation score fell from 0.446
(`vscrowd`) to 0.174 (best epoch 36); validation MAE fell from about 370 to 76.1 on ShanghaiTech A and from about 32
to 17.6 on ShanghaiTech B, with 2.23 on Beijing-BRT. Checkpoints were saved every epoch, so interrupted sessions resume.

## Comparative evaluation

All models are evaluated on the same md5-verified test sets. Our baseline numbers reproduce the failure analysis
(4/4 checks within 1 %), so the comparison is like for like.

**Table X. Test MAE (lower is better).**

| model | Beijing-BRT | ShanghaiTech B | ShanghaiTech A | UCF_CC_50 |
|---|---|---|---|---|
| SR baseline (`vscrowd`) | 2.33 | 30.33 | 243.77 | 1092.83 |
| SR baseline + TTA | 2.33 | 30.33 | 240.85 | 1070.09 |
| **Improved SR (Option A)** | **2.10** | **16.75** | **67.70** | **402.04** |
| change | −10.0 % | −44.8 % | −72.2 % | −63.2 % |
| images with lower error | 45.7 % | 84.2 % | 89.0 % | 94.0 % |

A paired one-sided Wilcoxon test on per-image absolute errors (Holm-corrected) shows the improvement is significant
on ShanghaiTech B, ShanghaiTech A and UCF_CC_50 (p < 0.001). On Beijing-BRT the error drops by 10 %, but the
difference is not significant (p = 0.80): the baseline was already accurate on this sparse dataset. The largest gain is
on UCF_CC_50, which was never seen in training, so the model generalises to new dense scenes rather than memorising
the training sets.

TTA gives the baseline only a small, non-significant gain on the densest sets (−1.2 % on ShanghaiTech A, −2.1 % on
UCF_CC_50). For the improved model the gate never fires, because fine-tuning already removed the undercounting of
small heads that upscaling was meant to correct. The whole improvement therefore comes from the fine-tuning.

**Table Y. Challenging subsets (MAE).**

| dataset | subset | baseline | improved |
|---|---|---|---|
| ShanghaiTech A | dense third / worst decile | 518.9 / 593.3 | 123.7 / 141.9 |
| ShanghaiTech B | dense third / worst decile | 71.0 / 134.6 | 36.7 / 56.6 |
| UCF_CC_50 | dense third / worst decile | 2164.7 / 1725.7 | 713.8 / 1057.3 |
| Beijing-BRT | dense third / worst decile | 3.92 / 5.49 | 2.54 / 3.56 |
| Beijing-BRT | sparse third / evening | 1.05 / 1.48 | 1.93 / 1.66 |

The improved model is better on every dense and worst-case subset, which are the cases the failure analysis
identified as most severe. Its remaining weakness is a slight overcount on the sparsest and evening Beijing-BRT
images (about one person per image).

**Preservation on the paper's benchmarks (MAE).**

| model | Mall | FDST | UCSD | Venice |
|---|---|---|---|---|
| paper's dedicated checkpoints (unchanged) | 1.43 | 1.27 | 0.76 | 8.35 |
| `vscrowd` (starting point) | 7.16 | 2.87 | 6.24 | 26.92 |
| improved SR | 5.81 | 3.05 | 8.14 | 21.17 |

The paper's reported results come from dataset-specific checkpoints that we do not modify, so they are fully
preserved. Compared with its own starting point, the improved model is better on Mall (−19 %) and Venice (−21 %)
and somewhat worse on FDST (+6 %) and UCSD (+31 %), two small, sparse, low-resolution scenes. This is the expected
trade-off of adapting a general model towards dense crowds.

### Limitations

* One training run per option; the variance across seeds was not measured.
* The stress-test comparison (7 corruptions × 3 levels) was not re-run for the final model because of the GPU budget;
  robustness to image damage is reflected only in the stressed half of the validation score.
* Beijing-BRT was trained on 232 labelled images because part of the annotations were missing.
* Option B's pseudo frame pairs imitate camera motion and image damage, not people walking independently.
