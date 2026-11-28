# Crowd-Monitoring

Computer Vision project (Fall 2026), domain **Security & Surveillance**, sub-domain **Crowd monitoring**:
crowd counting and density estimation in public spaces, crowd-flow analysis, and alerts for abnormal
crowd behaviour.

## Baseline paper

Weibo Shu and Antoni B. Chan, *Adapting Lightweight Image-based Counting Models for Video Crowd Counting*,
CVPR 2026, pp. 35227–35237. Official code: <https://github.com/wbshu/SR> (MIT licence).

## Repository structure

| Folder | Contents |
| --- | --- |
| [`baseline/`](baseline/) | Reproducibility of the baseline paper: the authors' code (training, evaluation and inference scripts) with documented fixes, our notebooks, scripts and results |

## Results at a glance (reproducibility)

Released checkpoints evaluated with the authors' `test.py` on a Colab T4 (MAE / MSE, lower is better):

| Dataset | Ours | Paper (Table 5) |
| --- | --- | --- |
| Mall | 1.428 / 1.826 | 1.43 / 1.82 |
| FDST | 1.270 / 1.613 | 1.27 / 1.61 |
| UCSD | 0.756 / 0.988 * | 0.75 / 0.97 |
| Venice | 8.351 / 10.694 * | 8.2 / 10.5 |

\* with the ROI-mask fix; the released code gives 0.970 / 1.236 (UCSD) and 9.545 / 12.560 (Venice).
Details in [`baseline/README.md`](baseline/README.md).
