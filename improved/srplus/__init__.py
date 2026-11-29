"""Improved system for the SR baseline (Shu & Chan, CVPR 2026).

Modules
-------
paths       locate the authors' code (baseline/SR) and the shared helpers (failure_analysis/common.py)
model       build / load the SR counting network, single-image prediction, gated test-time upscaling
data        read the converted datasets (<split>/<seq>/000001.jpg + gt_points/000001.npy)
pairs       targeted augmentation and pseudo frame pairs (exact point transforms)
regstats    estimate the SR regulariser statistics (epsilon*, Lambda) from pseudo pairs
train       fine-tuning script (Option A: alpha = 0, Option B: alpha = 0.8 with pseudo pairs)
evaluate    baseline vs improved on test sets, challenging subsets and stress copies
preserve    baseline vs improved on the paper's benchmarks (Mall, FDST, UCSD, Venice)
infer       single-image inference and side-by-side visualisation for the demo
check_pairs quality checks for the pseudo pairs (point accuracy, visual overlay, motion statistics)
"""
