# Training results (step 7)

Files copied from the Colab run folders (`MyDrive/SR_improved/option_A|option_B`). The trained weights (`best.pth`,
about 80 MB each) stay on Drive and are not stored in git.

| | vscrowd (start) | Option A (α = 0) | Option B (α = 0.8) |
|---|---|---|---|
| best epoch (1-based) | – | 76 | 38 |
| validation score (lower = better) | 0.843 | **0.447** | 0.494 |
| clean nMAE | 0.830 | **0.421** | 0.469 |
| stressed nMAE | 0.856 | **0.474** | 0.519 |
| val MAE ShanghaiTech A | 370.5 | **89.7** | 118.7 |
| val MAE ShanghaiTech B | 32.5 | **15.3** | 17.4 |
| val MAE Beijing-BRT | 8.7 | **5.4** | 5.8 |
| TTA gate τ (density per 10k px), factor | – | 0.590, ×1.5 | 3.277, ×1.5 |

Both runs: 100 epochs on a Tesla T4, about 80 s per epoch (about 2.25 h).

Notes:
* `summary.json` stores the best epoch 0-based (A: 75 = epoch 76 in the log).
* Option B was resumed after a Colab disconnect, so its `hours` field only covers the last session. `train.py` now
  reports `train_hours` (sum of epoch times) and `session_hours` separately.
* The validation curve is noisy on ShanghaiTech A (60 images); selection on the validation score avoids picking a
  late, overfitted epoch.
* These are validation numbers. Test-set results come from `srplus.evaluate` (Comparative_Evaluation notebook).
