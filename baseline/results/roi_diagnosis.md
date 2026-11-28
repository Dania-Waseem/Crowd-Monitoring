# ROI diagnosis (output of `scripts/diag_roi.py`, Tesla T4)

Each row re-runs the authors' UCSD / Venice evaluation, changing one thing. Row A reproduces `test.py`.
Last column: mean(predicted − ground truth) per frame; negative = under-counting.

## UCSD (checkpoint epoch 370, 1200 test frames, paper MAE 0.75)

| Variant | MAE | MSE (RMSE) | mean(pred − gt) |
| --- | --- | --- | --- |
| A. authors' pipeline (= test.py) | 0.970 | 1.236 | −0.703 |
| B. prediction mask: float zoom ≥ 0.5 | **0.756** | **0.988** | −0.195 |
| C. prediction mask: nearest-neighbour zoom | 0.773 | 1.009 | −0.250 |
| D. no ROI on prediction (whole map) | 20.894 | 21.087 | 20.894 |
| E. image resize NEAREST | 1.123 | 1.422 | −0.093 |
| E. image resize BILINEAR | 1.238 | 1.521 | −1.116 |
| E. image resize BICUBIC (PIL default) | 0.970 | 1.236 | −0.703 |
| E. image resize LANCZOS | 1.024 | 1.300 | −0.779 |

## Venice (checkpoint epoch 51, 87 test frames, paper MAE 8.2)

| Variant | MAE | MSE (RMSE) | mean(pred − gt) |
| --- | --- | --- | --- |
| A. authors' pipeline (= test.py) | 9.545 | 12.560 | −6.356 |
| B. prediction mask: float zoom ≥ 0.5 | **8.351** | **10.694** | −1.552 |
| C. prediction mask: nearest-neighbour zoom | 8.354 | 10.703 | −1.563 |
| D. no ROI on prediction (whole map) | 46.588 | 55.860 | 44.872 |
| E. GT = all dots, no ROI on prediction | 46.588 | 55.860 | 44.872 |

**Conclusion:** the gap comes from how the ROI mask is resized before masking the predicted density
map. `scipy.ndimage.zoom(order=1)` applied to a boolean mask shrinks it (identical behaviour in SciPy
1.7.3 to 1.18.1), so predictions near the ROI border are dropped. Resizing the mask as float and
rounding at 0.5 (row B) reproduces Table 5 of the paper.
