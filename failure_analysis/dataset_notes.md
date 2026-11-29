# Dataset notes

## Data sources
| Dataset | Source | Role |
|---|---|---|
| ShanghaiTech Part A and B | Zhang et al., CVPR 2016 (github.com/desenzhou/ShanghaiTechDataset) | new test domain; train splits for fine-tuning |
| UCF_CC_50 | Idrees et al., CVPR 2013 (crcv.ucf.edu/data/ucf-cc-50/) | extreme-density stress case |
| Beijing-BRT | github.com/XMU-smartdsp/Beijing-BRT-dataset | sparse surveillance, real lighting changes |
| Baseline checkpoints | github.com/wbshu/SR releases | models under test |

## Size and format
| Dataset | Test images | Train images | People per test image (mean / min / max) | Resolution | Format |
|---|---|---|---|---|---|
| ShanghaiTech A | 182 | 300 | 433.9 / TODO / TODO | varies | JPEG + .mat head points |
| ShanghaiTech B | 316 | 400 | 124.1 / TODO / TODO | 768 x 1024 | JPEG + .mat head points |
| UCF_CC_50 | 50 | none (5 folds) | 1279.5 / 96 / 4633 | varies | JPEG + .mat head points |
| Beijing-BRT | 560 | 720 | TODO | 640 x 360 | JPEG + .mat head points |

Fill the TODO values from `results/dataset_statistics.csv` and `results/annotation_report.csv`.

## Preprocessing steps (`Data_Preparation.ipynb`)
1. Convert every dataset to one format: `<split>/<sequence>/000001.jpg` plus `gt_points/000001.npy` (head points as x, y).
2. Test images are copied byte for byte. Only grayscale images are re-saved as RGB. UCF_CC_50 images above 2048 px on the long side would be resized, with points rescaled (see the `scale` column in `results/manifest.csv`).
3. Annotation checks on every image: points outside the image, duplicate points, non-finite points, point count against the file's own count, grayscale images (`results/annotation_report.csv`). Test annotations are only reported, never edited. Training annotations drop out-of-image and duplicate points.
4. Splits: 80/20 train/validation, balanced by crowd size (every fifth image by count goes to validation): ShanghaiTech A 240/60, ShanghaiTech B 320/80, Beijing-BRT 576/144. UCF_CC_50 has 5 folds balanced by crowd size (column `fold`).
5. Test-set fingerprints (md5) are stored and re-checked before every analysis.

## Conditions and edge cases curated to expose limitations
Synthetic stress copies of every test image (never saved over the originals; seeded):

| Condition | Levels | Real-world analogue |
|---|---|---|
| darkening (brightness factor) | 0.5, 0.3, 0.15 | dusk, night, backlight |
| Gaussian noise (sigma) | 10, 25, 50 | cheap sensors, low light |
| Gaussian blur (kernel) | 5, 11, 21 | defocus, motion |
| low resolution (downscale factor) | 2, 4, 8 | distant or low-quality cameras |
| JPEG quality | 30, 15, 5 | heavy compression |
| occlusion (area covered) | 10%, 25%, 40% | poles, vehicles, overlap |
| scale (resize factor) | 0.5, 0.75, 1.5 | camera distance or zoom |

Natural variation also analysed: crowd density (ShanghaiTech A and B, UCF_CC_50, Beijing-BRT), time of day and camera (Beijing-BRT), image brightness and sharpness.

## Targeted augmentation (for the improvement step)
`common.train_augment` applies random flip, scale jitter, darkening, noise, blur, low resolution, JPEG compression and occlusion to **training images only**.

## Ethical and legal considerations
- All datasets are public research datasets used for coursework. Check each dataset's licence on its page before any reuse (some restrict use to non-commercial research).
- The images show real people. The repository does not redistribute the images; it contains only derived tables and figures with a small number of example frames.
- No new personal data was collected.
- Head-point annotations are not person-identifying; no faces are analysed or stored separately.
