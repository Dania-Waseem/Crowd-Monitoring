# Trained weights

| File | Model | Size | SHA-256 |
|---|---|---|---|
| `option_A_v2_best.pth` | Improved SR, Option A v2 (α = 0), best epoch 36 of 40 | 86 MB | `0888b8874070f66e81ab8f440cae0bcd4b3259682eeaeb3428f715710d8f967a` |

This is the exact checkpoint evaluated in `../results/evaluation_v2/`. Validation: score 0.174,
MAE Beijing-BRT 2.23, ShanghaiTech A 76.1, ShanghaiTech B 17.6. No retraining is needed to reproduce the results.

Use (from `improved/`):
```bash
# single image, side by side with the original SR (demo)
python -m srplus.infer --image img.jpg --model baseline=vscrowd.tar --model A=weights/option_A_v2_best.pth
# full evaluation
python -m srplus.evaluate --data_root <converted> --out runs/eval --model baseline=vscrowd.tar \
    --model A=weights/option_A_v2_best.pth --no_stress --figures
```
In Python: `from srplus import model as M; net = M.load_model('weights/option_A_v2_best.pth')`.
