"""Performance preservation on the paper's benchmarks (Mall, FDST, UCSD, Venice).

    python -m srplus.preserve --out <dir> --model baseline=<vscrowd.tar> --model A=<...> --model B=<...> \
        [--reference MALL=<mall.tar> ...]

The improved models start from `vscrowd`, so the question is whether fine-tuning on the new still-image
datasets damaged what `vscrowd` could already do on video benchmarks. Every model is run through the
authors' own evaluation path (the settings hard-coded in baseline/SR/test.py, the authors' data loaders and
Val_Functions.val_img_pure), so the numbers are directly comparable with baseline/results/. The ROI fix is on
by default (SR_ROI_FIX=1), as in the reproduction.

The processed datasets must be in baseline/SR/Dataset/<NAME>/ (extract processed/<NAME>.tar from the
SR_reproducibility Drive folder). Needs a GPU (the authors' evaluation calls .cuda()).
"""
import argparse
import json
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader as _DL

from . import paths
from . import model as M

SETTINGS = {  # exactly the branches of baseline/SR/test.py
    'MALL': dict(with_roi=False, is_gray=False, img_size=None),
    'FDST': dict(with_roi=False, is_gray=False, img_size=(640, 360)),
    'UCSD': dict(with_roi=True, is_gray=True, img_size=(720, 480)),
    'VENICE': dict(with_roi=True, is_gray=False, img_size=None),
}


def evaluate(net, name, workers=2):
    import trainer
    from Utils.trainer_factory import Val_Functions

    def capped(*a, **k):
        k['num_workers'] = min(k.get('num_workers', 0), workers)
        return _DL(*a, **k)
    trainer.DataLoader = capped
    params = dict(datahandler='h_img', batch_size=4, **SETTINGS[name])
    cwd = os.getcwd()
    os.chdir(paths.SR_DIR)          # the authors' paths are relative to baseline/SR
    try:
        dl = trainer.dataloader_parser(params, name, {'test': ('test', 'test')}, num_workers_for_test=workers,
                                       pin_memory_for_test=False)
        mae, mse = Val_Functions.val_img_pure(net, dl['test'], sample_interval=8)
    finally:
        os.chdir(cwd)
    return float(mae), float(mse)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', action='append', required=True, help='name=checkpoint')
    ap.add_argument('--reference', action='append', default=[], help='DATASET=dedicated checkpoint (optional)')
    ap.add_argument('--datasets', default='MALL,FDST,UCSD,VENICE')
    ap.add_argument('--no_roi_fix', action='store_true')
    a = ap.parse_args(argv)
    assert torch.cuda.is_available(), 'the authors evaluation code needs a GPU'
    os.environ['SR_ROI_FIX'] = '0' if a.no_roi_fix else '1'
    os.makedirs(a.out, exist_ok=True)
    rows = []
    names = [d for d in a.datasets.split(',') if d]
    missing = [d for d in names if not os.path.isdir(os.path.join(paths.SR_DIR, 'Dataset', d, 'test_data'))]
    if missing:
        raise FileNotFoundError(f'processed datasets missing in baseline/SR/Dataset: {missing}')
    for spec in a.model:
        name, path = spec.split('=', 1)
        net = M.load_model(path, 'cuda')
        for d in names:
            mae, mse = evaluate(net, d)
            rows.append(dict(dataset=d, model=name, MAE=mae, MSE=mse))
            print(f'{d:7s} {name:12s} MAE {mae:8.3f}  MSE {mse:8.3f}', flush=True)
    for spec in a.reference:
        d, path = spec.split('=', 1)
        mae, mse = evaluate(M.load_model(path, 'cuda'), d.upper())
        rows.append(dict(dataset=d.upper(), model='dedicated checkpoint', MAE=mae, MSE=mse))
    t = pd.DataFrame(rows)
    base = t[t.model == 'baseline'].set_index('dataset').MAE
    t['MAE_change_vs_baseline_pct'] = [100 * (m / base[d] - 1) if d in base else None for m, d in zip(t.MAE, t.dataset)]
    t.round(4).to_csv(os.path.join(a.out, 'preservation.csv'), index=False)
    print('\n' + t.pivot(index='model', columns='dataset', values='MAE').round(3).to_string())
    with open(os.path.join(a.out, 'preservation_config.json'), 'w') as f:
        json.dump(vars(a), f, indent=1)


if __name__ == '__main__':
    main()
