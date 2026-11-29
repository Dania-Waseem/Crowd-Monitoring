"""Quality checks for the pseudo frame pairs (run before Option B training).

    python -m srplus.check_pairs --data_root <converted> --out <dir> [--real_root baseline/SR/Dataset/FDST --real_interval 2 --real_scale 0.3333]

1. Label accuracy  : for every sampled pair, max |x + u(x) - p| (pixels) between where the pixels moved and
                     where the labels were moved. Must be far below 1 pixel.
2. Count consistency: heads in view 2 minus heads in view 1 (only heads crossing the crop border may differ).
3. Visual check    : overlays of both views with their labels (pairs_overlay.png).
4. Motion realism  : distribution of || C_post - C_pre ||_1 / mean heads for pseudo pairs, compared with real
                     consecutive frames of a video dataset in the authors' format (e.g. FDST, at the authors'
                     frame interval and resolution), when --real_root is given. Use it to tune
                     --shift_max / --elastic_amp so that pseudo motion matches real motion.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from . import data, pairs, regstats  # noqa: E402


def l1(pa, pb, dev):
    d = regstats.chf(pb, dev) - regstats.chf(pa, dev)
    return float(torch.sum(torch.norm(d, dim=2)) * regstats.CHF_TIK ** 2)


def real_pairs(root, interval, scale, crop, n, rng):
    """Consecutive frames (t, t + interval) from <root>/train_data/<clip>/*.jpg with gt_points."""
    clips = sorted(glob.glob(os.path.join(root, 'train_data', '*')))
    out = []
    for _ in range(n * 3):
        if len(out) >= n:
            break
        c = clips[rng.integers(len(clips))]
        fr = sorted(glob.glob(os.path.join(c, '*.jpg')) + glob.glob(os.path.join(c, '*.png')))
        if len(fr) <= interval:
            continue
        t = int(rng.integers(len(fr) - interval))
        w, h = Image.open(fr[t]).size
        w, h = w * scale, h * scale
        if min(w, h) < crop:
            continue
        x0, y0 = rng.uniform(0, w - crop), rng.uniform(0, h - crop)
        pts = []
        for f in (fr[t], fr[t + interval]):
            p = data.load_points(os.path.join(c, 'gt_points', os.path.basename(f)[:-4] + '.npy')) * scale
            pts.append(pairs._inside(p, x0, y0, crop))
        out.append(pts)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=300, help='pairs per dataset')
    ap.add_argument('--real_root', default=None)
    ap.add_argument('--real_interval', type=int, default=2)
    ap.add_argument('--real_scale', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    for k, v in pairs.PairConfig().to_dict().items():
        ap.add_argument(f'--{k}', type=type(v) if not isinstance(v, tuple) else float, nargs=2 if isinstance(v, tuple) else None, default=v)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    cfg = pairs.PairConfig(**{k: (tuple(getattr(a, k)) if isinstance(v, tuple) else getattr(a, k))
                              for k, v in pairs.PairConfig().to_dict().items()})
    sampler = pairs.PairSampler(cfg)
    rng = np.random.default_rng(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows, shown = [], []
    for d in data.TRAIN_SETS:
        sp = data.Split(a.data_root, d, 'train')
        for _ in range(a.n):
            i = int(rng.integers(len(sp)))
            img, pts = sp.get(i)
            s = sampler.sample(img, pts, rng, return_debug=True)
            n1, n2 = len(s['pts_pre']), len(s['pts_post'])
            rows.append(dict(dataset=d, image=i, residual_px=s['residual'], heads_view1=n1, heads_view2=n2,
                             count_diff=n2 - n1, damaged=s['damaged'], scale=s['scale'],
                             l1_per_head=l1(s['pts_pre'], s['pts_post'], dev) / max(1.0, (n1 + n2) / 2)))
            if len(shown) < 6 and n1 > 3 and _ % 50 == 0:
                shown.append((d, s))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, 'pair_checks.csv'), index=False)
    summ = t.groupby('dataset').agg(pairs=('image', 'size'), max_residual_px=('residual_px', 'max'),
                                    mean_abs_count_diff=('count_diff', lambda x: x.abs().mean()),
                                    mean_heads=('heads_view1', 'mean'), l1_per_head_median=('l1_per_head', 'median'))
    print(summ.round(4).to_string())

    fig, axs = plt.subplots(len(shown), 2, figsize=(9, 4.4 * len(shown)), squeeze=False)
    for r, (d, s) in enumerate(shown):
        for c, (v, p, ttl) in enumerate([(s['pre'], s['pts_pre'], 'view 1'), (s['post'], s['pts_post'], 'view 2')]):
            axs[r, c].imshow(v); axs[r, c].scatter(p[:, 0], p[:, 1], s=6, c='lime', edgecolors='k', linewidths=0.3)
            axs[r, c].set_title(f'{d} {ttl}: {len(p)} heads' + (' (damaged)' if c == 1 and s['damaged'] else ''), fontsize=9)
            axs[r, c].axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'pairs_overlay.png'), dpi=130); plt.close(fig)

    report = dict(config=cfg.to_dict(), max_residual_px=float(t.residual_px.max()),
                  pseudo_l1_per_head=dict(median=float(t.l1_per_head.median()), p95=float(t.l1_per_head.quantile(0.95))))
    if a.real_root:
        rp = real_pairs(a.real_root, a.real_interval, a.real_scale, cfg.crop, a.n, rng)
        rl = [l1(p0, p1, dev) / max(1.0, (len(p0) + len(p1)) / 2) for p0, p1 in rp if len(p0) + len(p1) > 0]
        report['real_l1_per_head'] = dict(median=float(np.median(rl)), p95=float(np.percentile(rl, 95)), pairs=len(rl),
                                          root=a.real_root, interval=a.real_interval, scale=a.real_scale)
        fig, ax = plt.subplots(figsize=(7, 4))
        bins = np.linspace(0, max(np.percentile(rl, 99), t.l1_per_head.quantile(0.99)), 40)
        ax.hist(rl, bins, alpha=0.6, density=True, label='real consecutive frames')
        ax.hist(t.l1_per_head, bins, alpha=0.6, density=True, label='pseudo pairs')
        ax.set_xlabel('||C_post - C_pre||_1 per head'); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(a.out, 'motion_realism.png'), dpi=130); plt.close(fig)
        ratio = report['pseudo_l1_per_head']['median'] / max(report['real_l1_per_head']['median'], 1e-12)
        report['pseudo_over_real_median'] = ratio
        print(f'median ChF change per head: pseudo {report["pseudo_l1_per_head"]["median"]:.4f} | '
              f'real {report["real_l1_per_head"]["median"]:.4f} | ratio {ratio:.2f} '
              '(about 1 = realistic; >1 pseudo motion too strong, <1 too weak)')
    with open(os.path.join(a.out, 'pair_checks.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(f"max label residual over all pairs: {report['max_residual_px']:.4f} px")


if __name__ == '__main__':
    main()
