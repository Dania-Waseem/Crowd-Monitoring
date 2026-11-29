"""Figures for the report and slides, drawn from the CSV files written by srplus.evaluate."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, model as M  # noqa: E402
import common  # noqa: E402

FAMILY = {'baseline': ('#636363', '#bdbdbd'), 'A': ('#1f77b4', '#9ecae1'), 'B': ('#d62728', '#fc9272')}
EXTRA = [('#2ca02c', '#a1d99b'), ('#9467bd', '#cbc9e2'), ('#ff7f0e', '#fdd0a2')]


def _colors(models):
    """Same colour family for a model and its +TTA variant (dark = plain, light = +TTA)."""
    out, extra = {}, iter(EXTRA * 4)
    fam = {}
    for m in models:
        base = m[:-4] if m.endswith('+TTA') else m
        if base not in fam:
            fam[base] = FAMILY.get(base) or next(extra)
        out[m] = fam[base][1 if m.endswith('+TTA') else 0]
    return out


def _save(fig, out, name):
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'figures', name), dpi=150, bbox_inches='tight'); plt.close(fig)


def clean_bars(out):
    s = pd.read_csv(os.path.join(out, 'clean_summary.csv'))
    models, ds = list(dict.fromkeys(s.model)), [d for d in data.TEST_SETS if d in set(s.dataset)]
    col = _colors(models)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        v = [s[(s.model == m) & (s.dataset == d)].MAE_pct_of_mean.values[0] for d in ds]
        b = ax.bar(np.arange(len(ds)) + k * w, v, w, label=m, color=col[m])
        ax.bar_label(b, fmt='%.0f', fontsize=7)
    ax.set_xticks(np.arange(len(ds)) + 0.4 - w / 2); ax.set_xticklabels([data.LABEL[d] for d in ds])
    ax.set_ylabel('MAE as % of mean true count'); ax.set_title('Clean test sets: baseline vs improved'); ax.legend(fontsize=8)
    _save(fig, out, 'clean_mae_pct.png')


def subset_bars(out):
    s = pd.read_csv(os.path.join(out, 'subsets_summary.csv'))
    if s.empty:
        return
    models = list(dict.fromkeys(s.model)); col = _colors(models)
    keys = list(dict.fromkeys(zip(s.dataset, s.subset)))
    fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(keys)), 4.5))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        v = [s[(s.model == m) & (s.dataset == d) & (s.subset == t)].MAE_pct_of_mean.values[0] for d, t in keys]
        ax.bar(np.arange(len(keys)) + k * w, v, w, label=m, color=col[m])
    ax.set_xticks(np.arange(len(keys)) + 0.4 - w / 2); ax.set_xticklabels([f'{d}\n{t}' for d, t in keys], fontsize=8)
    ax.set_ylabel('MAE as % of mean true count'); ax.set_title('Challenging subsets'); ax.legend(fontsize=8)
    _save(fig, out, 'subsets_mae_pct.png')


def stress_curves(out):
    p = os.path.join(out, 'stress_summary.csv')
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    models = list(dict.fromkeys(s.model)); col = _colors(models)
    for d in [x for x in data.TEST_SETS if x in set(s.dataset)]:
        fig, axs = plt.subplots(2, 4, figsize=(20, 8)); axs = axs.ravel()
        for ax, kind in zip(axs, common.STRESS):
            for m in models:
                x = s[(s.dataset == d) & (s.model == m) & (s.kind == kind)]
                order = {float(l): i for i, l in enumerate(common.STRESS[kind])}   # mild -> strong
                x = x.assign(o=x.level.map(order)).sort_values('o')
                c0 = s[(s.dataset == d) & (s.model == m) & (s.kind == 'clean')].MAE.values
                ls = '--' if m.endswith('+TTA') else '-'
                ax.plot(['clean'] + [f'{l:g}' for l in x.level], list(c0) + list(x.MAE), ls, marker='o', color=col[m], label=m)
            ax.set_title(kind); ax.set_ylabel('MAE')
        axs[-1].axis('off'); axs[0].legend(fontsize=8)
        fig.suptitle(f'{data.LABEL[d]}: MAE under stress, baseline vs improved')
        _save(fig, out, f'stress_curves_{d}.png')


def scorecard_bars(out):
    p = os.path.join(out, 'weakness_scorecard_before_after.csv')
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    models = list(dict.fromkeys(s.model)); col = _colors(models)
    ws = list(dict.fromkeys(s.weakness))
    fig, axs = plt.subplots(1, 2, figsize=(16, 4.5))
    for ax, metric in zip(axs, ['people missed, moderate (%)', 'people missed, strongest (%)']):
        h = 0.8 / len(models)
        for k, m in enumerate(models):
            v = [s[(s.model == m) & (s.weakness == w)][metric].values[0] for w in ws]
            ax.barh(np.arange(len(ws)) + k * h, v, h, label=m, color=col[m])
        ax.set_yticks(np.arange(len(ws)) + 0.4 - h / 2); ax.set_yticklabels(ws); ax.invert_yaxis()
        ax.set_xlabel(metric); ax.axvline(0, color='k', lw=0.8)
    axs[0].legend(fontsize=8); fig.suptitle('Weakness scorecard before and after (lower = fewer people missed)')
    _save(fig, out, 'weakness_scorecard_before_after.png')


def gallery(out, data_root, variants, k=4):
    """For each test set: the k images with the largest baseline error, with baseline and improved density maps."""
    pi = pd.read_csv(os.path.join(out, 'clean_per_image.csv'))
    show = [v for v in variants if not v.name.endswith('+TTA')]
    for d in [x for x in data.TEST_SETS if x in set(pi.dataset)]:
        sp = data.Split(data_root, d, 'test')
        b = pi[(pi.dataset == d) & (pi.model == 'baseline')].assign(ae=lambda x: (x.pred - x.true).abs()).nlargest(k, 'ae')
        fig, axs = plt.subplots(k, 1 + len(show), figsize=(4.2 * (1 + len(show)), 3.4 * k), squeeze=False)
        for r, idx in enumerate(b.idx):
            img, pts = sp.get(int(idx))
            axs[r, 0].imshow(img); axs[r, 0].scatter(pts[:, 0], pts[:, 1], s=2, c='lime')
            axs[r, 0].set_title(f'{sp.names[int(idx)]}: true {len(pts)}', fontsize=9)
            for c, v in enumerate(show, 1):
                cnt, dm = M.predict(v.net, img, return_map=True)
                axs[r, c].imshow(dm, cmap='jet'); axs[r, c].set_title(f'{v.name}: {cnt:.0f}', fontsize=9)
            for ax in axs[r]:
                ax.axis('off')
        fig.suptitle(f'{data.LABEL[d]}: images where the baseline fails most')
        _save(fig, out, f'gallery_{d}.png')


def make_all(out, data_root, variants):
    clean_bars(out); subset_bars(out); stress_curves(out); scorecard_bars(out); gallery(out, data_root, variants)
    print('figures written to', os.path.join(out, 'figures'), flush=True)
