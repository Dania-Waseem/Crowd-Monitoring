"""Comparative evaluation, baseline vs improved (step 8).

    python -m srplus.evaluate --data_root <converted> --out <dir> \
        --model baseline=<vscrowd.tar> --model A=<runA>/best.pth --model B=<runB>/best.pth

For every model (and its "+TTA" variant when a gate.json sits next to the checkpoint, or for the baseline when
--baseline_gate is given) it measures, on exactly the same images:
  1. the full, unchanged test sets of BRT, SHB, SHA, UCF_CC_50 (md5-checked against Data_Preparation)
  2. the challenging subsets (dense_third, sparse_third, worst_decile, brt_evening)
  3. the stress copies: 7 conditions x 3 levels, built with the same code and seeds as Failure_Analysis
     (common.apply_stress, seed = 1000 + image index, saved as JPEG quality 98, 4:4:4)
and writes per-image predictions, summary tables, paired significance tests, a before/after weakness
scorecard and figures. The baseline numbers are checked against the failure-analysis results.
"""
import argparse
import io
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats

from . import paths
from . import data, model as M
import common

PLAN = [('clean', 0.0)] + [(k, float(l)) for k, ls in common.STRESS.items() for l in ls]
MODERATE = {'brightness': 0.3, 'noise': 25, 'blur': 11, 'lowres': 4, 'jpeg': 15, 'occlusion': 0.25, 'scale': 0.75}
STRONGEST = {'brightness': 0.15, 'noise': 50, 'blur': 21, 'lowres': 8, 'jpeg': 5, 'occlusion': 0.4, 'scale': 0.5}
GROUPS = {'W2 loss of fine detail': ['noise', 'blur', 'lowres', 'jpeg'], 'W3 occlusion': ['occlusion'],
          'W4 low illumination': ['brightness'], 'W5 zoomed-out view': ['scale']}


def stressed_image(img, pts, kind, level, idx):
    """Exactly the image Failure_Analysis.build_stress fed to the model."""
    if kind in ('noise', 'blur', 'lowres', 'jpeg'):
        level = int(level)   # same types as common.STRESS (blur kernel and low-res factor must be integers)
    im, _ = common.apply_stress(img, pts, kind, level, seed=1000 + int(idx))
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=98, subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


class Variant:
    def __init__(self, name, net, gate=None):
        self.name, self.net, self.gate = name, net, gate


def load_variants(specs, baseline_gate=None):
    """specs: ['name=path', ...]. Adds 'name+TTA' when <dir>/gate.json exists."""
    out, cache = [], {}
    for s in specs:
        name, path = s.split('=', 1)
        net = cache.setdefault(path, M.load_model(path))
        out.append(Variant(name, net))
        g = os.path.join(os.path.dirname(path), 'gate.json')
        if name == 'baseline' and baseline_gate:
            g = baseline_gate
        if os.path.exists(g) and (name != 'baseline' or baseline_gate):
            out.append(Variant(name + '+TTA', net, M.TTAGate.from_json(g)))
    return out


def run_images(variants, images, gts):
    """Predictions of every variant on a list of images. Returns {variant: (pred array, upscaled flags)}."""
    res = {v.name: ([], []) for v in variants}
    for im in images:
        first = {}
        for v in variants:
            key = id(v.net)
            if key not in first:
                first[key] = M.predict(v.net, im)
            if v.gate is None:
                p, u = first[key], False
            else:
                p, u = v.gate.predict(v.net, im, first=first[key])
            res[v.name][0].append(p); res[v.name][1].append(u)
    return {k: (np.array(a), np.array(b)) for k, (a, b) in res.items()}


def summarize(df, by):
    def f(g):
        e = g.pred - g.true
        return pd.Series(dict(n=len(g), MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()), bias=e.mean(),
                              pred_over_gt=g.pred.sum() / max(g.true.sum(), 1),
                              MAE_pct_of_mean=100 * e.abs().mean() / max(g.true.mean(), 1e-9)))
    return df.groupby(by, sort=False)[['pred', 'true']].apply(f).reset_index()


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); adj[o] = np.minimum(1, np.maximum.accumulate(p[o] * (m - np.arange(m))))
    return adj


def paired_tests(df, keys, ref='baseline'):
    """Wilcoxon signed-rank on per-image |error|: is the variant's error lower than the baseline's?"""
    rows = []
    df = df.drop_duplicates(keys + ['idx', 'model'], keep='last')
    base = df[df.model == ref].set_index(keys + ['idx'])
    for (vals), g in df[df.model != ref].groupby(keys + ['model'], sort=False):
        b = base.loc[[tuple(list(vals[:-1]) + [i]) for i in g.idx]]
        d = np.abs(g.pred.values - g.true.values) - np.abs(b.pred.values - b.true.values)
        p = stats.wilcoxon(d, alternative='less').pvalue if np.any(d != 0) else 1.0
        rows.append(dict(zip(keys + ['model'], vals), n=len(d), MAE_baseline=np.abs(b.pred.values - b.true.values).mean(),
                         MAE_model=np.abs(g.pred.values - g.true.values).mean(), images_better_pct=100 * (d < 0).mean(), p=p))
    t = pd.DataFrame(rows)
    if len(t):
        t['MAE_change_pct'] = 100 * (t.MAE_model / t.MAE_baseline - 1)
        t['p_holm'] = holm(t.p.values); t['significant'] = t.p_holm < 0.05
    return t


def scorecard(clean_pi, stress_sum):
    """Before/after version of failure_analysis/results/weakness_scorecard.csv (same definitions)."""
    rows = []
    for m, g in clean_pi.groupby('model', sort=False):
        miss = []
        for d, x in g.groupby('dataset'):
            t = pd.qcut(x.true.rank(method='first'), 3, labels=['low', 'mid', 'high'])
            h = x[t == 'high']
            miss.append(100 * (1 - h.pred.sum() / h.true.sum()))
        rows.append(dict(model=m, weakness='W1 dense crowds / small heads', moderate=np.mean(miss), strongest=np.max(miss)))
        s = stress_sum[stress_sum.model == m]
        for w, kinds in GROUPS.items():
            x = s[s.kind.isin(kinds)]
            mod = x.loc[np.array([MODERATE[k] == l for k, l in zip(x.kind, x.level)], bool), 'extra_missed_pct'].mean()
            st = x.loc[np.array([STRONGEST[k] == l for k, l in zip(x.kind, x.level)], bool), 'extra_missed_pct'].mean()
            rows.append(dict(model=m, weakness=w, moderate=mod, strongest=st))
    return pd.DataFrame(rows).rename(columns={'moderate': 'people missed, moderate (%)',
                                              'strongest': 'people missed, strongest (%)'})


def check_baseline(clean_sum, stress_sum, tol=0.01):
    """Compare our baseline numbers with failure_analysis/results (vscrowd)."""
    out = []
    fs = pd.read_csv(os.path.join(paths.FA_RESULTS, 'failure_summary.csv'))
    st = pd.read_csv(os.path.join(paths.FA_RESULTS, 'stress_test.csv'))
    for r in clean_sum[clean_sum.model == 'baseline'].itertuples():
        ref = fs[(fs.dataset == r.dataset) & (fs.checkpoint == 'vscrowd')].MAE
        if len(ref):
            out.append(dict(check=f'clean {r.dataset}', ours=r.MAE, reference=float(ref.iloc[0])))
    for r in (stress_sum[stress_sum.model == 'baseline'] if len(stress_sum) else stress_sum).itertuples():
        ref = st[(st.dataset == r.dataset) & (st.checkpoint == 'vscrowd') & (st.kind == r.kind) & np.isclose(st.level, r.level)].MAE
        if len(ref):
            out.append(dict(check=f'stress {r.dataset} {r.kind} {r.level:g}', ours=r.MAE, reference=float(ref.iloc[0])))
    t = pd.DataFrame(out)
    if len(t):
        t['rel_diff'] = (t.ours - t.reference).abs() / t.reference.clip(lower=1e-6)
        t['ok'] = t.rel_diff <= tol
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', action='append', required=True, help="name=checkpoint; the first must be 'baseline'")
    ap.add_argument('--baseline_gate', default=None, help='gate.json for baseline+TTA (calibrate with --calibrate_baseline_gate)')
    ap.add_argument('--calibrate_baseline_gate', action='store_true', help='calibrate a TTA gate for the baseline on the val splits')
    ap.add_argument('--datasets', default=','.join(data.TEST_SETS))
    ap.add_argument('--no_stress', action='store_true')
    ap.add_argument('--stress_kinds', default=','.join(common.STRESS))
    ap.add_argument('--figures', action='store_true', help='also draw the figures (srplus.figures)')
    a = ap.parse_args(argv)
    assert a.model[0].startswith('baseline='), "first --model must be baseline=<vscrowd checkpoint>"
    os.makedirs(a.out, exist_ok=True)
    names = [d for d in a.datasets.split(',') if d]

    bad = data.verify_test_hashes(a.data_root, names)
    print('test sets identical to Data_Preparation' if not bad else f'WARNING {len(bad)} test files differ: {bad[:5]}', flush=True)

    if a.calibrate_baseline_gate:
        net = M.load_model(a.model[0].split('=', 1)[1])
        imgs, gts, grp = [], [], []
        for d in data.TRAIN_SETS:
            sp = data.Split(a.data_root, d, 'val')
            for i in range(len(sp)):
                im, pts = sp.get(i); imgs.append(im); gts.append(len(pts)); grp.append(d)
        gate, _ = M.calibrate_gate(net, imgs, gts, grp)
        a.baseline_gate = os.path.join(a.out, 'baseline_gate.json'); gate.to_json(a.baseline_gate)
        print(f'baseline gate: x{gate.factor} when density > {gate.tau:.3f}', flush=True)
    variants = load_variants(a.model, a.baseline_gate)
    print('variants:', [v.name for v in variants], flush=True)

    tests = {d: data.Split(a.data_root, d, 'test') for d in names}
    # 1. clean test sets (the original, byte-identical files)
    rows = []
    for d, sp in tests.items():
        t0 = time.time()
        imgs, gts = zip(*[(sp.get(i)[0], c) for i, c in enumerate(sp.counts)])
        res = run_images(variants, imgs, gts)
        for v, (p, u) in res.items():
            rows += [dict(dataset=d, idx=i, image=sp.names[i], true=float(gts[i]), model=v, pred=float(p[i]), upscaled=bool(u[i]))
                     for i in range(len(sp))]
        print(f'clean {d}: {time.time() - t0:.0f} s | ' + ' | '.join(f'{v} MAE {np.abs(p - np.array(gts)).mean():.2f}' for v, (p, _) in res.items()), flush=True)
    clean_pi = pd.DataFrame(rows)
    clean_pi.to_csv(os.path.join(a.out, 'clean_per_image.csv'), index=False)
    clean_sum = summarize(clean_pi, ['dataset', 'model'])
    sub = data.challenging_subsets()
    sub_rows = []
    for (d, s), g in sub[sub.dataset.isin(names)].groupby(['dataset', 'subset']):
        x = clean_pi[(clean_pi.dataset == d) & clean_pi.idx.isin(g.idx)]
        sub_rows.append(summarize(x, ['model']).assign(dataset=d, subset=s))
    subsets_sum = pd.concat(sub_rows, ignore_index=True) if sub_rows else pd.DataFrame()
    clean_sum.round(4).to_csv(os.path.join(a.out, 'clean_summary.csv'), index=False)
    subsets_sum.round(4).to_csv(os.path.join(a.out, 'subsets_summary.csv'), index=False)

    # 2. stress copies (resumable: one chunk per dataset x condition)
    stress_sum = pd.DataFrame()
    if not a.no_stress:
        kinds = set(a.stress_kinds.split(','))
        chunk_dir = os.path.join(a.out, 'stress_chunks'); os.makedirs(chunk_dir, exist_ok=True)
        vnames = [v.name for v in variants]
        files = []
        for d, sp in tests.items():
            for kind, level in PLAN:
                if kind != 'clean' and kind not in kinds:
                    continue
                f = os.path.join(chunk_dir, f'{d}_{kind}_{level:g}.csv')
                files.append(f)
                old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=['model'])
                todo = [v for v in variants if v.name not in set(old.model)]   # only the models not computed yet
                if not todo:
                    continue
                t0 = time.time()
                imgs, gts = [], []
                for i in range(len(sp)):
                    im, pts = sp.get(i)
                    imgs.append(stressed_image(im, pts, kind, level, i)); gts.append(len(pts))
                res = run_images(todo, imgs, gts)
                new = pd.DataFrame([dict(dataset=d, kind=kind, level=level, idx=i, true=float(gts[i]), model=v, pred=float(p[i]), upscaled=bool(u[i]))
                                    for v, (p, u) in res.items() for i in range(len(imgs))])
                (pd.concat([old, new], ignore_index=True) if len(old) else new).to_csv(f + '.tmp', index=False)
                os.replace(f + '.tmp', f)
                print(f'stress {d} {kind} {level:g}: {time.time() - t0:.0f} s | ' +
                      ' | '.join(f'{v} {np.abs(p - np.array(gts)).mean():.2f}' for v, (p, _) in res.items()), flush=True)
        # read only the expected chunk files (Drive can leave copies such as "x (1).csv" after a disconnect)
        stress_pi = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        stress_pi = stress_pi[stress_pi.dataset.isin(names) & stress_pi.model.isin(vnames)]
        stress_pi = stress_pi.drop_duplicates(['dataset', 'kind', 'level', 'idx', 'model'], keep='last')
        stress_pi.to_csv(os.path.join(a.out, 'stress_per_image.csv'), index=False)
        stress_sum = summarize(stress_pi, ['dataset', 'model', 'kind', 'level'])
        clean_ref = stress_sum[stress_sum.kind == 'clean'].set_index(['dataset', 'model'])
        stress_sum['change_pct'] = [100 * (m / clean_ref.loc[(d, v), 'MAE'] - 1) for m, d, v in zip(stress_sum.MAE, stress_sum.dataset, stress_sum.model)]
        stress_sum['extra_missed_pct'] = [100 * (1 - r / clean_ref.loc[(d, v), 'pred_over_gt']) for r, d, v in zip(stress_sum.pred_over_gt, stress_sum.dataset, stress_sum.model)]
        stress_sum.round(4).to_csv(os.path.join(a.out, 'stress_summary.csv'), index=False)
        paired_tests(stress_pi[stress_pi.kind != 'clean'], ['dataset', 'kind', 'level']).round(5).to_csv(os.path.join(a.out, 'significance_stress.csv'), index=False)
        scorecard(clean_pi, stress_sum).round(2).to_csv(os.path.join(a.out, 'weakness_scorecard_before_after.csv'), index=False)

    paired_tests(clean_pi, ['dataset']).round(5).to_csv(os.path.join(a.out, 'significance_clean.csv'), index=False)
    chk = check_baseline(clean_sum, stress_sum)
    chk.round(4).to_csv(os.path.join(a.out, 'baseline_reproduction_check.csv'), index=False)
    if len(chk):
        print(f'baseline reproduces the failure analysis in {int(chk.ok.sum())}/{len(chk)} checks (tolerance 1%)', flush=True)

    piv = clean_sum.pivot(index='model', columns='dataset', values='MAE')[names].loc[[v.name for v in variants]]
    print('\nClean test MAE\n' + piv.round(2).to_string(), flush=True)
    with open(os.path.join(a.out, 'eval_config.json'), 'w') as f:
        json.dump(dict(vars(a), variants=[v.name for v in variants]), f, indent=1)
    if a.figures:
        from . import figures
        figures.make_all(a.out, a.data_root, variants)


if __name__ == '__main__':
    main()
