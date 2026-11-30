"""Fine-tune the SR network on the new datasets (step 7).

    Option A:  python -m srplus.train --option A --data_root <converted> --init vscrowd.tar --out <dir>
    Option B:  python -m srplus.train --option B --data_root <converted> --init vscrowd.tar --out <dir>

Both options start from the released `vscrowd` checkpoint and see exactly the same pseudo pairs, crops and
augmentations, with the authors' optimiser settings (Adam, lr 1e-5, weight decay 1e-4, 4 pairs = 8 images
per batch). They differ only in the loss:
    A: ground-truth ChF loss on both views (alpha = 0, the paper's "baseline (alpha = 0)" row)
    B: + alpha * SR motion-tolerant regulariser between the views (alpha = 0.8, paper default),
       with epsilon* and Lambda estimated from the pseudo pairs (srplus/regstats.py)

Model selection uses the validation splits only (never the test sets): the score is the mean of
  - clean nMAE    : mean over SHA/SHB/BRT of MAE / mean true count on clean validation images
  - stressed nMAE : the same on validation images with one moderate corruption each (fixed seeds)
After training, the test-time upscaling gate is calibrated on the validation images (gate.json).

Everything needed to resume is saved after every epoch (resume.pth), so a disconnected Colab session can be
restarted with the same command.
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, get_worker_info

from . import paths  # noqa: F401
from . import data, model as M, pairs, regstats
from Dataset import dataprocessor as dp  # authors' density-map generation
import common

VAL_STRESS = [('noise', 25), ('blur', 11), ('lowres', 4), ('jpeg', 15), ('brightness', 0.3), ('occlusion', 0.25)]


class PairDataset(Dataset):
    def __init__(self, splits, sampler, seed=0):
        self.index = [(k, i) for k, sp in enumerate(splits) for i in range(len(sp))]
        self.splits, self.sampler, self.seed = splits, sampler, seed
        self._key, self._rng = None, None

    def __len__(self):
        return len(self.index)

    def rng(self):
        info = get_worker_info()
        key = info.seed if info is not None else self.seed
        if key != self._key:
            self._key, self._rng = key, np.random.default_rng(key % (2 ** 63))
        return self._rng

    @staticmethod
    def density(pts, size):
        dm = dp.Generating_data_from_dotted_annotation.construct_estf_density_map(
            [size, size], np.asarray(pts, np.float32), None, 8, M.SAMPLE_INTERVAL, align=False)
        return torch.as_tensor(dm, dtype=torch.float32)[None]

    def __getitem__(self, j):
        k, i = self.index[j]
        img, pts = self.splits[k].get(i)
        s = self.sampler.sample(img, pts, self.rng())
        c = self.sampler.cfg.crop
        return (M.to_tensor(s['pre'])[0], M.to_tensor(s['post'])[0],
                self.density(s['pts_pre'], c), self.density(s['pts_post'], c),
                torch.tensor([len(s['pts_pre']), len(s['pts_post'])], dtype=torch.float32))

    def weights(self, balance):
        if not balance:
            return np.ones(len(self.index))
        sizes = np.array([len(sp) for sp in self.splits], float)
        return np.array([1.0 / sizes[k] for k, _ in self.index])


class ValSet:
    """Validation images held in memory, plus one deterministic moderate corruption per image."""

    def __init__(self, splits):
        self.images, self.stressed, self.gts, self.groups = [], [], [], []
        for sp in splits:
            for i in range(len(sp)):
                img, pts = sp.get(i)
                kind, level = VAL_STRESS[i % len(VAL_STRESS)]
                self.images.append(img)
                self.stressed.append(common.apply_stress(img, pts, kind, level, seed=50000 + i)[0])
                self.gts.append(len(pts))
                self.groups.append(sp.dataset)

    def evaluate(self, net):
        net.eval()
        clean = [M.predict(net, im) for im in self.images]
        stress = [M.predict(net, im) for im in self.stressed]
        out = dict(val_clean_nMAE=M.normalised_mae(clean, self.gts, self.groups),
                   val_stress_nMAE=M.normalised_mae(stress, self.gts, self.groups))
        g, t, c = np.array(self.groups), np.array(self.gts, float), np.array(clean)
        for d in np.unique(g):
            out[f'val_MAE_{d}'] = float(np.abs(c[g == d] - t[g == d]).mean())
        out['score'] = 0.5 * (out['val_clean_nMAE'] + out['val_stress_nMAE'])
        return out, clean


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--option', choices=['A', 'B'], required=True)
    ap.add_argument('--data_root', required=True, help='converted datasets folder (SR_Part2/converted)')
    ap.add_argument('--init', required=True, help='starting checkpoint (released vscrowd.tar)')
    ap.add_argument('--out', required=True, help='output folder (on Google Drive)')
    ap.add_argument('--datasets', default=','.join(data.TRAIN_SETS))
    ap.add_argument('--alpha', type=float, default=None, help='default: 0 for A, 0.8 for B')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_pairs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--val_every', type=int, default=2)
    ap.add_argument('--no_balance', action='store_true', help='do not equalise sampling across datasets')
    ap.add_argument('--stats_pairs', type=int, default=600, help='pseudo pairs per dataset for epsilon*/Lambda')
    ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument('--max_hours', type=float, default=23.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry_run', type=int, default=0, help='stop each epoch after N steps (smoke test)')
    for k, v in pairs.PairConfig().to_dict().items():
        ap.add_argument(f'--{k}', type=type(v) if not isinstance(v, tuple) else float, nargs=2 if isinstance(v, tuple) else None, default=v)
    a = ap.parse_args(argv)
    alpha = a.alpha if a.alpha is not None else (0.0 if a.option == 'A' else 0.8)
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = M.default_device()
    if dev == 'cpu' and not a.dry_run:
        raise SystemExit('PyTorch sees no GPU, refusing to train on CPU. Run "!nvidia-smi"; if it fails, '
                         'Runtime > Disconnect and delete runtime, select a GPU, then Run all.')

    cfg = pairs.PairConfig(**{k: (tuple(getattr(a, k)) if isinstance(v, tuple) else getattr(a, k))
                              for k, v in pairs.PairConfig().to_dict().items()})
    sampler = pairs.PairSampler(cfg)
    names = [d for d in a.datasets.split(',') if d]
    train_splits = [data.Split(a.data_root, d, 'train') for d in names]
    val_splits = [data.Split(a.data_root, d, 'val') for d in names]
    run_cfg = dict(vars(a), alpha=alpha, pair_config=cfg.to_dict(), device=dev,
                   train_images={s.dataset: len(s) for s in train_splits},
                   val_images={s.dataset: len(s) for s in val_splits})
    with open(os.path.join(a.out, 'config.json'), 'w') as f:
        json.dump(run_cfg, f, indent=1, default=str)
    print(f'Option {a.option} | alpha {alpha} | device {dev} | train {run_cfg["train_images"]} | val {run_cfg["val_images"]}', flush=True)

    stats = None
    if alpha > 0:
        sp = os.path.join(a.out, 'regstats.pt')
        if os.path.exists(sp):
            stats = regstats.load(sp)
        else:
            t0 = time.time()
            stats = regstats.estimate(train_splits, sampler, n_per_split=a.stats_pairs, seed=a.seed, device=dev)
            regstats.save(stats, sp)
            print(f'regulariser statistics in {time.time() - t0:.0f} s', flush=True)
        print(f"epsilon* = {stats['eps_star']:.4f} | Lambda = {np.round(stats['Lambda'], 2).tolist()} | "
              f"fit MSE {stats['fit_error']:.2e} | {stats['per_group']}", flush=True)
    lossfn = regstats.build_loss(stats, alpha)

    net = M.load_model(a.init, dev).train()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.wd)
    resume_p, best_p = os.path.join(a.out, 'resume.pth'), os.path.join(a.out, 'best.pth')
    history, best, start = [], {'score': math.inf, 'epoch': None}, 0
    if os.path.exists(resume_p):
        r = torch.load(resume_p, map_location='cpu', weights_only=False)
        net.load_state_dict(r['model']); opt.load_state_dict(r['optimizer'])
        history, best, start = r['history'], r['best'], r['epoch'] + 1
        be = 'n/a' if best['epoch'] is None else best['epoch'] + 1
        print(f'resumed after epoch {start} (best score {best["score"]:.4f} at epoch {be})', flush=True)

    ds = PairDataset(train_splits, sampler, a.seed)
    valset = ValSet(val_splits)
    if start == 0 and not a.dry_run:   # the starting checkpoint is the reference point of every curve
        v0, _ = valset.evaluate(net)
        history.append(dict(epoch=-1, **v0))
        print('initial checkpoint:', {k: round(v, 4) for k, v in v0.items()}, flush=True)
        net.train()

    for epoch in range(start, a.epochs):
        e0 = time.time()
        g = torch.Generator().manual_seed(a.seed * 1000 + epoch)
        dl = DataLoader(ds, batch_size=a.batch_pairs, drop_last=True, num_workers=a.workers, generator=g,
                        sampler=WeightedRandomSampler(ds.weights(not a.no_balance), len(ds), True, generator=g),
                        pin_memory=dev == 'cuda', persistent_workers=False)
        net.train()
        sums = dict(loss=0.0, mae=0.0, n=0, skipped=0)
        for step, (pre, post, dpre, dpost, cnt) in enumerate(dl):
            if a.dry_run and step >= a.dry_run:
                break
            c = pre.shape[-1]
            img = torch.stack([pre, post], 1).view(-1, 3, c, c).to(dev, non_blocking=True)
            tgt = torch.stack([dpre, dpost], 1).view(-1, 1, c // 8, c // 8).to(dev, non_blocking=True)
            pred = net(img)
            loss = lossfn(pred, tgt, epoch)
            if not torch.isfinite(loss):
                sums['skipped'] += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums['loss'] += loss.item(); sums['n'] += 1
            sums['mae'] += float((pred.detach().sum((1, 2, 3)) - cnt.view(-1).to(dev)).abs().mean())
        row = dict(epoch=epoch, train_loss=sums['loss'] / max(sums['n'], 1), train_MAE=sums['mae'] / max(sums['n'], 1),
                   skipped_steps=sums['skipped'], epoch_time_s=round(time.time() - e0, 1))
        if (epoch + 1) % a.val_every == 0 or epoch == a.epochs - 1:
            v, _ = valset.evaluate(net)
            row.update(v)
            if v['score'] < best['score']:
                best = dict(score=v['score'], epoch=epoch, **{k: v[k] for k in v if k != 'score'})
                M.save_checkpoint(net, best_p, epoch=epoch, option=a.option, alpha=alpha, val=v)
        history.append(row)
        msg = f"epoch {epoch + 1}/{a.epochs} loss {row['train_loss']:.4f} train MAE {row['train_MAE']:.2f} ({row['epoch_time_s']:.0f} s)"
        if 'score' in row:
            msg += (f" | val clean nMAE {row['val_clean_nMAE']:.4f} stress nMAE {row['val_stress_nMAE']:.4f}"
                    f" score {row['score']:.4f} (best {best['score']:.4f} @ {best['epoch'] + 1})")
        print(msg, flush=True)
        torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), epoch=epoch, history=history, best=best),
                   resume_p + '.tmp')
        os.replace(resume_p + '.tmp', resume_p)
        keys = sorted({k for r in history for k in r}, key=lambda k: (k != 'epoch', k))
        with open(os.path.join(a.out, 'history.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(history)
        if (time.time() - t_start) / 3600 > a.max_hours and epoch < a.epochs - 1:
            print('time limit reached: progress saved, run the same command again to continue', flush=True)
            return

    # test-time upscaling gate, calibrated on the validation images with the selected model
    if os.path.exists(best_p) and not a.dry_run:
        net = M.load_model(best_p, dev)
        _, first = valset.evaluate(net)
        gate, rows = M.calibrate_gate(net, valset.images, valset.gts, valset.groups, first_counts=first)
        gate.to_json(os.path.join(a.out, 'gate.json'))
        with open(os.path.join(a.out, 'gate_calibration.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f'gate: upscale x{gate.factor} when predicted density > {gate.tau:.3f} per 10k px', flush=True)
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(dict(option=a.option, alpha=alpha, best=best, epochs_done=len([r for r in history if r['epoch'] >= 0]),
                       train_hours=round(sum(r.get('epoch_time_s') or 0 for r in history) / 3600, 2),
                       session_hours=round((time.time() - t_start) / 3600, 2)), f, indent=1, default=float)
    print(f'done: best score {best["score"]:.4f} at epoch {None if best["epoch"] is None else best["epoch"] + 1}', flush=True)


if __name__ == '__main__':
    main()
