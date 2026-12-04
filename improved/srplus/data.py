"""Read the converted datasets produced by failure_analysis/notebooks/Data_Preparation.ipynb.

Layout: <root>/<DATASET>/<split>_data/<split>_001/000001.jpg  and  .../gt_points/000001.npy  (N x 2, x then y)
Datasets: SHA, SHB, BRT (train/val/test) and UCFCC50 (test only).
"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd
from PIL import Image

from . import paths

TRAIN_SETS = ('SHA', 'SHB', 'BRT')
TEST_SETS = ('BRT', 'SHB', 'SHA', 'UCFCC50')  # sparse -> dense, same order as the failure analysis
LABEL = {'BRT': 'Beijing-BRT', 'SHB': 'ShanghaiTech B', 'SHA': 'ShanghaiTech A', 'UCFCC50': 'UCF_CC_50'}


def split_dir(root, dataset, split):
    d = os.path.join(root, dataset, f'{split}_data')
    seqs = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))) if os.path.isdir(d) else []
    return [os.path.join(d, s) for s in seqs]


def list_split(root, dataset, split):
    """[(image_path, points_path), ...] sorted by sequence then file name."""
    out = []
    for seq in split_dir(root, dataset, split):
        for p in sorted(glob.glob(os.path.join(seq, '*.jpg'))):
            out.append((p, os.path.join(seq, 'gt_points', os.path.basename(p)[:-4] + '.npy')))
    return out


def load_points(path):
    pts = np.load(path).astype(np.float32)
    if pts.size == 0:
        return np.zeros((0, 2), np.float32)
    return pts.reshape(-1, pts.shape[-1])[:, :2]


def load_image(path):
    with Image.open(path) as im:
        return im.convert('RGB')


class Split:
    """One dataset split held as file lists (images are read lazily)."""

    def __init__(self, root, dataset, split):
        self.dataset, self.split = dataset, split
        self.items = list_split(root, dataset, split)
        if not self.items:
            raise FileNotFoundError(f'no images for {dataset}/{split} under {root}')
        self.counts = np.array([len(load_points(p)) for _, p in self.items])
        self.n_unlabelled = 0
        if split != 'test':
            # Beijing-BRT: 430 of the 720 train/val images have no annotation file in the shared copy and were exported
            # with 0 people although people are visible. Training on them teaches the model to ignore people.
            keep = self.counts > 0
            self.n_unlabelled = int((~keep).sum())
            self.items = [x for x, k in zip(self.items, keep) if k]
            self.counts = self.counts[keep]
            if not self.items:
                raise ValueError(f'{dataset}/{split}: no image has labels')
            if self.n_unlabelled:
                print(f'{dataset}/{split}: skipped {self.n_unlabelled} images without labels, {len(self.items)} used', flush=True)
        self.names = [os.path.basename(i)[:-4] for i, _ in self.items]

    def __len__(self):
        return len(self.items)

    def get(self, i):
        img_p, pts_p = self.items[i]
        return load_image(img_p), load_points(pts_p)


def challenging_subsets():
    """dataset, subset, idx (0-based position in the test split), ... (from the weakness identification)."""
    return pd.read_csv(os.path.join(paths.FA_RESULTS, 'challenging_subsets.csv'), dtype={'new_name': str})


def verify_test_hashes(root, datasets=TEST_SETS):
    """Compare every test file with the fingerprints stored by Data_Preparation. Returns the changed files."""
    ref = pd.read_csv(os.path.join(paths.FA_RESULTS, 'test_set_hashes.csv'))
    bad = []
    for f, h in zip(ref.file, ref.md5):
        if f.split('/')[0] not in datasets:
            continue
        p = os.path.join(root, *f.split('/'))
        if not os.path.exists(p):
            bad.append((f, 'missing'))
            continue
        with open(p, 'rb') as fh:
            if hashlib.md5(fh.read()).hexdigest() != h:
                bad.append((f, 'changed'))
    return bad
