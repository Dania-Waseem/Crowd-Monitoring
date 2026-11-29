"""Shared helpers for the crowd-monitoring notebooks (data preparation, failure analysis, improvement).

Everything here works on plain numpy arrays / PIL images so it can be reused unchanged in the improved system.
"""
import hashlib
import math
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

# ----------------------------------------------------------------------------------------------
# Stress-test definitions: kind -> severity levels (the last level is not always the strongest,
# e.g. brightness gets darker as the number shrinks).
# ----------------------------------------------------------------------------------------------
STRESS = {'brightness': [0.5, 0.3, 0.15], 'noise': [10, 25, 50], 'blur': [5, 11, 21],
          'lowres': [2, 4, 8], 'jpeg': [30, 15, 5], 'occlusion': [0.1, 0.25, 0.4], 'scale': [0.5, 0.75, 1.5]}

STRESS_INFO = {
    'brightness': ('multiply pixel values by the level', 'dusk, night, backlit or under-exposed cameras'),
    'noise': ('add Gaussian noise, level = sigma', 'cheap sensors, low light, high ISO'),
    'blur': ('Gaussian blur, level = kernel size', 'defocus, motion blur, dirty lens'),
    'lowres': ('downscale then upscale, level = factor', 'low-resolution or distant cameras'),
    'jpeg': ('JPEG re-compression, level = quality', 'streaming and heavily compressed video'),
    'occlusion': ('grey rectangles covering a fraction of the image', 'poles, vehicles, banners, overlapping people'),
    'scale': ('resize the whole image by the level', 'different camera distance or zoom'),
}


def corrupt(a, kind, level, rng):
    """a: uint8 RGB array. Returns the corrupted uint8 RGB array (not used for 'scale')."""
    a = a.astype(np.float32)
    if kind == 'brightness':
        a = a * level
    elif kind == 'noise':
        a = a + rng.normal(0, level, a.shape)
    elif kind == 'blur':
        a = cv2.GaussianBlur(a, (level, level), 0)
    elif kind == 'lowres':
        h, w = a.shape[:2]
        small = cv2.resize(a, (max(1, w // level), max(1, h // level)), interpolation=cv2.INTER_AREA)
        a = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif kind == 'jpeg':
        ok, buf = cv2.imencode('.jpg', np.clip(a, 0, 255).astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        a = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32)
    elif kind == 'occlusion':
        h, w = a.shape[:2]
        mask = np.zeros((h, w), bool)
        fill = a.reshape(-1, 3).mean(0)
        while mask.mean() < level:
            ph, pw = max(2, int(h * rng.uniform(0.08, 0.2))), max(2, int(w * rng.uniform(0.08, 0.2)))
            y, x = rng.integers(0, max(1, h - ph)), rng.integers(0, max(1, w - pw))
            mask[y:y + ph, x:x + pw] = True
        a[mask] = fill
    return np.clip(a, 0, 255).astype(np.uint8)


def apply_stress(img, pts, kind, level, seed=0):
    """img: PIL RGB image, pts: Nx2 head points. Returns (PIL image, points). Counts never change."""
    if kind == 'clean':
        return img, pts
    if kind == 'scale':
        return img.resize((round(img.width * level), round(img.height * level)), Image.LANCZOS), pts * level
    out = corrupt(np.asarray(img), kind, level, np.random.default_rng(seed))
    return Image.fromarray(out), pts


# ----------------------------------------------------------------------------------------------
# Enhancement (candidate fixes) - input and output are uint8 RGB arrays
# ----------------------------------------------------------------------------------------------
def auto_gamma(a, target=0.5):
    """Brighten dark images: choose gamma so that the mean brightness moves to `target`."""
    m = float(np.clip(a.mean() / 255.0, 0.02, 0.98))
    g = float(np.clip(math.log(target) / math.log(m), 0.3, 1.0))
    lut = ((np.arange(256) / 255.0) ** g * 255).astype(np.uint8)
    return cv2.LUT(a, lut)


def clahe(a):
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    l, x, y = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, x, y)), cv2.COLOR_LAB2RGB)


def denoise(a):
    return cv2.fastNlMeansDenoisingColored(a, None, 10, 10, 7, 21)


def sharpen(a):
    return cv2.addWeighted(a, 1.5, cv2.GaussianBlur(a, (0, 0), 2), -0.5, 0)


ENHANCE = {'auto_gamma': auto_gamma, 'clahe': clahe, 'denoise': denoise, 'sharpen': sharpen}


def enhance(a, modes):
    """Apply a list of enhancement names in order, e.g. ['denoise', 'auto_gamma']."""
    for m in modes:
        a = ENHANCE[m](a)
    return a


# ----------------------------------------------------------------------------------------------
# Training augmentation targeted at the weaknesses found by the stress tests
# ----------------------------------------------------------------------------------------------
def train_augment(img, pts, rng):
    """Random flip, scale jitter and random photometric / quality / occlusion damage. Returns (PIL, pts)."""
    pts = np.asarray(pts, dtype=np.float32).copy()
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        pts[:, 0] = img.width - 1 - pts[:, 0]
    s = rng.uniform(0.7, 1.3)
    img, pts = img.resize((max(8, round(img.width * s)), max(8, round(img.height * s))), Image.LANCZOS), pts * s
    a = np.asarray(img)
    if rng.random() < 0.6: a = corrupt(a, 'brightness', rng.uniform(0.2, 1.2), rng)
    if rng.random() < 0.4: a = corrupt(a, 'noise', rng.uniform(5, 40), rng)
    if rng.random() < 0.3: a = corrupt(a, 'blur', int(rng.choice([3, 5, 9])), rng)
    if rng.random() < 0.3: a = corrupt(a, 'lowres', int(rng.choice([2, 3, 4])), rng)
    if rng.random() < 0.3: a = corrupt(a, 'jpeg', int(rng.choice([15, 40, 80])), rng)
    if rng.random() < 0.3: a = corrupt(a, 'occlusion', rng.uniform(0.05, 0.25), rng)
    return Image.fromarray(a), pts


# ----------------------------------------------------------------------------------------------
# Annotation checks, splits, image statistics
# ----------------------------------------------------------------------------------------------
def check_points(pts, w, h):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(pts).all(1)
    inside = finite & (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    n_dup = len(pts) - len(np.unique(np.round(pts, 1), axis=0)) if len(pts) else 0
    return dict(n_points=len(pts), n_nonfinite=int((~finite).sum()),
                n_out_of_bounds=int((finite & ~inside).sum()), n_duplicates=int(n_dup))


def clean_points(pts, w, h):
    """Drop non-finite, out-of-image and exactly duplicated head points (used for training data only)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    keep = np.isfinite(pts).all(1)
    keep &= (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    pts = pts[keep]
    if len(pts) == 0:
        return pts
    _, first = np.unique(np.round(pts, 1), axis=0, return_index=True)
    return pts[np.sort(first)]


def stratified_split(counts, val_every=5):
    """'train'/'val' labels: sort by crowd size and give every `val_every`-th image to validation."""
    order = np.argsort(np.asarray(counts), kind='stable')
    lab = np.array(['train'] * len(order), dtype=object)
    lab[order[val_every - 1::val_every]] = 'val'
    return lab


def fold_ids(counts, k=5):
    """Cross-validation fold per image, balanced by crowd size (for datasets without an official split)."""
    order = np.argsort(np.asarray(counts), kind='stable')
    f = np.zeros(len(order), dtype=int)
    f[order] = np.arange(len(order)) % k
    return f


def image_stats(a):
    """a: uint8 RGB array -> brightness, contrast and sharpness (variance of the Laplacian)."""
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    return dict(brightness=float(g.mean()), contrast=float(g.std()), sharpness=float(cv2.Laplacian(g, cv2.CV_64F).var()))


def md5_tree(root):
    """{relative path: md5} for every file under root (used to prove the test sets were not changed)."""
    out = {}
    for d, _, files in os.walk(root):
        for f in sorted(files):
            p = os.path.join(d, f)
            with open(p, 'rb') as fh:
                out[os.path.relpath(p, root)] = hashlib.md5(fh.read()).hexdigest()
    return out


# ----------------------------------------------------------------------------------------------
# Simple box-and-arrow diagram (for reports and slides)
# ----------------------------------------------------------------------------------------------
def flow_diagram(steps, title='', path=None, per_row=4, colors=None):
    rows = math.ceil(len(steps) / per_row)
    fig, ax = plt.subplots(figsize=(3.6 * min(per_row, len(steps)), 2.3 * rows))
    ax.set_xlim(0, per_row); ax.set_ylim(0, rows); ax.axis('off')
    for i, s in enumerate(steps):
        r, c = divmod(i, per_row)
        y = rows - 1 - r
        fc = (colors or {}).get(i, '#e8f0fe')
        ax.add_patch(FancyBboxPatch((c + 0.07, y + 0.2), 0.74, 0.6, boxstyle='round,pad=0.02', fc=fc, ec='#3367d6', lw=1.5))
        ax.text(c + 0.44, y + 0.5, s, ha='center', va='center', fontsize=10)
        if i < len(steps) - 1:
            nr, nc = divmod(i + 1, per_row)
            if nr == r:
                ax.annotate('', xy=(c + 1.07, y + 0.5), xytext=(c + 0.84, y + 0.5), arrowprops=dict(arrowstyle='->', lw=1.5))
            else:
                ax.annotate('', xy=(0.44, y - 0.17), xytext=(c + 0.44, y + 0.18),
                            arrowprops=dict(arrowstyle='->', lw=1.5, connectionstyle='arc3,rad=0.0'))
    if title:
        ax.set_title(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
