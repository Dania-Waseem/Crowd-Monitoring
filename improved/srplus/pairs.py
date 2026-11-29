"""Targeted augmentation and pseudo frame pairs.

SR's regulariser needs two consecutive frames of the same scene. Our new datasets are still images, so each
training sample is turned into a *pseudo pair*:

    view 1 ("pre")  : a random crop of the (rescaled, flipped, possibly occluded) image
    view 2 ("post") : the same crop after a small, smooth, known motion field (global shift + local
                      elastic displacement, like a camera jitter plus people moving a few pixels), optionally
                      with photometric / quality damage (noise, blur, low resolution, JPEG, darkening)

Every head point is moved with the same displacement field that moves the pixels, so the labels of
view 2 are exact by construction (checked by `point_residual` and `check_pairs.py`). The crop is cut from a
larger region with a margin wider than the largest displacement, so no reflected or empty borders enter the
crop and no unlabeled heads appear.

Both options use exactly the same samples; only the loss differs:
    Option A: alpha = 0   (ground-truth ChF loss on both views; the paper's "baseline (alpha = 0)" ablation)
    Option B: alpha = 0.8 (plus SR's motion-tolerant regulariser between the two views)

The augmentation targets the weaknesses found in failure_analysis (results/weakness_handoff.json):
    W1/W5 small heads, zoomed-out views -> scale jitter biased towards enlarging (log-uniform 0.7 .. 1.6)
    W2 loss of fine detail             -> noise, blur, low resolution, JPEG on one view
    W3 occlusion                       -> grey rectangles; heads under them are REMOVED from the labels
    W4 low illumination                -> darkening down to x0.15
"""
import math
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from . import paths  # noqa: F401
import common  # failure_analysis/common.py (same corruption code as the stress tests)


@dataclass
class PairConfig:
    crop: int = 256                  # training crop (authors use 256 for VSCrowd)
    scale_min: float = 0.7           # log-uniform scale jitter
    scale_max: float = 1.6
    flip_p: float = 0.5
    occlusion_p: float = 0.2
    occlusion_area: tuple = (0.05, 0.25)
    shift_max: float = 4.0           # global translation between the two views (pixels, each axis)
    elastic_amp: float = 3.0         # max local displacement (pixels)
    elastic_sigma: float = 16.0      # smoothness of the local displacement field (pixels)
    pre_jitter_p: float = 0.3        # mild brightness jitter on view 1
    degrade_p: float = 0.8           # probability that view 2 is damaged
    two_damages_p: float = 0.3       # probability of applying two damages instead of one
    swap_p: float = 0.5              # randomly swap the views so the damaged one is not always second

    @property
    def margin(self):
        return int(math.ceil(self.shift_max * math.sqrt(2) + self.elastic_amp)) + 4

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------------------------------
# photometric / quality damage (training ranges; the strongest test levels lie outside them)
# ---------------------------------------------------------------------------------------------------
def lowres(a, factor):
    h, w = a.shape[:2]
    small = cv2.resize(a, (max(1, round(w / factor)), max(1, round(h / factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


DAMAGES = {
    'noise': lambda a, r: common.corrupt(a, 'noise', r.uniform(3, 35), r),
    'blur': lambda a, r: common.corrupt(a, 'blur', int(r.choice([3, 5, 7, 9, 11])), r),
    'lowres': lambda a, r: lowres(a, r.uniform(1.5, 4.0)),
    'jpeg': lambda a, r: common.corrupt(a, 'jpeg', int(r.integers(10, 61)), r),
    'dark': lambda a, r: common.corrupt(a, 'brightness', r.uniform(0.15, 0.6), r),
}


def damage(a, rng, n=1):
    for k in rng.choice(list(DAMAGES), size=n, replace=False):
        a = DAMAGES[k](a, rng)
    return a


def occlude(a, pts, rng, area):
    """Grey rectangles over `area` of the image; heads under them are removed from the labels."""
    h, w = a.shape[:2]
    mask = np.zeros((h, w), bool)
    while mask.mean() < area:
        ph, pw = max(2, int(h * rng.uniform(0.08, 0.2))), max(2, int(w * rng.uniform(0.08, 0.2)))
        y, x = rng.integers(0, max(1, h - ph)), rng.integers(0, max(1, w - pw))
        mask[y:y + ph, x:x + pw] = True
    a = a.copy()
    a[mask] = a.reshape(-1, 3).mean(0).astype(np.uint8)
    if len(pts):
        xi = np.clip(pts[:, 0].astype(int), 0, w - 1)
        yi = np.clip(pts[:, 1].astype(int), 0, h - 1)
        pts = pts[~mask[yi, xi]]
    return a, pts


# ---------------------------------------------------------------------------------------------------
# motion field and exact point transform
# ---------------------------------------------------------------------------------------------------
def motion_field(h, w, rng, shift_max, amp, sigma):
    """Backward displacement (ux, uy): output pixel x shows input pixel x + u(x)."""
    t = rng.uniform(-shift_max, shift_max, size=2)
    fields = []
    for k in range(2):
        f = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
        m = np.abs(f).max()
        fields.append((f / m * amp if m > 0 else f) + t[k])
    return fields[0].astype(np.float32), fields[1].astype(np.float32)


def warp_image(a, ux, uy):
    h, w = a.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(a, xx + ux, yy + uy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _sample(field, pts):
    # pixel (i, j) holds the displacement at continuous position (j + 0.5, i + 0.5) in point coordinates
    return map_coordinates(field, [pts[:, 1] - 0.5, pts[:, 0] - 0.5], order=1, mode='nearest')


def warp_points(pts, ux, uy, iters=8):
    """Solve x + u(x) = p for every head p (fixed-point iteration; |grad u| << 1 so it converges)."""
    if len(pts) == 0:
        return pts.copy()
    x = pts.astype(np.float64).copy()
    for _ in range(iters):
        x = pts - np.stack([_sample(ux, x), _sample(uy, x)], 1)
    return x.astype(np.float32)


def point_residual(pts, warped, ux, uy):
    """max |x + u(x) - p| in pixels: 0 means the transformed labels sit exactly where the pixels moved."""
    if len(pts) == 0:
        return 0.0
    back = warped + np.stack([_sample(ux, warped), _sample(uy, warped)], 1)
    return float(np.abs(back - pts).max())


def _inside(pts, x0, y0, size):
    if len(pts) == 0:
        return pts.reshape(0, 2)
    p = pts - np.array([x0, y0], np.float32)
    keep = (p[:, 0] >= 0) & (p[:, 0] < size) & (p[:, 1] >= 0) & (p[:, 1] < size)
    return p[keep]


# ---------------------------------------------------------------------------------------------------
# the sampler
# ---------------------------------------------------------------------------------------------------
class PairSampler:
    def __init__(self, cfg: PairConfig = None):
        self.cfg = cfg or PairConfig()

    def region(self, img, pts, rng):
        """Rescaled, flipped square region of side crop + 2*margin, with its head points."""
        c = self.cfg
        big = c.crop + 2 * c.margin
        w, h = img.size
        s = math.exp(rng.uniform(math.log(c.scale_min), math.log(c.scale_max)))
        s = max(s, big / min(w, h))           # small images are enlarged until the region fits
        r = big / s                            # region side in original pixels
        x0, y0 = rng.uniform(0, w - r), rng.uniform(0, h - r)
        reg = img.resize((big, big), Image.BILINEAR, box=(x0, y0, x0 + r, y0 + r))
        p = (np.asarray(pts, np.float32).reshape(-1, 2) - np.array([x0, y0], np.float32)) * (big / r)
        p = _inside(p, 0, 0, big)
        a = np.asarray(reg, dtype=np.uint8)
        if rng.random() < c.flip_p:
            a = a[:, ::-1]
            if len(p):
                p = p.copy()
                p[:, 0] = big - p[:, 0]
        return np.ascontiguousarray(a), p, s

    def sample(self, img, pts, rng, return_debug=False):
        c = self.cfg
        a, p, s = self.region(img, pts, rng)
        if rng.random() < c.occlusion_p:
            a, p = occlude(a, p, rng, rng.uniform(*c.occlusion_area))
        big = a.shape[0]
        ux, uy = motion_field(big, big, rng, c.shift_max, c.elastic_amp, c.elastic_sigma)
        a2, p2 = warp_image(a, ux, uy), warp_points(p, ux, uy)
        m = c.margin
        v1, q1 = a[m:m + c.crop, m:m + c.crop].copy(), _inside(p, m, m, c.crop)
        v2, q2 = a2[m:m + c.crop, m:m + c.crop].copy(), _inside(p2, m, m, c.crop)
        if rng.random() < c.pre_jitter_p:
            f = rng.uniform(0.7, 1.2)
            v1 = common.corrupt(v1, 'brightness', f, rng)
            v2 = common.corrupt(v2, 'brightness', f, rng)
        damaged = rng.random() < c.degrade_p
        if damaged:
            v2 = damage(v2, rng, 2 if rng.random() < c.two_damages_p else 1)
        if rng.random() < c.swap_p:
            v1, q1, v2, q2 = v2, q2, v1, q1
        out = dict(pre=v1, post=v2, pts_pre=q1, pts_post=q2, scale=s, damaged=damaged)
        if return_debug:
            out.update(region=a, region_pts=p, warped=a2, warped_pts=p2, ux=ux, uy=uy,
                       residual=point_residual(p, p2, ux, uy))
        return out
