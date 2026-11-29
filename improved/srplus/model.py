"""SR counting network: construction, checkpoint I/O, single-image prediction and gated test-time upscaling.

The network is the authors' `VGG_Baysian_Ma` (VGG19-BN backbone, density map at 1/8 of the input size).
It is built without downloading the ImageNet/NWPU initialisation, because every run here starts from a
released checkpoint. Prediction reproduces the authors' evaluation exactly (RGB, ImageNet normalisation,
native resolution, batch size 1, count = sum of the density map), and also works on CPU, unlike the
released `Utils/model_test.py`.
"""
import json
import warnings

import numpy as np
import torch
from PIL import Image

from . import paths  # noqa: F401  (sets sys.path)
from Model import vgg_19  # authors' module

warnings.filterwarnings('ignore', message='.*upsample_bilinear.*')

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SAMPLE_INTERVAL = 8  # output stride of the network


def default_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def build_model():
    """Authors' architecture with random weights (no download)."""
    return vgg_19.VGG_Baysian_Ma(vgg_19.make_layers(vgg_19.cfg['Baysian_Ma'], batch_norm=True), True)


def load_model(path, device=None):
    """Load a checkpoint saved as {'state_dict': ...} (released .tar files and ours) or a bare state dict."""
    device = device or default_device()
    ck = torch.load(path, map_location='cpu', weights_only=False)
    state = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    m = build_model()
    m.load_state_dict(state)
    return m.to(device).eval()


def save_checkpoint(model, path, **extra):
    torch.save({'state_dict': model.state_dict(), **extra}, path)


def to_tensor(img):
    """PIL image or uint8 HxWx3 array -> normalised 1x3xHxW float tensor (same as the authors' transform)."""
    a = np.asarray(img.convert('RGB') if isinstance(img, Image.Image) else img, dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None]


@torch.no_grad()
def predict(model, img, return_map=False):
    """Count (and optionally the density map as a float32 array) for one image at native resolution."""
    dev = next(model.parameters()).device
    dm = model(to_tensor(img).to(dev))
    count = float(dm.sum())
    if return_map:
        return count, dm.squeeze().float().cpu().numpy()
    return count


# ---------------------------------------------------------------------------------------------------
# Gated test-time upscaling (targets W1: heads too small for the network)
# ---------------------------------------------------------------------------------------------------
def density_per_10k(count, img):
    w, h = img.size
    return 1e4 * count / max(1, w * h)


def upscale(img, factor, max_side=2048):
    w, h = img.size
    f = min(factor, max_side / max(w, h))
    if f <= 1.0:
        return img, 1.0
    return img.resize((round(w * f), round(h * f)), Image.LANCZOS), f


class TTAGate:
    """Re-run the image at `factor`x only when the first-pass predicted density exceeds `tau`.

    Enlarging helps dense scenes (small heads) and hurts sparse ones (failure analysis, scale asymmetry),
    so the decision is made per image from the model's own first-pass density. `tau` is calibrated on the
    validation split, never on test data.
    """

    def __init__(self, tau=float('inf'), factor=1.5):
        self.tau, self.factor = float(tau), float(factor)

    def to_json(self, path):
        with open(path, 'w') as f:
            json.dump({'tau': self.tau, 'factor': self.factor}, f, indent=1)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d['tau'], d['factor'])

    def predict(self, model, img, first=None, return_map=False):
        """Returns (count, used_upscale[, density map]). `first` = already computed first-pass count."""
        if first is None or return_map:
            out = predict(model, img, return_map=return_map)
            first, dm = (out if return_map else (out, None))
        if density_per_10k(first, img) > self.tau:
            big, f = upscale(img, self.factor)
            if f > 1.0:
                if return_map:
                    c, m2 = predict(model, big, return_map=True)
                    return c, True, m2
                return predict(model, big), True
        return (first, False, dm) if return_map else (first, False)


def normalised_mae(pred, gts, groups):
    """Mean over datasets of MAE / mean true count (so dense datasets do not dominate)."""
    pred, gts, groups = np.asarray(pred, float), np.asarray(gts, float), np.asarray(groups)
    return float(np.mean([np.abs(pred[groups == g] - gts[groups == g]).mean() / max(gts[groups == g].mean(), 1e-6)
                          for g in np.unique(groups)]))


def calibrate_gate(model, images, gts, groups, factors=(1.5, 2.0), first_counts=None):
    """Choose (tau, factor) minimising the normalised MAE on validation images.

    images: list of PIL images; gts: true counts; groups: dataset name per image.
    Returns (TTAGate, rows) where rows lists every candidate tried.
    """
    first = np.array(first_counts if first_counts is not None else [predict(model, im) for im in images])
    dens = np.array([density_per_10k(c, im) for c, im in zip(first, images)])
    best = (normalised_mae(first, gts, groups), float('inf'), float(factors[0]))
    rows = [dict(tau='off', factor=None, nMAE=best[0], share_upscaled=0.0)]
    for fac in factors:
        up = np.array([predict(model, upscale(im, fac)[0]) for im in images])
        for tau in np.unique(np.quantile(dens, np.linspace(0, 0.95, 20))):
            pred = np.where(dens > tau, up, first)
            err = normalised_mae(pred, gts, groups)
            rows.append(dict(tau=float(tau), factor=fac, nMAE=err, share_upscaled=float((dens > tau).mean())))
            if err < best[0]:
                best = (err, float(tau), float(fac))
    return TTAGate(best[1], best[2]), rows
