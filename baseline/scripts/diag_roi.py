"""Diagnose the UCSD / VENICE gap between our evaluation and the paper's Table 5.

Re-implements the authors' test pipeline for ROI datasets frame by frame, then
changes ONE thing at a time to see which choice moves MAE towards the paper.
Run from the repo root:  python diag_roi.py UCSD   or   python diag_roi.py VENICE
"""
import sys, os, glob, warnings
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import zoom
from torchvision import transforms

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
from Model import vgg_19
from Dataset import dataprocessor as dp

NAME = sys.argv[1].upper()
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
PAPER = {'UCSD': 0.75, 'VENICE': 8.2}[NAME]

model = vgg_19.VGG_Baysian_Ma(vgg_19.make_layers(vgg_19.cfg['Baysian_Ma'], batch_norm=True), True)  # same as test.py, no download
ck = torch.load(f'Model/model_pretrain/{NAME.lower()}.tar', map_location=DEV)
model.load_state_dict(ck['state_dict'])
model = model.to(DEV).eval()
print(f'{NAME}: checkpoint epoch {ck.get("epoch")}, device {DEV}')

ext = 'png' if NAME == 'UCSD' else 'jpg'
frames = sorted(glob.glob(f'Dataset/{NAME}/test_data/*/*.{ext}'))
print('test frames:', len(frames))

if NAME == 'UCSD':
    tf = transforms.Compose([transforms.Grayscale(3), transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
else:
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def dots_in(dots, roi):
    """Authors' dot_map_with_roi: truncate to int, clip, keep dots inside the mask."""
    if dots.shape[0] == 0:
        return 0
    d = dots[:, :2].astype(np.int_)
    d[:, 0] = np.clip(d[:, 0], 0, roi.shape[1] - 1)
    d[:, 1] = np.clip(d[:, 1], 0, roi.shape[0] - 1)
    return int(roi[d[:, 1], d[:, 0]].astype(bool).sum())


def zoom_mask(roi, ratio, mode):
    if mode == 'bool_order1':      # what the authors' roi_resize does (bool in, bool out)
        return zoom(roi.astype(bool), ratio, order=1).astype(bool)
    if mode == 'float_ge_0.5':     # interpolate as float, round
        return zoom(roi.astype(np.float64), ratio, order=1) >= 0.5
    if mode == 'nearest':
        return zoom(roi.astype(bool), ratio, order=0).astype(bool)
    raise ValueError(mode)


@torch.no_grad()
def predict(img):
    return model(tf(img).unsqueeze(0).to(DEV)).squeeze()


def run(resample=None, mask_mode='bool_order1', gt_mode='code', apply_roi=True):
    errs = []
    for f in frames:
        folder, base = os.path.split(f)
        no = os.path.splitext(base)[0]
        dots = np.load(os.path.join(folder, 'gt_points', no + '.npy'))
        if dots.ndim == 1:
            dots = dots[None, :2] if dots.size >= 2 else np.zeros((0, 2))
        roi = np.load(os.path.join(folder, 'roi', no + '.npy')).astype(bool)
        img = Image.open(f).convert('L' if NAME == 'UCSD' else 'RGB')

        if NAME == 'UCSD':
            size = np.array((720, 480))
            ratio = size / np.array(img.size)
            img = img.resize(tuple(size), resample) if resample is not None else img.resize(tuple(size))
            rr = (size[1] / roi.shape[0], size[0] / roi.shape[1])
            roi_gt = zoom_mask(roi, rr, 'nearest')            # authors use order 0 for GT dots
            gt = dots_in(dots * ratio, roi_gt) if gt_mode == 'code' else dots_in(dots, roi)
            dm = predict(img)
            if not apply_roi:
                pred = dm.sum().item()
            else:
                roi_pd = torch.from_numpy(zoom_mask(roi, rr, mask_mode))[None]
                pred = dp.Data_Processing.density_map_with_roi(dm, 8, roi_pd).sum().item()
        else:
            gt = dots_in(dots, roi) if gt_mode == 'code' else dots.shape[0]
            dm = predict(img)
            if not apply_roi:
                pred = dm.sum().item()
            else:
                m = zoom_mask(roi, (dm.shape[-2] / roi.shape[0], dm.shape[-1] / roi.shape[1]), mask_mode)
                pred = (dm.cpu() * torch.from_numpy(m)).sum().item()
        errs.append(pred - gt)
    e = np.array(errs)
    return np.abs(e).mean(), np.sqrt((e ** 2).mean()), e.mean()


tests = [('A. authors pipeline (should match our test.py run)', {}),
         ('B. prediction mask: float zoom >= 0.5', {'mask_mode': 'float_ge_0.5'}),
         ('C. prediction mask: nearest-neighbour zoom', {'mask_mode': 'nearest'}),
         ('D. no ROI on prediction (whole map)', {'apply_roi': False})]
if NAME == 'UCSD':
    tests += [(f'E. image resize {n}', {'resample': r}) for n, r in
              [('NEAREST', Image.NEAREST), ('BILINEAR', Image.BILINEAR),
               ('BICUBIC', Image.BICUBIC), ('LANCZOS', Image.LANCZOS)]]
else:
    tests += [('E. GT = all dots (no ROI) and no ROI on prediction', {'gt_mode': 'all', 'apply_roi': False})]

print(f'\npaper MAE: {PAPER}')
print(f'{"variant":58s} {"MAE":>7s} {"RMSE":>7s} {"mean(pred-gt)":>14s}')
for label, kw in tests:
    mae, rmse, bias = run(**kw)
    print(f'{label:58s} {mae:7.3f} {rmse:7.3f} {bias:14.3f}')
