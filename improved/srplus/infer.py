"""Single-image inference and side-by-side comparison (for the demo, step 10).

    python -m srplus.infer --image img.jpg [--points gt.npy] --model baseline=<vscrowd.tar> --model B=<best.pth> \
        [--stress noise 25] --out compare.png

Shows the input (with true heads if --points is given), then each model's density map and count. With
--stress the image is first damaged with the same code as the stress tests, to show previously failing cases.
A gate.json next to a checkpoint adds the "+TTA" result.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import data, model as M  # noqa: E402
import common  # noqa: E402


def compare(img, specs, points=None, title=None, out=None):
    """specs: list of (name, net, gate or None). Returns {name: count} and saves the figure if out is given."""
    res = {}
    fig, axs = plt.subplots(1, 1 + len(specs), figsize=(4.5 * (1 + len(specs)), 4.2), squeeze=False)
    axs = axs[0]
    axs[0].imshow(img)
    if points is not None and len(points):
        axs[0].scatter(points[:, 0], points[:, 1], s=3, c='lime')
    axs[0].set_title('input' + (f' | true {len(points)}' if points is not None else ''))
    for ax, (name, net, gate) in zip(axs[1:], specs):
        if gate is None:
            cnt, dm = M.predict(net, img, return_map=True); up = False
        else:
            cnt, up, dm = gate.predict(net, img, return_map=True)
        res[name] = cnt
        ax.imshow(dm, cmap='jet')
        ax.set_title(f'{name}: {cnt:.1f}' + (' (x upscaled)' if up else ''))
    for ax in axs:
        ax.axis('off')
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=140, bbox_inches='tight')
    plt.close(fig)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image', required=True)
    ap.add_argument('--points', default=None)
    ap.add_argument('--model', action='append', required=True, help='name=checkpoint')
    ap.add_argument('--stress', nargs=2, default=None, metavar=('KIND', 'LEVEL'))
    ap.add_argument('--out', default='compare.png')
    a = ap.parse_args(argv)
    img = data.load_image(a.image)
    pts = data.load_points(a.points) if a.points else None
    if a.stress:
        kind, level = a.stress[0], float(a.stress[1])
        img, p2 = common.apply_stress(img, pts if pts is not None else np.zeros((0, 2), np.float32), kind,
                                      int(level) if kind in ('noise', 'blur', 'lowres', 'jpeg') else level, seed=0)
        pts = p2 if pts is not None else None
    specs = []
    for s in a.model:
        name, path = s.split('=', 1)
        net = M.load_model(path)
        specs.append((name, net, None))
        g = os.path.join(os.path.dirname(path), 'gate.json')
        if os.path.exists(g):
            specs.append((name + '+TTA', net, M.TTAGate.from_json(g)))
    res = compare(img, specs, pts, os.path.basename(a.image) + (f' | {a.stress[0]} {a.stress[1]}' if a.stress else ''), a.out)
    for k, v in res.items():
        print(f'{k:14s} {v:9.1f}')
    print('saved', a.out)


if __name__ == '__main__':
    main()
