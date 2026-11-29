"""Statistics of SR's regulariser, estimated from pseudo pairs instead of real consecutive frames.

Follows the authors' code (Utils/statistics.py) step by step:
  * epsilon* : 95th percentile (paper: "slightly modified version of Eq. 3 for robustness to outlier frames")
               of || C_{t+1} - C_t ||_1 over training crops, computed from ground-truth head points
               (Gaussian bandwidth 8, frequency grid [-0.3, 0.3]^2, step 0.01)
  * S(w)     : mean |C_{t+1}(w) - C_t(w)|^2 divided by the mean head count, per group, averaged over groups
               (groups = datasets here, video clips in the authors' code)
  * Lambda   : fitted with the authors' `Tools.fit_lambda` so that (1 - exp(-w'Lw)) exp(-g^2 |w|^2) ~ S(w)
The fitted h_Lambda(w) is the `var_kernel` that the authors' `V_Chf_reg` turns into the weight H_t(w).
"""
import numpy as np
import torch

from . import paths  # noqa: F401
from Dataset import dataprocessor as dp      # authors' module
from Utils.statistics import Tools             # authors' module

CHF_STEP, CHF_TIK, BANDWIDTH = 30, 0.01, 8


def chf(points, device):
    p = torch.from_numpy(np.asarray(points, np.float32).reshape(-1, 2)).to(device)
    c = dp.Generating_data_from_dotted_annotation.construct_characteristic_function(
        p, BANDWIDTH, step=CHF_STEP, step_length=CHF_TIK)
    return c.to(device)


def estimate(splits, sampler, n_per_split=600, percentile=95, seed=0, device=None):
    """splits: list of data.Split (training splits); sampler: pairs.PairSampler.

    Returns a dict with eps_star, h_r (torch 60x60), Lambda (2x2), S (60x60), and summaries.
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(seed)
    l1_all, s_groups, per_group = [], [], {}
    for sp in splits:
        sq, counts, l1 = [], [], []
        for _ in range(n_per_split):
            i = int(rng.integers(len(sp)))
            img, pts = sp.get(i)
            s = sampler.sample(img, pts, rng)
            d = chf(s['pts_post'], device) - chf(s['pts_pre'], device)
            l1.append(float(torch.sum(torch.norm(d, dim=2)) * CHF_TIK ** 2))
            sq.append(torch.norm(d, dim=-1) ** 2)
            counts.append(len(s['pts_pre']))
        norm = max(float(np.mean(counts)), 1.0)
        s_groups.append(torch.stack(sq).mean(0) / norm)
        l1_all += l1
        per_group[sp.dataset] = dict(l1_median=float(np.median(l1)), l1_p95=float(np.percentile(l1, percentile)),
                                     mean_heads_per_crop=float(np.mean(counts)))
    S = torch.stack(s_groups).mean(0)
    torch.manual_seed(seed)
    A, h_r, _, _ = Tools.fit_lambda(CHF_STEP, CHF_TIK, S, BANDWIDTH, device=device)
    lam = (A @ A.T).cpu().numpy()
    return dict(eps_star=float(np.percentile(l1_all, percentile)), h_r=h_r.detach().cpu(), Lambda=lam,
                S=S.cpu(), percentile=percentile, n_pairs=len(l1_all), per_group=per_group,
                fit_error=float(torch.mean((h_r.to(S.device) - S) ** 2)))


def save(stats, path):
    torch.save(stats, path)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def build_loss(stats, alpha):
    """Authors' composite loss: ChF ground-truth loss + alpha * motion-tolerant regulariser (Eq. 13)."""
    from Loss import chfloss
    main = chfloss.V_Chf_L2(CHF_STEP, CHF_TIK, 8, 0)
    if alpha == 0 or stats is None:
        return main
    boundary = {1: {'max': np.float64(stats['eps_star']), 'min': -1e6}}
    reg = chfloss.V_Chf_reg(CHF_STEP, CHF_TIK, 8, 0, boundary, stats['h_r'].float())
    return chfloss.V_reg_comp(main, reg, alpha)
