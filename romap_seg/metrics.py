"""Unified evaluation metrics and paired statistical tests for RoMAP-Seg."""

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import rankdata

from lib.metrics_journal import compute_ece, paired_wilcoxon_pvalue, safe_assd, safe_hd95


def compute_swap_specificity(mat, i, j):
    """Symmetric pairwise cross-rater swap specificity Δ_swap(i, j) in percent.

    Δ_swap(i, j) = 0.5 * [(M[i, i] - M[j, i]) + (M[j, j] - M[i, j])] * 100
    """
    return 0.5 * ((mat[i, i] - mat[j, i]) + (mat[j, j] - mat[i, j])) * 100.0


def bayes_expected_dice_thresh(prob_vol):
    """Zero-parameter Bayes-optimal Dice threshold maximizing E[Dice] under calibrated probs."""
    p = np.asarray(prob_vol, dtype=np.float64).ravel()
    s_p = float(p.sum())
    if s_p < 1e-4:
        return 0.5
    best_t, best_ed = 0.5, -1.0
    for t in np.linspace(0.25, 0.55, 31):
        m = p > t
        ed = 2.0 * float(p[m].sum()) / (s_p + float(m.sum()) + 1e-8)
        if ed > best_ed:
            best_ed, best_t = ed, float(t)
    return best_t


def _hd95_worker(args):
    p_bin, g_bin = args
    return safe_hd95(p_bin, g_bin)


def _assd_worker(args):
    p_bin, g_bin = args
    return safe_assd(p_bin, g_bin)


def compute_dice_per_case(probs, gts, thresh=0.5):
    """
    probs: (N, R, H, W) tensor in [0, 1]
    gts:   (N, R, H, W) tensor in {0, 1}
    Returns (N, R) numpy float64 binary Dice per (case, rater).
    """
    pb = (probs > thresh).float()
    gb = (gts > 0.5).float()
    inter = (pb * gb).sum(dim=(-2, -1))
    psum = pb.sum(dim=(-2, -1))
    gsum = gb.sum(dim=(-2, -1))
    denom = psum + gsum
    dice = torch.where(denom > 0, (2.0 * inter) / denom.clamp(min=1e-8), torch.ones_like(denom))
    return dice.cpu().numpy().astype(np.float64)


def compute_roi_ece_and_brier(probs, gts, roi_masks):
    """
    Computes ECE and Brier strictly over y-independent ROI pixels (`roi_masks > 0.5`).
      probs:     (N, R, H, W)
      gts:       (N, R, H, W)
      roi_masks: (N, 1, H, W)
    """
    N, R, H, W = probs.shape
    mask_exp = (roi_masks > 0.5).expand(N, R, H, W)
    p_roi = probs[mask_exp].detach().cpu().numpy().astype(np.float64)
    y_roi = gts[mask_exp].detach().cpu().numpy().astype(np.float64)
    if p_roi.size == 0:
        return 0.0, 0.0
    ece = compute_ece(p_roi, y_roi, n_bins=15)
    brier = float(np.mean((p_roi - y_roi) ** 2))
    return ece, brier


def compute_hd95_parallel(probs, gts, pool, thresh=0.5):
    """Returns (N, R) float64 array of exact safe_hd95."""
    N, R, H, W = probs.shape
    pb = (probs > thresh).cpu().numpy()
    gb = (gts > 0.5).cpu().numpy()
    pairs = [(pb[i, r], gb[i, r]) for i in range(N) for r in range(R)]
    vals = list(pool.map(_hd95_worker, pairs, chunksize=64))
    return np.array(vals, dtype=np.float64).reshape(N, R)


def compute_assd_parallel(probs, gts, pool, thresh=0.5):
    """Returns float mean ASSD across (N, R)."""
    N, R, H, W = probs.shape
    pb = (probs > thresh).cpu().numpy()
    gb = (gts > 0.5).cpu().numpy()
    pairs = [(pb[i, r], gb[i, r]) for i in range(N) for r in range(R)]
    vals = list(pool.map(_assd_worker, pairs, chunksize=64))
    return float(np.mean(vals))


def _surface_metrics_worker(args):
    """
    Computes (HD95, NSD@1px, NSD@2px) in one pass per 2D binary mask pair.
    Surface extracted with 3x3 connectivity and border_value=0 so 1px lesions remain intact.
    """
    p_bin, g_bin = args
    p = np.asarray(p_bin, dtype=bool)
    g = np.asarray(g_bin, dtype=bool)
    p_any = p.any()
    g_any = g.any()
    if not p_any and not g_any:
        return 0.0, 1.0, 1.0
    if p_any != g_any:
        h, w = g.shape[-2], g.shape[-1]
        return float(np.hypot(h, w)), 0.0, 0.0

    hd = safe_hd95(p, g)
    struct = np.ones((3, 3), dtype=bool)
    sp = p ^ binary_erosion(p, structure=struct, border_value=0)
    sg = g ^ binary_erosion(g, structure=struct, border_value=0)
    if not sp.any():
        sp = p
    if not sg.any():
        sg = g
    dt_p = distance_transform_edt(~sp)
    dt_g = distance_transform_edt(~sg)
    d_p2g = dt_g[sp]
    d_g2p = dt_p[sg]
    denom = float(sp.sum() + sg.sum())
    nsd1 = float(((d_p2g <= 1.0 + 1e-6).sum() + (d_g2p <= 1.0 + 1e-6).sum()) / denom)
    nsd2 = float(((d_p2g <= 2.0 + 1e-6).sum() + (d_g2p <= 2.0 + 1e-6).sum()) / denom)
    return hd, nsd1, nsd2


def compute_surface_metrics_parallel(probs, gts, pool, thresh=0.5):
    """Returns (hd95 (N, R), nsd1 (N, R), nsd2 (N, R)) float64 arrays."""
    N, R, _, _ = probs.shape
    pb = (probs > thresh).cpu().numpy()
    gb = (gts > 0.5).cpu().numpy()
    pairs = [(pb[i, r], gb[i, r]) for i in range(N) for r in range(R)]
    vals = np.array(list(pool.map(_surface_metrics_worker, pairs, chunksize=64)), dtype=np.float64)
    vals = vals.reshape(N, R, 3)
    return vals[:, :, 0], vals[:, :, 1], vals[:, :, 2]


def compute_uncertain_ece(probs, gts, u_map, thresh=0.25):
    """Computes ECE strictly on pixels where normalized Stage-I uncertainty > thresh."""
    N, R, H, W = probs.shape
    peak = u_map.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
    u_mask = ((u_map / peak) > thresh).expand(N, R, H, W)
    p_u = probs[u_mask].detach().cpu().numpy().astype(np.float64)
    y_u = gts[u_mask].detach().cpu().numpy().astype(np.float64)
    if p_u.size == 0:
        return 0.0
    return float(compute_ece(p_u, y_u, n_bins=15))


def paired_stats_summary(a, b, seed=2026, n_boot=2000):
    """
    Computes paired mean delta (a - b), paired bootstrap 95% CI, exact Wilcoxon p,
    and matched-pairs rank-biserial correlation effect size r over N unique cases.
    """
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    diff = a_arr - b_arr
    n = diff.size
    mean_d = float(diff.mean())

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    pval = paired_wilcoxon_pvalue(a_arr, b_arr)
    nz = diff[np.abs(diff) > 1e-12]
    if nz.size == 0:
        r_eff = 0.0
    else:
        ranks = rankdata(np.abs(nz))
        w_pos = float(ranks[nz > 0].sum())
        w_neg = float(ranks[nz < 0].sum())
        r_eff = (w_pos - w_neg) / max(w_pos + w_neg, 1e-12)
    return mean_d, float(ci_lo), float(ci_hi), float(pval), float(r_eff)


def holm_bonferroni(pvals):
    """Returns Holm-Bonferroni adjusted p-values in original order."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()
