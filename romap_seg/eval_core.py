"""Shared Prob. U-Net / Stage-I loaders, convex MAP solvers, and fixed-support evaluator."""

import copy
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from configs.config import Config
from dataloader.riga_dataset import SupportBank, preprocess_riga_batch
from lib.UCSPersona import UCSPersona

from .metrics import (
    compute_assd_parallel,
    compute_dice_per_case,
    compute_hd95_parallel,
    compute_roi_ece_and_brier,
)

LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5


K_LIST = [1, 2, 3, 5]


N_EPISODES = 20


BASIS_SPECS = {
    "B0_Global2": [0, 1],
    "Physics5": [0, 1, 8, 9, 10],
    "Tangent8": [0, 1, 2, 3, 4, 5, 6, 7],
    "TangentPhysics11": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
}


@torch.no_grad()
def build_agnostic_bases(net, imgs):
    """
    Extracts frozen Stage-I rulers and builds 11 morphology/orientation/modality-agnostic
    basis channels + y-independent ROI weights:
      phi11[:, 0]: l = logit(clamp(p_mean, 1e-4, 1-1e-4))
      phi11[:, 1]: 1.0
      phi11[:, 2..7]: Stage-I generative tangent basis J_0..J_5
      phi11[:, 8]: w_soft * u_norm
      phi11[:, 9]: w_soft * c_fisher
      phi11[:, 10]: w_soft * g_perp
    """
    feats, mu, sigma, p_mean, u_map = net.extract_stage1_rulers(imgs)
    N, C, H, W = imgs.shape
    d = mu.shape[1]

    l = torch.logit(p_mean.clamp(1e-4, 1.0 - 1e-4))
    peak = u_map.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
    u_norm = (u_map / peak).clamp(0.0, 1.0)
    w_soft = 0.12 + 0.88 * u_norm

    roi_bin = F.max_pool2d((p_mean > 0.01).float(), kernel_size=7, stride=1, padding=3)
    w_roi = u_norm + 0.05 * roi_bin
    w_hat = w_roi / (w_roi.sum(dim=(-2, -1), keepdim=True) + 16.0)

    # Generative tangent basis J_0..J_{d-1}
    delta = 0.5
    j_list = []
    for j in range(d):
        zp = mu.clone()
        zm = mu.clone()
        zp[:, j] = zp[:, j] + delta * sigma[:, j]
        zm[:, j] = zm[:, j] - delta * sigma[:, j]
        jj = (net.fcomb_fast(feats, zp) - net.fcomb_fast(feats, zm)) / (2.0 * delta)
        j_list.append(jj)
    j_all = torch.cat(j_list, dim=1)  # (N, d, H, W)

    # Fisher foreground-vs-ring channel projection Contrast c_fisher
    fg_mask = (p_mean > 0.5).float()
    ring_mask = (F.max_pool2d((p_mean > 0.05).float(), kernel_size=9, stride=1, padding=4) - fg_mask).clamp(0.0, 1.0)
    fg_cnt = fg_mask.sum(dim=(-2, -1), keepdim=True)
    rg_cnt = ring_mask.sum(dim=(-2, -1), keepdim=True)
    mu_fg = (imgs * fg_mask).sum(dim=(-2, -1), keepdim=True) / fg_cnt.clamp(min=1.0)
    mu_rg = (imgs * ring_mask).sum(dim=(-2, -1), keepdim=True) / rg_cnt.clamp(min=1.0)
    diff_v = mu_fg - mu_rg
    v_norm = torch.linalg.norm(diff_v, dim=1, keepdim=True)
    fallback_v = torch.full_like(diff_v, 1.0 / math.sqrt(float(C)))
    v_hat = torch.where(
        (fg_cnt >= 1.0) & (rg_cnt >= 1.0) & (v_norm > 1e-5),
        diff_v / v_norm.clamp(min=1e-5),
        fallback_v,
    )
    proj = (imgs * v_hat).sum(dim=1, keepdim=True)

    m_roi = (p_mean > 0.05).float()
    m_cnt = m_roi.sum(dim=(-2, -1), keepdim=True)
    r_mean = (proj * m_roi).sum(dim=(-2, -1), keepdim=True) / m_cnt.clamp(min=1.0)
    r_var = (((proj - r_mean) ** 2) * m_roi).sum(dim=(-2, -1), keepdim=True) / m_cnt.clamp(min=1.0)
    r_std = torch.sqrt(r_var).clamp(min=1e-4)
    f_mean = proj.mean(dim=(-2, -1), keepdim=True)
    f_std = proj.std(dim=(-2, -1), unbiased=False, keepdim=True).clamp(min=1e-4)
    c_fisher = torch.where(
        m_cnt >= 4.0,
        ((proj - r_mean) / r_std).clamp(-3.0, 3.0),
        ((proj - f_mean) / f_std).clamp(-3.0, 3.0),
    )

    # Normal edge contrast gradient g_perp along outward normal of p_mean
    p_pad = F.pad(p_mean, (1, 1, 1, 1), mode="replicate")
    c_pad = F.pad(c_fisher, (1, 1, 1, 1), mode="replicate")
    dp_x = 0.5 * (p_pad[:, :, 1:-1, 2:] - p_pad[:, :, 1:-1, :-2])
    dp_y = 0.5 * (p_pad[:, :, 2:, 1:-1] - p_pad[:, :, :-2, 1:-1])
    dc_x = 0.5 * (c_pad[:, :, 1:-1, 2:] - c_pad[:, :, 1:-1, :-2])
    dc_y = 0.5 * (c_pad[:, :, 2:, 1:-1] - c_pad[:, :, :-2, 1:-1])
    grad_mag = torch.sqrt(dp_x * dp_x + dp_y * dp_y) + 1e-4
    nx = -dp_x / grad_mag
    ny = -dp_y / grad_mag
    g_perp = (nx * dc_x + ny * dc_y).clamp(-3.0, 3.0)

    ones = torch.ones_like(l)
    phi11 = torch.cat(
        [l, ones, j_all, w_soft * u_norm, w_soft * c_fisher, w_soft * g_perp], dim=1
    )
    return {
        "phi11": phi11,
        "w_hat": w_hat,
        "roi_bin": roi_bin,
        "p_mean": p_mean,
        "u_map": u_map,
        "feats": feats,
        "mu": mu,
        "sigma": sigma,
    }


def precompute_loader_cache(net, loader, batch_size_imgs=32):
    imgs_l, msks_l, phi_l, w_l, roi_l, pm_l, um_l, feats_l, mu_l, sig_l = (
        [], [], [], [], [], [], [], [], [], []
    )
    # Re-batch if loader batch_size is 1 for faster GPU precomputation
    raw_items = list(loader)
    all_patch = torch.cat([x[0] for x in raw_items], dim=0)
    all_masks = torch.cat([x[1] for x in raw_items], dim=0)
    with torch.no_grad():
        for i0 in range(0, all_patch.shape[0], batch_size_imgs):
            i1 = min(i0 + batch_size_imgs, all_patch.shape[0])
            pt, mt = preprocess_riga_batch(all_patch[i0:i1], all_masks[i0:i1], training=False)
            out = build_agnostic_bases(net, pt.cuda())
            imgs_l.append(pt.cpu())
            msks_l.append(mt.cpu())
            phi_l.append(out["phi11"].cpu())
            w_l.append(out["w_hat"].cpu())
            roi_l.append(out["roi_bin"].cpu())
            pm_l.append(out["p_mean"].cpu())
            um_l.append(out["u_map"].cpu())
            feats_l.append(out["feats"].cpu())
            mu_l.append(out["mu"].cpu())
            sig_l.append(out["sigma"].cpu())
    return {
        "imgs": torch.cat(imgs_l, dim=0),
        "masks": torch.cat(msks_l, dim=0),
        "phi11": torch.cat(phi_l, dim=0),
        "w_hat": torch.cat(w_l, dim=0),
        "roi_bin": torch.cat(roi_l, dim=0),
        "p_mean": torch.cat(pm_l, dim=0),
        "u_map": torch.cat(um_l, dim=0),
        "feats": torch.cat(feats_l, dim=0),
        "mu": torch.cat(mu_l, dim=0),
        "sigma": torch.cat(sig_l, dim=0),
    }


def precompute_indices_cache(net, dataset, indices, batch_size=32):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
    return precompute_loader_cache(net, loader, batch_size_imgs=batch_size)


@torch.no_grad()
def solve_convex_map_newton(phi_k, w_hat_k, y_k, lam_vec, max_iters=12, tol=1e-5):
    """
    Batched strictly convex Damped Newton-Raphson with trust-region norm scaling
    and Armijo backtracking line search.
      phi_k:   (M, K, D, H, W)
      w_hat_k: (M, K, 1, H, W)  -- strictly y-independent weights!
      y_k:     (M, K, H, W)
      lam_vec: (D,)
    Returns (theta_star (M, D), H_star (M, D, D)).
    """
    M, K, D, H, W = phi_k.shape
    device = phi_k.device
    w_flat = w_hat_k.squeeze(2)  # (M, K, H, W)
    theta0 = torch.zeros(D, device=device, dtype=torch.float32)
    theta0[0] = 1.0
    theta = theta0.unsqueeze(0).expand(M, D).clone()
    lam_mat = torch.diag(lam_vec).unsqueeze(0)
    eye = torch.eye(D, device=device, dtype=torch.float32).unsqueeze(0)

    def _obj(th):
        logits = torch.einsum("md,mkdhw->mkhw", th, phi_k)
        # Stable softplus BCE: softplus(z) - y*z
        nll = F.softplus(logits) - y_k * logits
        data_l = (w_flat * nll).sum(dim=(1, 2, 3))
        prior_l = 0.5 * (((th - theta0.unsqueeze(0)) ** 2) * lam_vec.unsqueeze(0)).sum(dim=1)
        return data_l + prior_l, logits

    obj_cur, logits_cur = _obj(theta)
    alphas = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625], device=device)

    for _ in range(max_iters):
        prob = torch.sigmoid(logits_cur)
        pq = (prob * (1.0 - prob)).clamp(min=1e-6)
        err = prob - y_k

        g = (theta - theta0.unsqueeze(0)) * lam_vec.unsqueeze(0) + torch.einsum(
            "mkhw,mkdhw->md", w_flat * err, phi_k
        )
        hess = (
            lam_mat.expand(M, D, D)
            + torch.einsum("mkhw,mkdhw,mkehw->mde", w_flat * pq, phi_k, phi_k)
            + 1e-5 * eye
        )
        delta = torch.linalg.solve(hess, g.unsqueeze(-1)).squeeze(-1)
        d_norm = torch.linalg.norm(delta, dim=1, keepdim=True)
        step_dir = delta * torch.clamp(2.0 / (d_norm + 1e-8), max=1.0)
        g_dot_d = (g * step_dir).sum(dim=1)

        if float(d_norm.max().item()) < tol:
            break

        # Vectorized Armijo backtracking across M tasks
        best_th = theta
        best_obj = obj_cur
        best_lg = logits_cur
        accepted = torch.zeros(M, dtype=torch.bool, device=device)
        for a in alphas:
            if accepted.all():
                break
            th_try = theta - a * step_dir
            th_try[:, 0] = th_try[:, 0].clamp(0.20, 4.0)
            obj_try, lg_try = _obj(th_try)
            ok = (~accepted) & (obj_try <= obj_cur - 1e-4 * a * g_dot_d)
            if ok.any():
                best_th = torch.where(ok.unsqueeze(1), th_try, best_th)
                best_obj = torch.where(ok, obj_try, best_obj)
                best_lg = torch.where(ok.view(M, 1, 1, 1), lg_try, best_lg)
                accepted = accepted | ok
        theta, obj_cur, logits_cur = best_th, best_obj, best_lg

    prob_f = torch.sigmoid(logits_cur)
    pq_f = (prob_f * (1.0 - prob_f)).clamp(min=1e-6)
    H_star = (
        lam_mat.expand(M, D, D)
        + torch.einsum("mkhw,mkdhw,mkehw->mde", w_flat * pq_f, phi_k, phi_k)
        + 1e-5 * eye
    )
    assert not torch.isnan(theta).any() and not torch.isnan(H_star).any()
    return theta, H_star


@torch.no_grad()
def solve_convex_map_seen_chunked(phi_sup, w_hat_sup, y_sup, lam_vec, max_iters=12, chunk_size=64):
    """
    Fits theta_r for R raters across large N support images in memory-safe chunks.
      phi_sup:   (N, D, H, W)
      w_hat_sup: (N, 1, H, W)
      y_sup:     (R, N, H, W)
    """
    N, D, H, W = phi_sup.shape
    R = y_sup.shape[0]
    device = phi_sup.device
    theta0 = torch.zeros(D, device=device, dtype=torch.float32)
    theta0[0] = 1.0
    theta = theta0.unsqueeze(0).expand(R, D).clone()
    lam_mat = torch.diag(lam_vec).unsqueeze(0)
    eye = torch.eye(D, device=device, dtype=torch.float32).unsqueeze(0)

    def _obj_chunked(th):
        tot = 0.5 * (((th - theta0.unsqueeze(0)) ** 2) * lam_vec.unsqueeze(0)).sum(dim=1)
        for i0 in range(0, N, chunk_size):
            i1 = min(i0 + chunk_size, N)
            lg = torch.einsum("rd,cdhw->rchw", th, phi_sup[i0:i1])
            nll = F.softplus(lg) - y_sup[:, i0:i1] * lg
            tot = tot + (w_hat_sup[i0:i1, 0].unsqueeze(0) * nll).sum(dim=(1, 2, 3))
        return tot

    obj_cur = _obj_chunked(theta)
    for _ in range(max_iters):
        g = (theta - theta0.unsqueeze(0)) * lam_vec.unsqueeze(0)
        hess = lam_mat.expand(R, D, D).clone()
        for i0 in range(0, N, chunk_size):
            i1 = min(i0 + chunk_size, N)
            ph = phi_sup[i0:i1]
            wf = w_hat_sup[i0:i1, 0].unsqueeze(0)
            ys = y_sup[:, i0:i1]
            lg = torch.einsum("rd,cdhw->rchw", theta, ph)
            pr = torch.sigmoid(lg)
            pq = (pr * (1.0 - pr)).clamp(min=1e-6)
            g = g + torch.einsum("rchw,cdhw->rd", wf * (pr - ys), ph)
            hess = hess + torch.einsum("rchw,cdhw,cehw->rde", wf * pq, ph, ph)
        hess = hess + 1e-5 * eye
        delta = torch.linalg.solve(hess, g.unsqueeze(-1)).squeeze(-1)
        d_norm = torch.linalg.norm(delta, dim=1, keepdim=True)
        if float(d_norm.max().item()) < 1e-5:
            break
        step_dir = delta * torch.clamp(2.0 / (d_norm + 1e-8), max=1.0)
        g_dot_d = (g * step_dir).sum(dim=1)
        for a in [1.0, 0.5, 0.25, 0.125, 0.0625]:
            th_try = theta - a * step_dir
            th_try[:, 0] = th_try[:, 0].clamp(0.20, 4.0)
            obj_try = _obj_chunked(th_try)
            ok = obj_try <= obj_cur - 1e-4 * a * g_dot_d
            if ok.any():
                theta = torch.where(ok.unsqueeze(1), th_try, theta)
                obj_cur = torch.where(ok, obj_try, obj_cur)
            if ok.all():
                break
    return theta


def run_fcomb_fewshot_ft(fcomb_template, sup_feats, sup_mu, sup_w_hat, sup_y, qry_feats, qry_mu, steps=25, lr=2e-3, l2_w=0.02):
    """
    Strong gradient baseline on frozen Stage I: fine-tunes ONLY `fcomb` (~1.2K params)
    on K support scans for 1 rater with L2 weight anchor, returning query probs and adapt ms.
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fcomb = copy.deepcopy(fcomb_template).cuda()
    fcomb.train()
    orig_params = [p.detach().clone() for p in fcomb.parameters()]
    params = [p for p in fcomb.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)

    K, C, H, W = sup_feats.shape
    z_sup = sup_mu.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
    sup_in = torch.cat([sup_feats, z_sup], dim=1)
    wf = sup_w_hat.squeeze(1)

    for _ in range(steps):
        opt.zero_grad()
        logits = fcomb.last_layer(fcomb.layers(sup_in)).squeeze(1)  # (K, H, W)
        bce = (wf * (F.softplus(logits) - sup_y * logits)).sum(dim=(-2, -1)).mean()
        probs = torch.sigmoid(logits)
        inter = (probs * sup_y).sum(dim=(-2, -1))
        sd = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(-2, -1)) + sup_y.sum(dim=(-2, -1)) + 1.0)).mean()
        l2 = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, orig_params))
        loss = 0.5 * bce + 0.5 * sd + l2_w * l2
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    adapt_ms = (time.perf_counter() - t0) * 1000.0

    fcomb.eval()
    preds = []
    with torch.no_grad():
        for i0 in range(0, qry_feats.shape[0], 32):
            i1 = min(i0 + 32, qry_feats.shape[0])
            zq = qry_mu[i0:i1].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
            qin = torch.cat([qry_feats[i0:i1], zq], dim=1)
            preds.append(torch.sigmoid(fcomb.last_layer(fcomb.layers(qin))).cpu())
    return torch.cat(preds, dim=0), adapt_ms


def make_lam_vec(ch_idx, lam_a, lam_b, lam_v, device="cuda"):
    vals = []
    for c in ch_idx:
        if c == 0:
            vals.append(lam_a)
        elif c == 1:
            vals.append(lam_b)
        else:
            vals.append(lam_v)
    return torch.tensor(vals, device=device, dtype=torch.float32)


def audit_tangent_basis(title, cache):
    lines = [f"\n--- Diagnostic A: Prior & Stage-I Tangent Basis Audit [{title}] ---"]
    mu = cache["mu"].numpy()
    sig = cache["sigma"].numpy()
    lines.append(f"  prior(x) mu  mean={np.round(mu.mean(0), 3)} | cross-img std={np.round(mu.std(0), 4)}")
    lines.append(f"  prior(x) sig mean={np.round(sig.mean(0), 3)} | cross-img std={np.round(sig.std(0), 4)}")

    phi = cache["phi11"]       # (N, 11, H, W)
    roi = cache["roi_bin"][:, 0] > 0.5  # (N, H, W)
    j_raw = phi[:, 2:8]        # (N, 6, H, W)
    b0 = phi[:, 0:2]           # (N, 2, H, W)

    j_rms_list, j_perp_rms_list, r2_list, sv_list = [], [], [], []
    for i in range(phi.shape[0]):
        m = roi[i]
        if m.sum() < 20:
            continue
        J_i = j_raw[i, :, m].T     # (P, 6)
        B_i = b0[i, :, m].T        # (P, 2)
        sol = torch.linalg.lstsq(B_i, J_i).solution  # (2, 6)
        J_perp = J_i - B_i @ sol
        j_norm2 = float((J_i ** 2).sum().item())
        jp_norm2 = float((J_perp ** 2).sum().item())
        r2 = 1.0 - (jp_norm2 / max(j_norm2, 1e-8))
        r2_list.append(r2)
        j_rms_list.append(torch.sqrt((J_i ** 2).mean(dim=0)).numpy())
        j_perp_rms_list.append(math.sqrt(jp_norm2 / (J_i.shape[0] * 6)))
        s = torch.linalg.svdvals(J_perp).numpy()
        sv_list.append(s / max(s.sum(), 1e-8))

    sv_mean = np.mean(sv_list, axis=0)
    eff_rank = float(np.exp(-np.sum(sv_mean * np.log(np.clip(sv_mean, 1e-12, None)))))
    lines.append(f"  J_1..J_6 ROI RMS per dim : {np.round(np.mean(j_rms_list, axis=0), 3)}")
    lines.append(f"  R^2 explained by [l, 1]  : {np.mean(r2_list):.4f} (residual J_perp RMS = {np.mean(j_perp_rms_list):.4f})")
    lines.append(f"  Normalized SV of J_perp  : {np.round(sv_mean, 4)} (effective rank = {eff_rank:.2f} / 6.0)")
    return "\n".join(lines)


def eval_seen_cached(net_s1, uc_net, dp_net, sup_cache, tst_cache, locked_cfg, pool, label_prefix, sup_raters=(0, 1, 2, 3), target_raters=(0, 1, 2, 3)):
    """Evaluates Seen R1..R4 using cached support prototypes on `sup_cache`."""
    tst_gts = tst_cache["masks"][:, target_raters]
    tst_roi = tst_cache["roi_bin"]
    results = {}

    # 1. Stage I Consensus
    p_cons = tst_cache["p_mean"].expand(-1, len(target_raters), -1, -1)
    d = compute_dice_per_case(p_cons, tst_gts).mean(axis=1)
    h = compute_hd95_parallel(p_cons, tst_gts, pool).mean(axis=1)
    ass = compute_assd_parallel(p_cons, tst_gts, pool)
    ece, bri = compute_roi_ece_and_brier(p_cons, tst_gts, tst_roi)
    results["0-shot Consensus"] = {"d": d, "h": h, "assd": ass, "ece": ece, "brier": bri, "deach": compute_dice_per_case(p_cons, tst_gts).mean(axis=0)}

    # 2. DPersonaFair (if provided)
    if dp_net is not None:
        dp_probs = []
        with torch.no_grad():
            for i0 in range(0, tst_cache["imgs"].shape[0], 32):
                i1 = min(i0 + 32, tst_cache["imgs"].shape[0])
                dp_probs.append(torch.sigmoid(dp_net.test_step(tst_cache["imgs"][i0:i1].cuda(), sample_num=100)).cpu())
        dp_p = torch.cat(dp_probs, dim=0)
        d = compute_dice_per_case(dp_p, tst_gts).mean(axis=1)
        h = compute_hd95_parallel(dp_p, tst_gts, pool).mean(axis=1)
        ass = compute_assd_parallel(dp_p, tst_gts, pool)
        ece, bri = compute_roi_ece_and_brier(dp_p, tst_gts, tst_roi)
        results["DPersonaFair"] = {"d": d, "h": h, "assd": ass, "ece": ece, "brier": bri, "deach": compute_dice_per_case(dp_p, tst_gts).mean(axis=0)}

    # 3. UCSP-Net v2 (if provided, already cached in ckpt)
    if uc_net is not None:
        uc_probs = []
        with torch.no_grad():
            for i0 in range(0, tst_cache["imgs"].shape[0], 32):
                i1 = min(i0 + 32, tst_cache["imgs"].shape[0])
                uc_probs.append(torch.sigmoid(uc_net.test_step(tst_cache["imgs"][i0:i1].cuda(), sample_num=100)).cpu())
        uc_p = torch.cat(uc_probs, dim=0)
        d = compute_dice_per_case(uc_p, tst_gts).mean(axis=1)
        h = compute_hd95_parallel(uc_p, tst_gts, pool).mean(axis=1)
        ass = compute_assd_parallel(uc_p, tst_gts, pool)
        ece, bri = compute_roi_ece_and_brier(uc_p, tst_gts, tst_roi)
        results["UCSP-Net v2"] = {"d": d, "h": h, "assd": ass, "ece": ece, "brier": bri, "deach": compute_dice_per_case(uc_p, tst_gts).mean(axis=0)}

    # 4. Convex MAP basis variants
    sup_phi = sup_cache["phi11"].cuda()
    sup_wh = sup_cache["w_hat"].cuda()
    y_sup = sup_cache["masks"][:, sup_raters].permute(1, 0, 2, 3).contiguous().cuda()
    tst_phi = tst_cache["phi11"].cuda()

    for bname, ch_idx in BASIS_SPECS.items():
        la, lb, lv = locked_cfg[bname]
        lam_vec = make_lam_vec(ch_idx, la, lb, lv, device="cuda")
        theta_r = solve_convex_map_seen_chunked(sup_phi[:, ch_idx], sup_wh, y_sup, lam_vec)
        logits = torch.einsum("rd,ndhw->nrhw", theta_r, tst_phi[:, ch_idx])
        probs = torch.sigmoid(logits).cpu()
        d = compute_dice_per_case(probs, tst_gts).mean(axis=1)
        h = compute_hd95_parallel(probs, tst_gts, pool).mean(axis=1)
        ass = compute_assd_parallel(probs, tst_gts, pool)
        ece, bri = compute_roi_ece_and_brier(probs, tst_gts, tst_roi)
        results[bname] = {"d": d, "h": h, "assd": ass, "ece": ece, "brier": bri, "deach": compute_dice_per_case(probs, tst_gts).mean(axis=0)}
    return results


def eval_fixed_support_fold(net_s1, uc_net, tgt_sup_cache, tst_cache, locked_cfg, fold_idx, opt, pool, target_raters=(4, 5), k_list=None):
    """
    Fixed-support-set evaluation for ONE fold across k_list and N_EPISODES.
    For each (K, episode), samples ONE fixed K-shot support set for ALL test images.
    """
    k_eval = K_LIST if k_list is None else k_list
    sup_phi = tgt_sup_cache["phi11"].cuda()
    sup_wh = tgt_sup_cache["w_hat"].cuda()
    sup_msks = tgt_sup_cache["masks"][:, target_raters].cuda()  # (N_sup, R, H, W)
    sup_imgs = tgt_sup_cache["imgs"].cuda()
    sup_feats = tgt_sup_cache["feats"].cuda()
    sup_mu = tgt_sup_cache["mu"].cuda()

    tst_phi = tst_cache["phi11"].cuda()
    tst_gts = tst_cache["masks"][:, target_raters]
    tst_roi = tst_cache["roi_bin"]
    tst_feats = tst_cache["feats"].cuda()
    tst_mu = tst_cache["mu"].cuda()

    n_sup = sup_phi.shape[0]
    n_tst = tst_gts.shape[0]
    n_rat = len(target_raters)

    method_names = ["UCSP-Net v2", "Few-Shot Fcomb-FT"] + list(BASIS_SPECS.keys())
    out = {k: {m: {"ep_dice": [], "ep_hd95": [], "ep_ece": [], "ep_bri": [], "ep_assd": [], "adapt_ms": [], "case_d": [], "case_h": []} for m in method_names} for k in k_eval}

    # 0-shot Consensus once
    p0 = tst_cache["p_mean"].expand(-1, n_rat, -1, -1)
    d0 = compute_dice_per_case(p0, tst_gts).mean(axis=1)
    h0 = compute_hd95_parallel(p0, tst_gts, pool).mean(axis=1)
    ece0, bri0 = compute_roi_ece_and_brier(p0, tst_gts, tst_roi)
    assd0 = compute_assd_parallel(p0, tst_gts, pool)
    consensus_res = {"dice": d0, "hd95": h0, "ece": ece0, "brier": bri0, "assd": assd0}

    for k in k_eval:
        ep_indices = []
        for ep in range(N_EPISODES):
            rng = np.random.RandomState(opt.RANDOM_SEED + ep * 101 + fold_idx)
            chosen = rng.choice(n_sup, size=k, replace=(n_sup < k)).tolist()
            ep_indices.append(chosen)
        ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)  # (N_EP, K)

        # 1. Convex MAP variants (batched across all N_EP * n_rat simultaneously!)
        for bname, ch_idx in BASIS_SPECS.items():
            la, lb, lv = locked_cfg[bname]
            lam_vec = make_lam_vec(ch_idx, la, lb, lv, device="cuda")
            idx_rep = ep_idx_t.repeat(n_rat, 1)  # (n_rat * N_EP, K)
            ph_k = sup_phi[:, ch_idx][idx_rep]
            wh_k = sup_wh[idx_rep]
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(n_rat)], dim=0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            th, _ = solve_convex_map_newton(ph_k, wh_k, y_k, lam_vec)
            torch.cuda.synchronize()
            per_rater_ms = ((time.perf_counter() - t0) * 1000.0) / (N_EPISODES * n_rat)

            th_re = th.reshape(n_rat, N_EPISODES, len(ch_idx))  # (R, EP, D)
            for ep in range(N_EPISODES):
                pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_phi[:, ch_idx])).cpu()
                cd = compute_dice_per_case(pr, tst_gts).mean(axis=1)
                ch = compute_hd95_parallel(pr, tst_gts, pool).mean(axis=1)
                ece, bri = compute_roi_ece_and_brier(pr, tst_gts, tst_roi)
                out[k][bname]["ep_dice"].append(float(cd.mean()))
                out[k][bname]["ep_hd95"].append(float(ch.mean()))
                out[k][bname]["ep_ece"].append(ece)
                out[k][bname]["ep_bri"].append(bri)
                out[k][bname]["adapt_ms"].append(per_rater_ms)
                out[k][bname]["case_d"].append(cd)
                out[k][bname]["case_h"].append(ch)
                if k == 5 and ep == 0:
                    out[k][bname]["ep_assd"].append(compute_assd_parallel(pr, tst_gts, pool))

        # 2. UCSP-Net v2 & Few-Shot Fcomb-FT per episode
        for ep in range(N_EPISODES):
            c_idx = ep_indices[ep]
            s_img = sup_imgs[c_idx]
            s_msk = sup_msks[c_idx].permute(1, 0, 2, 3).contiguous()  # (R, K, H, W)

            # UCSP-Net v2
            if uc_net is not None:
                with torch.no_grad():
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    c_r, e_r = uc_net.encode_support_pairs(s_img, s_msk)
                    torch.cuda.synchronize()
                    uc_ms = ((time.perf_counter() - t0) * 1000.0) / n_rat
                    uc_l = []
                    for i0 in range(0, n_tst, 32):
                        i1 = min(i0 + 32, n_tst)
                        lg, _, _, _ = uc_net.forward_with_prototypes(tst_cache["imgs"][i0:i1].cuda(), c_r, e_r)
                        uc_l.append(torch.sigmoid(lg).cpu())
                    pr_uc = torch.cat(uc_l, dim=0)
                cd = compute_dice_per_case(pr_uc, tst_gts).mean(axis=1)
                ch = compute_hd95_parallel(pr_uc, tst_gts, pool).mean(axis=1)
                ece, bri = compute_roi_ece_and_brier(pr_uc, tst_gts, tst_roi)
                out[k]["UCSP-Net v2"]["ep_dice"].append(float(cd.mean()))
                out[k]["UCSP-Net v2"]["ep_hd95"].append(float(ch.mean()))
                out[k]["UCSP-Net v2"]["ep_ece"].append(ece)
                out[k]["UCSP-Net v2"]["ep_bri"].append(bri)
                out[k]["UCSP-Net v2"]["adapt_ms"].append(uc_ms)
                out[k]["UCSP-Net v2"]["case_d"].append(cd)
                out[k]["UCSP-Net v2"]["case_h"].append(ch)
                if k == 5 and ep == 0:
                    out[k]["UCSP-Net v2"]["ep_assd"].append(compute_assd_parallel(pr_uc, tst_gts, pool))

            # Few-Shot Fcomb-FT (per rater independently)
            ft_probs_r = []
            ft_ms_list = []
            for r in range(n_rat):
                pr_r, ms_r = run_fcomb_fewshot_ft(
                    net_s1.fcomb,
                    sup_feats[c_idx],
                    sup_mu[c_idx],
                    sup_wh[c_idx],
                    sup_msks[c_idx, r],
                    tst_feats,
                    tst_mu,
                )
                ft_probs_r.append(pr_r)
                ft_ms_list.append(ms_r)
            pr_ft = torch.cat(ft_probs_r, dim=1)  # (N_tst, R, H, W)
            cd = compute_dice_per_case(pr_ft, tst_gts).mean(axis=1)
            ch = compute_hd95_parallel(pr_ft, tst_gts, pool).mean(axis=1)
            ece, bri = compute_roi_ece_and_brier(pr_ft, tst_gts, tst_roi)
            out[k]["Few-Shot Fcomb-FT"]["ep_dice"].append(float(cd.mean()))
            out[k]["Few-Shot Fcomb-FT"]["ep_hd95"].append(float(ch.mean()))
            out[k]["Few-Shot Fcomb-FT"]["ep_ece"].append(ece)
            out[k]["Few-Shot Fcomb-FT"]["ep_bri"].append(bri)
            out[k]["Few-Shot Fcomb-FT"]["adapt_ms"].append(float(np.mean(ft_ms_list)))
            out[k]["Few-Shot Fcomb-FT"]["case_d"].append(cd)
            out[k]["Few-Shot Fcomb-FT"]["case_h"].append(ch)
            if k == 5 and ep == 0:
                out[k]["Few-Shot Fcomb-FT"]["ep_assd"].append(compute_assd_parallel(pr_ft, tst_gts, pool))

    return consensus_res, out


def load_net(ckpt_path, arch, use_ddc):
    opt = Config("configs/params_riga.yaml")
    net = UCSPersona(
        input_channels=opt.INPUT_CHANNEL,
        num_classes=opt.OUTPUT_CHANNEL,
        latent_dim=6,
        no_convs_fcomb=4,
        num_experts=4,
        reg_factor=1e-5,
        original_backbone=False,
        use_ddc=use_ddc,
        arch=arch,
        tau_0=0.12,
    )
    if arch == "ucsp_full" and use_ddc:
        net.load_stage1_weights(ckpt_path, map_location="cpu")
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        missing, unexpected = net.load_state_dict(ckpt["model"], strict=False)
        bad_m = [k for k in missing if k != "seen_ab_r"]
        if bad_m or unexpected:
            raise RuntimeError(f"Unexpected state_dict mismatch in {ckpt_path}: missing={bad_m}, unexpected={unexpected}")
    net.cuda().eval()
    return net


def _make_uniform_w(w_like):
    _, _, H, W = w_like.shape
    return torch.full_like(w_like, 1.0 / float(H * W))
