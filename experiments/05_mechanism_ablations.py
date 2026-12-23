"""Experiment 05: Mechanism ablations (w_roi vs uniform, leave-one-basis-out, prior sensitivity, R3 K=1..20, interpretability)."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from romap_seg.paths import REPORT_DIR, setup_runtime

setup_runtime(chdir_legacy=True)

from romap_seg.eval_core import (
    BASIS_SPECS,
    N_EPISODES,
    load_net,
    make_lam_vec,
    precompute_indices_cache,
    precompute_loader_cache,
    run_fcomb_fewshot_ft,
    solve_convex_map_newton,
    solve_convex_map_seen_chunked,
)
from romap_seg.metrics import (
    compute_dice_per_case,
    compute_roi_ece_and_brier,
)

import copy
import multiprocessing as mp
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import rankdata



from configs.config import Config
from dataloader.riga_dataset import RigaPlusSpliter
from lib.metrics_journal import compute_ece, paired_wilcoxon_pvalue, safe_hd95

OUT_REPORT = os.path.join(REPORT_DIR, "05_mechanism_ablations.txt")
LOCKED_LA = 0.8
LOCKED_LB = 0.2
LOCKED_LV = 1.5
PHYSICS5_CH = BASIS_SPECS["Physics5"]  # [0, 1, 8, 9, 10]
B0_CH = BASIS_SPECS["B0_Global2"]       # [0, 1]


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


def run_fcomb_lastlayer_ft(fcomb_template, sup_feats, sup_mu, sup_w_hat, sup_y, qry_feats, qry_mu, steps=25, lr=2e-3, l2_w=0.02):
    """
    Low-DoF neural baseline: freezes `fcomb.layers` and adapts ONLY `fcomb.last_layer`
    (17 parameters: 1x1 conv weight + bias) with the identical loss and L2 anchor.
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fcomb = copy.deepcopy(fcomb_template).cuda()
    fcomb.eval()
    for p in fcomb.layers.parameters():
        p.requires_grad_(False)
    params = [p for p in fcomb.last_layer.parameters()]
    for p in params:
        p.requires_grad_(True)
    orig_params = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=lr)

    _, _, H, W = sup_feats.shape
    z_sup = sup_mu.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
    with torch.no_grad():
        feat_fixed = fcomb.layers(torch.cat([sup_feats, z_sup], dim=1))
    wf = sup_w_hat.squeeze(1)

    for _ in range(steps):
        opt.zero_grad()
        logits = fcomb.last_layer(feat_fixed).squeeze(1)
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

    preds = []
    with torch.no_grad():
        for i0 in range(0, qry_feats.shape[0], 32):
            i1 = min(i0 + 32, qry_feats.shape[0])
            zq = qry_mu[i0:i1].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
            qin = torch.cat([qry_feats[i0:i1], zq], dim=1)
            preds.append(torch.sigmoid(fcomb.last_layer(fcomb.layers(qin))).cpu())
    return torch.cat(preds, dim=0), adapt_ms


def _make_uniform_w(w_like):
    _, _, H, W = w_like.shape
    return torch.full_like(w_like, 1.0 / float(H * W))


@torch.no_grad()
def run_exp1a_and_1b(suite_title, protocol, folds, s1_dir, pool):
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol=protocol, val_ratio=0.15)
    target_raters = (4, 5)
    k_ab = [1, 2, 3, 5]
    k_sens = [1, 3, 5]

    variants_1a = [
        ("B0_Global2", B0_CH, False),
        ("Physics5_UniformW", PHYSICS5_CH, True),
        ("Physics5_NoU", [0, 1, 9, 10], False),
        ("Physics5_NoCFisher", [0, 1, 8, 10], False),
        ("Physics5_NoGPerp", [0, 1, 8, 9], False),
        ("Physics5_Full", PHYSICS5_CH, False),
    ]

    sens_cfgs = (
        [(f"scale={sc}", LOCKED_LA * sc, LOCKED_LB * sc, LOCKED_LV * sc) for sc in [0.25, 0.5, 1.0, 2.0, 4.0]]
        + [(f"lv={lv}", LOCKED_LA, LOCKED_LB, lv) for lv in [0.5, 1.0, 1.5, 3.0, 6.0]]
    )

    agg_1a = {
        k: {v[0]: {"ep_d": [], "ep_h": [], "ep_nsd1": [], "ep_nsd2": [], "ece": [], "uece": [], "bri": [], "case_d": [], "case_h": [], "case_nsd2": []} for v in variants_1a}
        for k in k_ab
    }
    agg_1b = {
        k: {c[0]: {"ep_d": [], "ep_h": [], "ep_nsd2": [], "ece": []} for c in sens_cfgs}
        for k in k_sens
    }

    for f in folds:
        _, _, test_loader = spliter.get_datasets(fold_idx=f)
        cand_idx = spliter.splits[f]["subtrain_index"] if protocol == "kfold" else spliter.splits[f]["target_support_index"]
        s1_net = load_net(os.path.join(s1_dir, f"UCSPersona1_RIGA_{f}_best.pth"), "ucsp_full", True)
        sup_cache = precompute_indices_cache(s1_net, spliter.dataset, cand_idx)
        tst_cache = precompute_loader_cache(s1_net, test_loader)

        sup_phi = sup_cache["phi11"].cuda()
        sup_wh = sup_cache["w_hat"].cuda()
        sup_wu = _make_uniform_w(sup_wh)
        sup_msks = sup_cache["masks"][:, target_raters].cuda()

        tst_phi = tst_cache["phi11"].cuda()
        tst_gts = tst_cache["masks"][:, target_raters]
        tst_roi = tst_cache["roi_bin"]
        tst_umap = tst_cache["u_map"]

        n_sup = sup_phi.shape[0]
        n_rat = len(target_raters)

        # Exp 1A
        for k in k_ab:
            ep_indices = [np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=k, replace=(n_sup < k)).tolist() for ep in range(N_EPISODES)]
            ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
            idx_rep = ep_idx_t.repeat(n_rat, 1)
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(n_rat)], dim=0)

            for vname, ch_idx, use_unif in variants_1a:
                lam_vec = make_lam_vec(ch_idx, LOCKED_LA, LOCKED_LB, LOCKED_LV, device="cuda")
                w_use = sup_wu if use_unif else sup_wh
                th, _ = solve_convex_map_newton(sup_phi[:, ch_idx][idx_rep], w_use[idx_rep], y_k, lam_vec)
                th_re = th.reshape(n_rat, N_EPISODES, len(ch_idx))

                for ep in range(N_EPISODES):
                    pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_phi[:, ch_idx])).cpu()
                    cd = compute_dice_per_case(pr, tst_gts).mean(axis=1)
                    ch, cn1, cn2 = compute_surface_metrics_parallel(pr, tst_gts, pool)
                    ch_m, cn1_m, cn2_m = ch.mean(axis=1), cn1.mean(axis=1), cn2.mean(axis=1)
                    ece, bri = compute_roi_ece_and_brier(pr, tst_gts, tst_roi)
                    uece = compute_uncertain_ece(pr, tst_gts, tst_umap)
                    d_slot = agg_1a[k][vname]
                    d_slot["ep_d"].append(float(cd.mean()))
                    d_slot["ep_h"].append(float(ch_m.mean()))
                    d_slot["ep_nsd1"].append(float(cn1_m.mean()))
                    d_slot["ep_nsd2"].append(float(cn2_m.mean()))
                    d_slot["ece"].append(ece)
                    d_slot["uece"].append(uece)
                    d_slot["bri"].append(bri)
                    d_slot["case_d"].append(cd)
                    d_slot["case_h"].append(ch_m)
                    d_slot["case_nsd2"].append(cn2_m)

        # Exp 1B
        for k in k_sens:
            ep_indices = [np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=k, replace=(n_sup < k)).tolist() for ep in range(N_EPISODES)]
            ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
            idx_rep = ep_idx_t.repeat(n_rat, 1)
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(n_rat)], dim=0)
            ph_k = sup_phi[:, PHYSICS5_CH][idx_rep]
            wh_k = sup_wh[idx_rep]

            for cname, la, lb, lv in sens_cfgs:
                lam_vec = make_lam_vec(PHYSICS5_CH, la, lb, lv, device="cuda")
                th, _ = solve_convex_map_newton(ph_k, wh_k, y_k, lam_vec)
                th_re = th.reshape(n_rat, N_EPISODES, len(PHYSICS5_CH))
                for ep in range(N_EPISODES):
                    pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_phi[:, PHYSICS5_CH])).cpu()
                    cd = compute_dice_per_case(pr, tst_gts).mean(axis=1)
                    ch, _, cn2 = compute_surface_metrics_parallel(pr, tst_gts, pool)
                    ece, _ = compute_roi_ece_and_brier(pr, tst_gts, tst_roi)
                    agg_1b[k][cname]["ep_d"].append(float(cd.mean()))
                    agg_1b[k][cname]["ep_h"].append(float(ch.mean()))
                    agg_1b[k][cname]["ep_nsd2"].append(float(cn2.mean()))
                    agg_1b[k][cname]["ece"].append(ece)

        del s1_net
        print(f"Finished Exp 1A/1B {suite_title} fold {f}", flush=True)

    # Fold-averaged episode vectors
    n_f = len(folds)
    def _fold_ep_mean(vals):
        return np.array(vals, dtype=np.float64).reshape(n_f, N_EPISODES).mean(axis=0)

    def _fold_case_ep_mean(lst):
        out_f = []
        for fi in range(n_f):
            chunk = lst[fi * N_EPISODES : (fi + 1) * N_EPISODES]
            out_f.append(np.mean(chunk, axis=0))
        return np.concatenate(out_f)

    lines = ["\n" + "=" * 96, f"EXP 1A: LEAVE-ONE-BASIS-OUT & WEIGHTING ABLATION [{suite_title}]", "=" * 96]
    # Collect p-values across K for Holm-Bonferroni within this suite
    raw_p_b0, raw_p_unif = [], []
    stats_cache = {}
    for k in k_ab:
        full_d = _fold_case_ep_mean(agg_1a[k]["Physics5_Full"]["case_d"])
        b0_d = _fold_case_ep_mean(agg_1a[k]["B0_Global2"]["case_d"])
        un_d = _fold_case_ep_mean(agg_1a[k]["Physics5_UniformW"]["case_d"])
        full_h = _fold_case_ep_mean(agg_1a[k]["Physics5_Full"]["case_h"])
        b0_h = _fold_case_ep_mean(agg_1a[k]["B0_Global2"]["case_h"])
        full_n2 = _fold_case_ep_mean(agg_1a[k]["Physics5_Full"]["case_nsd2"])
        b0_n2 = _fold_case_ep_mean(agg_1a[k]["B0_Global2"]["case_nsd2"])
        st_b0 = paired_stats_summary(full_d, b0_d)
        st_un = paired_stats_summary(full_d, un_d)
        st_h_b0 = paired_stats_summary(full_h, b0_h)
        st_n2_b0 = paired_stats_summary(full_n2, b0_n2)
        raw_p_b0.append(st_b0[3])
        raw_p_unif.append(st_un[3])
        stats_cache[k] = (st_b0, st_un, st_h_b0, st_n2_b0)

    holm_b0 = holm_bonferroni(raw_p_b0)
    holm_un = holm_bonferroni(raw_p_unif)

    for idx_k, k in enumerate(k_ab):
        lines.append(f"\n--- K = {k}-shot (Unseen [R5, R6], 20 Fixed Episodes) ---")
        for vname, _, _ in variants_1a:
            ds = agg_1a[k][vname]
            ep_d = _fold_ep_mean(ds["ep_d"])
            ep_h = _fold_ep_mean(ds["ep_h"])
            ep_n1 = _fold_ep_mean(ds["ep_nsd1"])
            ep_n2 = _fold_ep_mean(ds["ep_nsd2"])
            lines.append(
                f"  [{vname:<18}] Dice={ep_d.mean()*100:.2f}±{ep_d.std()*100:.2f}% | "
                f"HD95={ep_h.mean():.3f}±{ep_h.std():.3f} | "
                f"NSD@1={ep_n1.mean()*100:.2f}% | NSD@2={ep_n2.mean()*100:.2f}% | "
                f"ROI-ECE={np.mean(ds['ece']):.4f} | U-ECE={np.mean(ds['uece']):.4f} | Brier={np.mean(ds['bri']):.4f}"
            )
        st_b0, st_un, st_h_b0, st_n2_b0 = stats_cache[k]
        lines.append(
            f"  >> Full vs B0_Global2 (Dice): Δ={st_b0[0]*100:+.3f}% 95%CI=[{st_b0[1]*100:+.3f}%, {st_b0[2]*100:+.3f}%] | "
            f"r={st_b0[4]:+.3f} | p_raw={st_b0[3]:.2e}, p_holm={holm_b0[idx_k]:.2e}"
        )
        lines.append(
            f"  >> Full vs B0_Global2 (Boundary): ΔHD95={st_h_b0[0]:+.4f}px (95%CI=[{st_h_b0[1]:+.4f}, {st_h_b0[2]:+.4f}], p={st_h_b0[3]:.2e}) | "
            f"ΔNSD@2={st_n2_b0[0]*100:+.3f}% (95%CI=[{st_n2_b0[1]*100:+.3f}%, {st_n2_b0[2]*100:+.3f}%], p={st_n2_b0[3]:.2e})"
        )
        lines.append(
            f"  >> Full vs UniformW (Dice)  : Δ={st_un[0]*100:+.3f}% 95%CI=[{st_un[1]*100:+.3f}%, {st_un[2]*100:+.3f}%] | "
            f"r={st_un[4]:+.3f} | p_raw={st_un[3]:.2e}, p_holm={holm_un[idx_k]:.2e}"
        )

    lines.extend(["\n" + "=" * 96, f"EXP 1B: PRIOR SENSITIVITY PLATEAU [{suite_title}]", "=" * 96])
    for k in k_sens:
        lines.append(f"\n--- K = {k}-shot ---")
        for cname, _, _, _ in sens_cfgs:
            ds = agg_1b[k][cname]
            ep_d = _fold_ep_mean(ds["ep_d"])
            ep_h = _fold_ep_mean(ds["ep_h"])
            ep_n2 = _fold_ep_mean(ds["ep_nsd2"])
            lines.append(
                f"  [{cname:<11}] Dice={ep_d.mean()*100:.2f}±{ep_d.std()*100:.2f}% | "
                f"HD95={ep_h.mean():.3f} | NSD@2={ep_n2.mean()*100:.2f}% | ROI-ECE={np.mean(ds['ece']):.4f}"
            )
    return "\n".join(lines)


def run_exp1c_rotated_r3_scaling(pool):
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol="kfold", val_ratio=0.15)
    target_raters = (2, 5)  # R3, R6
    k_grid = [1, 2, 3, 5, 10, 20]
    methods = ["B0_Global2", "Physics5", "Fcomb-LastLayer-FT", "Fcomb-Full-FT"]
    folds = [0, 1, 2, 3]

    agg = {
        k: {m: {"ep_d": [], "ep_h": [], "ep_nsd2": [], "ece": [], "bri": [], "ms": [], "case_d": [], "ep_rat_d": []} for m in methods}
        for k in k_grid
    }
    cons_d, cons_h, cons_n2, cons_ece, cons_bri, cons_rat = [], [], [], [], [], []

    for f in folds:
        _, _, test_loader = spliter.get_datasets(fold_idx=f)
        sub_idx = spliter.splits[f]["subtrain_index"]
        s1_net = load_net(f"../models/RIGA_cup_rotR3_S1_DDC/UCSPersona1_RIGA_{f}_best.pth", "ucsp_full", True)
        sup_cache = precompute_indices_cache(s1_net, spliter.dataset, sub_idx)
        tst_cache = precompute_loader_cache(s1_net, test_loader)

        sup_phi = sup_cache["phi11"].cuda()
        sup_wh = sup_cache["w_hat"].cuda()
        sup_msks = sup_cache["masks"][:, target_raters].cuda()
        sup_feats = sup_cache["feats"].cuda()
        sup_mu = sup_cache["mu"].cuda()

        tst_phi = tst_cache["phi11"].cuda()
        tst_gts = tst_cache["masks"][:, target_raters]
        tst_roi = tst_cache["roi_bin"]
        tst_feats = tst_cache["feats"].cuda()
        tst_mu = tst_cache["mu"].cuda()

        n_sup = sup_phi.shape[0]
        n_rat = len(target_raters)

        # 0-shot Consensus
        p0 = tst_cache["p_mean"].expand(-1, n_rat, -1, -1)
        d0_all = compute_dice_per_case(p0, tst_gts)
        h0, _, n2_0 = compute_surface_metrics_parallel(p0, tst_gts, pool)
        ece0, bri0 = compute_roi_ece_and_brier(p0, tst_gts, tst_roi)
        cons_d.append(d0_all.mean(axis=1))
        cons_h.append(h0.mean(axis=1))
        cons_n2.append(n2_0.mean(axis=1))
        cons_ece.append(ece0)
        cons_bri.append(bri0)
        cons_rat.append(d0_all.mean(axis=0))

        for k in k_grid:
            ep_indices = [np.random.RandomState(opt.RANDOM_SEED + ep * 101 + f).choice(n_sup, size=k, replace=(n_sup < k)).tolist() for ep in range(N_EPISODES)]
            ep_idx_t = torch.tensor(ep_indices, device="cuda", dtype=torch.long)
            idx_rep = ep_idx_t.repeat(n_rat, 1)
            y_k = torch.cat([sup_msks[:, r][ep_idx_t] for r in range(n_rat)], dim=0)

            for mname, ch_idx, lv_val in [("B0_Global2", B0_CH, 0.0), ("Physics5", PHYSICS5_CH, LOCKED_LV)]:
                lam_vec = make_lam_vec(ch_idx, LOCKED_LA, LOCKED_LB, lv_val, device="cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    th, _ = solve_convex_map_newton(sup_phi[:, ch_idx][idx_rep], sup_wh[idx_rep], y_k, lam_vec)
                torch.cuda.synchronize()
                ms_per_r = ((time.perf_counter() - t0) * 1000.0) / (N_EPISODES * n_rat)
                th_re = th.reshape(n_rat, N_EPISODES, len(ch_idx))
                for ep in range(N_EPISODES):
                    with torch.no_grad():
                        pr = torch.sigmoid(torch.einsum("rd,ndhw->nrhw", th_re[:, ep], tst_phi[:, ch_idx])).cpu()
                    cd_all = compute_dice_per_case(pr, tst_gts)
                    cd = cd_all.mean(axis=1)
                    ch, _, cn2 = compute_surface_metrics_parallel(pr, tst_gts, pool)
                    ece, bri = compute_roi_ece_and_brier(pr, tst_gts, tst_roi)
                    slot = agg[k][mname]
                    slot["ep_d"].append(float(cd.mean()))
                    slot["ep_h"].append(float(ch.mean()))
                    slot["ep_nsd2"].append(float(cn2.mean()))
                    slot["ece"].append(ece)
                    slot["bri"].append(bri)
                    slot["ms"].append(ms_per_r)
                    slot["case_d"].append(cd)
                    slot["ep_rat_d"].append(cd_all.mean(axis=0))

            for mname, ft_fn in [("Fcomb-LastLayer-FT", run_fcomb_lastlayer_ft), ("Fcomb-Full-FT", run_fcomb_fewshot_ft)]:
                for ep in range(N_EPISODES):
                    c_idx = ep_indices[ep]
                    pr_list, ms_list = [], []
                    for r in range(n_rat):
                        pr_r, ms_r = ft_fn(
                            s1_net.fcomb, sup_feats[c_idx], sup_mu[c_idx], sup_wh[c_idx],
                            sup_msks[c_idx, r], tst_feats, tst_mu
                        )
                        pr_list.append(pr_r)
                        ms_list.append(ms_r)
                    pr = torch.cat(pr_list, dim=1)
                    cd_all = compute_dice_per_case(pr, tst_gts)
                    cd = cd_all.mean(axis=1)
                    ch, _, cn2 = compute_surface_metrics_parallel(pr, tst_gts, pool)
                    ece, bri = compute_roi_ece_and_brier(pr, tst_gts, tst_roi)
                    slot = agg[k][mname]
                    slot["ep_d"].append(float(cd.mean()))
                    slot["ep_h"].append(float(ch.mean()))
                    slot["ep_nsd2"].append(float(cn2.mean()))
                    slot["ece"].append(ece)
                    slot["bri"].append(bri)
                    slot["ms"].append(float(np.mean(ms_list)))
                    slot["case_d"].append(cd)
                    slot["ep_rat_d"].append(cd_all.mean(axis=0))

        del s1_net
        print(f"Finished Exp 1C Rotated-R3 fold {f}", flush=True)

    n_f = len(folds)
    def _fep(vals):
        return np.array(vals, dtype=np.float64).reshape(n_f, N_EPISODES).mean(axis=0)

    def _fcase(lst):
        return np.concatenate([np.mean(lst[fi * N_EPISODES : (fi + 1) * N_EPISODES], axis=0) for fi in range(n_f)])

    c_d = np.concatenate(cons_d)
    c_h = np.concatenate(cons_h)
    c_n2 = np.concatenate(cons_n2)
    c_r = np.mean(cons_rat, axis=0) * 100.0
    lines = [
        "\n" + "=" * 96,
        "EXP 1C: ROTATED-R3 K-SCALING CROSSOVER (K=1,2,3,5,10,20) & LOW-DOF FT BASELINE [Unseen R3, R6]",
        f"0-shot Consensus: Dice={c_d.mean()*100:.2f}% [R3={c_r[0]:.2f}, R6={c_r[1]:.2f}] | HD95={c_h.mean():.3f} | NSD@2={c_n2.mean()*100:.2f}% | ROI-ECE={np.mean(cons_ece):.4f}",
        "=" * 96,
    ]
    for k in k_grid:
        lines.append(f"\n--- K = {k}-shot ---")
        ph_cd = _fcase(agg[k]["Physics5"]["case_d"])
        ll_cd = _fcase(agg[k]["Fcomb-LastLayer-FT"]["case_d"])
        fl_cd = _fcase(agg[k]["Fcomb-Full-FT"]["case_d"])
        for m in methods:
            ds = agg[k][m]
            ep_d = _fep(ds["ep_d"])
            ep_h = _fep(ds["ep_h"])
            ep_n2 = _fep(ds["ep_nsd2"])
            rat_d = np.mean(ds["ep_rat_d"], axis=0) * 100.0
            lines.append(
                f"  [{m:<19}] Dice={ep_d.mean()*100:.2f}±{ep_d.std()*100:.2f}% [{rat_d[0]:.2f} {rat_d[1]:.2f}] | "
                f"HD95={ep_h.mean():.3f} | NSD@2={ep_n2.mean()*100:.2f}% | "
                f"ROI-ECE={np.mean(ds['ece']):.4f} | Brier={np.mean(ds['bri']):.4f} | Adapt={np.mean(ds['ms']):.1f}ms"
            )
        st_ll = paired_stats_summary(ph_cd, ll_cd)
        st_fl = paired_stats_summary(ph_cd, fl_cd)
        lines.append(
            f"  >> Physics5 vs LastLayer-FT: Δ={st_ll[0]*100:+.2f}% 95%CI=[{st_ll[1]*100:+.2f}%, {st_ll[2]*100:+.2f}%] | p={st_ll[3]:.2e}"
        )
        lines.append(
            f"  >> Physics5 vs Full-FT     : Δ={st_fl[0]*100:+.2f}% 95%CI=[{st_fl[1]*100:+.2f}%, {st_fl[2]*100:+.2f}%] | p={st_fl[3]:.2e}"
        )
    return "\n".join(lines)


@torch.no_grad()
def run_exp1d_theta_interpretability():
    opt = Config("configs/params_riga.yaml")
    spliter = RigaPlusSpliter(opt, target="cup", rater_indices=[0, 1, 2, 3, 4, 5], protocol="kfold", val_ratio=0.15)
    lam_vec = make_lam_vec(PHYSICS5_CH, LOCKED_LA, LOCKED_LB, LOCKED_LV, device="cuda")

    thetas_folds = []
    areas_folds = []
    for f in [0, 1, 2, 3]:
        sub_idx = spliter.splits[f]["subtrain_index"]
        s1_net = load_net(f"../models/RIGA_cup_S1_DDC/UCSPersona1_RIGA_{f}_best.pth", "ucsp_full", True)
        sub_cache = precompute_indices_cache(s1_net, spliter.dataset, sub_idx)
        sup_phi = sub_cache["phi11"][:, PHYSICS5_CH].cuda()
        sup_wh = sub_cache["w_hat"].cuda()
        y_sup = sub_cache["masks"].permute(1, 0, 2, 3).contiguous().cuda()  # (6, N, H, W)
        theta_r = solve_convex_map_seen_chunked(sup_phi, sup_wh, y_sup, lam_vec).cpu().numpy()
        mean_area = sub_cache["masks"].sum(dim=(-2, -1)).mean(dim=0).cpu().numpy()  # (6,)
        thetas_folds.append(theta_r)
        areas_folds.append(mean_area)
        del s1_net

    th_arr = np.stack(thetas_folds, axis=0)   # (4, 6, 5)
    ar_arr = np.stack(areas_folds, axis=0)    # (4, 6)
    mean_area = ar_arr.mean(axis=0)
    mean_th = th_arr.mean(axis=0)
    std_th = th_arr.std(axis=0)

    lines = [
        "\n" + "=" * 96,
        "EXP 1D: PER-RATER PHYSICAL PARAMETER INTERPRETABILITY (Physics5 theta_r across 4 Folds)",
        "Channels: [a (logit slope), b (threshold shift), c_u (uncertainty), c_fisher (contrast), c_gperp (boundary grad)]",
        "=" * 96,
    ]
    for r in range(6):
        role = "Seen" if r < 4 else "Unseen"
        lines.append(
            f"  R{r+1} ({role:<6}, area={mean_area[r]:6.1f}px): "
            f"a={mean_th[r,0]:.3f}±{std_th[r,0]:.3f} | "
            f"b={mean_th[r,1]:+.3f}±{std_th[r,1]:.3f} | "
            f"c_u={mean_th[r,2]:+.3f}±{std_th[r,2]:.3f} | "
            f"c_fisher={mean_th[r,3]:+.3f}±{std_th[r,3]:.3f} | "
            f"c_gperp={mean_th[r,4]:+.3f}±{std_th[r,4]:.3f}"
        )
    corr_b = float(np.corrcoef(mean_area, mean_th[:, 1])[0, 1])
    corr_cu = float(np.corrcoef(mean_area, mean_th[:, 2])[0, 1])
    lines.append(f"  Pearson corr(mean_area, b)={corr_b:+.4f}, corr(mean_area, c_u)={corr_cu:+.4f}")
    return "\n".join(lines)


def main():
    t0 = time.time()
    n_workers = min(24, os.cpu_count() or 8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        rep_kf = run_exp1a_and_1b("RIGA+ Cup 4-Fold CV", "kfold", [0, 1, 2, 3], "../models/RIGA_cup_S1_DDC", pool)
        rep_cd = run_exp1a_and_1b("RIGA+ Cup MESSIDOR 440 Blind", "cross_domain", [0], "../models/RIGA_cd_cup_S1_DDC", pool)
        rep_rot = run_exp1c_rotated_r3_scaling(pool)

    rep_interp = run_exp1d_theta_interpretability()
    elapsed = time.time() - t0
    full_rep = (
        f"HYBRID PHASE 1 REPORT: RIGA+ MECHANISM ABLATIONS, BOUNDARY METRICS & PARETO FRONTIER\n"
        f"Locked Priors (from Cup Fold-0 Val, 0 test tuning): la={LOCKED_LA}, lb={LOCKED_LB}, lv={LOCKED_LV}\n"
        + rep_kf + "\n" + rep_cd + "\n" + rep_rot + "\n" + rep_interp + f"\n\nPhase 1 elapsed: {elapsed:.1f}s\n"
    )
    print(full_rep)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(full_rep)
    print(f"Saved Phase 1 report to {OUT_REPORT}")


if __name__ == "__main__":
    main()